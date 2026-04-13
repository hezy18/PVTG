"""Qwen-Image-Edit pipeline: load, run, and helpers."""

import gc
import math
import threading
import warnings

import torch
from diffusers import DiffusionPipeline
from PIL import Image

BASE_MODEL_ID = "Qwen/Qwen-Image-Edit-2511"
DIRECT_GPU_LOAD_THRESHOLD_GB = 60.0
_BYTES_PER_GIB = 1024**3

# Optional pipeline cache used when callers want to reuse loaded models across
# repeated stage invocations.
_pipe_cache: dict[int | None, DiffusionPipeline] = {}


def _get_cuda_device(gpu_id: int | None = None) -> torch.device | None:
    if not torch.cuda.is_available():
        return None
    idx = gpu_id if gpu_id is not None else torch.cuda.current_device()
    return torch.device("cuda", idx)


def _get_cuda_memory_gb(gpu_id: int | None = None) -> float | None:
    device = _get_cuda_device(gpu_id)
    if device is None:
        return None
    props = torch.cuda.get_device_properties(device)
    return props.total_memory / _BYTES_PER_GIB


def _get_cuda_name(gpu_id: int | None = None) -> str | None:
    device = _get_cuda_device(gpu_id)
    if device is None:
        return None
    return torch.cuda.get_device_name(device)


def _should_load_direct_to_gpu(
    direct_gpu_threshold_gb: float | None, gpu_id: int | None = None,
) -> bool:
    if direct_gpu_threshold_gb is None or direct_gpu_threshold_gb < 0:
        return False
    if not torch.cuda.is_available():
        return False
    if direct_gpu_threshold_gb == 0:
        return True
    total_memory_gb = _get_cuda_memory_gb(gpu_id)
    return total_memory_gb is not None and total_memory_gb >= direct_gpu_threshold_gb


def load_pipeline(
    direct_gpu_threshold_gb: float | None = None,
    gpu_id: int | None = None,
) -> DiffusionPipeline:
    pipe = DiffusionPipeline.from_pretrained(BASE_MODEL_ID, torch_dtype=torch.bfloat16)
    if not torch.cuda.is_available():
        pipe = pipe.to("cpu")
        print("[diffusion] CUDA unavailable; loaded pipeline on CPU")
        return pipe

    device = _get_cuda_device(gpu_id)
    total_memory_gb = _get_cuda_memory_gb(gpu_id)
    gpu_name = _get_cuda_name(gpu_id) or "unknown GPU"

    if _should_load_direct_to_gpu(direct_gpu_threshold_gb, gpu_id):
        pipe = pipe.to(device)
        if direct_gpu_threshold_gb == 0:
            threshold_text = "forced direct GPU load"
        else:
            threshold_text = f">= {direct_gpu_threshold_gb:.1f} GiB threshold"
        print(
            f"[diffusion] loaded pipeline directly on {device} ({gpu_name}, "
            f"{total_memory_gb:.2f} GiB, {threshold_text})"
        )
        return pipe

    pipe.enable_model_cpu_offload(gpu_id=gpu_id if gpu_id is not None else 0)
    if direct_gpu_threshold_gb is None:
        reason = "direct GPU loading disabled"
    elif direct_gpu_threshold_gb < 0:
        reason = "direct GPU loading forced off"
    else:
        reason = f"{total_memory_gb:.2f} GiB < {direct_gpu_threshold_gb:.1f} GiB threshold"
    print(f"[diffusion] enabled model CPU offload on {device} ({gpu_name}; {reason})")
    return pipe


def unload_pipeline(pipe, gpu_id: int | None = None) -> None:
    del pipe
    gc.collect()
    if torch.cuda.is_available():
        device = _get_cuda_device(gpu_id)
        if device is not None:
            torch.cuda.empty_cache()


def release_all_pipelines() -> None:
    """Unload any cached pipelines created with keep_loaded=True."""
    for gid in list(_pipe_cache):
        pipe = _pipe_cache.pop(gid)
        unload_pipeline(pipe, gpu_id=gid)


def load_image(path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def _generator_device(pipe) -> str:
    execution_device = getattr(pipe, "_execution_device", None)
    if execution_device is not None:
        return str(execution_device)
    return "cuda" if torch.cuda.is_available() else "cpu"


def _uses_guidance_embeds(pipe) -> bool:
    transformer = getattr(pipe, "transformer", None)
    config = getattr(transformer, "config", None)
    return bool(getattr(config, "guidance_embeds", False))


def _calculate_output_size(target_area: int, aspect_ratio: float) -> tuple[int, int]:
    width = round(math.sqrt(target_area * aspect_ratio) / 32) * 32
    height = round((width / aspect_ratio) / 32) * 32
    return int(width), int(height)


def run_diffusion(
    pipe,
    images: list[Image.Image],
    prompt: str,
    negative_prompt: str,
    guidance_scale: float,
    seed: int,
    num_inference_steps: int = 40,
) -> Image.Image:
    gen = torch.Generator(device=_generator_device(pipe)).manual_seed(seed)
    width, height = images[0].size
    output_width, output_height = _calculate_output_size(1024 * 1024, width / height)
    multiple_of = pipe.vae_scale_factor * 2
    output_width = output_width // multiple_of * multiple_of
    output_height = output_height // multiple_of * multiple_of

    call_kwargs = {
        "prompt": prompt,
        "image": images,
        "height": output_height,
        "width": output_width,
        "num_inference_steps": num_inference_steps,
        "generator": gen,
    }
    if _uses_guidance_embeds(pipe):
        call_kwargs["guidance_scale"] = guidance_scale
    else:
        call_kwargs["true_cfg_scale"] = guidance_scale
        call_kwargs["negative_prompt"] = negative_prompt

    vae = getattr(pipe, "vae", None)
    if vae is not None:
        vae.enable_slicing()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        output = pipe(**call_kwargs)
        result = output.images[0]
        del output
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return result


def run_diffusion_batch(
    pipe,
    images: list[Image.Image],
    prompt: str,
    negative_prompt: str,
    guidance_scale: float,
    seeds: list[int],
    num_inference_steps: int = 40,
) -> list[Image.Image]:
    """Run diffusion for multiple seeds in a single forward pass.

    Falls back to sequential per-seed calls on OOM.
    """
    if len(seeds) == 1:
        return [run_diffusion(pipe, images, prompt, negative_prompt, guidance_scale, seeds[0], num_inference_steps)]

    gen_device = _generator_device(pipe)
    generators = [torch.Generator(device=gen_device).manual_seed(s) for s in seeds]

    width, height = images[0].size
    output_width, output_height = _calculate_output_size(1024 * 1024, width / height)
    multiple_of = pipe.vae_scale_factor * 2
    output_width = output_width // multiple_of * multiple_of
    output_height = output_height // multiple_of * multiple_of

    call_kwargs = {
        "prompt": prompt,
        "image": images,
        "height": output_height,
        "width": output_width,
        "num_inference_steps": num_inference_steps,
        "generator": generators,
        "num_images_per_prompt": len(seeds),
    }
    if _uses_guidance_embeds(pipe):
        call_kwargs["guidance_scale"] = guidance_scale
    else:
        call_kwargs["true_cfg_scale"] = guidance_scale
        call_kwargs["negative_prompt"] = negative_prompt

    # Enable VAE slicing to reduce peak VRAM when decoding the batch
    vae = getattr(pipe, "vae", None)
    if vae is not None:
        vae.enable_slicing()

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            output = pipe(**call_kwargs)
            results = list(output.images)
            del output
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return results
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        print(f"[diffusion] OOM with batch size {len(seeds)}, falling back to sequential")
        return [
            run_diffusion(pipe, images, prompt, negative_prompt, guidance_scale, s, num_inference_steps)
            for s in seeds
        ]


def run_parallel_on_gpus(
    gpu_ids: list[int],
    video_ids: list[str],
    diffusion_fn,
    direct_gpu_threshold_gb: float | None = None,
    keep_loaded: bool = False,
) -> None:
    """Run diffusion_fn across multiple GPUs in parallel threads.

    diffusion_fn(pipe, video_id_subset) is called once per GPU.
    Single GPU: loads pipeline, calls fn, unloads. No threads.
    Multi GPU: loads pipelines sequentially, runs fn in parallel threads.

    When keep_loaded=True, loaded pipelines remain cached until
    release_all_pipelines() is called.
    """
    if not video_ids:
        return

    if torch.cuda.is_available():
        n_visible = torch.cuda.device_count()
        bad = [gid for gid in gpu_ids if gid >= n_visible]
        if bad:
            raise RuntimeError(
                f"Requested GPU IDs {bad} but only {n_visible} device(s) are visible "
                f"(valid ids: 0..{n_visible - 1}). Check CUDA_VISIBLE_DEVICES, "
                "HIP_VISIBLE_DEVICES, or --diffusion-devices."
            )

    if len(gpu_ids) <= 1:
        gid = gpu_ids[0] if gpu_ids else None
        pipe = _pipe_cache.pop(gid, None)
        if pipe is None:
            pipe = load_pipeline(direct_gpu_threshold_gb=direct_gpu_threshold_gb, gpu_id=gid)
        else:
            print(f"[diffusion] reusing cached pipeline on gpu={gid}")
        try:
            diffusion_fn(pipe, video_ids)
        except BaseException:
            unload_pipeline(pipe, gpu_id=gid)
            raise
        if keep_loaded:
            _pipe_cache[gid] = pipe
        else:
            unload_pipeline(pipe, gpu_id=gid)
        return

    # Split videos round-robin across GPUs
    splits: dict[int, list[str]] = {gid: [] for gid in gpu_ids}
    for i, vid in enumerate(video_ids):
        splits[gpu_ids[i % len(gpu_ids)]].append(vid)

    # Load pipelines sequentially to avoid CPU RAM spike.
    pipes: dict[int, DiffusionPipeline] = {}
    for gid in gpu_ids:
        if not splits[gid]:
            continue
        cached = _pipe_cache.pop(gid, None)
        if cached is not None:
            pipes[gid] = cached
            print(f"[diffusion] reusing cached pipeline on gpu={gid}")
        else:
            pipes[gid] = load_pipeline(direct_gpu_threshold_gb=direct_gpu_threshold_gb, gpu_id=gid)

    errors: list[Exception] = []

    def _worker(gid: int) -> None:
        try:
            diffusion_fn(pipes[gid], splits[gid])
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=_worker, args=(gid,)) for gid in pipes]
    for t in threads:
        t.start()
    try:
        for t in threads:
            t.join()
    except BaseException:
        for gid, pipe in pipes.items():
            unload_pipeline(pipe, gpu_id=gid)
        raise

    if errors:
        for gid, pipe in pipes.items():
            unload_pipeline(pipe, gpu_id=gid)
        raise errors[0]

    if keep_loaded:
        _pipe_cache.update(pipes)
    else:
        for gid, pipe in pipes.items():
            unload_pipeline(pipe, gpu_id=gid)
