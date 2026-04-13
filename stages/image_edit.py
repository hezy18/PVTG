"""Stage: execute editing instructions with Qwen-Image-Edit."""

import json
from pathlib import Path

from modules.diffusion import load_image, run_diffusion_batch
from modules.data import save_stage_meta, stage_meta_matches

NEGATIVE_PROMPT = (
    "collage, split panels, multiple competing subjects, busy background, "
    "tiny unreadable details, low contrast, muddy colors, distorted face, "
    "distorted hands, watermark, logo, black bars"
)

EDITOR_SYSTEM_PROMPT = (
    "Edit the input image as a thumbnail cover executor. "
    "Follow the requested modifications literally and conservatively. "
    "Do not redesign the concept beyond the provided edit instructions. "
    "Prioritize clear cover communication, visual coherence, and faithful scene meaning."
)

INTENSITY_ORDER = ["low", "medium", "high", "extra_high"]


def _resolve_frame(video_dir: Path, frame_id: str) -> Path:
    if not frame_id.startswith("top"):
        raise KeyError(f"Unsupported frame id '{frame_id}'")
    try:
        frame_idx = int(frame_id[3:])
    except ValueError as exc:
        raise KeyError(f"Unsupported frame id '{frame_id}'") from exc
    if frame_idx < 1:
        raise KeyError(f"Unsupported frame id '{frame_id}'")
    return video_dir / f"best_{frame_idx}.jpg"


def _select_frames(video_dir: Path, instruction: dict, key_frame_count: int) -> tuple[list, list[Path]]:
    if key_frame_count == 1:
        base_path = video_dir / "best_1.jpg"
        images = [load_image(base_path)]
        return images, [base_path]

    plan = instruction["editor_input_plan"]
    base_path = _resolve_frame(video_dir, plan["base_frame"])
    ref_paths = [_resolve_frame(video_dir, ref) for ref in plan["reference_frames"]]
    all_paths = [base_path, *ref_paths]
    images = [load_image(p) for p in all_paths]
    return images, all_paths


def _build_editor_prompt(execution_prompt: str, num_references: int) -> str:
    parts = [EDITOR_SYSTEM_PROMPT, ""]
    parts.append("Picture 1 is the base frame to edit.")
    for i in range(num_references):
        parts.append(
            f"Picture {i + 2} is a reference frame providing "
            "supporting visual details for fusion."
        )
    parts.append("")
    parts.append(execution_prompt)
    return "\n".join(parts)


def run(
    pipe,
    instruction_dir: Path,
    exp_root: Path,
    seeds: list[int],
    guidance_scale: float = 7.5,
    video_ids: list[str] | None = None,
    retry_targets: dict[str, list[str]] | None = None,
    force: bool = False,
    key_frame_count: int = 3,
) -> None:
    """Execute edits at 4 intensity levels -> exp_root/{video_id}/image_edit/

    Generates len(seeds) candidates per intensity level.
    video_ids: if provided, only process these (for retry).
    retry_targets: if provided, only regenerate the listed intensities per video.
    force: if True, regenerate even if output files already exist.
    """
    for vid_dir in sorted(exp_root.iterdir()):
        if not vid_dir.is_dir():
            continue
        video_id = vid_dir.name
        if video_ids is not None and video_id not in video_ids:
            continue

        instruction_path = instruction_dir / f"{video_id}.json"
        if not instruction_path.exists():
            continue

        # Resolve frames from Stage 1 cleaned outputs
        cleaned_dir = vid_dir / "text_removed"
        if not cleaned_dir.is_dir():
            print(f"[image_edit][{video_id}] skipping -- no text_removed dir")
            continue

        instruction = json.loads(instruction_path.read_text())
        if "editor_input_plan" not in instruction or "stage1_execution_prompts" not in instruction:
            print(f"[image_edit][{video_id}] skipping -- malformed instruction (missing required keys)")
            continue
        if key_frame_count == 1:
            print(f"[image_edit][{video_id}] key_frame_count=1 -> forcing single-image input best_1.jpg")
        images, frame_paths = _select_frames(cleaned_dir, instruction, key_frame_count)
        num_references = len(images) - 1

        out_dir = exp_root / video_id / "image_edit"
        out_dir.mkdir(parents=True, exist_ok=True)
        stage_force = force or not stage_meta_matches(out_dir, key_frame_count)

        # Save reference frames
        ref_dir = out_dir / "ref"
        ref_dir.mkdir(parents=True, exist_ok=True)
        for existing_ref in ref_dir.iterdir():
            if existing_ref.is_file():
                existing_ref.unlink()
        for index, source_path in enumerate(frame_paths, start=1):
            import shutil
            suffix = source_path.suffix.lower() or ".jpg"
            shutil.copy2(source_path, ref_dir / f"{index}{suffix}")

        stage1_prompts = instruction["stage1_execution_prompts"]
        print(f"[image_edit][{video_id}] frames={[p.name for p in frame_paths]}")

        if retry_targets is None:
            target_intensities = INTENSITY_ORDER
        else:
            target_intensities = [
                intensity for intensity in INTENSITY_ORDER
                if intensity in retry_targets.get(video_id, [])
            ]
            if not target_intensities:
                continue

        for intensity in target_intensities:
            if intensity not in stage1_prompts:
                continue

            execution_prompt = stage1_prompts[intensity]
            prompt = _build_editor_prompt(execution_prompt, num_references)

            # Save prompt for judge reference
            prompt_file = out_dir / f"prompt_{intensity}.txt"
            prompt_file.write_text(prompt)

            pending_seeds = []
            pending_paths = []
            for seed in seeds:
                cover_name = f"cover_{intensity}_cfg_{guidance_scale:.1f}_seed{seed}.jpg"
                cover_path = out_dir / cover_name
                if cover_path.exists() and not stage_force:
                    print(f"[image_edit][{video_id}] {intensity} seed={seed} -- exists, skipping")
                    continue
                pending_seeds.append(seed)
                pending_paths.append(cover_path)

            if not pending_seeds:
                continue
            results = run_diffusion_batch(
                pipe, images, prompt, NEGATIVE_PROMPT,
                guidance_scale, pending_seeds, num_inference_steps=40,
            )
            for result, cover_path, seed in zip(results, pending_paths, pending_seeds):
                result.save(cover_path, quality=95)
                print(f"[image_edit][{video_id}] {intensity} seed={seed} -> {cover_path}")
            del results

        save_stage_meta(out_dir, key_frame_count)
        del images
