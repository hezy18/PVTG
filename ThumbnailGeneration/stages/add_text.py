"""Stage: add title text overlay to video covers."""

import json
from pathlib import Path

from modules.data import save_stage_meta, stage_meta_matches
from modules.diffusion import load_image, run_diffusion_batch

NEGATIVE_PROMPT = (
    "blurry text, illegible text, distorted text, warped letters, "
    "tiny text, text clipping, altered background, cropped image, "
    "collage, split panels, watermark"
)


def _build_prompt(text: str, style_guidance: str) -> str:
    return (
        f'Add the text "{text}" to the image as a title overlay. '
        f"{style_guidance} "
        "Preserve the original image content consistently. "
        "Do not alter, crop, or distort the underlying image content."
    )


def _iter_cover_paths(video_dir: Path) -> list[Path]:
    return sorted(
        path for path in video_dir.glob("cover_*.jpg")
        if path.is_file()
    )


def run(
    pipe,
    exp_root: Path,
    instruction_dir: Path,
    seeds: list[int],
    guidance_scale: float = 7.5,
    video_ids: list[str] | None = None,
    force: bool = False,
    key_frame_count: int = 3,
) -> None:
    """Add title text to covers -> exp_root/{video_id}/text_added/cover_*_seed{s}.jpg

    Generates len(seeds) candidates per cover.
    video_ids: if provided, only process these (for retry).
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
            print(f"[add_text][{video_id}] skipping -- no instruction file")
            continue

        instruction = json.loads(instruction_path.read_text())
        if "recommended_caption" not in instruction or "text_style_guidance" not in instruction:
            print(f"[add_text][{video_id}] skipping -- malformed instruction (missing required keys)")
            continue
        text = instruction["recommended_caption"]
        style = instruction["text_style_guidance"]
        prompt = _build_prompt(text, style)

        # Use best covers from image_edit (symlinked by judge)
        ie_dir = vid_dir / "image_edit"
        cover_paths = sorted(ie_dir.glob("best_*.jpg"))
        if not cover_paths:
            # Fallback to all covers
            cover_paths = _iter_cover_paths(ie_dir)
        if not cover_paths:
            print(f"[add_text][{video_id}] skipping -- no covers found in {ie_dir}")
            continue

        out_dir = vid_dir / "text_added"
        out_dir.mkdir(parents=True, exist_ok=True)
        stage_force = force or not stage_meta_matches(out_dir, key_frame_count)

        print(f"[add_text][{video_id}] adding '{text}' to {len(cover_paths)} cover(s)")
        for frame_path in cover_paths:
            image = load_image(frame_path)
            # Derive intensity label from filename (e.g., best_high.jpg -> high)
            stem = frame_path.stem
            intensity = stem.replace("best_", "") if stem.startswith("best_") else stem

            pending_seeds = []
            pending_paths = []
            for seed_val in seeds:
                save_name = f"cover_{intensity}_cfg_{guidance_scale:.1f}_seed{seed_val}.jpg"
                save_path = out_dir / save_name
                if save_path.exists() and not stage_force:
                    print(f"[add_text][{video_id}] {intensity} seed={seed_val} -- exists, skipping")
                    continue
                pending_seeds.append(seed_val)
                pending_paths.append(save_path)

            if pending_seeds:
                results = run_diffusion_batch(
                    pipe, [image], prompt, NEGATIVE_PROMPT,
                    guidance_scale, pending_seeds, num_inference_steps=30,
                )
                for result, save_path, seed_val in zip(results, pending_paths, pending_seeds):
                    result.save(save_path, quality=95)
                    print(f"[add_text][{video_id}] {intensity} seed={seed_val} -> {save_path}")
                del results
            del image

        # Process ori/1.jpg as baseline
        ori_path = vid_dir / "ori" / "1.jpg"
        if ori_path.exists():
            ori_image = load_image(ori_path)
            pending_seeds = []
            pending_paths = []
            for seed_val in seeds:
                save_name = f"cover_ori_cfg_{guidance_scale:.1f}_seed{seed_val}.jpg"
                save_path = out_dir / save_name
                if save_path.exists() and not stage_force:
                    print(f"[add_text][{video_id}] ori seed={seed_val} -- exists, skipping")
                    continue
                pending_seeds.append(seed_val)
                pending_paths.append(save_path)

            if pending_seeds:
                results = run_diffusion_batch(
                    pipe, [ori_image], prompt, NEGATIVE_PROMPT,
                    guidance_scale, pending_seeds, num_inference_steps=30,
                )
                for result, save_path, seed_val in zip(results, pending_paths, pending_seeds):
                    result.save(save_path, quality=95)
                    print(f"[add_text][{video_id}] ori seed={seed_val} -> {save_path}")
                del results
            del ori_image

        save_stage_meta(out_dir, key_frame_count)
