"""Stage: watermark/text removal from sampled video frames."""

from pathlib import Path

from modules.diffusion import load_image, run_diffusion_batch

PROMPT = (
    "Remove all text, captions, subtitles, watermarks, and logos from the image. "
    "Fill in the removed areas by naturally extending the surrounding background. "
    "Keep everything else in the image unchanged."
)
NEGATIVE_PROMPT = "text, watermark, logo, caption, subtitle, overlay"


def run(
    pipe,
    sampled_vids: dict[str, list[Path]],
    exp_root: Path,
    seeds: list[int],
    guidance_scale: float = 7.5,
    video_ids: list[str] | None = None,
    force: bool = False,
    key_frame_count: int = 3,
) -> None:
    """Remove text from sampled frames -> exp_root/{video_id}/text_removed/{idx}_{seed}.jpg

    Generates len(seeds) candidates per frame.
    video_ids: if provided, only process these (for retry).
    force: if True, regenerate even if output files already exist.
    """
    for video_id, frame_paths in sorted(sampled_vids.items()):
        if video_ids is not None and video_id not in video_ids:
            continue
        if not frame_paths:
            print(f"[remove_text][{video_id}] skipping -- no frames")
            continue

        out_dir = exp_root / video_id / "text_removed"
        out_dir.mkdir(parents=True, exist_ok=True)

        for idx, frame_path in enumerate(frame_paths[:key_frame_count], start=1):
            pending_seeds = []
            pending_paths = []
            for seed in seeds:
                save_path = out_dir / f"{idx}_{seed}.jpg"
                if save_path.exists() and not force:
                    print(f"[remove_text][{video_id}] frame {idx} seed={seed} -- exists, skipping")
                    continue
                pending_seeds.append(seed)
                pending_paths.append(save_path)

            if not pending_seeds:
                continue
            image = load_image(frame_path)
            results = run_diffusion_batch(
                pipe, [image], PROMPT, NEGATIVE_PROMPT,
                guidance_scale, pending_seeds, num_inference_steps=30,
            )
            for result, save_path, seed in zip(results, pending_paths, pending_seeds):
                result.save(save_path, quality=95)
                print(f"[remove_text][{video_id}] frame {idx} seed={seed} -> {save_path}")
            del image, results
