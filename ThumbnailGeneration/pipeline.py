"""End-to-end thumbnail generation pipeline with model swapping and retry loop."""

import argparse
import contextlib
import json
import shutil
import signal
import sys
from pathlib import Path

from modules import diffusion, vlm, data
from modules.intensity_predictor import (
    build_axis_text_cache, build_platform_predictions, compute_reference_style_stats,
    load_prototypes, load_history_manifest, build_history_manifest_from_root,
    STYLE_AXES_BY_PLATFORM,
)
from modules.metrics import (
    load_metrics, compute_metrics, summarize_metrics, format_metric, METRIC_KEYS,
)
from stages import remove_text, instruction_gen, image_edit, vlm_judge, add_text

REMOVE_TEXT_NUM_CANDIDATES = 1
ADD_TEXT_NUM_CANDIDATES = 1

# Type aliases for cross-user dedup registries
FrameKey = tuple[str, str]                    # (video_id, frame_filename)
VideoKey = tuple[str, tuple[str, ...]]        # (video_id, (frame_filenames...))

IMAGE_EDIT_BEST_NAMES = [f"best_{i}.jpg" for i in ("low", "medium", "high", "extra_high")]
DEFAULT_IMG_DIR = Path("imgs")
DEFAULT_INTENSITY_ARTIFACTS_DIR = Path("artifacts/intensity_predictor")
DEFAULT_INTENSITY_REFERENCE_ROOT = Path("imgs/thumbnail_ref")


# -- Completion checkers --


def remove_text_best_names(key_frame_count: int) -> list[str]:
    return [f"best_{idx}.jpg" for idx in range(1, key_frame_count + 1)]


def select_key_frames(frame_paths: list[Path], key_frame_count: int) -> list[Path]:
    return frame_paths[:key_frame_count]


def validate_key_frame_request(
    scope_label: str,
    sampled_vids: dict[str, list[Path]],
    key_frame_count: int,
) -> None:
    for video_id, frame_paths in sampled_vids.items():
        available = len(frame_paths)
        if available < key_frame_count:
            raise SystemExit(
                f"Error: --key_frame {key_frame_count} requested for {scope_label}/{video_id}, "
                f"but only {available} sampled frame(s) are available."
            )


def instruction_meta_path(instruction_dir: Path, video_id: str) -> Path:
    return instruction_dir / f"{video_id}.meta.json"


def instruction_meta_matches(instruction_dir: Path, video_id: str, key_frame_count: int) -> bool:
    payload = data.load_json_dict(instruction_meta_path(instruction_dir, video_id))
    if payload:
        return payload.get("key_frame_count") == key_frame_count
    # Legacy instruction outputs did not write per-video meta files.
    return key_frame_count == 3 and (instruction_dir / f"{video_id}.json").exists()


def is_instruction_complete(instruction_dir: Path, video_id: str, key_frame_count: int) -> bool:
    return (
        (instruction_dir / f"{video_id}.json").exists()
        and instruction_meta_matches(instruction_dir, video_id, key_frame_count)
    )


def is_remove_text_complete(exp_root: Path, video_id: str, key_frame_count: int) -> bool:
    """Check if remove_text is fully complete (judge.json + all best symlinks)."""
    out_dir = exp_root / video_id / "text_removed"
    if not (out_dir / "judge.json").exists():
        return False
    return all((out_dir / name).exists() for name in remove_text_best_names(key_frame_count))


def is_image_edit_complete(
    exp_root: Path,
    video_id: str,
    key_frame_count: int,
    target_intensities: list[str] | None = None,
) -> bool:
    """Check if image_edit is fully complete (judge.json + all intensity best files)."""
    out_dir = exp_root / video_id / "image_edit"
    if not (out_dir / "judge.json").exists():
        return False
    if not data.stage_meta_matches(out_dir, key_frame_count):
        return False
    names = [f"best_{i}.jpg" for i in target_intensities] if target_intensities else IMAGE_EDIT_BEST_NAMES
    return all((out_dir / name).exists() for name in names)


def is_add_text_complete(exp_root: Path, video_id: str, key_frame_count: int) -> bool:
    """Check if add_text is fully complete (judge.json + matching best files)."""
    text_added_dir = exp_root / video_id / "text_added"
    if not (text_added_dir / "judge.json").exists():
        return False
    if not data.stage_meta_matches(text_added_dir, key_frame_count):
        return False
    ie_dir = exp_root / video_id / "image_edit"
    if not ie_dir.is_dir():
        return False
    ie_bests = sorted(ie_dir.glob("best_*.jpg"))
    if not ie_bests:
        return False
    if not all((text_added_dir / b.name).exists() for b in ie_bests):
        return False
    # Also require best_ori.jpg if ori/1.jpg exists
    ori_frame = exp_root / video_id / "ori" / "1.jpg"
    if ori_frame.exists() and not (text_added_dir / "best_ori.jpg").exists():
        return False
    return True


def is_metrics_complete(exp_root: Path, video_id: str, key_frame_count: int) -> bool:
    metrics_path = exp_root / video_id / "metrics.json"
    if not metrics_path.exists():
        return False
    payload = data.load_json_dict(metrics_path)
    return payload.get("key_frame_count") == key_frame_count


def ensure_ori_frames(
    sampled_vids: dict[str, list[Path]],
    exp_root: Path,
    key_frame_count: int,
) -> None:
    """Copy selected sampled frames to exp_root/{video_id}/ori/{1..N}.jpg."""
    for video_id, frame_list in sampled_vids.items():
        ori_dir = exp_root / video_id / "ori"
        ori_dir.mkdir(parents=True, exist_ok=True)
        for idx, src in enumerate(select_key_frames(frame_list, key_frame_count), start=1):
            dst = ori_dir / f"{idx}.jpg"
            if dst.exists():
                continue
            if not src.exists():
                raise FileNotFoundError(f"[ori][{video_id}] resolved source frame missing: {src}")
            shutil.copy2(src, dst)
            print(f"[ori][{video_id}] saved {dst}")


def filter_completed(
    stage_name: str,
    video_ids: list[str],
    checker,
    exp_root: Path,
    force: bool,
) -> list[str]:
    """Remove already-completed videos from the list. Returns pending video IDs."""
    if force:
        return list(video_ids)
    pending = [vid for vid in video_ids if not checker(exp_root, vid)]
    skipped = len(video_ids) - len(pending)
    if skipped:
        print(f"[{stage_name}] skipping {skipped}/{len(video_ids)} already-completed videos")
    return pending


def filter_fragment(
    user_groups: dict[str | None, dict],
    fragment: int,
    num_fragments: int = 5,
) -> dict[str | None, dict]:
    """Keep only users belonging to the given fragment (1-indexed).

    Splits sorted user IDs into num_fragments equal chunks.
    Flat datasets (None key) are returned unchanged.
    """
    if None in user_groups:
        return user_groups
    sorted_ids = sorted(user_groups.keys())
    chunk_size = len(sorted_ids) // num_fragments
    remainder = len(sorted_ids) % num_fragments
    start = 0
    for i in range(num_fragments):
        size = chunk_size + (1 if i < remainder else 0)
        if i == fragment - 1:
            selected = sorted_ids[start:start + size]
            return {uid: user_groups[uid] for uid in selected}
        start += size
    return user_groups


def dataset_root_for_img_dir(img_dir: Path) -> Path:
    """Normalize a platform dataset path back to its dataset root."""
    if img_dir.name in STYLE_AXES_BY_PLATFORM and img_dir.parent != img_dir:
        return img_dir.parent
    return img_dir


def resolve_intensity_paths(
    img_dir: Path,
    artifacts_dir: str | Path | None,
    history_root: str | Path | None,
    reference_root: str | Path | None,
) -> tuple[Path, Path, Path]:
    dataset_root = dataset_root_for_img_dir(img_dir)

    resolved_artifacts_dir = Path(artifacts_dir) if artifacts_dir else DEFAULT_INTENSITY_ARTIFACTS_DIR
    if history_root:
        resolved_history_root = Path(history_root)
    else:
        resolved_history_root = dataset_root.parent / f"{dataset_root.name}_hisclick"
    resolved_reference_root = Path(reference_root) if reference_root else DEFAULT_INTENSITY_REFERENCE_ROOT
    return resolved_artifacts_dir, resolved_history_root, resolved_reference_root


# -- Cross-user dedup helpers --


def copy_duplicate_remove_text(
    frame_registry: dict[FrameKey, tuple[Path, int]],
    sampled_vids: dict[str, list[Path]],
    exp_root: Path,
    key_frame_count: int,
) -> None:
    """Pre-copy remove_text results for frames already processed by earlier users.

    For each frame in sampled_vids, checks the registry for a matching
    (video_id, frame_filename). If found, copies candidate files from the
    source directory, adjusting the frame index in filenames when it differs.
    When all selected frames have cached results, also copies judge.json and best
    symlinks so the video is marked fully complete.
    """
    for video_id, frame_paths in sampled_vids.items():
        dst_dir = exp_root / video_id / "text_removed"
        frames = select_key_frames(frame_paths, key_frame_count)
        copied_indices: list[int] = []
        src_dir_for_full_copy: Path | None = None

        for dst_idx, frame_path in enumerate(frames, start=1):
            key: FrameKey = (video_id, frame_path.name)
            if key not in frame_registry:
                continue

            src_dir, src_idx = frame_registry[key]

            # Skip if destination already has candidates for this index
            existing = list(dst_dir.glob(f"{dst_idx}_*.jpg")) if dst_dir.exists() else []
            if existing:
                copied_indices.append(dst_idx)
                src_dir_for_full_copy = src_dir
                continue

            # Copy candidate files, adjusting index prefix if needed
            src_candidates = sorted(src_dir.glob(f"{src_idx}_*.jpg"))
            if not src_candidates:
                continue

            dst_dir.mkdir(parents=True, exist_ok=True)
            for src_file in src_candidates:
                if src_idx == dst_idx:
                    dst_name = src_file.name
                else:
                    # Replace leading index: "{src_idx}_{seed}.jpg" -> "{dst_idx}_{seed}.jpg"
                    dst_name = f"{dst_idx}_{src_file.name[len(str(src_idx)) + 1:]}"
                shutil.copy2(src_file, dst_dir / dst_name)

            copied_indices.append(dst_idx)
            src_dir_for_full_copy = src_dir
            print(f"[dedup][{video_id}] copied frame {dst_idx} from {src_dir.parent.parent.name}")

        # Full match shortcut: all selected frames cached -> copy judge + best symlinks
        if len(copied_indices) == len(frames) and src_dir_for_full_copy is not None:
            src_judge = src_dir_for_full_copy / "judge.json"
            dst_judge = dst_dir / "judge.json"
            if src_judge.exists() and not dst_judge.exists():
                shutil.copy2(src_judge, dst_judge)
                # Recreate best symlinks with adjusted indices
                for dst_idx, frame_path in enumerate(frames, start=1):
                    src_idx = frame_registry[(video_id, frame_path.name)][1]
                    src_best = src_dir_for_full_copy / f"best_{src_idx}.jpg"
                    dst_best = dst_dir / f"best_{dst_idx}.jpg"
                    if src_best.exists() and not dst_best.exists():
                        if src_best.is_symlink():
                            target_name = src_best.resolve().name
                            if src_idx != dst_idx:
                                target_name = f"{dst_idx}_{target_name[len(str(src_idx)) + 1:]}"
                            dst_best.symlink_to(target_name)
                        else:
                            shutil.copy2(src_best, dst_best)
                print(f"[dedup][{video_id}] copied judge + best symlinks (full match)")


def copy_duplicate_stage(
    video_registry: dict[VideoKey, Path],
    sampled_vids: dict[str, list[Path]],
    exp_root: Path,
    key_frame_count: int,
    stage_subdir: str,
) -> None:
    """Pre-copy stage output for videos already fully processed by earlier users.

    For instruction_gen: copies {src_instruction_dir}/{video_id}.json
    For image_edit/text_added: copies the entire stage subdirectory
    """
    for video_id, frame_paths in sampled_vids.items():
        frame_names = tuple(f.name for f in select_key_frames(frame_paths, key_frame_count))
        key: VideoKey = (video_id, frame_names)
        if key not in video_registry:
            continue

        src_exp_root = video_registry[key]

        if stage_subdir == "instruction":
            src_file = src_exp_root / "instruction" / f"{video_id}.json"
            dst_file = exp_root / "instruction" / f"{video_id}.json"
            if src_file.exists() and not dst_file.exists():
                dst_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_file, dst_file)
                src_meta = instruction_meta_path(src_exp_root / "instruction", video_id)
                dst_meta = instruction_meta_path(exp_root / "instruction", video_id)
                if src_meta.exists() and not dst_meta.exists():
                    shutil.copy2(src_meta, dst_meta)
                print(f"[dedup][{video_id}] copied instruction from {src_exp_root.name}")
        else:
            src_dir = src_exp_root / video_id / stage_subdir
            dst_dir = exp_root / video_id / stage_subdir
            if src_dir.is_dir() and not dst_dir.exists():
                shutil.copytree(src_dir, dst_dir, copy_function=shutil.copy2)
                print(f"[dedup][{video_id}] copied {stage_subdir}/ from {src_exp_root.name}")


def register_processed_frames(
    frame_registry: dict[FrameKey, tuple[Path, int]],
    sampled_vids: dict[str, list[Path]],
    exp_root: Path,
    key_frame_count: int,
) -> None:
    """Register successfully processed frames from this user into the registry."""
    for video_id, frame_paths in sampled_vids.items():
        out_dir = exp_root / video_id / "text_removed"
        for idx, frame_path in enumerate(select_key_frames(frame_paths, key_frame_count), start=1):
            key: FrameKey = (video_id, frame_path.name)
            if key in frame_registry:
                continue
            # Only register if best symlink exists (confirming success)
            if (out_dir / f"best_{idx}.jpg").exists():
                frame_registry[key] = (out_dir, idx)


def register_processed_videos(
    video_registry: dict[VideoKey, Path],
    sampled_vids: dict[str, list[Path]],
    exp_root: Path,
    key_frame_count: int,
) -> None:
    """Register the best available source for each video into the registry."""
    for video_id, frame_paths in sampled_vids.items():
        frame_names = tuple(f.name for f in select_key_frames(frame_paths, key_frame_count))
        key: VideoKey = (video_id, frame_names)
        current_score = 0
        if is_instruction_complete(exp_root / "instruction", video_id, key_frame_count):
            current_score = 1
        if is_image_edit_complete(exp_root, video_id, key_frame_count):
            current_score = 2
        if is_add_text_complete(exp_root, video_id, key_frame_count):
            current_score = 3
        if is_metrics_complete(exp_root, video_id, key_frame_count):
            current_score = 4

        if current_score == 0:
            continue

        existing_root = video_registry.get(key)
        if existing_root is None:
            video_registry[key] = exp_root
            continue

        existing_score = 0
        if is_instruction_complete(existing_root / "instruction", video_id, key_frame_count):
            existing_score = 1
        if is_image_edit_complete(existing_root, video_id, key_frame_count):
            existing_score = 2
        if is_add_text_complete(existing_root, video_id, key_frame_count):
            existing_score = 3
        if is_metrics_complete(existing_root, video_id, key_frame_count):
            existing_score = 4

        if current_score > existing_score:
            video_registry[key] = exp_root


# -- Seed management --


def make_seeds(base_seed: int, num_candidates: int = 3, round_num: int = 0) -> list[int]:
    """Generate seed list for a given retry round.

    Round 0: [42, 43, 44]
    Round 1: [45, 46, 47]  (only for failed videos)
    """
    start = base_seed + round_num * num_candidates
    return [start + i for i in range(num_candidates)]


# -- Judge skip helpers --


def parse_judge_flags(value: str) -> tuple[bool, bool, bool]:
    """Parse --judge flag: comma-separated 0/1 for stages 0,2,3."""
    parts = [int(x.strip()) for x in value.split(",")]
    assert len(parts) == 3, "--judge requires exactly 3 values (stages 0,2,3)"
    return tuple(bool(p) for p in parts)


TASK_SUBDIRS = {
    "remove_text": "text_removed",
    "image_edit": "image_edit",
    "add_text": "text_added",
}

INTENSITIES = ["low", "medium", "high", "extra_high"]


def select_first_candidates(
    task: str,
    exp_root: Path,
    video_ids: list[str],
    sampled_vids: dict[str, list[Path]] | None = None,
    key_frame_count: int = 3,
) -> None:
    """Select first candidate per group when judge is skipped.

    Creates best_*.jpg symlinks and a minimal judge.json so downstream
    completion checkers continue to work.
    """
    subdir = TASK_SUBDIRS[task]
    for video_id in video_ids:
        out_dir = exp_root / video_id / subdir
        if not out_dir.is_dir():
            continue

        if task == "remove_text":
            num_frames = len(select_key_frames(sampled_vids[video_id], key_frame_count)) if sampled_vids else key_frame_count
            for idx in range(1, num_frames + 1):
                candidates = sorted(out_dir.glob(f"{idx}_*.jpg"))
                if not candidates:
                    continue
                link = out_dir / f"best_{idx}.jpg"
                if link.exists() or link.is_symlink():
                    link.unlink()
                link.symlink_to(candidates[0].name)
        else:
            # image_edit and add_text share intensity-based naming
            for intensity in INTENSITIES:
                candidates = sorted(out_dir.glob(f"cover_{intensity}_*.jpg"))
                if not candidates:
                    continue
                link = out_dir / f"best_{intensity}.jpg"
                if link.exists() or link.is_symlink():
                    link.unlink()
                link.symlink_to(candidates[0].name)

            if task == "add_text":
                ori_candidates = sorted(out_dir.glob("cover_ori_*.jpg"))
                if ori_candidates:
                    link = out_dir / "best_ori.jpg"
                    if link.exists() or link.is_symlink():
                        link.unlink()
                    link.symlink_to(ori_candidates[0].name)

        # Write judge.json so completion checkers pass
        judge_payload = {
            "video_id": video_id,
            "task": task,
            "judgments": {},
            "auto_selected": True,
        }
        judge_path = out_dir / "judge.json"
        judge_path.write_text(json.dumps(judge_payload, indent=2, ensure_ascii=False))
        print(f"[{task}][{video_id}] auto-selected first candidates (judge skipped)")


# -- Retry loop --


def run_step_with_retry(
    step_name: str,
    diffusion_fn,
    judge_task: str,
    all_video_ids: list[str],
    base_seed: int,
    num_candidates: int,
    max_retries: int,
    exp_root: Path,
    instruction_dir: Path,
    sampled_vids: dict[str, list[Path]] | None,
    direct_gpu_threshold_gb: float | None,
    force: bool,
    client,
    model_id: str | None,
    diffusion_devices: list[int] | None = None,
    skip_judge: bool = False,
    keep_loaded: bool = False,
    key_frame_count: int = 3,
) -> dict[str, str]:
    """Generic retry loop for any diffusion+judge step."""
    pending = list(all_video_ids)
    all_results: dict[str, str] = {}
    gpu_ids = diffusion_devices or [0]

    for round_num in range(max_retries + 1):
        seeds = make_seeds(base_seed, num_candidates, round_num)
        print(f"\n=== {step_name} round {round_num} | seeds={seeds} | videos={len(pending)} ===")

        # Diffusion phase
        def _run_on_subset(pipe, subset, _seeds=seeds):
            diffusion_fn(pipe, subset, _seeds)

        diffusion.run_parallel_on_gpus(
            gpu_ids, pending, _run_on_subset,
            direct_gpu_threshold_gb=direct_gpu_threshold_gb,
            keep_loaded=keep_loaded,
        )

        if skip_judge:
            select_first_candidates(
                judge_task,
                exp_root,
                pending,
                sampled_vids=sampled_vids,
                key_frame_count=key_frame_count,
            )
            break

        # VLM judge phase
        results = vlm_judge.run(
            client, judge_task, exp_root, instruction_dir,
            sampled_vids=sampled_vids,
            force=True, video_ids=pending,
            model=model_id,
            reset_cache=force and round_num == 0,
        )

        all_results.update(results)
        pending = vlm_judge.get_retry_list(results)

        if not pending:
            print(f"[{step_name}] all videos passed quality threshold")
            break
        print(f"[{step_name}] round {round_num}: {len(pending)} videos need retry: {pending}")

    return all_results


def predict_intensities_for_dataset(
    platform: str,
    user_groups: dict[str | None, dict],
    artifacts_dir: str | Path,
    history_root: str | Path,
    reference_root: str | Path,
) -> dict[str, dict[str, str]]:
    """Predict per-user per-video intensity using CLIP-based profiling.

    Returns {user_id: {video_id: intensity}} for users with click history.
    Returns {} for flat datasets or unknown platforms.
    """
    if None in user_groups:
        return {}
    if platform not in STYLE_AXES_BY_PLATFORM:
        return {}

    artifacts_dir = Path(artifacts_dir)
    history_root = Path(history_root)
    reference_root = Path(reference_root)

    prototypes = load_prototypes(artifacts_dir / platform / "prototypes.json")
    axis_cache = build_axis_text_cache(
        platform,
        cache_path=artifacts_dir / platform / "axis_text_embeddings.pt",
    )

    manifest_path = history_root / "history_manifest.json"
    if manifest_path.exists():
        history_manifest = load_history_manifest(manifest_path)
    else:
        history_manifest = build_history_manifest_from_root(history_root, [platform])

    target_video_ids_by_user: dict[str, list[str]] = {}
    for uid, sampled in user_groups.items():
        if uid is not None:
            target_video_ids_by_user[uid] = sorted(sampled.keys())

    reference_stats = compute_reference_style_stats(
        reference_root=reference_root,
        platform=platform,
        axis_cache=axis_cache,
    )
    result = build_platform_predictions(
        platform=platform,
        history_root=history_root,
        history_manifest=history_manifest,
        target_video_ids_by_user=target_video_ids_by_user,
        prototypes=prototypes,
        axis_cache=axis_cache,
        reference_stats=reference_stats,
        profile_alignment="mean_shift",
    )

    predictions: dict[str, dict[str, str]] = {}
    for uid, user_data in result.get("users", {}).items():
        per_video = user_data.get("per_video")
        if per_video:
            predictions[uid] = per_video

    predicted_count = sum(len(v) for v in predictions.values())
    skipped_count = len(result.get("skipped_users", {}))
    print(f"[auto-intensity] predicted={predicted_count} videos for {len(predictions)} users, skipped={skipped_count} users")

    return predictions


def run_image_edit_with_retry(
    all_video_ids: list[str],
    base_seed: int,
    num_candidates: int,
    max_retries: int,
    exp_root: Path,
    instruction_dir: Path,
    guidance_scale: float,
    direct_gpu_threshold_gb: float | None,
    client,
    model_id: str | None,
    force: bool = False,
    diffusion_devices: list[int] | None = None,
    skip_judge: bool = False,
    keep_loaded: bool = False,
    key_frame_count: int = 3,
    initial_targets: dict[str, list[str]] | None = None,
) -> dict[str, str]:
    """Retry image_edit at per-intensity granularity.

    Round 0 generates all intensities for all videos. Later rounds only
    regenerate intensities that remain below threshold.
    initial_targets: if provided, used as retry_targets for round 0
    (e.g. from auto-intensity prediction to generate only one intensity per video).
    GPUs meeting the configured VRAM threshold load the editor directly on GPU.
    """
    all_results: dict[str, str] = {}
    pending_targets: dict[str, list[str]] = {}
    gpu_ids = diffusion_devices or [0]

    for round_num in range(max_retries + 1):
        if round_num == 0:
            current_video_ids = list(all_video_ids)
            current_retry_targets = initial_targets
            if initial_targets is not None:
                total_intensities = sum(
                    len(initial_targets.get(vid, image_edit.INTENSITY_ORDER))
                    for vid in current_video_ids
                )
            else:
                total_intensities = len(current_video_ids) * len(image_edit.INTENSITY_ORDER)
        else:
            current_video_ids = sorted(pending_targets)
            current_retry_targets = pending_targets
            total_intensities = sum(len(intensities) for intensities in pending_targets.values())

        if not current_video_ids:
            print("[image_edit] all videos passed quality threshold")
            break

        seeds = make_seeds(base_seed, num_candidates, round_num)
        print(
            f"\n=== image_edit round {round_num} | seeds={seeds} | "
            f"videos={len(current_video_ids)} | intensities={total_intensities} ==="
        )

        def _run_on_subset(pipe, subset, _seeds=seeds, _targets=current_retry_targets):
            image_edit.run(
                pipe, instruction_dir, exp_root, _seeds,
                guidance_scale=guidance_scale,
                video_ids=subset,
                retry_targets=_targets,
                force=force,
                key_frame_count=key_frame_count,
            )

        diffusion.run_parallel_on_gpus(
            gpu_ids, current_video_ids, _run_on_subset,
            direct_gpu_threshold_gb=direct_gpu_threshold_gb,
            keep_loaded=keep_loaded,
        )

        if skip_judge:
            select_first_candidates("image_edit", exp_root, current_video_ids)
            break

        results = vlm_judge.run(
            client, "image_edit", exp_root, instruction_dir,
            sampled_vids=None,
            force=True,
            video_ids=current_video_ids,
            retry_targets=current_retry_targets,
            model=model_id,
            reset_cache=force and round_num == 0,
        )

        all_results.update(results)
        pending_targets = vlm_judge.get_image_edit_retry_targets(
            exp_root,
            video_ids=current_video_ids,
        )

        if not pending_targets:
            print("[image_edit] all videos passed quality threshold")
            break

        formatted = {
            video_id: intensities
            for video_id, intensities in sorted(pending_targets.items())
        }
        print(
            f"[image_edit] round {round_num}: "
            f"{len(pending_targets)} videos need retry: {formatted}"
        )

    return all_results


# -- CLI --


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-end thumbnail generation pipeline",
    )
    parser.add_argument(
        "img_dir",
        nargs="?",
        default=str(DEFAULT_IMG_DIR),
        help="Dataset root or a single platform dataset directory",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--num-candidates", type=int, default=1, help="Number of candidates for image_edit")
    parser.add_argument(
        "--direct-gpu-threshold-gb",
        "--image-edit-direct-gpu-threshold-gb",
        dest="direct_gpu_threshold_gb",
        type=float,
        default=diffusion.DIRECT_GPU_LOAD_THRESHOLD_GB,
        help=(
            "Load diffusion models fully onto GPU when visible VRAM meets this threshold. "
            "Use 0 to always load directly on CUDA, or a negative value to keep CPU offload."
        ),
    )
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument(
        "--key_frame",
        type=int,
        choices=range(1, 6),
        default=3,
        help="Number of ranked frames to use for remove_text and instruction generation",
    )
    parser.add_argument(
        "--judge", default="1,1,1",
        help="Comma-separated 0/1 for VLM judge on stages 0,2,3 (e.g. '0,0,0' to skip all)",
    )
    parser.add_argument("--stage", type=int, default=-1, choices=range(-1, 5),
                        help="Run only this stage (-1=all, 0=remove_text, 1=instruction_gen, 2=image_edit, 3=add_text, 4=metrics)")
    parser.add_argument("--skip-metrics", action="store_true")
    parser.add_argument("--vlm-base-url", default=None, help="External vLLM server URL (skips auto-start)")
    parser.add_argument("--vlm-port", type=int, default=8000)
    parser.add_argument("--vlm-cuda-devices", default="0,1")
    parser.add_argument("--vlm-model-variant", choices=["bf16", "fp8"], default=None,
                        help="VLM weight format: bf16 (~54GB) or fp8 (~27GB). Default: bf16 on NVIDIA, fp8 on ROCm.")
    parser.add_argument("--vlm-gpu-memory-utilization", type=float, default=None,
                        help="Override vLLM gpu_memory_utilization (default: per-variant)")
    parser.add_argument("--diffusion-devices", default=None,
        help="Comma-separated GPU IDs for parallel diffusion (e.g., '0,1'). Default: single GPU.")
    parser.add_argument("--fragment", type=int, default=None,
                        help="Process only fragment N (1-indexed) for user-grouped datasets")
    parser.add_argument("--num-fragments", type=int, default=5,
                        help="Total number of fragments used when splitting user-grouped datasets")
    parser.add_argument(
        "--reuse-diffusion-pipeline",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep diffusion pipelines loaded between retry rounds for throughput-sensitive runs",
    )
    parser.add_argument(
        "--auto-intensity", action="store_true",
        help="Use CLIP-based intensity prediction to generate only the predicted intensity per user (default: off)",
    )
    parser.add_argument(
        "--intensity-artifacts-dir",
        default=None,
        help=(
            "Directory containing calibrated intensity prototypes "
            f"(default: {DEFAULT_INTENSITY_ARTIFACTS_DIR})"
        ),
    )
    parser.add_argument(
        "--intensity-history-root",
        default=None,
        help="Root directory of user click-history thumbnails (default: sibling *_hisclick dataset root)",
    )
    parser.add_argument(
        "--intensity-reference-root",
        default=None,
        help=(
            "Root directory of reference thumbnails for profile alignment "
            f"(default: {DEFAULT_INTENSITY_REFERENCE_ROOT})"
        ),
    )
    parser.add_argument("--random_select", action="store_true",
                        help="Use rand_samples_vids.json instead of sampled_vids.json")
    parser.add_argument("--force", action="store_true", help="Overwrite existing outputs")
    parser.add_argument("--exp-name", default="vid_thumbnail_gen", help="Experiment name (first subdirectory under output/)")
    return parser.parse_args(argv)


def parse_diffusion_devices(value: str | None) -> list[int]:
    if value is None:
        return [0]
    return [int(x.strip()) for x in value.split(",")]


def main() -> None:
    args = parse_args()
    if args.vlm_model_variant is None:
        args.vlm_model_variant = "fp8" if vlm.detect_gpu_backend() == "rocm" else "bf16"
    img_dir = Path(args.img_dir)
    if not img_dir.exists():
        sys.exit(f"Error: input directory not found: {img_dir}")
    stage = args.stage
    judge_rt, judge_ie, judge_at = parse_judge_flags(args.judge)
    sampled_filename = "rand_samples_vids.json" if args.random_select else "sampled_vids.json"
    key_frame_count = min(args.key_frame, 3) if args.random_select else args.key_frame
    intensity_artifacts_dir, intensity_history_root, intensity_reference_root = resolve_intensity_paths(
        img_dir,
        args.intensity_artifacts_dir,
        args.intensity_history_root,
        args.intensity_reference_root,
    )

    diffusion_devices = parse_diffusion_devices(args.diffusion_devices)

    if args.fragment is not None and not (1 <= args.fragment <= args.num_fragments):
        sys.exit(f"Error: --fragment {args.fragment} out of range [1, {args.num_fragments}]")

    if args.random_select:
        print(f"[random_select] using {sampled_filename}")
        if args.key_frame > key_frame_count:
            print(
                f"[random_select] --key_frame {args.key_frame} requested; "
                f"using {key_frame_count} random frame(s)"
            )

    datasets = data.discover_datasets(img_dir)
    if not datasets:
        sys.exit(
            "Error: no datasets found. Expected either a dataset root containing platform "
            "subdirectories or a single dataset directory with sampled_vids.json, "
            "video_captions.json, and vids/."
        )
    print(f"Discovered {len(datasets)} dataset(s): {[d.name for d in datasets]}")

    signal.signal(
        signal.SIGTERM,
        lambda *_: (diffusion.release_all_pipelines(), vlm.stop_vllm_server(), sys.exit(1)),
    )

    # Determine whether any selected stage needs the VLM server
    needs_vlm = False
    if stage in (-1, 1):
        needs_vlm = True
    if stage in (-1, 0) and judge_rt:
        needs_vlm = True
    if stage in (-1, 2) and judge_ie:
        needs_vlm = True
    if stage in (-1, 3) and judge_at:
        needs_vlm = True

    if needs_vlm:
        vlm_ctx = vlm.vlm_session(
            args.vlm_port, args.vlm_cuda_devices, args.vlm_base_url,
            model_variant=args.vlm_model_variant,
            gpu_memory_utilization=args.vlm_gpu_memory_utilization,
        )
    else:
        vlm_ctx = contextlib.nullcontext((None, None))

    try:
      with vlm_ctx as (client, model_id):
        for dataset_dir in datasets:
            dataset_name = dataset_dir.name
            captions = data.load_captions(dataset_dir)
            user_groups = data.load_sampled_vids_by_user(
                dataset_dir,
                sampled_filename=sampled_filename,
            )
            if args.fragment is not None:
                user_groups = filter_fragment(user_groups, args.fragment, args.num_fragments)
                print(f"Fragment {args.fragment}/{args.num_fragments}: processing {len(user_groups)} user(s)")

            # Auto-intensity prediction (per dataset, before user loop)
            intensity_predictions: dict[str, dict[str, str]] = {}
            auto_intensity_active = False
            if args.auto_intensity and stage in (-1, 2):
                try:
                    print(
                        "[auto-intensity] using "
                        f"artifacts={intensity_artifacts_dir} "
                        f"history={intensity_history_root} "
                        f"reference={intensity_reference_root}"
                    )
                    intensity_predictions = predict_intensities_for_dataset(
                        platform=dataset_name,
                        user_groups=user_groups,
                        artifacts_dir=intensity_artifacts_dir,
                        history_root=intensity_history_root,
                        reference_root=intensity_reference_root,
                    )
                    auto_intensity_active = bool(intensity_predictions)
                except (FileNotFoundError, ValueError, KeyError) as exc:
                    print(f"[auto-intensity] failed for {dataset_name}: {exc}, falling back to all intensities")

            # Cross-user dedup registries (reset per dataset)
            frame_registry: dict[FrameKey, tuple[Path, int]] = {}
            video_registry: dict[VideoKey, Path] = {}

            for user_id, sampled in user_groups.items():
                all_video_ids = list(sampled.keys())

                if user_id is not None:
                    exp_root = Path("output") / args.exp_name / dataset_name / user_id
                    scope_label = f"{dataset_name}/{user_id}"
                else:
                    exp_root = Path("output") / args.exp_name / dataset_name
                    scope_label = dataset_name

                instruction_dir = exp_root / "instruction"

                print(f"\n{'=' * 60}")
                print(f"Dataset: {scope_label} | videos={len(all_video_ids)}")
                print(f"{'=' * 60}")

                validate_key_frame_request(scope_label, sampled, key_frame_count)
                ensure_ori_frames(sampled, exp_root, key_frame_count)

                # === STAGE 0: Remove Text ===
                if stage in (-1, 0):
                    print("\n" + "=" * 60)
                    print(f"STAGE 0: Remove Text [{scope_label}]")
                    print("=" * 60)

                    # Pre-copy duplicate frames from prior users
                    if user_id is not None and not args.force:
                        copy_duplicate_remove_text(frame_registry, sampled, exp_root, key_frame_count)

                    rt_pending = filter_completed(
                        "remove_text",
                        all_video_ids,
                        lambda root, vid: is_remove_text_complete(root, vid, key_frame_count),
                        exp_root, args.force,
                    )

                    if rt_pending:
                        def remove_text_fn(pipe, pending, seeds):
                            remove_text.run(
                                pipe, sampled, exp_root, seeds,
                                guidance_scale=args.guidance_scale, video_ids=pending,
                                force=args.force, key_frame_count=key_frame_count,
                            )

                        run_step_with_retry(
                            "remove_text", remove_text_fn, "remove_text",
                            rt_pending, args.seed, REMOVE_TEXT_NUM_CANDIDATES, args.max_retries,
                            exp_root, instruction_dir, sampled_vids=sampled,
                            direct_gpu_threshold_gb=args.direct_gpu_threshold_gb,
                            force=args.force, client=client, model_id=model_id,
                            diffusion_devices=diffusion_devices,
                            skip_judge=not judge_rt,
                            keep_loaded=args.reuse_diffusion_pipeline,
                            key_frame_count=key_frame_count,
                        )
                    else:
                        print(f"[remove_text] all {len(all_video_ids)} videos complete, skipping stage")

                    # Register processed frames for future users
                    if user_id is not None:
                        register_processed_frames(frame_registry, sampled, exp_root, key_frame_count)

                # === STAGE 1: Instruction Generation (VLM only) ===
                if stage in (-1, 1):
                    print("\n" + "=" * 60)
                    print(f"STAGE 1: Instruction Generation [{scope_label}]")
                    print("=" * 60)

                    # Pre-copy instructions from prior users
                    if user_id is not None and not args.force:
                        copy_duplicate_stage(video_registry, sampled, exp_root, key_frame_count, "instruction")

                    if args.force or any(
                        not is_instruction_complete(instruction_dir, vid, key_frame_count)
                        for vid in all_video_ids
                    ):
                        instruction_gen.run(
                            client,
                            captions,
                            instruction_dir,
                            exp_root,
                            force=args.force,
                            model=model_id,
                            key_frame_count=key_frame_count,
                        )
                    else:
                        print(f"[instruction_gen] all {len(all_video_ids)} videos complete, skipping stage")

                # Compute edit_video_ids (needed by stages 2, 3, 4)
                edit_video_ids = [
                    vid for vid in all_video_ids
                    if is_instruction_complete(instruction_dir, vid, key_frame_count)
                ]

                # === STAGE 2: Image Edit ===
                if stage in (-1, 2):
                    print("\n" + "=" * 60)
                    print(f"STAGE 2: Image Edit [{scope_label}]")
                    print("=" * 60)

                    # Build initial_targets from intensity predictions
                    user_predictions = intensity_predictions.get(user_id, {}) if user_id is not None else {}
                    initial_targets: dict[str, list[str]] | None = None
                    if user_predictions:
                        initial_targets = {}
                        for vid in edit_video_ids:
                            if vid in user_predictions:
                                initial_targets[vid] = [user_predictions[vid]]
                            else:
                                initial_targets[vid] = list(image_edit.INTENSITY_ORDER)
                        # Save predictions alongside outputs
                        pred_path = exp_root / "intensity_predictions.json"
                        pred_path.parent.mkdir(parents=True, exist_ok=True)
                        pred_path.write_text(json.dumps(user_predictions, indent=2, ensure_ascii=False))

                    # Pre-copy image_edit results from prior users
                    # Skip dedup when auto-intensity is active (different users need different intensities)
                    if user_id is not None and not args.force and not auto_intensity_active:
                        copy_duplicate_stage(video_registry, sampled, exp_root, key_frame_count, "image_edit")

                    ie_pending = filter_completed(
                        "image_edit",
                        edit_video_ids,
                        lambda root, vid: is_image_edit_complete(
                            root, vid, key_frame_count,
                            target_intensities=initial_targets.get(vid) if initial_targets else None,
                        ),
                        exp_root, args.force,
                    )

                    if ie_pending:
                        run_image_edit_with_retry(
                            ie_pending,
                            args.seed, args.num_candidates, args.max_retries,
                            exp_root, instruction_dir, args.guidance_scale,
                            args.direct_gpu_threshold_gb,
                            client=client, model_id=model_id,
                            force=args.force,
                            diffusion_devices=diffusion_devices,
                            skip_judge=not judge_ie,
                            keep_loaded=args.reuse_diffusion_pipeline,
                            key_frame_count=key_frame_count,
                            initial_targets=initial_targets,
                        )
                    else:
                        print(f"[image_edit] all {len(edit_video_ids)} videos complete, skipping stage")

                # === STAGE 3: Add Text ===
                if stage in (-1, 3):
                    print("\n" + "=" * 60)
                    print(f"STAGE 3: Add Text [{scope_label}]")
                    print("=" * 60)

                    # Pre-copy add_text results from prior users
                    # Skip dedup when auto-intensity is active (different users need different intensities)
                    if user_id is not None and not args.force and not auto_intensity_active:
                        copy_duplicate_stage(video_registry, sampled, exp_root, key_frame_count, "text_added")

                    at_pending = filter_completed(
                        "add_text",
                        edit_video_ids,
                        lambda root, vid: is_add_text_complete(root, vid, key_frame_count),
                        exp_root, args.force,
                    )

                    if at_pending:
                        def add_text_fn(pipe, pending, seeds):
                            add_text.run(
                                pipe, exp_root, instruction_dir, seeds,
                                guidance_scale=args.guidance_scale, video_ids=pending,
                                force=args.force,
                                key_frame_count=key_frame_count,
                            )

                        run_step_with_retry(
                            "add_text", add_text_fn, "add_text",
                            at_pending, args.seed, ADD_TEXT_NUM_CANDIDATES, args.max_retries,
                            exp_root, instruction_dir, sampled_vids=None,
                            direct_gpu_threshold_gb=args.direct_gpu_threshold_gb,
                            force=args.force, client=client, model_id=model_id,
                            diffusion_devices=diffusion_devices,
                            skip_judge=not judge_at,
                            keep_loaded=args.reuse_diffusion_pipeline,
                        )
                    else:
                        print(f"[add_text] all {len(edit_video_ids)} videos complete, skipping stage")

                    # Symlink final thumbnails
                    print(f"\nLinking final thumbnails [{scope_label}]")
                    for video_id in edit_video_ids:
                        text_added_dir = exp_root / video_id / "text_added"
                        vid_dir = exp_root / video_id
                        if not text_added_dir.is_dir():
                            continue
                        for best in sorted(text_added_dir.glob("best_*.jpg")):
                            link = vid_dir / best.name
                            if link.exists() or link.is_symlink():
                                link.unlink()
                            link.symlink_to(f"text_added/{best.name}")
                            print(f"  [{video_id}] {best.name} -> text_added/{best.name}")

                # === STAGE 4: Metrics Summary ===
                if not args.skip_metrics and stage in (-1, 4):
                    diffusion.release_all_pipelines()

                    print("\n" + "=" * 60)
                    print(f"STAGE 4: Metrics Summary [{scope_label}]")
                    print("=" * 60)

                    cleaned = data.load_cleaned_frames(exp_root, key_frame_count)
                    metrics_pending = filter_completed(
                        "metrics",
                        edit_video_ids,
                        lambda root, vid: is_metrics_complete(root, vid, key_frame_count),
                        exp_root, args.force,
                    )

                    if metrics_pending:
                        metrics_device = "cuda"
                        metric_fns = load_metrics(metrics_device)

                        for video_id in metrics_pending:
                            if video_id not in cleaned:
                                continue
                            frame_paths = cleaned[video_id]
                            base_image = diffusion.load_image(frame_paths[0])
                            images = [diffusion.load_image(p) for p in frame_paths]

                            _chinese, english = data.get_topic(captions.get(video_id))
                            topic = english or _chinese

                            best_dir = exp_root / video_id / "text_added"
                            if not best_dir.is_dir():
                                continue

                            vid_records: list[dict] = []
                            for cover_path in sorted(best_dir.glob("best_*.jpg")):
                                generated = diffusion.load_image(cover_path)
                                metrics = compute_metrics(
                                    base_image, generated, topic, *metric_fns, metrics_device,
                                    all_sources=images,
                                )
                                vid_records.append({**metrics, "video_id": video_id})

                                print(
                                    f"[{video_id}] {cover_path.name}  "
                                    f"LPIPS={format_metric(metrics['lpips'])}  "
                                    f"CLIP-Score={format_metric(metrics['clip_score'])}  "
                                    f"CLIP-IQA out={format_metric(metrics['clip_iqa_output'])}"
                                )

                            if vid_records:
                                data.save_json(
                                    exp_root / video_id / "metrics.json",
                                    {
                                        "video_id": video_id,
                                        "key_frame_count": key_frame_count,
                                        "covers": vid_records,
                                    },
                                )

                    # Aggregate from all videos (cached + newly computed)
                    all_records: list[dict] = []
                    for video_id in edit_video_ids:
                        mpath = exp_root / video_id / "metrics.json"
                        if mpath.exists():
                            vid_data = json.loads(mpath.read_text())
                            all_records.extend(vid_data["covers"])

                    if all_records:
                        summary = {"n": len(all_records), **summarize_metrics(all_records)}
                        data.save_json(exp_root / "pipeline_summary.json", summary)
                        print(f"\n--- Pipeline Summary [{scope_label}] ---")
                        for key in METRIC_KEYS:
                            print(f"  {key}={format_metric(summary[key])}")

                # Register this user's processed videos for future users
                if user_id is not None:
                    register_processed_videos(video_registry, sampled, exp_root, key_frame_count)

        print("\nPipeline complete.")

    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        diffusion.release_all_pipelines()
        vlm.stop_vllm_server()


if __name__ == "__main__":
    main()
