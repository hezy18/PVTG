"""Load top-1 pre-edit frame per method for Highlight Relevance evaluation."""

import json
from pathlib import Path


def _remap_path(abs_path: str, source_dir: Path) -> Path | None:
    """Remap absolute paths like /abs/path/.../shot_frames/163/shot_xxx.jpg
    to source_dir/vids/163/shot_xxx.jpg."""
    parts = Path(abs_path).parts
    try:
        sf_idx = parts.index("shot_frames")
        vid_id = parts[sf_idx + 1]
        filename = parts[sf_idx + 2]
        return source_dir / "vids" / vid_id / filename
    except (ValueError, IndexError):
        return None


def _platform_name(source_dir: Path) -> str | None:
    for part in reversed(source_dir.parts):
        if part in {"Tiktok", "Youtube"}:
            return part
    return None


def _baseline_root(baselines_dir: Path, source_dir: Path) -> Path:
    platform = _platform_name(source_dir)
    if platform is None:
        return baselines_dir
    candidate = baselines_dir / platform
    return candidate if candidate.is_dir() else baselines_dir


def _find_existing(base_dir: Path, candidates: list[str]) -> Path | None:
    for candidate in candidates:
        path = base_dir / candidate
        if path.exists():
            return path
    return None


def _keep_top1(frame_map: dict[str, list[str]]) -> dict[str, list[str]]:
    """Normalize highlight candidates to a single top-1 frame per pair."""
    return {key: [frames[0]] for key, frames in frame_map.items() if frames}


def load_highlight_frames(method: str, gt: dict, source_dir: Path,
                          baselines_dir: Path, exp_output_root: Path) -> dict[str, list[str]]:
    """Return {user/vid: [frame_path]} for a method's top-1 pre-edit frame.

    - hecate: single frame from hecate_immersdata/{vid}.jpg
    - initial: original cover image from initial/{user}/{vid}/initial.jpg
    - klive: top-1 from klive_top3_immersdata_results.json (remap path)
    - showme: top-1 from showme_top3_immersdata_results.json (remap path)
    - Ours: top-1 frame from exp_output_root/{user}/{vid}/ori/*.jpg
    - posterO/hpcvtg: return empty dict (skip -- they share Ours' frame selection)
    """
    if method in ("posterO", "hpcvtg"):
        return {}

    baseline_root = _baseline_root(baselines_dir, source_dir)

    if method == "hecate":
        return _keep_top1(_load_hecate(gt, baseline_root))
    if method == "initial":
        return _keep_top1(_load_initial(gt, baseline_root))
    if method == "klive":
        return _keep_top1(_load_json_top3(
            gt, baseline_root, source_dir, ["klive_top3_immersdata_results.json", "klive.json"]
        ))
    if method == "showme":
        return _keep_top1(_load_json_top3(
            gt, baseline_root, source_dir, ["showme_top3_immersdata_results.json", "showme.json"]
        ))

    # Ours (any method name that isn't a known baseline)
    return _keep_top1(_load_ours_ori(gt, exp_output_root))


def load_clip_text_reference_predictions(method: str, gt: dict,
                                         exp_output_root: Path) -> dict[str, str]:
    """Return alternate image inputs for CLIP-Text when the rendered output is not comparable.

    posterO overlays caption-like text directly onto the output image, which inflates
    CLIP image-text similarity. For this method, evaluate the underlying pre-edit frame
    instead, following the same pre-modification protocol used by other highlight metrics.
    """
    if method != "posterO":
        return {}
    return {
        key: frames[0]
        for key, frames in _keep_top1(_load_ours_ori(gt, exp_output_root)).items()
        if frames
    }


def _load_hecate(gt: dict, baselines_dir: Path) -> dict[str, list[str]]:
    hecate_dir = _find_existing(baselines_dir, ["hecate_immersdata", "hecate_phdyoutube_thumbnail"])
    if hecate_dir is None:
        return {}

    result = {}
    for user_id, videos in gt.items():
        for vid_id in videos:
            path = hecate_dir / f"{vid_id}.jpg"
            if path.exists():
                result[f"{user_id}/{vid_id}"] = [str(path.resolve())]
    return result


def _load_initial(gt: dict, baselines_dir: Path) -> dict[str, list[str]]:
    initial_dir = baselines_dir / "initial"
    if not initial_dir.exists():
        return {}

    result = {}
    for user_id, videos in gt.items():
        for vid_id in videos:
            path = initial_dir / str(user_id) / str(vid_id) / "initial.jpg"
            if path.exists():
                result[f"{user_id}/{vid_id}"] = [str(path.resolve())]
    return result


def _load_json_top3(gt: dict, baselines_dir: Path, source_dir: Path,
                    json_filenames: list[str]) -> dict[str, list[str]]:
    json_path = _find_existing(baselines_dir, json_filenames)
    if json_path is None:
        return {}
    raw = json.loads(json_path.read_text())
    result = {}
    for user_id, videos in gt.items():
        for vid_id in videos:
            if user_id in raw and vid_id in raw[user_id]:
                frames = raw[user_id][vid_id]
                resolved = []
                for frame_path in frames[:3]:
                    remapped = _remap_path(frame_path, source_dir)
                    if remapped and remapped.exists():
                        resolved.append(str(remapped))
                if resolved:
                    result[f"{user_id}/{vid_id}"] = resolved
    return result


def _load_ours_ori(gt: dict, exp_output_root: Path) -> dict[str, list[str]]:
    """Load ori/ frames from pipeline output: exp_output_root/{user}/{vid}/ori/*.jpg"""
    result = {}
    for user_id, videos in gt.items():
        for vid_id in videos:
            ori_dir = exp_output_root / user_id / vid_id / "ori"
            if not ori_dir.is_dir():
                continue
            frames = sorted(
                str(p) for p in ori_dir.iterdir()
                if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")
            )
            if frames:
                result[f"{user_id}/{vid_id}"] = frames
    return result
