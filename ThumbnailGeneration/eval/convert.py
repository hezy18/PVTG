"""Convert baseline results to unified manifest format."""

import json
import sys
from argparse import ArgumentParser
from pathlib import Path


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


def convert_hecate(gt: dict, baselines_dir: Path, source_dir: Path) -> dict:
    baseline_root = _baseline_root(baselines_dir, source_dir)
    hecate_dir = _find_existing(
        baseline_root,
        ["hecate_immersdata", "hecate_phdyoutube_thumbnail"],
    )
    predictions = {}
    missing = 0
    for user_id, videos in gt.items():
        for vid_id in videos:
            path = hecate_dir / f"{vid_id}.jpg" if hecate_dir is not None else None
            if path is not None and path.exists():
                predictions[f"{user_id}/{vid_id}"] = str(path.resolve())
            else:
                missing += 1
    _report("hecate", len(predictions), missing)
    return {"method": "hecate", "predictions": predictions}


def convert_hpcvtg(gt: dict, baselines_dir: Path, source_dir: Path) -> dict:
    baseline_root = _baseline_root(baselines_dir, source_dir)
    hpcvtg_dir = _find_existing(
        baseline_root,
        ["hpcvtg_immersdata", "hpcvtg_phdyoutube_thumbnail"],
    )
    predictions = {}
    missing = 0
    for user_id, videos in gt.items():
        for vid_id in videos:
            path = hpcvtg_dir / f"{vid_id}.jpg" if hpcvtg_dir is not None else None
            if path is not None and not path.exists():
                path = hpcvtg_dir / str(user_id) / f"{vid_id}.jpg"
            if path is not None and path.exists():
                predictions[f"{user_id}/{vid_id}"] = str(path.resolve())
            else:
                missing += 1
    _report("hpcvtg", len(predictions), missing)
    return {"method": "hpcvtg", "predictions": predictions}


def convert_posterO(gt: dict, baselines_dir: Path, source_dir: Path) -> dict:
    baseline_root = _baseline_root(baselines_dir, source_dir)
    poster_dir = baseline_root / "posterO"
    poster_roots = [poster_dir]
    if (poster_dir / source_dir.name).exists():
        poster_roots.insert(0, poster_dir / source_dir.name)
    if source_dir.parent.name and (poster_dir / source_dir.parent.name).exists():
        poster_roots.insert(0, poster_dir / source_dir.parent.name)
    predictions = {}
    missing = 0
    for user_id, videos in gt.items():
        for vid_id in videos:
            path = None
            for root in poster_roots:
                candidate = root / str(user_id) / str(vid_id) / "poster.jpg"
                if candidate.exists():
                    path = candidate
                    break
            if path is not None and path.exists():
                predictions[f"{user_id}/{vid_id}"] = str(path.resolve())
            else:
                missing += 1
    _report("posterO", len(predictions), missing)
    return {"method": "posterO", "predictions": predictions}


def convert_initial(gt: dict, baselines_dir: Path, source_dir: Path) -> dict:
    baseline_root = _baseline_root(baselines_dir, source_dir)
    initial_dir = baseline_root / "initial"
    predictions = {}
    missing = 0
    for user_id, videos in gt.items():
        for vid_id in videos:
            path = initial_dir / str(user_id) / str(vid_id) / "initial.jpg"
            if path.exists():
                predictions[f"{user_id}/{vid_id}"] = str(path.resolve())
            else:
                missing += 1
    _report("initial", len(predictions), missing)
    return {"method": "initial", "predictions": predictions}


def convert_klive(gt: dict, baselines_dir: Path, source_dir: Path) -> dict:
    baseline_root = _baseline_root(baselines_dir, source_dir)
    json_path = _find_existing(
        baseline_root,
        ["klive_top3_immersdata_results.json", "klive.json"],
    )
    if json_path is None:
        predictions = {}
        missing = sum(len(videos) for videos in gt.values())
        _report("klive", len(predictions), missing)
        return {"method": "klive", "predictions": predictions}
    raw = json.loads(json_path.read_text())
    predictions = {}
    missing = 0
    for user_id, videos in gt.items():
        for vid_id in videos:
            if user_id in raw and vid_id in raw[user_id]:
                frames = raw[user_id][vid_id]
                if frames:
                    resolved = _remap_path(frames[0], source_dir)
                    if resolved and resolved.exists():
                        predictions[f"{user_id}/{vid_id}"] = str(resolved.resolve())
                        continue
            missing += 1
    _report("klive", len(predictions), missing)
    return {"method": "klive", "predictions": predictions}


def convert_showme(gt: dict, baselines_dir: Path, source_dir: Path) -> dict:
    baseline_root = _baseline_root(baselines_dir, source_dir)
    json_path = _find_existing(
        baseline_root,
        ["showme_top3_immersdata_results.json", "showme.json"],
    )
    if json_path is None:
        predictions = {}
        missing = sum(len(videos) for videos in gt.values())
        _report("showme", len(predictions), missing)
        return {"method": "showme", "predictions": predictions}
    raw = json.loads(json_path.read_text())
    predictions = {}
    missing = 0
    for user_id, videos in gt.items():
        for vid_id in videos:
            if user_id in raw and vid_id in raw[user_id]:
                frames = raw[user_id][vid_id]
                if frames:
                    resolved = _remap_path(frames[0], source_dir)
                    if resolved and resolved.exists():
                        predictions[f"{user_id}/{vid_id}"] = str(resolved.resolve())
                        continue
            missing += 1
    _report("showme", len(predictions), missing)
    return {"method": "showme", "predictions": predictions}


def _remap_path(abs_path: str, source_dir: Path) -> Path | None:
    """Remap paths ending in shot_frames/<vid>/<frame>.jpg to source_dir/vids/..."""
    parts = Path(abs_path).parts
    try:
        sf_idx = parts.index("shot_frames")
        vid_id = parts[sf_idx + 1]
        filename = parts[sf_idx + 2]
        return source_dir / "vids" / vid_id / filename
    except (ValueError, IndexError):
        return None


def _report(method: str, found: int, missing: int):
    total = found + missing
    print(f"  {method}: {found}/{total} pairs covered ({missing} missing)")


def convert_ours_edited(gt: dict, baselines_dir: Path, source_dir: Path,
                        manifest_edited_path: Path | None = None) -> dict:
    """Convert Ours edited manifest (image_edit only, pre-text overlay).

    Reads manifest_edited.json from predict_and_select output.
    """
    if manifest_edited_path is None or not manifest_edited_path.exists():
        print("  Ours-edited: no manifest_edited.json found, skipping")
        return {"method": "Ours-edited", "predictions": {}}
    raw = json.loads(manifest_edited_path.read_text())
    predictions = raw.get("predictions", {})
    found = sum(1 for p in predictions.values() if Path(p).exists())
    missing = len(predictions) - found
    _report("Ours-edited", found, missing)
    return {"method": "Ours-edited", "predictions": predictions}


def _resolve_pipeline_selected_source(
    exp_output_root: Path,
    platform: str,
    user_id: str,
    video_id: str,
    intensity: str,
    selection_stage: str,
) -> Path | None:
    video_root = exp_output_root / platform / user_id / video_id
    if selection_stage == "edited":
        candidates = [video_root / "image_edit" / f"best_{intensity}.jpg"]
    else:
        candidates = [
            video_root / f"best_{intensity}.jpg",
            video_root / "text_added" / f"best_{intensity}.jpg",
            video_root / "image_edit" / f"best_{intensity}.jpg",
        ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def convert_pipeline_selected(
    gt: dict,
    exp_output_root: Path,
    platform: str,
    method_name: str,
    selection_stage: str = "final",
) -> dict:
    """Convert pipeline outputs using per-video intensity_predictions.json.

    This explicitly ignores best_ori.jpg and only selects best_{intensity}.jpg
    chosen by the intensity predictor for each user/video pair.

    selection_stage:
      - final: prefer final add-text outputs
      - edited: use image_edit outputs only (pre-text)
    """
    predictions = {}
    missing = 0
    platform_root = exp_output_root / platform

    for user_id, videos in gt.items():
        prediction_path = platform_root / str(user_id) / "intensity_predictions.json"
        if prediction_path.exists():
            user_predictions = json.loads(prediction_path.read_text())
        else:
            user_predictions = {}

        for vid_id in videos:
            intensity = user_predictions.get(str(vid_id))
            if not intensity or intensity == "ori":
                missing += 1
                continue

            path = _resolve_pipeline_selected_source(
                exp_output_root=exp_output_root,
                platform=platform,
                user_id=str(user_id),
                video_id=str(vid_id),
                intensity=str(intensity),
                selection_stage=selection_stage,
            )
            if path is None:
                missing += 1
                continue

            predictions[f"{user_id}/{vid_id}"] = str(path.resolve())

    _report(method_name, len(predictions), missing)
    return {"method": method_name, "predictions": predictions}


CONVERTERS = {
    "hecate": convert_hecate,
    "hpcvtg": convert_hpcvtg,
    "initial": convert_initial,
    "posterO": convert_posterO,
    "klive": convert_klive,
    "showme": convert_showme,
}


def main():
    parser = ArgumentParser(description="Convert baselines to unified manifest format")
    parser.add_argument("--gt", type=Path, default=Path("imgs/immers_gt_results.json"))
    parser.add_argument("--source-dir", type=Path, default=Path("imgs/original_dataset/Tiktok"))
    parser.add_argument("--baselines-dir", type=Path, default=Path("imgs/baselines"))
    parser.add_argument("--output-dir", type=Path, default=Path("eval/manifests"))
    parser.add_argument("--methods", nargs="+", default=list(CONVERTERS.keys()))
    parser.add_argument("--pipeline-output-root", type=Path)
    parser.add_argument("--pipeline-platform", default="Tiktok")
    parser.add_argument("--pipeline-method-name")
    parser.add_argument(
        "--pipeline-selection-stage",
        choices=("final", "edited"),
        default="final",
        help="Which pipeline outputs to export when using --pipeline-output-root",
    )
    args = parser.parse_args()

    gt = json.loads(args.gt.read_text())
    args.output_dir.mkdir(parents=True, exist_ok=True)

    n_users = len(gt)
    n_videos = len({vid for videos in gt.values() for vid in videos})
    n_pairs = sum(len(videos) for videos in gt.values())
    print(f"GT: {n_users} users, {n_videos} unique videos, {n_pairs} user-video pairs")

    if args.pipeline_output_root is not None:
        method_name = args.pipeline_method_name or args.pipeline_output_root.name
        print("\nConverting pipeline output:")
        manifest = convert_pipeline_selected(
            gt,
            exp_output_root=args.pipeline_output_root,
            platform=args.pipeline_platform,
            method_name=method_name,
            selection_stage=args.pipeline_selection_stage,
        )
        out_path = args.output_dir / f"{method_name}.json"
        out_path.write_text(json.dumps(manifest, indent=2))
        print(f"    -> saved to {out_path}")
        print("\nDone.")
        return

    print("\nConverting baselines:")
    for method in args.methods:
        if method not in CONVERTERS:
            print(f"  Unknown method: {method}", file=sys.stderr)
            continue
        manifest = CONVERTERS[method](gt, args.baselines_dir, args.source_dir)
        out_path = args.output_dir / f"{method}.json"
        out_path.write_text(json.dumps(manifest, indent=2))
        print(f"    -> saved to {out_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
