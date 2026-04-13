"""Evaluation CLI: compare generated thumbnails across baseline methods."""

import json
from argparse import ArgumentParser
from pathlib import Path

from eval.metrics import METRIC_NAMES, METRIC_GROUPS, evaluate_method, group_results, load_models
from eval.metrics.highlight import load_highlight_frames, load_clip_text_reference_predictions
from eval.metrics.upa import load_user_history

DEFAULT_MANIFESTS_DIR = Path("eval/manifests/orignal_dataset/Tiktok")
DEFAULT_GT = Path("imgs/immers_gt_results.json")
DEFAULT_SOURCE_DIR = Path("imgs/original_dataset/Tiktok")
DEFAULT_BASELINES_DIR = Path("imgs/baselines")
DEFAULT_OUTPUT = Path("eval/results")

GT_BY_PLATFORM = {
    "Tiktok": Path("imgs/immers_gt_results.json"),
    "Youtube": Path("imgs/gt_phdyoutube_results.json"),
}

SOURCE_BY_PLATFORM = {
    "Tiktok": Path("imgs/original_dataset/Tiktok"),
    "Youtube": Path("imgs/original_dataset/Youtube"),
}

CAPTIONS_BY_PLATFORM = {
    "Tiktok": Path("imgs/original_dataset/Tiktok/video_captions.json"),
    "Youtube": Path("imgs/original_dataset/Youtube/video_captions.json"),
}

HISCLICK_BY_PLATFORM = {
    "Tiktok": Path("imgs/original_dataset_hisclick/Tiktok"),
    "Youtube": Path("imgs/original_dataset_hisclick/Youtube"),
}

EXP_OUTPUT_BY_PLATFORM = {
    "Tiktok": Path("output/VideoThumbnailGen_original/Tiktok"),
    "Youtube": Path("output/VideoThumbnailGen_original/Youtube"),
}


# Methods that skip highlight relevance (they reuse Ours' frame selection)
SKIP_HIGHLIGHT_METHODS = {"posterO", "hpcvtg"}

# Display names for metrics
METRIC_DISPLAY = {
    "nima": "NIMA", "clip_iqa": "CLIP-IQA", "musiq": "MUSIQ",
    "clip_sim": "CLIP-Sim", "dino_sim": "DINO-Sim", "lpips": "LPIPS",
    "clip_text": "CLIP-Text", "cpa_clip": "CPA-CLIP", "cpa_style": "CPA-Style",
    "iud": "IUD", "upa": "UPA",
}

GROUP_DISPLAY = {
    "thumbnail_quality": "Thumbnail Quality",
    "highlight_relevance": "Highlight Relevance",
    "style_personalization": "Style Personalization",
    "style_personalization_legacy": "Style Personalization (Legacy)",
}


def load_manifests(manifests_dir: Path, methods: list[str] | None) -> list[dict]:
    manifests = []
    paths = sorted(manifests_dir.rglob("*.json"), key=lambda path: path.relative_to(manifests_dir).as_posix())
    for path in paths:
        manifest = json.loads(path.read_text())
        if methods is None or manifest["method"] in methods:
            manifests.append(manifest)
    return manifests


def align_manifests_to_common_keys(manifests: list[dict]) -> tuple[list[dict], set[str]]:
    """Restrict manifests to the shared prediction keys for fair method comparison."""
    if not manifests:
        return manifests, set()

    key_sets = [set(manifest.get("predictions", {})) for manifest in manifests]
    common_keys = set.intersection(*key_sets) if key_sets else set()
    if all(len(keys) == len(common_keys) for keys in key_sets):
        return manifests, common_keys

    aligned = []
    for manifest in manifests:
        predictions = manifest.get("predictions", {})
        aligned_predictions = {
            key: value for key, value in predictions.items() if key in common_keys
        }
        aligned.append({**manifest, "predictions": aligned_predictions})
    return aligned, common_keys


def _infer_platform(*paths: Path | None) -> str | None:
    known = set(GT_BY_PLATFORM)
    for path in paths:
        if path is None:
            continue
        for part in reversed(path.parts):
            if part in known:
                return part
    return None


def _resolve_inputs(args) -> str | None:
    platform = _infer_platform(args.manifests_dir, args.source_dir, args.gt, args.hisclick_dir)
    if platform is None:
        return None

    if args.gt == DEFAULT_GT:
        args.gt = GT_BY_PLATFORM[platform]
    if args.source_dir == DEFAULT_SOURCE_DIR:
        args.source_dir = SOURCE_BY_PLATFORM[platform]
    if args.captions_file is None:
        candidate = CAPTIONS_BY_PLATFORM.get(platform)
        if candidate and candidate.exists():
            args.captions_file = candidate
    if args.hisclick_dir is None:
        candidate = HISCLICK_BY_PLATFORM.get(platform)
        if candidate and candidate.exists():
            args.hisclick_dir = candidate
    if args.exp_output_root is None:
        candidate = EXP_OUTPUT_BY_PLATFORM.get(platform)
        if candidate and candidate.exists():
            args.exp_output_root = candidate
    if args.output == DEFAULT_OUTPUT:
        args.output = args.output / platform

    return platform


def print_grouped_tables(grouped_results: list[dict], metrics: list[str]):
    """Print one table per metric group."""
    for group_name, group_metrics in METRIC_GROUPS.items():
        active = [m for m in group_metrics if m in metrics]
        if not active:
            continue

        display_name = GROUP_DISPLAY.get(group_name, group_name)
        print(f"\n{'=' * 60}")
        print(f"  {display_name}")
        print(f"{'=' * 60}")

        cols = ["Method", "Coverage"]
        for m in active:
            cols.append(METRIC_DISPLAY.get(m, m.upper()))
        cols.append("Group Avg")
        widths = [max(12, len(c) + 2) for c in cols]

        header = " | ".join(c.ljust(w) for c, w in zip(cols, widths))
        sep = "-|-".join("-" * w for w in widths)
        print(header)
        print(sep)

        for result in grouped_results:
            group_data = result.get(group_name, {})
            row = [result["method"], f"{result['coverage']}/{result['total']}"]

            for m in active:
                val = group_data.get(m)
                if val == "n/a":
                    row.append("n/a")
                elif isinstance(val, dict) and "mean" in val:
                    row.append(f"{val['mean']:.4f}")
                else:
                    row.append("n/a")

            gm = group_data.get("group_mean")
            row.append(f"{gm:.4f}" if isinstance(gm, (int, float)) else "n/a")

            print(" | ".join(v.ljust(w) for v, w in zip(row, widths)))


def main():
    parser = ArgumentParser(description="Evaluate thumbnail generation methods")
    parser.add_argument("--manifests-dir", type=Path, default=DEFAULT_MANIFESTS_DIR)
    parser.add_argument("--gt", type=Path, default=DEFAULT_GT)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--methods", nargs="+", default=None, help="Methods to evaluate (default: all)")
    parser.add_argument("--metrics", nargs="+", default=list(METRIC_NAMES),
                        choices=METRIC_NAMES, help="Metrics to compute")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--no-align-common-keys", dest="align_common_keys", action="store_false",
                        help="Evaluate each method on its raw key set instead of the shared intersection")
    # New args for grouped evaluation
    parser.add_argument("--exp-output-root", type=Path, default=None,
                        help="Pipeline output root for Ours ori/ frames (e.g. output/VideoThumbnailGen_original/Tiktok)")
    parser.add_argument("--hisclick-dir", type=Path, default=None,
                        help="User history click dir (e.g. imgs/original_dataset_hisclick/Tiktok)")
    parser.add_argument("--baselines-dir", type=Path, default=DEFAULT_BASELINES_DIR,
                        help="Baselines dir containing hecate/klive/showme results")
    parser.add_argument("--ours-edited-manifest", type=Path, default=None,
                        help="Manifest JSON for Ours image_edit-only predictions (for Thumbnail Quality)")
    parser.add_argument("--captions-file", type=Path, default=None,
                        help="Video captions JSON (auto-resolved from platform if omitted)")
    args = parser.parse_args()
    platform = _resolve_inputs(args)

    # Load GT
    print("Loading ground truth...")
    gt = json.loads(args.gt.read_text())
    n_pairs = sum(len(videos) for videos in gt.values())
    print(f"  {len(gt)} categories, {n_pairs} pairs")

    # Load manifests
    print("Loading manifests...")
    manifests = load_manifests(args.manifests_dir, args.methods)
    if not manifests:
        print("No manifests found. Run eval/convert.py first.")
        return
    print(f"  Found {len(manifests)} method(s): {[m['method'] for m in manifests]}")

    common_prediction_keys: set[str] | None = None
    if args.align_common_keys:
        original_counts = {manifest["method"]: len(manifest.get("predictions", {})) for manifest in manifests}
        manifests, common_prediction_keys = align_manifests_to_common_keys(manifests)
        aligned_counts = {manifest["method"]: len(manifest.get("predictions", {})) for manifest in manifests}
        if original_counts != aligned_counts:
            print(f"  Aligning methods to {len(common_prediction_keys)} shared prediction keys")
            for method in aligned_counts:
                before = original_counts[method]
                after = aligned_counts[method]
                if before != after:
                    print(f"    {method}: {before} -> {after}")

    # Load user history for UPA
    user_history = None
    if any(metric in args.metrics for metric in ("upa", "cpa_clip", "cpa_style")) and args.hisclick_dir:
        print("Loading user history for personalization metrics...")
        user_history = load_user_history(args.hisclick_dir)
        print(f"  {len(user_history)} users with history")

    # Load captions for CLIP-Text
    captions = None
    if "clip_text" in args.metrics and args.captions_file and args.captions_file.exists():
        print(f"Loading captions from {args.captions_file}...")
        captions = json.loads(args.captions_file.read_text())
        print(f"  {len(captions)} video captions loaded")

    # Load Ours edited manifest if provided
    ours_edited_predictions = None
    if args.ours_edited_manifest and args.ours_edited_manifest.exists():
        print(f"Loading Ours edited manifest: {args.ours_edited_manifest}")
        edited_manifest = json.loads(args.ours_edited_manifest.read_text())
        ours_edited_predictions = edited_manifest.get("predictions", {})
        if common_prediction_keys is not None:
            ours_edited_predictions = {
                key: value for key, value in ours_edited_predictions.items()
                if key in common_prediction_keys
            }
        print(f"  {len(ours_edited_predictions)} edited predictions")

    # Pre-load highlight frames per method
    highlight_data: dict[str, dict] = {}
    clip_text_prediction_data: dict[str, dict[str, str]] = {}
    need_highlight = any(m in args.metrics for m in ("clip_sim", "dino_sim", "lpips"))
    if need_highlight and args.exp_output_root:
        print("Loading highlight frames...")
        for manifest in manifests:
            method = manifest["method"]
            allowed_keys = set(manifest.get("predictions", {}))
            frames = load_highlight_frames(
                method, gt, args.source_dir, args.baselines_dir, args.exp_output_root
            )
            frames = {key: value for key, value in frames.items() if key in allowed_keys}
            highlight_data[method] = frames
            n = sum(len(v) for v in frames.values()) if frames else 0
            status = "skipped" if not frames and method in SKIP_HIGHLIGHT_METHODS else f"{len(frames)} pairs, {n} frames"
            print(f"  {method}: {status}")

    if "clip_text" in args.metrics and args.exp_output_root:
        for manifest in manifests:
            method = manifest["method"]
            allowed_keys = set(manifest.get("predictions", {}))
            refs = load_clip_text_reference_predictions(method, gt, args.exp_output_root)
            if refs:
                refs = {key: value for key, value in refs.items() if key in allowed_keys}
                clip_text_prediction_data[method] = refs
                print(f"  {method}: using {len(refs)} pre-edit images for CLIP-Text")

    # Load models
    print("Loading models...")
    models = load_models(args.metrics, args.device)

    # Evaluate each method
    args.output.mkdir(parents=True, exist_ok=True)
    if platform:
        print(f"Writing results to {args.output} ({platform})")
    all_results = []
    for manifest in manifests:
        method = manifest["method"]
        print(f"\n  Evaluating {method}...")

        # Determine per-method extras
        is_ours = "Ours" in method or method.startswith("user_intensity")
        edited_preds = ours_edited_predictions if (ours_edited_predictions and is_ours) else None
        highlight = highlight_data.get(method) if need_highlight and args.exp_output_root else None
        hist = user_history

        result = evaluate_method(
            manifest, gt, models, args.metrics, args.source_dir, args.device, args.batch_size,
            edited_predictions=edited_preds,
            highlight_frames=highlight,
            clip_text_predictions=clip_text_prediction_data.get(method),
            user_history=hist,
            captions=captions,
            platform=platform,
        )
        all_results.append(result)

    # Group results and compute normalized averages
    grouped = group_results(all_results, args.metrics)

    # Save per-method results
    for result, grouped_result in zip(all_results, grouped):
        out_path = args.output / f"{result['method']}.json"
        out_path.write_text(json.dumps(grouped_result, indent=2))
        print(f"    -> saved to {out_path}")

    # Save comparison
    comparison_path = args.output / "comparison.json"
    comparison_path.write_text(json.dumps(grouped, indent=2))

    # Print grouped tables
    print_grouped_tables(grouped, args.metrics)
    print(f"\nResults saved to {args.output}/")


if __name__ == "__main__":
    main()
