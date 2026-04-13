"""Metric registry: load models and dispatch evaluation."""

from pathlib import Path

from eval.metrics import (
    cpa_clip,
    cpa_style,
    clip_iqa,
    clip_sim,
    clip_text,
    dino_sim,
    iud,
    lpips_metric,
    musiq,
    nima,
    upa,
)

METRIC_NAMES = (
    "nima",
    "clip_iqa",
    "musiq",
    "clip_sim",
    "clip_text",
    "dino_sim",
    "lpips",
    "cpa_clip",
    "cpa_style",
    "iud",
    "upa",
)

METRIC_GROUPS = {
    "thumbnail_quality": ("nima", "clip_iqa", "musiq"),
    "highlight_relevance": ("clip_sim", "clip_text", "dino_sim", "lpips"),
    "style_personalization": ("cpa_clip", "cpa_style"),
    "style_personalization_legacy": ("iud", "upa"),
}


def load_models(metrics: list[str], device: str) -> dict:
    """Load only the requested metric models. CLIP is shared across image/text personalization metrics."""
    models = {}
    need_clip = any(m in metrics for m in ("clip_sim", "clip_text", "cpa_clip", "cpa_style", "iud", "upa"))

    if "nima" in metrics:
        print("  Loading NIMA model...")
        models["nima"] = nima.load(device)

    if "clip_iqa" in metrics:
        print("  Loading CLIP-IQA model...")
        models["clip_iqa"] = clip_iqa.load(device)

    if "musiq" in metrics:
        print("  Loading MUSIQ model...")
        models["musiq"] = musiq.load(device)

    if need_clip:
        print("  Loading CLIP ViT-L/14 (shared for CLIP/Text + personalization metrics)...")
        models["clip"] = clip_sim.load(device)

    if "dino_sim" in metrics:
        print("  Loading DINOv2 ViT-L/14...")
        models["dino"] = dino_sim.load(device)

    if "lpips" in metrics:
        print("  Loading LPIPS (AlexNet)...")
        models["lpips"] = lpips_metric.load(device)

    return models


def evaluate_method(manifest: dict, gt: dict, models: dict,
                    metrics: list[str], source_dir: Path, device: str,
                    batch_size: int = 64,
                    edited_predictions: dict | None = None,
                    highlight_frames: dict | None = None,
                    clip_text_predictions: dict | None = None,
                    user_history: dict | None = None,
                    captions: dict | None = None,
                    platform: str | None = None) -> dict:
    """Evaluate a single method across all requested metrics.

    Args:
        edited_predictions: Ours' image_edit-only paths for Thumbnail Quality (pre-text).
        highlight_frames: pre-edit frame paths for Highlight Relevance.
        clip_text_predictions: alternate image paths used only for CLIP-Text.
        user_history: {user_id: [paths]} for UPA computation.
        captions: {vid_id: caption} for CLIP-Text computation.
        platform: platform name used by style-profile metrics.
    """
    predictions = manifest["predictions"]
    method_name = manifest["method"]
    results = {"method": method_name, "coverage": len(predictions), "total": _count_gt_pairs(gt)}

    gt_frames = _resolve_gt_frames(gt, source_dir)

    # --- Thumbnail Quality ---
    quality_preds = edited_predictions if edited_predictions else predictions

    if "nima" in metrics:
        print(f"    Computing NIMA for {method_name}...")
        pred_paths = [p for p in quality_preds.values() if Path(p).exists()]
        scores = nima.score_images(models["nima"], pred_paths, device, batch_size)
        results["nima"] = _stats(scores)

    if "clip_iqa" in metrics:
        print(f"    Computing CLIP-IQA for {method_name}...")
        pred_paths = [p for p in quality_preds.values() if Path(p).exists()]
        scores = clip_iqa.score_images(models["clip_iqa"], pred_paths, device, batch_size)
        results["clip_iqa"] = _stats(scores)

    if "musiq" in metrics:
        print(f"    Computing MUSIQ for {method_name}...")
        pred_paths = [p for p in quality_preds.values() if Path(p).exists()]
        scores = musiq.score_images(models["musiq"], pred_paths, device, batch_size)
        results["musiq"] = _stats(scores)

    # --- Highlight Relevance ---
    if "clip_sim" in metrics:
        if highlight_frames is not None and len(highlight_frames) == 0:
            # Method explicitly skipped (posterO/hpcvtg)
            results["clip_sim"] = "n/a"
        elif highlight_frames is not None:
            print(f"    Computing CLIP-Sim (top-1 highlight frame) for {method_name}...")
            gt_embed_cache = {}
            pred_gt_pairs = []
            for key, pred_frames in highlight_frames.items():
                gt_paths = gt_frames.get(key, [])
                if not gt_paths or not pred_frames:
                    continue
                pred_path = pred_frames[0]
                if not Path(pred_path).exists():
                    continue
                pred_gt_pairs.append((pred_path, gt_paths))
            scores = clip_sim.score_pairs(
                models["clip"], pred_gt_pairs, device, gt_embed_cache, batch_size
            )
            results["clip_sim"] = _stats(scores)
        else:
            # Fallback: use predictions directly (original behavior)
            print(f"    Computing CLIP-Sim for {method_name}...")
            gt_embed_cache = {}
            pred_gt_pairs = []
            for key, pred_path in predictions.items():
                if not Path(pred_path).exists():
                    continue
                gt_paths = gt_frames.get(key, [])
                if not gt_paths:
                    continue
                pred_gt_pairs.append((pred_path, gt_paths))
            scores = clip_sim.score_pairs(
                models["clip"], pred_gt_pairs, device, gt_embed_cache, batch_size
            )
            results["clip_sim"] = _stats(scores)

    if "dino_sim" in metrics:
        if highlight_frames is not None and len(highlight_frames) == 0:
            results["dino_sim"] = "n/a"
        elif highlight_frames is not None:
            print(f"    Computing DINO-Sim (top-1 highlight frame) for {method_name}...")
            gt_embed_cache = {}
            pred_gt_pairs = []
            for key, pred_frames in highlight_frames.items():
                gt_paths = gt_frames.get(key, [])
                if not gt_paths or not pred_frames:
                    continue
                pred_path = pred_frames[0]
                if not Path(pred_path).exists():
                    continue
                pred_gt_pairs.append((pred_path, gt_paths))
            scores = dino_sim.score_pairs(
                models["dino"], pred_gt_pairs, device, gt_embed_cache, batch_size
            )
            results["dino_sim"] = _stats(scores)
        else:
            print(f"    Computing DINO-Sim for {method_name}...")
            gt_embed_cache = {}
            pred_gt_pairs = []
            for key, pred_path in predictions.items():
                if not Path(pred_path).exists():
                    continue
                gt_paths = gt_frames.get(key, [])
                if not gt_paths:
                    continue
                pred_gt_pairs.append((pred_path, gt_paths))
            scores = dino_sim.score_pairs(
                models["dino"], pred_gt_pairs, device, gt_embed_cache, batch_size
            )
            results["dino_sim"] = _stats(scores)

    if "lpips" in metrics:
        if highlight_frames is not None and len(highlight_frames) == 0:
            results["lpips"] = "n/a"
        elif highlight_frames is not None:
            print(f"    Computing LPIPS (top-1 highlight frame) for {method_name}...")
            scores = []
            for key, pred_frames in highlight_frames.items():
                gt_paths = gt_frames.get(key, [])
                if not gt_paths or not pred_frames:
                    continue
                score = lpips_metric.score_frames(
                    models["lpips"], pred_frames[:1], gt_paths, device
                )
                if score == score:  # not NaN
                    scores.append(score)
            results["lpips"] = _stats(scores)
        else:
            print(f"    Computing LPIPS for {method_name}...")
            scores = []
            for key, pred_path in predictions.items():
                if not Path(pred_path).exists():
                    continue
                gt_paths = gt_frames.get(key, [])
                if not gt_paths:
                    continue
                score = lpips_metric.score_frames(
                    models["lpips"], [pred_path], gt_paths, device
                )
                if score == score:
                    scores.append(score)
            results["lpips"] = _stats(scores)

    if "clip_text" in metrics:
        if captions:
            print(f"    Computing CLIP-Text for {method_name}...")
            quality_preds_for_text = (
                clip_text_predictions
                if clip_text_predictions
                else (edited_predictions if edited_predictions else predictions)
            )
            scores = clip_text.score_predictions(
                models["clip"], quality_preds_for_text, captions, device, batch_size
            )
            results["clip_text"] = _stats(scores)
        else:
            results["clip_text"] = "n/a"

    # --- Style Personalization ---
    if "cpa_clip" in metrics:
        if user_history:
            print(f"    Computing CPA-CLIP for {method_name}...")
            cpa_clip_result = cpa_clip.compute_cpa_clip(
                models["clip"], predictions, user_history, device, batch_size
            )
            results["cpa_clip"] = {
                "mean": cpa_clip_result["mean"],
                "std": cpa_clip_result["std"],
            }
        else:
            results["cpa_clip"] = "n/a"

    if "cpa_style" in metrics:
        if user_history and platform:
            print(f"    Computing CPA-Style for {method_name}...")
            cpa_style_result = cpa_style.compute_cpa_style(
                models["clip"], predictions, user_history, platform, device, batch_size
            )
            results["cpa_style"] = {
                "mean": cpa_style_result["mean"],
                "std": cpa_style_result["std"],
            }
        else:
            results["cpa_style"] = "n/a"

    if "iud" in metrics:
        print(f"    Computing IUD for {method_name}...")
        multi_user = iud.find_multi_user_videos(gt)
        iud_result = iud.compute_iud(models["clip"], predictions, multi_user, device, batch_size)
        results["iud"] = {"mean": iud_result["mean"], "n_multi_user_videos": iud_result["n_multi_user_videos"]}

    if "upa" in metrics:
        if user_history:
            print(f"    Computing UPA for {method_name}...")
            upa_result = upa.compute_upa(models["clip"], predictions, user_history, device, batch_size)
            results["upa"] = {"mean": upa_result["mean"], "std": upa_result["std"]}
        else:
            results["upa"] = "n/a"

    return results


def group_results(all_results: list[dict], metrics: list[str]) -> list[dict]:
    """Add grouped sub-dicts and min-max normalized group averages to each result."""
    # Collect raw values per metric across methods for normalization
    metric_values: dict[str, list[float]] = {m: [] for m in metrics}
    for result in all_results:
        for m in metrics:
            val = result.get(m)
            if isinstance(val, dict) and "mean" in val:
                metric_values[m].append(val["mean"])

    # Compute min/max per metric
    metric_range: dict[str, tuple[float, float]] = {}
    for m, values in metric_values.items():
        if values:
            metric_range[m] = (min(values), max(values))
        else:
            metric_range[m] = (0.0, 1.0)

    def _normalize(value: float, metric: str) -> float:
        lo, hi = metric_range[metric]
        if hi - lo < 1e-9:
            return 0.5
        # For LPIPS, lower is better -- invert normalization
        if metric == "lpips":
            return 1.0 - (value - lo) / (hi - lo)
        return (value - lo) / (hi - lo)

    grouped = []
    for result in all_results:
        out = {"method": result["method"], "coverage": result["coverage"], "total": result["total"]}

        for group_name, group_metrics in METRIC_GROUPS.items():
            active = [m for m in group_metrics if m in metrics]
            if not active:
                continue

            group_data = {}
            is_na = False
            for m in active:
                val = result.get(m)
                if val == "n/a":
                    is_na = True
                    group_data[m] = "n/a"
                elif isinstance(val, dict):
                    group_data[m] = val

            if is_na:
                group_data["group_mean"] = "n/a"
            else:
                norm_scores = []
                for m in active:
                    val = result.get(m)
                    if isinstance(val, dict) and "mean" in val:
                        norm_scores.append(_normalize(val["mean"], m))
                group_data["group_mean"] = round(sum(norm_scores) / len(norm_scores), 4) if norm_scores else "n/a"

            out[group_name] = group_data

        grouped.append(out)
    return grouped


def _count_gt_pairs(gt: dict) -> int:
    return sum(len(videos) for videos in gt.values())


def _resolve_gt_frames(gt: dict, source_dir: Path) -> dict[str, list[str]]:
    """Resolve GT frame paths: {user_id/vid_id: [abs_paths]}."""
    resolved = {}
    for user_id, videos in gt.items():
        for vid_id, frame_refs in videos.items():
            key = f"{user_id}/{vid_id}"
            paths = []
            for ref in frame_refs:
                parts = Path(ref).parts
                filename = Path(ref).name
                vid_from_path = parts[1] if len(parts) >= 2 else vid_id
                resolved_path = source_dir / "vids" / vid_from_path / filename
                if resolved_path.exists():
                    paths.append(str(resolved_path))
            resolved[key] = paths
    return resolved


def _stats(values: list[float]) -> dict:
    if not values:
        return {"mean": 0.0, "std": 0.0}
    import statistics
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return {"mean": round(mean, 4), "std": round(std, 4)}
