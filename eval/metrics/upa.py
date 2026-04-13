"""User Preference Alignment: CLIP cosine similarity between thumbnail and user history."""

import torch
from pathlib import Path

from eval.metrics.clip_sim import _encode_images, encode_path_map


def load_user_history(hisclick_dir: Path) -> dict[str, list[str]]:
    """Return {user_id: [abs_paths]} from hisclick_dir/{user_id}/."""
    history = {}
    if not hisclick_dir.is_dir():
        return history
    for user_dir in sorted(hisclick_dir.iterdir()):
        if not user_dir.is_dir():
            continue
        paths = sorted(
            str(p) for p in user_dir.iterdir()
            if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")
        )
        if paths:
            history[user_dir.name] = paths
    return history


def compute_upa(clip_model_and_processor, predictions: dict, user_history: dict,
                device: str, batch_size: int = 64) -> dict:
    """Compute mean CLIP cosine similarity between each thumbnail and user's history.

    Caches user history embeddings by user_id for efficiency.
    Returns {mean, std, per_pair: {user/vid: score}}.
    """
    model, processor = clip_model_and_processor
    user_embed_cache: dict[str, torch.Tensor] = {}
    per_pair: dict[str, float] = {}
    valid_predictions = []

    for key, pred_path in predictions.items():
        if not Path(pred_path).exists():
            continue
        user_id = key.split("/")[0]
        if user_id not in user_history:
            continue
        valid_predictions.append((key, user_id, pred_path))

    pred_embed_cache = encode_path_map(
        clip_model_and_processor, [pred_path for _, _, pred_path in valid_predictions], device, batch_size
    )

    for key, user_id, pred_path in valid_predictions:
        # Cache user history embeddings
        if user_id not in user_embed_cache:
            history_paths = [p for p in user_history[user_id] if Path(p).exists()]
            if not history_paths:
                continue
            user_embed_cache[user_id] = _encode_images(
                model, processor, history_paths, device, batch_size
            )

        hist_embeds = user_embed_cache[user_id]
        pred_embed = pred_embed_cache[pred_path].unsqueeze(0)
        similarities = (pred_embed @ hist_embeds.T).squeeze(0)
        per_pair[key] = similarities.mean().item()

    scores = list(per_pair.values())
    if not scores:
        return {"mean": 0.0, "std": 0.0, "per_pair": per_pair}

    import statistics
    mean = statistics.mean(scores)
    std = statistics.stdev(scores) if len(scores) > 1 else 0.0
    return {"mean": round(mean, 4), "std": round(std, 4), "per_pair": per_pair}
