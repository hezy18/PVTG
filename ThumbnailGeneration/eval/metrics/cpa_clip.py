"""Contrastive Profile Alignment in CLIP image space."""

from __future__ import annotations

import statistics
from pathlib import Path

from eval.metrics.clip_sim import _encode_images, encode_path_map
from eval.metrics.personalization_common import build_video_to_users, select_negative_users


def compute_cpa_clip(
    clip_model_and_processor,
    predictions: dict[str, str],
    user_history: dict[str, list[str]],
    device: str,
    batch_size: int = 64,
    max_negative_users: int = 10,
) -> dict:
    """Measure whether each output looks more like the target user than negative users."""
    model, processor = clip_model_and_processor
    user_embed_cache: dict[str, object] = {}
    valid_predictions: list[tuple[str, str, str, str]] = []

    for key, pred_path in predictions.items():
        if not Path(pred_path).exists():
            continue
        user_id, video_id = key.split("/", 1)
        history_paths = [path for path in user_history.get(user_id, []) if Path(path).exists()]
        if not history_paths:
            continue
        valid_predictions.append((key, user_id, video_id, pred_path))

    if not valid_predictions:
        return {"mean": 0.0, "std": 0.0, "per_pair": {}, "mean_positive": 0.0, "mean_negative": 0.0}

    pred_embed_cache = encode_path_map(
        clip_model_and_processor,
        [pred_path for _, _, _, pred_path in valid_predictions],
        device,
        batch_size,
    )
    valid_keys = [key for key, _, _, _ in valid_predictions]
    video_to_users = build_video_to_users(valid_keys)
    candidate_users = sorted({user_id for _, user_id, _, _ in valid_predictions})

    per_pair: dict[str, float] = {}
    positive_scores: list[float] = []
    negative_scores: list[float] = []

    for key, user_id, video_id, pred_path in valid_predictions:
        target_history = _history_embeddings(
            user_id,
            user_history,
            user_embed_cache,
            model,
            processor,
            device,
            batch_size,
        )
        if target_history is None:
            continue

        pred_embed = pred_embed_cache[pred_path].unsqueeze(0)
        positive = (pred_embed @ target_history.T).mean().item()

        negative_users = select_negative_users(
            user_id,
            video_id,
            video_to_users,
            candidate_users,
            max_negative_users=max_negative_users,
        )
        if not negative_users:
            continue

        negatives = []
        for negative_user in negative_users:
            negative_history = _history_embeddings(
                negative_user,
                user_history,
                user_embed_cache,
                model,
                processor,
                device,
                batch_size,
            )
            if negative_history is None:
                continue
            negatives.append((pred_embed @ negative_history.T).mean().item())
        if not negatives:
            continue

        negative = statistics.mean(negatives)
        positive_scores.append(positive)
        negative_scores.append(negative)
        per_pair[key] = positive - negative

    scores = list(per_pair.values())
    if not scores:
        return {"mean": 0.0, "std": 0.0, "per_pair": per_pair, "mean_positive": 0.0, "mean_negative": 0.0}

    return {
        "mean": round(statistics.mean(scores), 4),
        "std": round(statistics.stdev(scores), 4) if len(scores) > 1 else 0.0,
        "per_pair": per_pair,
        "mean_positive": round(statistics.mean(positive_scores), 4),
        "mean_negative": round(statistics.mean(negative_scores), 4),
    }


def _history_embeddings(
    user_id: str,
    user_history: dict[str, list[str]],
    user_embed_cache: dict[str, object],
    model,
    processor,
    device: str,
    batch_size: int,
):
    if user_id in user_embed_cache:
        return user_embed_cache[user_id]

    history_paths = [path for path in user_history.get(user_id, []) if Path(path).exists()]
    if not history_paths:
        user_embed_cache[user_id] = None
        return None

    embeds = _encode_images(model, processor, history_paths, device, batch_size)
    user_embed_cache[user_id] = embeds
    return embeds
