"""Contrastive Profile Alignment in the shared 4D style-profile space."""

from __future__ import annotations

import statistics
from pathlib import Path

import torch

from eval.metrics.personalization_common import build_video_to_users, select_negative_users
from modules.intensity_predictor import (
    DEFAULT_CLIP_MODEL_ID,
    MAX_HISTORY_IMAGES,
    build_axis_text_cache,
    build_user_profile,
    score_image_style,
)


def compute_cpa_style(
    clip_model_and_processor,
    predictions: dict[str, str],
    user_history: dict[str, list[str]],
    platform: str,
    device: str,
    batch_size: int = 64,
    max_negative_users: int = 10,
) -> dict:
    """Measure whether each output is closer to the target user's style profile."""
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

    shared_embedder = _SharedClipEmbedder(clip_model_and_processor, device)
    axis_cache = build_axis_text_cache(
        platform,
        device=device,
        model_id=DEFAULT_CLIP_MODEL_ID,
        embedder=shared_embedder,
    )

    valid_keys = [key for key, _, _, _ in valid_predictions]
    video_to_users = build_video_to_users(valid_keys)
    candidate_users = sorted({user_id for _, user_id, _, _ in valid_predictions})
    user_profile_cache: dict[str, torch.Tensor | None] = {}
    pred_style_cache: dict[str, torch.Tensor] = {}

    per_pair: dict[str, float] = {}
    positive_scores: list[float] = []
    negative_scores: list[float] = []

    for key, user_id, video_id, pred_path in valid_predictions:
        target_profile = _user_profile(
            user_id,
            user_history,
            user_profile_cache,
            axis_cache,
            shared_embedder,
            device,
            batch_size,
        )
        if target_profile is None:
            continue

        pred_style = pred_style_cache.get(pred_path)
        if pred_style is None:
            pred_style = score_image_style(
                pred_path,
                axis_cache,
                embedder=shared_embedder,
                device=device,
                model_id=DEFAULT_CLIP_MODEL_ID,
                image_batch_size=batch_size,
            )
            pred_style_cache[pred_path] = pred_style

        positive = torch.linalg.vector_norm(pred_style - target_profile, ord=2).item()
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
            negative_profile = _user_profile(
                negative_user,
                user_history,
                user_profile_cache,
                axis_cache,
                shared_embedder,
                device,
                batch_size,
            )
            if negative_profile is None:
                continue
            negatives.append(torch.linalg.vector_norm(pred_style - negative_profile, ord=2).item())
        if not negatives:
            continue

        negative = statistics.mean(negatives)
        positive_scores.append(positive)
        negative_scores.append(negative)
        per_pair[key] = negative - positive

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


def _user_profile(
    user_id: str,
    user_history: dict[str, list[str]],
    user_profile_cache: dict[str, torch.Tensor | None],
    axis_cache,
    shared_embedder,
    device: str,
    batch_size: int,
) -> torch.Tensor | None:
    if user_id in user_profile_cache:
        return user_profile_cache[user_id]

    history_paths = [
        path for path in user_history.get(user_id, [])[:MAX_HISTORY_IMAGES]
        if Path(path).exists()
    ]
    if not history_paths:
        user_profile_cache[user_id] = None
        return None

    profile = build_user_profile(
        history_paths,
        axis_cache=axis_cache,
        embedder=shared_embedder,
        device=device,
        model_id=DEFAULT_CLIP_MODEL_ID,
        image_batch_size=batch_size,
    )
    user_profile_cache[user_id] = profile
    return profile


class _SharedClipEmbedder:
    """Adapter that reuses the already-loaded CLIP model for style-profile scoring."""

    def __init__(self, clip_model_and_processor, device: str):
        self.model, self.processor = clip_model_and_processor
        self.device = device

    def encode_texts(self, prompts: list[str]) -> torch.Tensor:
        inputs = self.processor(
            text=list(prompts),
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.no_grad():
            features = self.model.get_text_features(**inputs)
        return _l2_normalize(features).cpu()

    def encode_images(self, images: list) -> torch.Tensor:
        inputs = self.processor(images=list(images), return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.no_grad():
            features = self.model.get_image_features(**inputs)
        return _l2_normalize(features).cpu()


def _l2_normalize(tensor: torch.Tensor) -> torch.Tensor:
    tensor = tensor.float()
    return tensor / tensor.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-12)
