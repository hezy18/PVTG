"""Inter-User Diversity: mean pairwise CLIP embedding distance for multi-user videos."""

import torch
from itertools import combinations
from pathlib import Path


def find_multi_user_videos(gt: dict) -> dict[str, list[str]]:
    """Return {video_id: [user_ids]} for videos appearing in 2+ users."""
    vid_to_users: dict[str, list[str]] = {}
    for user_id, videos in gt.items():
        for vid_id in videos:
            vid_to_users.setdefault(vid_id, []).append(user_id)
    return {vid: users for vid, users in vid_to_users.items() if len(users) >= 2}


def compute_iud(clip_model_and_processor, predictions: dict, multi_user_videos: dict,
                device: str, batch_size: int = 64) -> dict:
    """Compute IUD for a method's predictions.

    Returns dict with 'mean', 'per_video', and 'n_multi_user_videos'.
    """
    from eval.metrics.clip_sim import encode_path_map

    per_video = {}
    paths_by_video: dict[str, list[str]] = {}
    all_paths: list[str] = []

    for vid_id, user_ids in multi_user_videos.items():
        # Collect thumbnails for this video across users
        paths = []
        for user_id in user_ids:
            key = f"{user_id}/{vid_id}"
            if key in predictions:
                paths.append(predictions[key])

        paths = [path for path in paths if Path(path).exists()]
        if len(paths) < 2:
            continue

        # Check if all paths are identical (user-agnostic methods)
        unique_paths = set(paths)
        if len(unique_paths) == 1:
            per_video[vid_id] = 0.0
            continue

        paths_by_video[vid_id] = paths
        all_paths.extend(paths)

    path_embed_cache = encode_path_map(clip_model_and_processor, all_paths, device, batch_size)

    for vid_id, paths in paths_by_video.items():
        embeds = torch.stack([path_embed_cache[path] for path in paths])
        # Mean pairwise cosine distance
        distances = []
        for i, j in combinations(range(len(embeds)), 2):
            sim = min((embeds[i] @ embeds[j]).item(), 1.0)
            distances.append(1.0 - sim)
        per_video[vid_id] = sum(distances) / len(distances)

    mean_iud = sum(per_video.values()) / len(per_video) if per_video else 0.0
    return {
        "mean": mean_iud,
        "per_video": per_video,
        "n_multi_user_videos": len(multi_user_videos),
    }
