"""Shared helpers for personalization metrics."""

from __future__ import annotations

import hashlib
from collections import defaultdict

DEFAULT_MAX_NEGATIVE_USERS = 10


def build_video_to_users(keys: list[str]) -> dict[str, list[str]]:
    """Return {video_id: [user_ids]} from prediction keys."""
    video_to_users: dict[str, set[str]] = defaultdict(set)
    for key in keys:
        user_id, video_id = key.split("/", 1)
        video_to_users[video_id].add(user_id)
    return {video_id: sorted(users) for video_id, users in video_to_users.items()}


def select_negative_users(
    target_user: str,
    video_id: str,
    video_to_users: dict[str, list[str]],
    candidate_users: list[str],
    max_negative_users: int = DEFAULT_MAX_NEGATIVE_USERS,
) -> list[str]:
    """Pick deterministic negative users, preferring users from the same video."""
    if max_negative_users <= 0:
        return []

    same_video = [
        user_id
        for user_id in video_to_users.get(video_id, [])
        if user_id != target_user
    ]
    if len(same_video) >= max_negative_users:
        return same_video[:max_negative_users]

    selected = list(same_video)
    selected_set = set(selected)
    remaining = [
        user_id
        for user_id in candidate_users
        if user_id != target_user and user_id not in selected_set
    ]
    ranked = sorted(
        remaining,
        key=lambda user_id: _stable_rank(f"{target_user}/{video_id}", user_id),
    )
    selected.extend(ranked[: max_negative_users - len(selected)])
    return selected


def _stable_rank(anchor: str, candidate: str) -> str:
    digest = hashlib.sha256(f"{anchor}::{candidate}".encode("utf-8")).hexdigest()
    return digest
