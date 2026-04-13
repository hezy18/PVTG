#!/usr/bin/env python3
"""Prepare a Stage-1-ready UserStudy/Tiktok experiment tree from legacy remove_text outputs."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass(frozen=True)
class CopyTask:
    source_path: Path
    dest_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Materialize a pipeline-compatible UserStudy/Tiktok tree for Stage 1 resume.",
    )
    parser.add_argument("--dataset-dir", default="imgs/UserStudy/Tiktok")
    parser.add_argument("--source-root", default="output/remove_text/UserStudy")
    parser.add_argument("--target-root", default="output/VideoThumbnailGen_2303/Tiktok_1")
    parser.add_argument("--legacy-seed", type=int, default=42)
    return parser.parse_args()


def natural_key(value: str) -> tuple[int, int | str]:
    return (0, int(value)) if value.isdigit() else (1, value)


def load_userstudy_sampled_vids(dataset_dir: Path) -> dict[str, dict[str, list[str]]]:
    path = dataset_dir / "sampled_vids.json"
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a dict in {path}, got {type(raw).__name__}")
    return raw


def list_video_frames(video_dir: Path) -> list[str]:
    return sorted(
        p.name
        for p in video_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )


def build_copy_plan(
    sampled_vids: dict[str, dict[str, list[str]]],
    dataset_dir: Path,
    source_root: Path,
    target_root: Path,
    legacy_seed: int,
) -> tuple[list[CopyTask], list[str]]:
    tasks: list[CopyTask] = []
    errors: list[str] = []

    for user_id in sorted(sampled_vids):
        video_map = sampled_vids[user_id]
        if not isinstance(video_map, dict):
            errors.append(
                f"[{user_id}] expected video mapping, got {type(video_map).__name__}"
            )
            continue

        for video_id in sorted(video_map, key=natural_key):
            sampled_frames = video_map[video_id]
            if len(sampled_frames) != 3:
                errors.append(
                    f"[{user_id}/{video_id}] expected 3 sampled frames, got {len(sampled_frames)}"
                )
                continue

            video_dir = dataset_dir / "vids" / video_id
            if not video_dir.is_dir():
                errors.append(f"[{user_id}/{video_id}] missing video dir: {video_dir}")
                continue

            raw_frames = list_video_frames(video_dir)
            if not raw_frames:
                errors.append(f"[{user_id}/{video_id}] no image frames found in {video_dir}")
                continue

            legacy_dir = source_root / video_id / "text_removed"
            if not legacy_dir.is_dir():
                errors.append(f"[{user_id}/{video_id}] missing legacy text_removed dir: {legacy_dir}")
                continue

            frame_to_index = {name: idx for idx, name in enumerate(raw_frames, start=1)}
            out_dir = target_root / user_id / video_id / "text_removed"

            for selected_idx, sampled_frame in enumerate(sampled_frames, start=1):
                sampled_name = Path(sampled_frame).name
                legacy_idx = frame_to_index.get(sampled_name)
                if legacy_idx is None:
                    errors.append(
                        f"[{user_id}/{video_id}] sampled frame not found in vids dir: {sampled_name}"
                    )
                    continue

                source_path = legacy_dir / f"{legacy_idx}_{legacy_seed}.jpg"
                if not source_path.exists():
                    errors.append(
                        f"[{user_id}/{video_id}] missing legacy output for {sampled_name}: {source_path}"
                    )
                    continue

                tasks.append(CopyTask(source_path=source_path, dest_path=out_dir / f"best_{selected_idx}.jpg"))
                tasks.append(CopyTask(source_path=source_path, dest_path=out_dir / f"{selected_idx}_{legacy_seed}.jpg"))

    return tasks, errors


def materialize_copy_plan(tasks: list[CopyTask]) -> None:
    for task in tasks:
        task.dest_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(task.source_path, task.dest_path)


def main() -> int:
    args = parse_args()
    dataset_dir = Path(args.dataset_dir)
    source_root = Path(args.source_root)
    target_root = Path(args.target_root)

    sampled_vids = load_userstudy_sampled_vids(dataset_dir)
    tasks, errors = build_copy_plan(
        sampled_vids=sampled_vids,
        dataset_dir=dataset_dir,
        source_root=source_root,
        target_root=target_root,
        legacy_seed=args.legacy_seed,
    )

    if errors:
        print("Preparation aborted due to validation errors:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1

    materialize_copy_plan(tasks)

    unique_video_pairs = len({task.dest_path.parent for task in tasks})
    print(f"Prepared {unique_video_pairs} user/video pairs into {target_root}")
    print(f"Copied {len(tasks)} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
