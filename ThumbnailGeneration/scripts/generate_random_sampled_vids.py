#!/usr/bin/env python3

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from modules.data import generate_random_sampled_vids_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate rand_samples_vids.json from vids/<video_id>/ frame directories.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("imgs/original_dataset/Tiktok"),
    )
    parser.add_argument(
        "--source-filename",
        default="sampled_vids.json",
    )
    parser.add_argument(
        "--output-filename",
        default="rand_samples_vids.json",
    )
    parser.add_argument(
        "--frames-per-video",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_dir = args.dataset_dir
    source_path = dataset_dir / args.source_filename
    output_path = dataset_dir / args.output_filename

    payload = json.loads(source_path.read_text())
    result = generate_random_sampled_vids_payload(
        payload,
        dataset_dir / "vids",
        frames_per_video=args.frames_per_video,
        seed=args.seed,
    )

    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))

    user_video_pairs = sum(len(video_map) for video_map in result.values())
    unique_video_ids = {video_id for video_map in result.values() for video_id in video_map}
    print(
        f"Saved {output_path} | users={len(result)} | "
        f"user_video_pairs={user_video_pairs} | unique_videos={len(unique_video_ids)}"
    )


if __name__ == "__main__":
    main()
