#!/usr/bin/env python3
"""Convert legacy UserStudy baseline exports to the unified baselines layout."""

from __future__ import annotations

import argparse
import filecmp
import json
import shutil
from pathlib import Path


PLATFORM_SPECS = {
    "b-EN": {
        "platform": "Youtube",
        "poster_dir": "Youtube",
    },
    "b-ZH": {
        "platform": "Tiktok",
        "poster_dir": "Tiktok",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert imgs/UserStudy_baseline to imgs/baselines/UserStudy.",
    )
    parser.add_argument("--legacy-root", default="imgs/UserStudy_baseline")
    parser.add_argument("--dataset-root", default="imgs/UserStudy")
    parser.add_argument("--output-root", default="imgs/baselines/UserStudy")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing output directory.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def ensure_empty_dir(path: Path, force: bool) -> None:
    if path.exists():
        if not force:
            raise FileExistsError(f"Output directory already exists: {path}")
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def copy_once(src: Path, dst: Path) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if not filecmp.cmp(src, dst, shallow=False):
            raise ValueError(f"Conflicting files for {dst}: {src}")
        return False
    shutil.copy2(src, dst)
    return True


def unique_child(path: Path, pattern: str) -> Path:
    matches = sorted(path.glob(pattern))
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one match for {pattern} in {path}, found {len(matches)}")
    return matches[0]


def resolve_source_frame(platform_root: Path, video_id: str, legacy_shot: Path) -> str:
    stem = legacy_shot.stem
    shot_token = stem.rsplit("_", 1)[0]
    if not shot_token.startswith("shot") or len(shot_token) != 8:
        raise ValueError(f"Unexpected shot filename: {legacy_shot.name}")
    shot_idx = shot_token[4:]
    source_dir = platform_root / "vids" / video_id
    matches = sorted(source_dir.glob(f"shot_{shot_idx}_*.jpg"))
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one source frame for {legacy_shot.name} under {source_dir}, "
            f"found {len(matches)}"
        )
    return f"shot_frames/{video_id}/{matches[0].name}"


def nested_sorted_dict(raw: dict[str, dict[str, list[str]]]) -> dict[str, dict[str, list[str]]]:
    return {
        user_id: {
            video_id: raw[user_id][video_id]
            for video_id in sorted(raw[user_id], key=str)
        }
        for user_id in sorted(raw, key=str)
    }


def main() -> None:
    args = parse_args()
    legacy_root = Path(args.legacy_root)
    dataset_root = Path(args.dataset_root)
    output_root = Path(args.output_root)

    ensure_empty_dir(output_root, force=args.force)
    hecate_dir = output_root / "hecate_immersdata"
    hpcvtg_dir = output_root / "hpcvtg_immersdata"
    initial_dir = output_root / "initial"
    poster_flat_dir = output_root / "posterO"
    poster_dataset_dir = poster_flat_dir / "UserStudy"

    hecate_copied = 0
    hpcvtg_copied = 0
    initial_copied = 0
    poster_copied = 0
    total_pairs = 0
    klive_payload: dict[str, dict[str, list[str]]] = {}
    showme_payload: dict[str, dict[str, list[str]]] = {}

    for legacy_split, spec in PLATFORM_SPECS.items():
        platform = spec["platform"]
        platform_root = dataset_root / platform
        sampled = load_json(platform_root / "sampled_vids.json")
        legacy_split_root = legacy_root / legacy_split
        legacy_poster_root = legacy_root / spec["poster_dir"] / "PosterO"

        for user_id, videos in sampled.items():
            user_klive = klive_payload.setdefault(user_id, {})
            user_showme = showme_payload.setdefault(user_id, {})
            for video_id in sorted(videos, key=str):
                total_pairs += 1
                pair_dir = legacy_split_root / user_id / video_id
                if not pair_dir.is_dir():
                    raise FileNotFoundError(f"Missing legacy pair directory: {pair_dir}")

                hpcvtg_src = pair_dir / "hpcvtg.jpg"
                initial_src = pair_dir / "initial.jpg"
                hecate_src = unique_child(pair_dir, "*_hecate.jpg")
                klive_src = unique_child(pair_dir, "*_klive.jpg")
                showme_src = unique_child(pair_dir, "*_showme.jpg")
                poster_src = legacy_poster_root / user_id / video_id / "poster.jpg"
                if not poster_src.exists():
                    raise FileNotFoundError(f"Missing posterO result: {poster_src}")

                if copy_once(hpcvtg_src, hpcvtg_dir / user_id / f"{video_id}.jpg"):
                    hpcvtg_copied += 1
                if copy_once(initial_src, initial_dir / user_id / video_id / "initial.jpg"):
                    initial_copied += 1
                if copy_once(hecate_src, hecate_dir / f"{video_id}.jpg"):
                    hecate_copied += 1

                flat_poster_dst = poster_flat_dir / user_id / video_id / "poster.jpg"
                nested_poster_dst = poster_dataset_dir / user_id / video_id / "poster.jpg"
                if copy_once(poster_src, flat_poster_dst):
                    poster_copied += 1
                copy_once(poster_src, nested_poster_dst)

                user_klive[video_id] = [resolve_source_frame(platform_root, video_id, klive_src)]
                user_showme[video_id] = [resolve_source_frame(platform_root, video_id, showme_src)]

    (output_root / "klive_top3_immersdata_results.json").write_text(
        json.dumps(nested_sorted_dict(klive_payload), indent=2) + "\n"
    )
    (output_root / "showme_top3_immersdata_results.json").write_text(
        json.dumps(nested_sorted_dict(showme_payload), indent=2) + "\n"
    )

    print(f"pairs={total_pairs}")
    print(f"hpcvtg_pairs={hpcvtg_copied}")
    print(f"initial_pairs={initial_copied}")
    print(f"hecate_unique_videos={hecate_copied}")
    print(f"poster_pairs={poster_copied}")
    print(f"klive_pairs={sum(len(videos) for videos in klive_payload.values())}")
    print(f"showme_pairs={sum(len(videos) for videos in showme_payload.values())}")


if __name__ == "__main__":
    main()
