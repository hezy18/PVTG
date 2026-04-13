#!/usr/bin/env python3
"""Materialize Youtube hisclick metadata into Tiktok-style user image folders."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

JSON_HISTORY_FILENAME = "history_user_youtube_dict.json"
JSON_URL_FILENAME = "history_thumbnail_url.json"
THUMBNAIL_VARIANTS = (
    "maxresdefault",
    "sddefault",
    "hq720",
    "hqdefault",
    "mqdefault",
    "default",
)
USER_AGENT = "ThumbnailGeneration/1.0"

Downloader = Callable[[str, float], bytes]


@dataclass(frozen=True)
class VideoPlan:
    video_id: str
    preferred_url: str | None
    all_destinations: tuple[Path, ...]
    pending_destinations: tuple[Path, ...]
    existing_source: Path | None


@dataclass(frozen=True)
class VideoResult:
    video_id: str
    source_kind: str
    copied_pairs: int
    skipped_pairs: int
    failed_destinations: tuple[Path, ...]
    downloaded_url: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class ConversionResult:
    total_pairs: int
    copied_pairs: int
    skipped_pairs: int
    downloaded_videos: int
    reused_existing_videos: int
    skipped_videos: int
    failed_videos: dict[str, str]
    failed_destinations: tuple[Path, ...]

    @property
    def ok(self) -> bool:
        return not self.failed_destinations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert Youtube hisclick metadata into Tiktok-style user folders.",
    )
    parser.add_argument(
        "--hisclick-root",
        type=Path,
        default=Path("imgs/original_dataset_hisclick/Youtube"),
        help="Root containing history_user_youtube_dict.json and history_thumbnail_url.json",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=16,
        help="Number of concurrent thumbnail download workers.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=20.0,
        help="Per-request timeout in seconds.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Redownload and overwrite already materialized thumbnails.",
    )
    return parser.parse_args()


def natural_key(value: str) -> tuple[int, int | str]:
    return (0, int(value)) if value.isdigit() else (1, value)


def target_thumbnail_path(hisclick_root: Path, user_id: str, video_id: str) -> Path:
    return hisclick_root / user_id / f"{video_id}_shot0000.jpg"


def is_materialized_thumbnail(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def load_history_inputs(hisclick_root: Path) -> tuple[dict[str, list[str]], dict[str, str]]:
    history_path = hisclick_root / JSON_HISTORY_FILENAME
    url_path = hisclick_root / JSON_URL_FILENAME

    history_raw = json.loads(history_path.read_text())
    urls_raw = json.loads(url_path.read_text())

    if not isinstance(history_raw, dict):
        raise ValueError(f"Expected dict in {history_path}, got {type(history_raw).__name__}")
    if not isinstance(urls_raw, dict):
        raise ValueError(f"Expected dict in {url_path}, got {type(urls_raw).__name__}")

    history: dict[str, list[str]] = {}
    for user_id, video_ids in history_raw.items():
        if not isinstance(user_id, str):
            raise ValueError(f"Expected string user_id, got {type(user_id).__name__}")
        if not isinstance(video_ids, list) or not all(isinstance(video_id, str) for video_id in video_ids):
            raise ValueError(f"Expected list[str] for user {user_id} in {history_path}")
        history[user_id] = video_ids

    urls: dict[str, str] = {}
    for video_id, url in urls_raw.items():
        if isinstance(video_id, str) and isinstance(url, str):
            urls[video_id] = url
    return history, urls


def ensure_user_dirs(hisclick_root: Path, user_ids: list[str]) -> None:
    for user_id in user_ids:
        (hisclick_root / user_id).mkdir(parents=True, exist_ok=True)


def build_thumbnail_candidates(video_id: str, preferred_url: str | None = None) -> list[str]:
    candidates: list[str] = []
    seen: set[str] = set()

    def add(url: str | None) -> None:
        if not url:
            return
        if url in seen:
            return
        seen.add(url)
        candidates.append(url)

    add(preferred_url)
    for variant in THUMBNAIL_VARIANTS:
        add(f"https://i.ytimg.com/vi/{video_id}/{variant}.jpg")
    return candidates


def download_thumbnail_bytes(url: str, timeout: float) -> bytes:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=timeout) as response:
        data = response.read()
    if not data:
        raise ValueError(f"Empty response body for {url}")
    return data


def build_video_plans(
    hisclick_root: Path,
    history_by_user: dict[str, list[str]],
    url_by_video: dict[str, str],
    force: bool,
) -> tuple[list[VideoPlan], int]:
    destinations_by_video: dict[str, list[Path]] = {}
    total_pairs = 0

    for user_id in sorted(history_by_user, key=natural_key):
        for video_id in history_by_user[user_id]:
            total_pairs += 1
            destinations_by_video.setdefault(video_id, []).append(
                target_thumbnail_path(hisclick_root, user_id, video_id)
            )

    plans: list[VideoPlan] = []
    for video_id in sorted(destinations_by_video):
        all_destinations = tuple(destinations_by_video[video_id])
        if force:
            pending_destinations = all_destinations
            existing_source = None
        else:
            pending_destinations = tuple(
                dest for dest in all_destinations if not is_materialized_thumbnail(dest)
            )
            existing_source = next(
                (dest for dest in all_destinations if is_materialized_thumbnail(dest)),
                None,
            )
        plans.append(
            VideoPlan(
                video_id=video_id,
                preferred_url=url_by_video.get(video_id),
                all_destinations=all_destinations,
                pending_destinations=pending_destinations,
                existing_source=existing_source,
            )
        )
    return plans, total_pairs


def copy_thumbnail_to_destinations(source_path: Path, destinations: tuple[Path, ...]) -> tuple[int, int]:
    copied_pairs = 0
    skipped_pairs = 0
    for dest_path in destinations:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        if dest_path.resolve() == source_path.resolve():
            skipped_pairs += 1
            continue
        shutil.copy2(source_path, dest_path)
        copied_pairs += 1
    return copied_pairs, skipped_pairs


def fetch_video_thumbnail(
    video_id: str,
    preferred_url: str | None,
    temp_dir: Path,
    timeout: float,
    downloader: Downloader,
) -> tuple[Path | None, str | None, str | None]:
    errors: list[str] = []
    temp_path = temp_dir / f"{video_id}.jpg"
    for url in build_thumbnail_candidates(video_id, preferred_url):
        try:
            payload = downloader(url, timeout)
        except (HTTPError, URLError, TimeoutError, ValueError) as exc:
            errors.append(f"{url} -> {exc}")
            continue
        except Exception as exc:  # pragma: no cover - defensive branch
            errors.append(f"{url} -> {type(exc).__name__}: {exc}")
            continue
        temp_path.write_bytes(payload)
        return temp_path, url, None
    return None, None, "; ".join(errors)


def materialize_video(
    plan: VideoPlan,
    temp_dir: Path,
    timeout: float,
    downloader: Downloader,
) -> VideoResult:
    if not plan.pending_destinations:
        return VideoResult(
            video_id=plan.video_id,
            source_kind="skipped",
            copied_pairs=0,
            skipped_pairs=len(plan.all_destinations),
            failed_destinations=(),
        )

    source_path = plan.existing_source
    source_kind = "existing"
    downloaded_url = None

    if source_path is None:
        source_path, downloaded_url, error = fetch_video_thumbnail(
            plan.video_id,
            plan.preferred_url,
            temp_dir,
            timeout,
            downloader,
        )
        if source_path is None:
            return VideoResult(
                video_id=plan.video_id,
                source_kind="failed",
                copied_pairs=0,
                skipped_pairs=0,
                failed_destinations=plan.pending_destinations,
                error=error or "download failed",
            )
        source_kind = "downloaded"

    copied_pairs, skipped_pairs = copy_thumbnail_to_destinations(
        source_path,
        plan.pending_destinations,
    )
    return VideoResult(
        video_id=plan.video_id,
        source_kind=source_kind,
        copied_pairs=copied_pairs,
        skipped_pairs=skipped_pairs,
        failed_destinations=(),
        downloaded_url=downloaded_url,
    )


def run_conversion(
    hisclick_root: Path,
    workers: int = 16,
    timeout: float = 20.0,
    force: bool = False,
    downloader: Downloader = download_thumbnail_bytes,
) -> ConversionResult:
    history_by_user, url_by_video = load_history_inputs(hisclick_root)
    ensure_user_dirs(hisclick_root, sorted(history_by_user, key=natural_key))
    plans, total_pairs = build_video_plans(hisclick_root, history_by_user, url_by_video, force)

    skipped_pairs = 0
    skipped_videos = 0
    copied_pairs = 0
    downloaded_videos = 0
    reused_existing_videos = 0
    failed_videos: dict[str, str] = {}
    failed_destinations: list[Path] = []

    executable_plans = [plan for plan in plans if plan.pending_destinations]
    skipped_videos = len(plans) - len(executable_plans)
    if not force:
        skipped_pairs = sum(
            len(plan.all_destinations) - len(plan.pending_destinations)
            for plan in plans
        )

    with tempfile.TemporaryDirectory(prefix="youtube_hisclick_") as tmpdir:
        temp_dir = Path(tmpdir)
        max_workers = max(1, workers)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(
                    materialize_video,
                    plan,
                    temp_dir,
                    timeout,
                    downloader,
                )
                for plan in executable_plans
            ]
            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                copied_pairs += result.copied_pairs
                skipped_pairs += result.skipped_pairs
                if result.source_kind == "downloaded":
                    downloaded_videos += 1
                elif result.source_kind == "existing":
                    reused_existing_videos += 1
                elif result.source_kind == "failed":
                    failed_videos[result.video_id] = result.error or "download failed"
                    failed_destinations.extend(result.failed_destinations)

    all_destinations = [
        target_thumbnail_path(hisclick_root, user_id, video_id)
        for user_id in history_by_user
        for video_id in history_by_user[user_id]
    ]
    for dest_path in all_destinations:
        if not is_materialized_thumbnail(dest_path):
            failed_destinations.append(dest_path)

    unique_failed_destinations = tuple(dict.fromkeys(failed_destinations))
    return ConversionResult(
        total_pairs=total_pairs,
        copied_pairs=copied_pairs,
        skipped_pairs=skipped_pairs,
        downloaded_videos=downloaded_videos,
        reused_existing_videos=reused_existing_videos,
        skipped_videos=skipped_videos,
        failed_videos=failed_videos,
        failed_destinations=unique_failed_destinations,
    )


def print_summary(result: ConversionResult, hisclick_root: Path) -> None:
    print(f"Converted Youtube hisclick root: {hisclick_root}")
    print(f"  total user/video pairs: {result.total_pairs}")
    print(f"  copied pairs: {result.copied_pairs}")
    print(f"  skipped existing pairs: {result.skipped_pairs}")
    print(f"  downloaded unique videos: {result.downloaded_videos}")
    print(f"  reused existing unique videos: {result.reused_existing_videos}")
    print(f"  already complete unique videos: {result.skipped_videos}")

    if result.failed_videos:
        print("  failed videos:", file=sys.stderr)
        for video_id in sorted(result.failed_videos):
            print(f"    {video_id}: {result.failed_videos[video_id]}", file=sys.stderr)

    if result.failed_destinations:
        print("  failed user/video pairs:", file=sys.stderr)
        for dest_path in result.failed_destinations:
            print(f"    {dest_path.relative_to(hisclick_root)}", file=sys.stderr)
    else:
        print("  all requested user/video pairs are materialized")


def main() -> int:
    args = parse_args()
    result = run_conversion(
        hisclick_root=args.hisclick_root,
        workers=args.workers,
        timeout=args.timeout,
        force=args.force,
    )
    print_summary(result, args.hisclick_root)
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
