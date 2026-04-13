"""Data loading: frames, captions, instructions, JSON I/O."""

import hashlib
import json
import random
from pathlib import Path

from PIL import Image

STAGE_META_NAME = "_stage_meta.json"


def cleaned_frame_names(num_frames: int) -> list[str]:
    if num_frames < 1:
        raise ValueError(f"num_frames must be >= 1, got {num_frames}")
    return [f"best_{idx}.jpg" for idx in range(1, num_frames + 1)]


class SampledFrameResolutionError(FileNotFoundError):
    """Raised when a sampled frame reference cannot be resolved uniquely."""

    def __init__(
        self,
        dataset_dir: Path,
        video_id: str,
        raw_frame_path: str,
        exact_path: Path,
        candidates: list[Path],
        user_id: str | None = None,
    ) -> None:
        candidate_list = [str(path) for path in candidates]
        scope = [
            f"dataset_dir={dataset_dir}",
            f"video_id={video_id}",
            f"raw_frame_path={raw_frame_path}",
            f"exact_path={exact_path}",
            f"candidates={candidate_list}",
        ]
        if user_id is not None:
            scope.insert(1, f"user_id={user_id}")
        super().__init__("Unable to resolve sampled frame uniquely: " + ", ".join(scope))
        self.dataset_dir = dataset_dir
        self.user_id = user_id
        self.video_id = video_id
        self.raw_frame_path = raw_frame_path
        self.exact_path = exact_path
        self.candidates = list(candidates)


def is_dataset_dir(path: Path) -> bool:
    """Return True when path matches the expected dataset layout."""
    return (
        path.is_dir()
        and (path / "sampled_vids.json").exists()
        and (path / "video_captions.json").exists()
        and (path / "vids").is_dir()
    )


def discover_datasets(img_root: Path) -> list[Path]:
    """Return dataset directories from a dataset root or a single dataset path."""
    if is_dataset_dir(img_root):
        return [img_root]

    return sorted(
        p for p in img_root.iterdir()
        if is_dataset_dir(p) and not p.name.startswith(".")
    )


def _is_sidecar_path(path: Path) -> bool:
    return path.name.startswith("._")


def _fallback_frame_candidates(video_dir: Path, frame_name: str) -> list[Path]:
    """Return sorted same-video fallback candidates for an old frame filename."""
    prefix, marker, _ = frame_name.partition("_frame_")
    if not marker:
        return []
    suffix = Path(frame_name).suffix
    pattern = f"{prefix}_frame_*{suffix}" if suffix else f"{prefix}_frame_*"
    return sorted(
        path for path in video_dir.glob(pattern)
        if path.is_file() and not _is_sidecar_path(path)
    )


def _resolve_frame_path(
    dataset_dir: Path,
    video_id: str,
    raw_frame_path: str,
    user_id: str | None = None,
) -> Path:
    """Resolve a sampled frame path under dataset_dir/vids/<video_id>/ with fallback."""
    video_dir = dataset_dir / "vids" / video_id
    frame_name = Path(raw_frame_path).name
    exact_path = video_dir / frame_name
    if exact_path.is_file() and not _is_sidecar_path(exact_path):
        return exact_path

    candidates = _fallback_frame_candidates(video_dir, frame_name)
    if len(candidates) == 1:
        return candidates[0]

    raise SampledFrameResolutionError(
        dataset_dir=dataset_dir,
        user_id=user_id,
        video_id=video_id,
        raw_frame_path=raw_frame_path,
        exact_path=exact_path,
        candidates=candidates,
    )


def _resolve_frames(
    dataset_dir: Path,
    raw_vids: dict[str, list[str]],
    user_id: str | None = None,
) -> dict[str, list[Path]]:
    """Resolve raw frame path strings to absolute Paths under dataset_dir/vids/."""
    resolved: dict[str, list[Path]] = {}
    for video_id, frame_paths in raw_vids.items():
        resolved[video_id] = [
            _resolve_frame_path(dataset_dir, video_id, fp, user_id=user_id)
            for fp in frame_paths
        ]
    return resolved


def _load_sampled_manifest(path: Path) -> dict:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"Expected object in {path}")
    return payload


def load_sampled_vids(
    dataset_dir: Path,
    sampled_filename: str = "sampled_vids.json",
) -> dict[str, list[Path]]:
    """Load sampled_vids.json and resolve frame paths under dataset_dir/vids/<video_id>/.

    Resolution is strict:
    - First try the exact filename under dataset_dir/vids/<video_id>/.
    - If missing, try a unique same-video fallback based on the shot prefix
      before ``_frame_`` (for example ``shot_0008_frame_*``).
    - Ignore macOS ``._*`` sidecar files.
    - Raise SampledFrameResolutionError when the fallback is missing or ambiguous.
    """
    path = dataset_dir / sampled_filename
    if not path.exists():
        return {}
    raw = _load_sampled_manifest(path)
    first_val = next(iter(raw.values()), None)
    if isinstance(first_val, dict):
        # User-grouped format: flatten all users into a single dict.
        # If the same video appears under multiple users the last entry wins,
        # which is fine for callers that only need a flat view.
        merged: dict[str, list[Path]] = {}
        for user_id, user_vids in raw.items():
            merged.update(_resolve_frames(dataset_dir, user_vids, user_id=user_id))
        return merged
    return _resolve_frames(dataset_dir, raw)


def load_sampled_vids_by_user(
    dataset_dir: Path,
    sampled_filename: str = "sampled_vids.json",
) -> dict[str | None, dict[str, list[Path]]]:
    """Load sampled_vids.json and return a user-keyed mapping.

    Two formats are handled transparently:
    - Flat (Tiktok/Youtube): ``{video_id: [frames]}``
      → returns ``{None: {video_id: [resolved_paths]}}``
    - User-grouped (UserStudy): ``{user_id: {video_id: [frames]}}``
      → returns ``{user_id: {video_id: [resolved_paths]}}``
    """
    path = dataset_dir / sampled_filename
    if not path.exists():
        return {None: {}}
    raw = _load_sampled_manifest(path)
    first_val = next(iter(raw.values()), None)
    if isinstance(first_val, dict):
        return {uid: _resolve_frames(dataset_dir, vids, user_id=uid) for uid, vids in raw.items()}
    return {None: _resolve_frames(dataset_dir, raw)}


def _iter_video_frame_paths(video_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in video_dir.iterdir()
        if path.is_file() and path.suffix.lower() == ".jpg" and not _is_sidecar_path(path)
    )


def generate_random_sampled_vids_payload(
    source_payload: dict[str, dict[str, list[str]]],
    vids_root: Path,
    frames_per_video: int = 3,
    seed: int = 42,
) -> dict[str, dict[str, list[str]]]:
    """Generate a user-grouped random frame manifest from vids/<video_id>/."""
    if frames_per_video < 1:
        raise ValueError(f"frames_per_video must be >= 1, got {frames_per_video}")

    first_val = next(iter(source_payload.values()), None)
    if not isinstance(first_val, dict):
        raise ValueError("source_payload must be user-grouped: {user_id: {video_id: [frames]}}")

    selected_by_video: dict[str, list[str]] = {}
    for user_vids in source_payload.values():
        for video_id in user_vids:
            if video_id in selected_by_video:
                continue

            video_dir = vids_root / video_id
            if not video_dir.is_dir():
                raise FileNotFoundError(f"Video directory not found: {video_dir}")

            frame_paths = _iter_video_frame_paths(video_dir)
            if len(frame_paths) < frames_per_video:
                raise ValueError(
                    f"Video {video_id} has only {len(frame_paths)} frame(s); "
                    f"need {frames_per_video}"
                )

            seed_bytes = f"{seed}:{video_id}".encode("utf-8")
            video_seed = int(hashlib.sha256(seed_bytes).hexdigest(), 16)
            rng = random.Random(video_seed)
            chosen = rng.sample(frame_paths, frames_per_video)
            selected_by_video[video_id] = [
                f"shot_frames/{video_id}/{path.name}"
                for path in chosen
            ]

    return {
        user_id: {
            video_id: list(selected_by_video[video_id])
            for video_id in user_vids
        }
        for user_id, user_vids in source_payload.items()
    }


def load_captions(dataset_dir: Path) -> dict[str, tuple[str | None, str | None]]:
    """Load video_captions.json, normalize into {vid: (chinese, english)} tuples.

    Handles two formats:
    - Youtube: {video_id: "caption string"} -> (None, caption)
    - Tiktok:  {video_id: ["chinese", "english"]} -> (chinese, english)
    """
    path = dataset_dir / "video_captions.json"
    if not path.exists():
        return {}
    raw = json.loads(path.read_text())
    captions: dict[str, tuple[str | None, str | None]] = {}
    for video_id, value in raw.items():
        if isinstance(value, list):
            chinese = value[0].strip() if len(value) > 0 and value[0] else None
            english = value[1].strip() if len(value) > 1 and value[1] else None
            captions[video_id] = (chinese, english)
        elif isinstance(value, str):
            captions[video_id] = (None, value.strip() or None)
        else:
            captions[video_id] = (None, None)
    return captions


def get_topic(caption: tuple[str | None, str | None] | None) -> tuple[str | None, str | None]:
    """Return (chinese, english) topic strings from a caption tuple."""
    if not caption:
        return None, None
    return caption


def load_cleaned_frames(exp_root: Path, num_frames: int = 3) -> dict[str, list[Path]]:
    """Load text-removed best frames from exp_root/<vid>/text_removed/."""
    video_frames: dict[str, list[Path]] = {}
    frame_names = cleaned_frame_names(num_frames)
    for vid_dir in sorted(exp_root.iterdir()):
        if not vid_dir.is_dir():
            continue
        tr_dir = vid_dir / "text_removed"
        frames = [tr_dir / name for name in frame_names]
        if all(f.exists() for f in frames):
            video_frames[vid_dir.name] = [f.resolve() for f in frames]
    return video_frames


def load_instruction(instruction_dir: Path, video_id: str) -> dict:
    path = instruction_dir / f"{video_id}.json"
    return json.loads(path.read_text())


def detect_platform(frame_path) -> str:
    """Return 'YouTube' or 'TikTok' based on aspect ratio."""
    with Image.open(frame_path) as img:
        width, height = img.size
    return "TikTok" if height > width else "YouTube"


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def load_json_dict(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def save_stage_meta(stage_dir: Path, key_frame_count: int) -> None:
    save_json(stage_dir / STAGE_META_NAME, {"key_frame_count": key_frame_count})


def stage_meta_matches(stage_dir: Path, key_frame_count: int) -> bool:
    payload = load_json_dict(stage_dir / STAGE_META_NAME)
    if payload:
        return payload.get("key_frame_count") == key_frame_count
    # Legacy stage outputs did not write _stage_meta.json.
    if key_frame_count != 3 or not stage_dir.is_dir():
        return False
    try:
        next(stage_dir.iterdir())
    except StopIteration:
        return False
    return True
