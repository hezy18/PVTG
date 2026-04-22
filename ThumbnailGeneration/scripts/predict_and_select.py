#!/usr/bin/env python3
"""Three-stage CLI for edit-intensity calibration and user-level thumbnail selection.

Usage
-----
Offline setup (run once per experiment output tree):

    uv run python scripts/predict_and_select.py --stage offline --exp-name VideoThumbnailGen_2303

Online prediction + selection (run per dataset):

    uv run python scripts/predict_and_select.py --stage online imgs/UserStudy --exp-name VideoThumbnailGen_2303
    uv run python scripts/predict_and_select.py --stage online imgs/original_dataset --exp-name VideoThumbnailGen_original

Intensity ablation manifest export (run after online prediction):

    uv run python scripts/predict_and_select.py \
        --stage intensity_ablation imgs/original_dataset \
        --exp-name VideoThumbnailGen_original \
        --platform Tiktok \
        --ablation-manifest-dir eval/manifests/orignal_dataset/Tiktok/ablation/intensity_selection

Fixed defaults
--------------
- model: clip
- device: cuda
- references: imgs/thumbnail_ref
- calibration artifacts: artifacts/intensity_predictor
- prediction/select outputs: output/UserIntensityPrediction
- history root: {dataset_root}_hisclick
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modules.intensity_predictor import (
    INTENSITY_ORDER,
    MODEL_REGISTRY,
    ClipEmbedder,
    build_axis_text_cache,
    build_history_manifest_from_root,
    build_platform_predictions,
    calibrate_intensity_prototypes,
    compute_reference_style_stats,
    load_history_manifest,
    load_prototypes,
    load_reference_samples,
    load_target_video_ids_by_user,
    predict_intensity,
    prototypes_to_serializable,
)

PLATFORMS = ("Youtube", "Tiktok")
MODEL_NAME = "clip"
MODEL_ID = MODEL_REGISTRY[MODEL_NAME]
DEVICE = "cuda"
REFERENCE_ROOT = Path("imgs/thumbnail_ref")
ARTIFACTS_DIR = Path("artifacts/intensity_predictor")
PREDICTION_OUTPUT_ROOT = Path("output/UserIntensityPrediction")
USERSTUDY_BASELINE_ROOT = Path("imgs/UserStudy_baseline")
USERSTUDY_BASELINE_SPLITS = {
    "Youtube": "b-EN",
    "Tiktok": "b-ZH",
}
MAX_PER_INTENSITY = 50
SEED = 42
CALIBRATE_IMAGE_BATCH_SIZE = 64
PREDICT_IMAGE_BATCH_SIZE = 32
LAMBDA_DECAY = 1.0
PROFILE_ALIGNMENT = "mean_shift"
INTENSITY_ABLATION_LEVELS = tuple(INTENSITY_ORDER[:index] for index in range(1, len(INTENSITY_ORDER) + 1))


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reset_dir(dest_dir: Path) -> None:
    if dest_dir.is_dir():
        for child in dest_dir.iterdir():
            if child.is_file() or child.is_symlink():
                child.unlink()
            else:
                shutil.rmtree(child)
    else:
        dest_dir.mkdir(parents=True, exist_ok=True)


def _axis_cache_path(platform: str) -> Path:
    return ARTIFACTS_DIR / platform / "axis_text_embeddings.pt"


def _prototypes_path(platform: str) -> Path:
    return ARTIFACTS_DIR / platform / "prototypes.json"


def _dataset_output_dir(dataset_name: str, output_root: Path = PREDICTION_OUTPUT_ROOT) -> Path:
    return output_root / dataset_name


def _platform_output_dir(
    dataset_name: str,
    platform: str,
    output_root: Path = PREDICTION_OUTPUT_ROOT,
) -> Path:
    return _dataset_output_dir(dataset_name, output_root=output_root) / platform


def _prediction_output_path(
    dataset_name: str,
    platform: str,
    output_root: Path = PREDICTION_OUTPUT_ROOT,
) -> Path:
    return _platform_output_dir(dataset_name, platform, output_root=output_root) / "predictions.json"


def _selected_output_dir(
    dataset_name: str,
    platform: str,
    output_root: Path = PREDICTION_OUTPUT_ROOT,
) -> Path:
    return _platform_output_dir(dataset_name, platform, output_root=output_root) / "selected"


def _selected_edited_output_dir(
    dataset_name: str,
    platform: str,
    output_root: Path = PREDICTION_OUTPUT_ROOT,
) -> Path:
    return _platform_output_dir(dataset_name, platform, output_root=output_root) / "selected_edited"


def _manifest_output_path(
    dataset_name: str,
    platform: str,
    output_root: Path = PREDICTION_OUTPUT_ROOT,
) -> Path:
    return _platform_output_dir(dataset_name, platform, output_root=output_root) / "manifest.json"


def _manifest_edited_output_path(
    dataset_name: str,
    platform: str,
    output_root: Path = PREDICTION_OUTPUT_ROOT,
) -> Path:
    return _platform_output_dir(dataset_name, platform, output_root=output_root) / "manifest_edited.json"


def _generated_history_manifest_path(
    dataset_name: str,
    output_root: Path = PREDICTION_OUTPUT_ROOT,
) -> Path:
    return _dataset_output_dir(dataset_name, output_root=output_root) / "history_manifest.json"


def _method_name(dataset_name: str, platform: str) -> str:
    dataset_key = dataset_name.lower().replace("-", "_").replace(" ", "_")
    return f"user_intensity_{dataset_key}_{platform.lower()}"


def _intensity_ablation_method_name(exp_name: str, level_count: int) -> str:
    return f"{exp_name}_intensity_selection_k{level_count}"


def _discover_dataset_platforms(dataset_root: Path) -> list[str]:
    platforms: list[str] = []
    for platform in PLATFORMS:
        platform_dir = dataset_root / platform
        if platform_dir.is_dir() and (platform_dir / "sampled_vids.json").exists():
            platforms.append(platform)
    return platforms


def _discover_offline_platforms(exp_output_root: Path) -> list[str]:
    return [platform for platform in PLATFORMS if (exp_output_root / platform).is_dir()]


def _collect_complete_calibration_sets(platform_output_root: Path) -> dict[str, dict[str, Path]]:
    """Find video dirs that have all four best_*.jpg files under image_edit/."""
    discovered: dict[str, dict[str, Path]] = {}
    for low_path in sorted(platform_output_root.rglob("image_edit/best_low.jpg")):
        parent_dir = low_path.parent
        if parent_dir.name != "image_edit":
            continue
        video_id = parent_dir.parent.name
        intensity_paths = {intensity: parent_dir / f"best_{intensity}.jpg" for intensity in INTENSITY_ORDER}
        if all(path.exists() for path in intensity_paths.values()):
            discovered.setdefault(video_id, intensity_paths)
    return discovered


def _select_unique_reference_paths(
    candidates: list[Path],
    max_per_intensity: int,
    seed: int,
) -> list[tuple[Path, str]]:
    unique_by_hash: dict[str, Path] = {}
    for path in sorted(candidates):
        unique_by_hash.setdefault(_sha256(path), path)
    unique_items = sorted(unique_by_hash.items(), key=lambda item: str(item[1]))
    if len(unique_items) <= max_per_intensity:
        return [(path, file_hash) for file_hash, path in unique_items]
    rng = random.Random(seed)
    selected = rng.sample(unique_items, k=max_per_intensity)
    return [(path, file_hash) for file_hash, path in sorted(selected, key=lambda item: str(item[1]))]


def _collect_references_for_platform(platform: str, exp_output_root: Path) -> None:
    calibration_sets = _collect_complete_calibration_sets(exp_output_root / platform)
    if not calibration_sets:
        raise FileNotFoundError(
            f"No complete best_* thumbnails found for platform '{platform}' under {exp_output_root / platform}"
        )

    manifest_payload: dict[str, Any] = {
        "platform": platform,
        "max_per_intensity": MAX_PER_INTENSITY,
        "intensities": {},
    }

    for intensity in INTENSITY_ORDER:
        candidates = [paths[intensity] for _, paths in sorted(calibration_sets.items())]
        selected = _select_unique_reference_paths(candidates, MAX_PER_INTENSITY, SEED)
        dest_dir = REFERENCE_ROOT / platform / intensity
        _reset_dir(dest_dir)

        entries = []
        for index, (src_path, file_hash) in enumerate(selected, start=1):
            dest_name = f"{index:03d}__{src_path.parent.parent.name}{src_path.suffix.lower()}"
            dest_path = dest_dir / dest_name
            shutil.copy2(src_path, dest_path)
            entries.append(
                {
                    "filename": dest_name,
                    "source": str(src_path),
                    "sha256": file_hash,
                }
            )

        manifest_payload["intensities"][intensity] = entries
        print(f"[offline][collect_refs][{platform}][{intensity}] selected={len(entries)} saved={dest_dir}")

    _save_json(REFERENCE_ROOT / platform / "reference_manifest.json", manifest_payload)


def _calibrate_platform(platform: str, embedder: ClipEmbedder) -> None:
    axis_cache = build_axis_text_cache(
        platform,
        device=DEVICE,
        model_id=MODEL_ID,
        cache_path=_axis_cache_path(platform),
        embedder=embedder,
    )
    samples_by_intensity = load_reference_samples(
        reference_root=REFERENCE_ROOT,
        platform=platform,
        max_per_intensity=MAX_PER_INTENSITY,
    )
    prototypes = calibrate_intensity_prototypes(
        samples_by_intensity=samples_by_intensity,
        axis_cache=axis_cache,
        embedder=embedder,
        device=DEVICE,
        model_id=MODEL_ID,
        image_batch_size=CALIBRATE_IMAGE_BATCH_SIZE,
    )
    payload = {
        "platform": platform,
        "model_id": MODEL_ID,
        "axes": list(axis_cache["axis_names"]),
        "intensities": prototypes_to_serializable(prototypes),
        "reference_root": str((REFERENCE_ROOT / platform).resolve()),
        "num_samples_per_intensity": {i: len(samples_by_intensity[i]) for i in INTENSITY_ORDER},
    }
    output_path = _prototypes_path(platform)
    _save_json(output_path, payload)
    print(f"[offline][calibrate][{platform}] saved={output_path}")


def run_offline(exp_name: str) -> None:
    exp_output_root = Path("output") / exp_name
    if not exp_output_root.is_dir():
        raise FileNotFoundError(f"Experiment output root not found: {exp_output_root}")

    platforms = _discover_offline_platforms(exp_output_root)
    if not platforms:
        raise FileNotFoundError(
            f"No supported platform directories found under {exp_output_root}; expected one of {PLATFORMS}"
        )

    for platform in platforms:
        _collect_references_for_platform(platform, exp_output_root)

    embedder = ClipEmbedder.from_pretrained(device=DEVICE, model_id=MODEL_ID)
    for platform in platforms:
        _calibrate_platform(platform, embedder)


def _load_or_build_history_manifest(
    dataset_root: Path,
    platforms: list[str],
    output_root: Path = PREDICTION_OUTPUT_ROOT,
) -> tuple[Path, dict[str, dict[str, list[str]]]]:
    dataset_name = dataset_root.name
    history_root = Path(str(dataset_root) + "_hisclick")
    source_manifest = history_root / "history_manifest.json"
    generated_manifest = _generated_history_manifest_path(dataset_name, output_root=output_root)

    if source_manifest.exists():
        return history_root, load_history_manifest(source_manifest)
    if generated_manifest.exists():
        return history_root, load_history_manifest(generated_manifest)

    history_manifest = build_history_manifest_from_root(history_root, platforms)
    _save_json(generated_manifest, history_manifest)
    print(f"[online] generated history manifest={generated_manifest}")
    return history_root, history_manifest


def _resolve_edited_source(exp_output_root: Path, platform: str, user_id: str, video_id: str, intensity: str) -> Path | None:
    """Resolve specifically to image_edit/best_{intensity}.jpg (pre-text overlay)."""
    path = exp_output_root / platform / user_id / video_id / "image_edit" / f"best_{intensity}.jpg"
    return path if path.exists() else None


def _resolve_userstudy_baseline_source(
    platform: str,
    user_id: str,
    video_id: str,
    intensity: str,
) -> Path | None:
    """Fallback to legacy UserStudy exports when experiment outputs are incomplete."""
    split = USERSTUDY_BASELINE_SPLITS.get(platform)
    if split is None:
        return None
    candidate = USERSTUDY_BASELINE_ROOT / split / user_id / video_id / f"best_{intensity}.jpg"
    return candidate if candidate.exists() else None


def _resolve_selected_source(exp_output_root: Path, platform: str, user_id: str, video_id: str, intensity: str) -> Path | None:
    video_root = exp_output_root / platform / user_id / video_id
    candidates = [
        video_root / f"best_{intensity}.jpg",
        video_root / "text_added" / f"best_{intensity}.jpg",
        video_root / "image_edit" / f"best_{intensity}.jpg",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return _resolve_userstudy_baseline_source(platform, user_id, video_id, intensity)


def _resolve_manifest_predictions(
    users: dict[str, Any],
    platform: str,
    exp_output_root: Path,
    *,
    log_prefix: str,
) -> tuple[dict[str, Path], int]:
    resolved: dict[str, Path] = {}
    skipped = 0

    for user_id, user_data in sorted(users.items()):
        predicted_intensity = user_data.get("predicted_intensity")
        per_video_raw = user_data.get("per_video", {})
        if not isinstance(per_video_raw, dict):
            raise ValueError(f"{log_prefix} user {user_id} has non-object per_video payload")
        if not predicted_intensity:
            print(f"{log_prefix} skip user {user_id}: no predicted_intensity")
            skipped += 1
            continue

        for video_id in sorted(per_video_raw):
            src = _resolve_selected_source(exp_output_root, platform, user_id, video_id, str(predicted_intensity))
            if src is None:
                print(
                    f"{log_prefix} missing best_{predicted_intensity}.jpg for "
                    f"{exp_output_root / platform / user_id / video_id}"
                )
                skipped += 1
                continue
            resolved[f"{user_id}/{video_id}"] = src.resolve()

    return resolved, skipped


def _copy_resolved_predictions(
    resolved_predictions: dict[str, Path],
    selected_dir: Path,
) -> dict[str, str]:
    copied_predictions: dict[str, str] = {}
    for key, src in sorted(resolved_predictions.items()):
        user_id, video_id = key.split("/", 1)
        dest = selected_dir / user_id / f"{video_id}.jpg"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        copied_predictions[key] = str(dest.resolve())
    return copied_predictions


def _load_prediction_payload(
    dataset_name: str,
    platform: str,
    output_root: Path = PREDICTION_OUTPUT_ROOT,
) -> dict[str, Any]:
    prediction_path = _prediction_output_path(dataset_name, platform, output_root=output_root)
    if not prediction_path.exists():
        raise FileNotFoundError(
            f"Prediction payload not found: {prediction_path}. Run --stage online first."
        )
    payload = json.loads(prediction_path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"Prediction payload at {prediction_path} must be a JSON object")
    return payload


def _build_ablation_users(
    users: dict[str, Any],
    prototypes: dict[str, Any],
    allowed_intensities: tuple[str, ...],
) -> dict[str, Any]:
    ablation_users: dict[str, Any] = {}
    for user_id, user_data in sorted(users.items()):
        if "user_profile" not in user_data:
            raise ValueError(f"Missing user_profile for user {user_id}")
        per_video_raw = user_data.get("per_video", {})
        if not isinstance(per_video_raw, dict) or not per_video_raw:
            raise ValueError(f"Missing per_video predictions for user {user_id}")

        predicted_intensity = predict_intensity(
            user_data["user_profile"],
            prototypes,
            allowed_intensities=allowed_intensities,
        )
        ablation_user = dict(user_data)
        ablation_user["predicted_intensity"] = predicted_intensity
        ablation_user["per_video"] = {video_id: predicted_intensity for video_id in sorted(per_video_raw)}
        ablation_users[user_id] = ablation_user
    return ablation_users


def _select_for_platform(
    payload: dict[str, Any],
    dataset_name: str,
    platform: str,
    exp_output_root: Path,
    output_root: Path = PREDICTION_OUTPUT_ROOT,
) -> None:
    users: dict[str, Any] = payload.get("users", {})
    selected_dir = _selected_output_dir(dataset_name, platform, output_root=output_root)
    manifest_path = _manifest_output_path(dataset_name, platform, output_root=output_root)
    _reset_dir(selected_dir)

    resolved_predictions, skipped = _resolve_manifest_predictions(
        users,
        platform,
        exp_output_root,
        log_prefix=f"[online][select][{platform}]",
    )
    predictions = _copy_resolved_predictions(resolved_predictions, selected_dir)
    manifest = {"method": _method_name(dataset_name, platform), "predictions": predictions}
    _save_json(manifest_path, manifest)
    print(
        f"[online][select][{platform}] copied={len(predictions)} skipped={skipped} manifest={manifest_path}"
    )

    # Second pass: create selected_edited/ from image_edit/ only (pre-text overlay)
    edited_dir = _selected_edited_output_dir(dataset_name, platform, output_root=output_root)
    edited_manifest_path = _manifest_edited_output_path(dataset_name, platform, output_root=output_root)
    _reset_dir(edited_dir)

    edited_predictions: dict[str, str] = {}
    edited_copied = edited_skipped = 0

    for user_id, user_data in sorted(users.items()):
        intensity = user_data.get("predicted_intensity")
        if not intensity:
            edited_skipped += 1
            continue

        per_video: dict[str, str] = user_data.get("per_video", {})
        for video_id in sorted(per_video):
            src = _resolve_edited_source(exp_output_root, platform, user_id, video_id, intensity)
            if src is None:
                edited_skipped += 1
                continue

            dest = edited_dir / user_id / f"{video_id}.jpg"
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src.resolve(), dest)
            edited_predictions[f"{user_id}/{video_id}"] = str(dest.resolve())
            edited_copied += 1

    edited_manifest = {"method": _method_name(dataset_name, platform), "predictions": edited_predictions}
    _save_json(edited_manifest_path, edited_manifest)
    print(
        f"[online][select_edited][{platform}] copied={edited_copied} skipped={edited_skipped} manifest={edited_manifest_path}"
    )


def run_online(dataset_root: Path, exp_name: str) -> None:
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")

    dataset_name = dataset_root.name
    platforms = _discover_dataset_platforms(dataset_root)
    if not platforms:
        raise FileNotFoundError(
            f"No supported platform directories found under {dataset_root}; expected one of {PLATFORMS}"
        )

    exp_output_root = Path("output") / exp_name
    if not exp_output_root.is_dir():
        raise FileNotFoundError(f"Experiment output root not found: {exp_output_root}")

    history_root, history_manifest = _load_or_build_history_manifest(dataset_root, platforms)
    embedder = ClipEmbedder.from_pretrained(device=DEVICE, model_id=MODEL_ID)

    for platform in platforms:
        platform_output_root = exp_output_root / platform
        if not platform_output_root.is_dir():
            raise FileNotFoundError(f"Platform output root not found: {platform_output_root}")

        axis_cache = build_axis_text_cache(
            platform,
            device=DEVICE,
            model_id=MODEL_ID,
            cache_path=_axis_cache_path(platform),
            embedder=embedder,
        )
        prototypes = load_prototypes(_prototypes_path(platform))
        reference_stats = compute_reference_style_stats(
            reference_root=REFERENCE_ROOT,
            platform=platform,
            axis_cache=axis_cache,
            embedder=embedder,
            device=DEVICE,
            model_id=MODEL_ID,
            image_batch_size=PREDICT_IMAGE_BATCH_SIZE,
            max_per_intensity=MAX_PER_INTENSITY,
        )
        target_video_ids_by_user = load_target_video_ids_by_user(dataset_root / platform)
        payload = build_platform_predictions(
            platform=platform,
            history_root=history_root,
            history_manifest=history_manifest,
            target_video_ids_by_user=target_video_ids_by_user,
            prototypes=prototypes,
            axis_cache=axis_cache,
            reference_stats=reference_stats,
            lambda_decay=LAMBDA_DECAY,
            profile_alignment=PROFILE_ALIGNMENT,
            embedder=embedder,
            device=DEVICE,
            model_id=MODEL_ID,
            image_batch_size=PREDICT_IMAGE_BATCH_SIZE,
        )

        prediction_path = _prediction_output_path(dataset_name, platform)
        _save_json(prediction_path, payload)
        print(
            f"[online][predict][{platform}] users={len(payload['users'])} "
            f"skipped={len(payload.get('skipped_users', {}))} saved={prediction_path}"
        )

        _select_for_platform(
            payload=payload,
            dataset_name=dataset_name,
            platform=platform,
            exp_output_root=exp_output_root,
        )


def run_intensity_ablation(
    dataset_root: Path,
    exp_name: str,
    platform: str,
    ablation_manifest_dir: Path,
) -> None:
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")
    if platform not in PLATFORMS:
        raise ValueError(f"Unsupported platform '{platform}'. Expected one of {PLATFORMS}")
    if not (dataset_root / platform / "sampled_vids.json").exists():
        raise FileNotFoundError(f"sampled_vids.json not found for platform '{platform}' under {dataset_root}")

    dataset_name = dataset_root.name
    exp_output_root = Path("output") / exp_name
    if not exp_output_root.is_dir():
        raise FileNotFoundError(f"Experiment output root not found: {exp_output_root}")
    if not (exp_output_root / platform).is_dir():
        raise FileNotFoundError(f"Platform output root not found: {exp_output_root / platform}")

    payload = _load_prediction_payload(dataset_name, platform)
    users = payload.get("users", {})
    if not isinstance(users, dict):
        raise ValueError("Prediction payload must contain an object field 'users'")
    prototypes = load_prototypes(_prototypes_path(platform))

    for level_count, allowed_intensities in enumerate(INTENSITY_ABLATION_LEVELS, start=1):
        ablation_users = _build_ablation_users(users, prototypes, allowed_intensities)
        resolved_predictions, skipped = _resolve_manifest_predictions(
            ablation_users,
            platform,
            exp_output_root,
            log_prefix=f"[intensity_ablation][{platform}][k{level_count}]",
        )
        method_name = _intensity_ablation_method_name(exp_name, level_count)
        manifest_path = ablation_manifest_dir / f"{method_name}.json"
        manifest = {
            "method": method_name,
            "predictions": {key: str(path) for key, path in sorted(resolved_predictions.items())},
        }
        _save_json(manifest_path, manifest)
        print(
            f"[intensity_ablation][{platform}][k{level_count}] "
            f"allowed={list(allowed_intensities)} selected={len(resolved_predictions)} "
            f"skipped={skipped} manifest={manifest_path}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CLI for collect+calibrate offline setup, predict+select online runs, and intensity ablation exports.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "dataset_root",
        nargs="?",
        help="Dataset root for --stage online or --stage intensity_ablation, e.g. imgs/original_dataset.",
    )
    parser.add_argument(
        "--stage",
        choices=("offline", "online", "intensity_ablation"),
        required=True,
        help="offline: collect_refs + calibrate, online: predict + select, intensity_ablation: export restricted-intensity manifests",
    )
    parser.add_argument(
        "--exp-name",
        required=True,
        help="Experiment name under output/<exp_name> that contains candidate thumbnails.",
    )
    parser.add_argument(
        "--platform",
        choices=PLATFORMS,
        help="Platform for --stage intensity_ablation.",
    )
    parser.add_argument(
        "--ablation-manifest-dir",
        type=Path,
        help="Output directory for --stage intensity_ablation manifests.",
    )
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.stage in ("online", "intensity_ablation") and not args.dataset_root:
        parser.error("dataset_root is required when --stage online or --stage intensity_ablation")
    if args.stage == "intensity_ablation" and not args.platform:
        parser.error("--platform is required when --stage intensity_ablation")
    if args.stage == "intensity_ablation" and args.ablation_manifest_dir is None:
        parser.error("--ablation-manifest-dir is required when --stage intensity_ablation")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.stage == "offline":
        run_offline(args.exp_name)
        return
    if args.stage == "intensity_ablation":
        assert args.dataset_root is not None
        assert args.platform is not None
        assert args.ablation_manifest_dir is not None
        run_intensity_ablation(
            Path(args.dataset_root),
            args.exp_name,
            args.platform,
            args.ablation_manifest_dir,
        )
        return
    assert args.dataset_root is not None
    run_online(Path(args.dataset_root), args.exp_name)


if __name__ == "__main__":
    main()
