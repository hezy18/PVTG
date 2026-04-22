#!/usr/bin/env python3
"""CLI for standalone CLIP-based edit-intensity calibration and prediction."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
import shutil
import sys

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modules.intensity_predictor import (
    DEFAULT_MODEL_NAME,
    INTENSITY_ORDER,
    MODEL_REGISTRY,
    PROFILE_ALIGNMENT_METHODS,
    build_axis_text_cache,
    build_history_manifest_from_root,
    build_platform_predictions,
    calibrate_intensity_prototypes,
    ClipEmbedder,
    compute_reference_style_stats,
    load_history_manifest,
    load_prototypes,
    load_reference_samples,
    load_target_video_ids_by_user,
    prototypes_to_serializable,
)

PLATFORMS = ("Youtube", "Tiktok")


def _default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _parse_platforms(value: str) -> list[str]:
    if value == "all":
        return list(PLATFORMS)
    return [value]


def _artifact_prefix(model_name: str) -> str:
    if model_name == "clip":
        return ""
    return f"{model_name}_"


def _platform_axis_cache_path(artifacts_dir: Path, platform: str, model_name: str = "clip") -> Path:
    prefix = _artifact_prefix(model_name)
    return _platform_artifact_dir(artifacts_dir, platform) / f"{prefix}axis_text_embeddings.pt"


def _platform_prototypes_path(artifacts_dir: Path, platform: str, model_name: str = "clip") -> Path:
    prefix = _artifact_prefix(model_name)
    return _platform_artifact_dir(artifacts_dir, platform) / f"{prefix}prototypes.json"


def _platform_artifact_dir(artifacts_dir: Path, platform: str) -> Path:
    return artifacts_dir / platform


def _collect_image_edit_dirs(output_root: Path, platform: str) -> list[Path]:
    candidates: list[Path] = []
    for image_edit_dir in sorted(output_root.rglob("image_edit")):
        if platform not in image_edit_dir.parts:
            continue
        candidates.append(image_edit_dir)
    return candidates


def _collect_complete_calibration_sets(output_root: Path, platform: str) -> dict[str, dict[str, Path]]:
    discovered: dict[str, dict[str, Path]] = {}
    for low_path in sorted(output_root.rglob("image_edit/best_low.jpg")):
        if platform not in low_path.parts:
            continue
        parent_dir = low_path.parent
        if parent_dir.name != "image_edit":
            continue
        video_id = parent_dir.parent.name
        intensity_paths = {
            intensity: parent_dir / f"best_{intensity}.jpg"
            for intensity in INTENSITY_ORDER
        }
        if not all(path.exists() for path in intensity_paths.values()):
            continue
        discovered.setdefault(video_id, intensity_paths)
    return discovered


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _select_unique_reference_paths(
    candidates: list[Path],
    max_per_intensity: int,
    seed: int,
) -> list[tuple[Path, str]]:
    unique_by_hash: dict[str, Path] = {}
    for path in sorted(candidates):
        file_hash = _sha256(path)
        unique_by_hash.setdefault(file_hash, path)

    unique_items = sorted(unique_by_hash.items(), key=lambda item: str(item[1]))
    if len(unique_items) <= max_per_intensity:
        return [(path, file_hash) for file_hash, path in unique_items]

    rng = random.Random(seed)
    selected = rng.sample(unique_items, k=max_per_intensity)
    return [(path, file_hash) for file_hash, path in sorted(selected, key=lambda item: str(item[1]))]


def _save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def _reset_reference_dir(dest_dir: Path) -> None:
    if dest_dir.is_dir():
        for child in dest_dir.iterdir():
            if child.is_file() or child.is_symlink():
                child.unlink()
            elif child.is_dir():
                shutil.rmtree(child)
    else:
        dest_dir.mkdir(parents=True, exist_ok=True)


def run_collect_refs(args: argparse.Namespace) -> None:
    source_root = Path(args.source_root)
    reference_root = Path(args.reference_root)

    for platform in _parse_platforms(args.platform):
        calibration_sets = _collect_complete_calibration_sets(source_root, platform)
        if not calibration_sets:
            raise FileNotFoundError(
                f"No complete best_* thumbnails found for platform '{platform}' under {source_root}"
            )

        manifest_payload = {
            "platform": platform,
            "max_per_intensity": args.max_per_intensity,
            "intensities": {},
        }

        for intensity in INTENSITY_ORDER:
            candidates = [paths[intensity] for _, paths in sorted(calibration_sets.items())]
            selected = _select_unique_reference_paths(
                candidates=candidates,
                max_per_intensity=args.max_per_intensity,
                seed=args.seed,
            )
            dest_dir = reference_root / platform / intensity
            _reset_reference_dir(dest_dir)

            entries = []
            for index, (source_path, file_hash) in enumerate(selected, start=1):
                dest_name = f"{index:03d}__{source_path.parent.parent.name}{source_path.suffix.lower()}"
                dest_path = dest_dir / dest_name
                shutil.copy2(source_path, dest_path)
                entries.append(
                    {
                        "filename": dest_name,
                        "source": str(source_path),
                        "sha256": file_hash,
                    }
                )

            manifest_payload["intensities"][intensity] = entries
            print(
                f"[collect_refs][{platform}][{intensity}] "
                f"selected={len(entries)} saved={dest_dir}"
            )

        _save_json(reference_root / platform / "reference_manifest.json", manifest_payload)


def run_calibrate(args: argparse.Namespace) -> None:
    artifacts_dir = Path(args.artifacts_dir)
    model_id = MODEL_REGISTRY[args.model]

    for platform in _parse_platforms(args.platform):
        axis_cache = build_axis_text_cache(
            platform,
            device=args.device,
            model_id=model_id,
            cache_path=_platform_axis_cache_path(artifacts_dir, platform, args.model),
            force=args.force_text_cache,
        )
        samples_by_intensity = load_reference_samples(
            reference_root=args.reference_root,
            platform=platform,
            max_per_intensity=args.max_per_intensity,
        )
        prototypes = calibrate_intensity_prototypes(
            samples_by_intensity=samples_by_intensity,
            axis_cache=axis_cache,
            device=args.device,
            model_id=model_id,
            image_batch_size=args.image_batch_size,
        )
        payload = {
            "platform": platform,
            "model_id": model_id,
            "axes": list(axis_cache["axis_names"]),
            "intensities": prototypes_to_serializable(prototypes),
            "reference_root": str(Path(args.reference_root) / platform),
            "num_samples_per_intensity": {
                intensity: len(samples_by_intensity[intensity])
                for intensity in INTENSITY_ORDER
            },
        }
        output_path = _platform_prototypes_path(artifacts_dir, platform, args.model)
        _save_json(output_path, payload)
        print(
            f"[calibrate][{platform}] "
            f"saved={output_path}"
        )


def run_predict(args: argparse.Namespace) -> None:
    artifacts_dir = Path(args.artifacts_dir)
    history_root = Path(args.history_root)
    dataset_root = Path(args.dataset_root)
    reference_root = Path(args.reference_root)
    manifest_path = Path(args.manifest_path)
    platforms = _parse_platforms(args.platform)
    if manifest_path.exists():
        history_manifest = load_history_manifest(manifest_path)
    else:
        history_manifest = build_history_manifest_from_root(history_root, platforms)
        _save_json(manifest_path, history_manifest)
        print(f"[predict] generated history manifest={manifest_path}")
    model_id = MODEL_REGISTRY[args.model]
    embedder = ClipEmbedder.from_pretrained(device=args.device, model_id=model_id)

    for platform in platforms:
        axis_cache = build_axis_text_cache(
            platform,
            device=args.device,
            model_id=model_id,
            cache_path=_platform_axis_cache_path(artifacts_dir, platform, args.model),
            embedder=embedder,
        )
        prototypes_path = _platform_prototypes_path(artifacts_dir, platform, args.model)
        prototypes = load_prototypes(prototypes_path)
        reference_stats = compute_reference_style_stats(
            reference_root=reference_root,
            platform=platform,
            axis_cache=axis_cache,
            embedder=embedder,
            device=args.device,
            model_id=model_id,
            image_batch_size=args.image_batch_size,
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
            lambda_decay=args.lambda_decay,
            profile_alignment=args.profile_alignment,
            embedder=embedder,
            device=args.device,
            model_id=model_id,
            image_batch_size=args.image_batch_size,
        )
        output_path = _platform_artifact_dir(artifacts_dir, platform) / "predictions.json"
        _save_json(output_path, payload)
        print(
            f"[predict][{platform}] users={len(payload['users'])} "
            f"skipped={len(payload.get('skipped_users', {}))} "
            f"saved={output_path}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Standalone CLIP-based edit-intensity calibration and prediction",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    collect_refs = subparsers.add_parser(
        "collect_refs",
        help="Copy unique best_* thumbnails into imgs/thumbnail_ref for calibration",
    )
    collect_refs.add_argument("--source-root", default="output")
    collect_refs.add_argument("--reference-root", default="imgs/thumbnail_ref")
    collect_refs.add_argument("--platform", choices=(*PLATFORMS, "all"), default="all")
    collect_refs.add_argument("--max-per-intensity", type=int, default=50)
    collect_refs.add_argument("--seed", type=int, default=42)
    collect_refs.set_defaults(func=run_collect_refs)

    calibrate = subparsers.add_parser(
        "calibrate",
        help="Build platform-specific intensity prototypes from imgs/thumbnail_ref",
    )
    calibrate.add_argument("--reference-root", default="imgs/thumbnail_ref")
    calibrate.add_argument("--artifacts-dir", default="artifacts/intensity_predictor")
    calibrate.add_argument("--platform", choices=(*PLATFORMS, "all"), default="all")
    calibrate.add_argument("--max-per-intensity", type=int, default=50)
    calibrate.add_argument("--image-batch-size", type=int, default=64)
    calibrate.add_argument("--device", default=_default_device())
    calibrate.add_argument("--model", choices=list(MODEL_REGISTRY), default=DEFAULT_MODEL_NAME)
    calibrate.add_argument("--force-text-cache", action="store_true")
    calibrate.set_defaults(func=run_calibrate)

    predict = subparsers.add_parser(
        "predict",
        help="Predict one preferred edit intensity per user per platform",
    )
    predict.add_argument("--history-root", default="imgs/UserStudy_hisclick")
    predict.add_argument("--dataset-root", default="imgs/UserStudy")
    predict.add_argument("--reference-root", default="imgs/thumbnail_ref")
    predict.add_argument("--manifest-path", default="imgs/UserStudy_hisclick/history_manifest.json")
    predict.add_argument("--artifacts-dir", default="artifacts/intensity_predictor")
    predict.add_argument("--platform", choices=(*PLATFORMS, "all"), default="all")
    predict.add_argument("--lambda-decay", type=float, default=1.0)
    predict.add_argument("--profile-alignment", choices=PROFILE_ALIGNMENT_METHODS, default="mean_shift")
    predict.add_argument("--image-batch-size", type=int, default=32)
    predict.add_argument("--device", default=_default_device())
    predict.add_argument("--model", choices=list(MODEL_REGISTRY), default=DEFAULT_MODEL_NAME)
    predict.set_defaults(func=run_predict)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
