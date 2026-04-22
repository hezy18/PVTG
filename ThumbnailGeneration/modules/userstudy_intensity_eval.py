"""Utilities for evaluating CLIP intensity prediction on the collected user study."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import pandas as pd

PLATFORMS = ("Youtube", "Tiktok")
DEFAULT_MODEL_NAME = "clip"
MODEL_REGISTRY = {
    "clip": "openai/clip-vit-large-patch14",
    "siglip": "google/siglip-so400m-patch14-384",
    "siglip2": "google/siglip2-so400m-patch14-384",
}
INTENSITY_ORDER = ("low", "medium", "high", "extra_high")
INTENSITY_FILENAME_RE = re.compile(r"^best_(low|medium|high|extra_high)\.jpg$")
NUMERIC_DOT_ZERO_RE = re.compile(r"^\d+\.0+$")
DEFAULT_IMAGE_BATCH_SIZE = 32
DEFAULT_HUMAN_TOP_K = 2
MAX_HUMAN_TOP_K = 3
DETAIL_COLUMNS = [
    "user_id",
    "platform",
    "human_vote_top_k",
    "human_label",
    "human_label_options",
    "human_label_is_tied",
    "predicted_label",
    "correct",
    "num_rows_after_dedup",
    "num_intensity_votes",
    "vote_distribution",
    "excluded_reason",
]

PredictorCallback = Callable[
    [Path, Path, Path, Path, Iterable[str], str, str, int],
    pd.DataFrame,
]


def default_device() -> str:
    try:
        import torch
    except ModuleNotFoundError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def normalize_user_id(value: object) -> str:
    text = "" if value is None else str(value).strip()
    if NUMERIC_DOT_ZERO_RE.fullmatch(text):
        return text.split(".", 1)[0]
    return text


def intensity_from_thumbnail_name(filename: object) -> str | None:
    text = "" if filename is None else str(filename).strip()
    match = INTENSITY_FILENAME_RE.fullmatch(text)
    return match.group(1) if match else None


def _validate_human_top_k(human_top_k: int) -> None:
    if not (1 <= human_top_k <= MAX_HUMAN_TOP_K):
        raise ValueError(f"human_top_k must be in [1, {MAX_HUMAN_TOP_K}], got {human_top_k}")


def load_userstudy_pair_lookup(dataset_root: str | Path) -> dict[tuple[str, str], str]:
    dataset_root = Path(dataset_root)
    pair_lookup: dict[tuple[str, str], str] = {}
    for platform in PLATFORMS:
        sampled_path = dataset_root / platform / "sampled_vids.json"
        payload = json.loads(sampled_path.read_text())
        if not isinstance(payload, dict):
            raise ValueError(f"Expected object in {sampled_path}")
        for raw_user_id, video_map in payload.items():
            if not isinstance(video_map, dict):
                raise ValueError(f"Expected user-grouped videos in {sampled_path}")
            user_id = normalize_user_id(raw_user_id)
            for video_id in video_map:
                key = (user_id, str(video_id))
                previous = pair_lookup.get(key)
                if previous is not None and previous != platform:
                    raise ValueError(f"Conflicting platform assignment for {key}: {previous} vs {platform}")
                pair_lookup[key] = platform
    return pair_lookup


def load_and_clean_module_b_results(
    csv_path: str | Path,
    dataset_root: str | Path,
) -> pd.DataFrame:
    df = pd.read_csv(csv_path, dtype=str).fillna("")
    df["user_id_norm"] = df["user_id"].map(normalize_user_id)
    df["video_id"] = df["video_id"].astype(str).str.strip()
    df["_timestamp_parsed"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    df["_original_row"] = range(len(df))

    df = df.sort_values(
        ["_timestamp_parsed", "_original_row"],
        kind="stable",
        na_position="last",
    ).drop_duplicates(["user_id_norm", "video_id"], keep="last")

    pair_lookup = load_userstudy_pair_lookup(dataset_root)
    df["platform"] = [
        pair_lookup.get((user_id, video_id))
        for user_id, video_id in zip(df["user_id_norm"], df["video_id"])
    ]
    for rank in range(1, MAX_HUMAN_TOP_K + 1):
        df[f"top{rank}_intensity"] = df[f"selected_thumbnail_{rank}"].map(intensity_from_thumbnail_name)
    return df.reset_index(drop=True)


def build_human_preference_table(
    cleaned_df: pd.DataFrame,
    cohort_users: Iterable[str] | None = None,
    human_top_k: int = DEFAULT_HUMAN_TOP_K,
) -> pd.DataFrame:
    _validate_human_top_k(human_top_k)
    if cohort_users is None:
        cohort_users = sorted(cleaned_df["user_id_norm"].dropna().unique())

    vote_columns = [f"top{rank}_intensity" for rank in range(1, human_top_k + 1)]
    rows: list[dict[str, Any]] = []
    for user_id in sorted(dict.fromkeys(cohort_users)):
        for platform in PLATFORMS:
            group = cleaned_df[
                (cleaned_df["user_id_norm"] == user_id)
                & (cleaned_df["platform"] == platform)
            ]
            votes: list[str] = []
            for column in vote_columns:
                votes.extend(group[column].dropna().tolist())
            vote_counter = Counter(votes)
            vote_distribution = {
                intensity: int(vote_counter.get(intensity, 0))
                for intensity in INTENSITY_ORDER
                if vote_counter.get(intensity, 0) > 0
            }
            human_label: str | None = None
            human_label_options: list[str] = []
            human_label_is_tied = False
            human_excluded_reason: str | None = None

            if group.empty:
                human_excluded_reason = "no_csv_rows_for_platform"
            elif not vote_counter:
                human_excluded_reason = "no_intensity_votes"
            else:
                max_count = max(vote_counter.values())
                winners = [
                    intensity
                    for intensity in INTENSITY_ORDER
                    if vote_counter.get(intensity, 0) == max_count
                ]
                human_label_options = winners
                human_label_is_tied = len(winners) > 1
                if human_label_is_tied:
                    human_label = "|".join(winners)
                else:
                    human_label = winners[0]

            rows.append(
                {
                    "user_id": user_id,
                    "platform": platform,
                    "human_vote_top_k": human_top_k,
                    "num_rows_after_dedup": int(len(group)),
                    "num_intensity_votes": int(len(votes)),
                    "vote_distribution": vote_distribution,
                    "human_label": human_label,
                    "human_label_options": human_label_options,
                    "human_label_is_tied": human_label_is_tied,
                    "human_excluded_reason": human_excluded_reason,
                }
            )

    return pd.DataFrame(rows)


def _artifact_prefix(model_name: str) -> str:
    return "" if model_name == "clip" else f"{model_name}_"


def _platform_axis_cache_path(artifacts_dir: Path, platform: str, model_name: str) -> Path:
    return artifacts_dir / platform / f"{_artifact_prefix(model_name)}axis_text_embeddings.pt"


def _platform_prototypes_path(artifacts_dir: Path, platform: str, model_name: str) -> Path:
    return artifacts_dir / platform / f"{_artifact_prefix(model_name)}prototypes.json"


def _classify_prediction_skip_reason(reason: str | None) -> str:
    if not reason:
        return "missing_prediction"
    lowered = reason.lower()
    if "history manifest entry" in lowered:
        return "missing_history_manifest_entry"
    if "history image not found" in lowered:
        return "missing_history_image"
    if "is empty" in lowered:
        return "empty_history_manifest_entry"
    return "missing_prediction"


def _has_label(value: object) -> bool:
    return pd.notna(value) and str(value).strip() != ""


def _load_intensity_predictor_components() -> dict[str, Any]:
    from modules.intensity_predictor import (
        ClipEmbedder,
        build_axis_text_cache,
        build_history_manifest_from_root,
        build_platform_predictions,
        compute_reference_style_stats,
        load_history_manifest,
        load_prototypes,
        load_target_video_ids_by_user,
    )

    return {
        "ClipEmbedder": ClipEmbedder,
        "build_axis_text_cache": build_axis_text_cache,
        "build_history_manifest_from_root": build_history_manifest_from_root,
        "build_platform_predictions": build_platform_predictions,
        "compute_reference_style_stats": compute_reference_style_stats,
        "load_history_manifest": load_history_manifest,
        "load_prototypes": load_prototypes,
        "load_target_video_ids_by_user": load_target_video_ids_by_user,
    }


def predict_userstudy_preferences(
    dataset_root: str | Path,
    history_root: str | Path,
    reference_root: str | Path,
    artifacts_dir: str | Path,
    cohort_users: Iterable[str],
    device: str | None = None,
    model: str = DEFAULT_MODEL_NAME,
    image_batch_size: int = DEFAULT_IMAGE_BATCH_SIZE,
) -> pd.DataFrame:
    if model not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{model}'. Known: {list(MODEL_REGISTRY)}")
    if image_batch_size <= 0:
        raise ValueError(f"image_batch_size must be positive, got {image_batch_size}")

    dataset_root = Path(dataset_root)
    history_root = Path(history_root)
    reference_root = Path(reference_root)
    artifacts_dir = Path(artifacts_dir)
    cohort_user_set = set(cohort_users)
    components = _load_intensity_predictor_components()
    clip_embedder = components["ClipEmbedder"]
    build_axis_text_cache = components["build_axis_text_cache"]
    build_history_manifest_from_root = components["build_history_manifest_from_root"]
    build_platform_predictions = components["build_platform_predictions"]
    compute_reference_style_stats = components["compute_reference_style_stats"]
    load_history_manifest = components["load_history_manifest"]
    load_prototypes = components["load_prototypes"]
    load_target_video_ids_by_user = components["load_target_video_ids_by_user"]

    manifest_path = history_root / "history_manifest.json"
    if manifest_path.exists():
        history_manifest = load_history_manifest(manifest_path)
    else:
        history_manifest = build_history_manifest_from_root(history_root, PLATFORMS)

    device = device or default_device()
    model_id = MODEL_REGISTRY[model]
    embedder = clip_embedder.from_pretrained(device=device, model_id=model_id)

    rows: list[dict[str, Any]] = []
    for platform in PLATFORMS:
        raw_targets = load_target_video_ids_by_user(dataset_root / platform)
        raw_targets = {
            raw_user_id: video_ids
            for raw_user_id, video_ids in raw_targets.items()
            if normalize_user_id(raw_user_id) in cohort_user_set
        }

        axis_cache = build_axis_text_cache(
            platform,
            device=device,
            model_id=model_id,
            cache_path=_platform_axis_cache_path(artifacts_dir, platform, model),
            embedder=embedder,
        )
        prototypes = load_prototypes(_platform_prototypes_path(artifacts_dir, platform, model))
        reference_stats = compute_reference_style_stats(
            reference_root=reference_root,
            platform=platform,
            axis_cache=axis_cache,
            embedder=embedder,
            device=device,
            model_id=model_id,
            image_batch_size=image_batch_size,
        )
        payload = build_platform_predictions(
            platform=platform,
            history_root=history_root,
            history_manifest=history_manifest,
            target_video_ids_by_user=raw_targets,
            prototypes=prototypes,
            axis_cache=axis_cache,
            reference_stats=reference_stats,
            lambda_decay=1.0,
            profile_alignment="mean_shift",
            embedder=embedder,
            device=device,
            model_id=model_id,
            image_batch_size=image_batch_size,
        )

        users_payload = payload.get("users", {})
        skipped_users = payload.get("skipped_users", {})
        for raw_user_id in sorted(raw_targets):
            normalized_user_id = normalize_user_id(raw_user_id)
            user_payload = users_payload.get(raw_user_id)
            predicted_label = None
            prediction_excluded_reason = None
            if user_payload is not None:
                predicted_label = user_payload.get("predicted_intensity")
                if not predicted_label:
                    prediction_excluded_reason = "missing_predicted_intensity"
            else:
                prediction_excluded_reason = _classify_prediction_skip_reason(
                    skipped_users.get(raw_user_id)
                )

            rows.append(
                {
                    "user_id": normalized_user_id,
                    "platform": platform,
                    "predicted_label": predicted_label,
                    "prediction_excluded_reason": prediction_excluded_reason,
                }
            )

    return pd.DataFrame(rows)


def build_detail_report(
    cohort_users: Iterable[str],
    human_df: pd.DataFrame,
    predicted_df: pd.DataFrame,
) -> pd.DataFrame:
    all_pairs = pd.DataFrame(
        [(user_id, platform) for user_id in sorted(dict.fromkeys(cohort_users)) for platform in PLATFORMS],
        columns=["user_id", "platform"],
    )
    detail = all_pairs.merge(human_df, on=["user_id", "platform"], how="left")
    detail = detail.merge(predicted_df, on=["user_id", "platform"], how="left")

    detail["human_vote_top_k"] = detail["human_vote_top_k"].fillna(DEFAULT_HUMAN_TOP_K).astype(int)
    detail["num_rows_after_dedup"] = detail["num_rows_after_dedup"].fillna(0).astype(int)
    detail["num_intensity_votes"] = detail["num_intensity_votes"].fillna(0).astype(int)
    detail["vote_distribution"] = detail["vote_distribution"].apply(
        lambda value: value if isinstance(value, dict) else {}
    )
    detail["human_label_options"] = detail["human_label_options"].apply(
        lambda value: value if isinstance(value, list) else []
    )
    detail["human_label_is_tied"] = detail["human_label_is_tied"].fillna(False).astype(bool)

    excluded_reasons: list[str | None] = []
    correct_values: list[bool | None] = []
    for row in detail.itertuples(index=False):
        human_label = row.human_label
        human_label_options = list(getattr(row, "human_label_options", []))
        predicted_label = row.predicted_label
        human_reason = getattr(row, "human_excluded_reason", None)
        prediction_reason = getattr(row, "prediction_excluded_reason", None)

        if human_label_options:
            if _has_label(predicted_label):
                correct_values.append(str(predicted_label) in human_label_options)
                excluded_reasons.append(None)
            else:
                correct_values.append(None)
                excluded_reasons.append(prediction_reason or "missing_prediction")
        else:
            correct_values.append(None)
            excluded_reasons.append(human_reason or "missing_human_label")

    detail["correct"] = pd.Series(correct_values, dtype="boolean")
    detail["excluded_reason"] = excluded_reasons
    return detail


def build_summary(
    detail_df: pd.DataFrame,
    cohort_users: Iterable[str],
) -> dict[str, Any]:
    compared = detail_df[detail_df["excluded_reason"].isna()].copy()
    compared_pairs = int(len(compared))
    correct_pairs = int(compared["correct"].sum()) if compared_pairs else 0
    overall_accuracy = (correct_pairs / compared_pairs) if compared_pairs else None

    per_platform: dict[str, dict[str, Any]] = {}
    for platform in PLATFORMS:
        platform_df = compared[compared["platform"] == platform]
        platform_compared = int(len(platform_df))
        platform_correct = int(platform_df["correct"].sum()) if platform_compared else 0
        per_platform[platform] = {
            "compared_pairs": platform_compared,
            "correct_pairs": platform_correct,
            "accuracy": (platform_correct / platform_compared) if platform_compared else None,
        }

    compared_human_labels = [str(label) for label in compared["human_label"].dropna().tolist()]
    extra_human_labels = sorted(
        label for label in set(compared_human_labels)
        if label not in INTENSITY_ORDER
    )
    human_label_keys = list(INTENSITY_ORDER) + extra_human_labels
    confusion_matrix = {
        human: {predicted: 0 for predicted in INTENSITY_ORDER}
        for human in human_label_keys
    }
    for row in compared.itertuples(index=False):
        confusion_matrix[str(row.human_label)][str(row.predicted_label)] += 1

    exclusion_counts = (
        detail_df["excluded_reason"]
        .dropna()
        .value_counts()
        .sort_index()
        .to_dict()
    )

    human_label_counts = (
        compared["human_label"]
        .value_counts()
        .reindex(human_label_keys, fill_value=0)
        .astype(int)
        .to_dict()
    )
    predicted_label_counts = (
        compared["predicted_label"]
        .value_counts()
        .reindex(INTENSITY_ORDER, fill_value=0)
        .astype(int)
        .to_dict()
    )
    human_vote_top_k = int(detail_df["human_vote_top_k"].iloc[0]) if not detail_df.empty else DEFAULT_HUMAN_TOP_K

    return {
        "human_vote_top_k": human_vote_top_k,
        "cohort_user_count": len(list(dict.fromkeys(cohort_users))),
        "max_user_platform_pairs": len(list(dict.fromkeys(cohort_users))) * len(PLATFORMS),
        "compared_pairs": compared_pairs,
        "correct_pairs": correct_pairs,
        "overall_accuracy": overall_accuracy,
        "tied_human_vote_pairs_compared": int(compared["human_label_is_tied"].sum()),
        "per_platform": per_platform,
        "exclusion_counts": exclusion_counts,
        "human_label_counts": human_label_counts,
        "predicted_label_counts": predicted_label_counts,
        "confusion_matrix": confusion_matrix,
    }


def write_evaluation_outputs(
    detail_df: pd.DataFrame,
    summary: dict[str, Any],
    output_dir: str | Path,
) -> dict[str, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    detail_path = output_dir / "detail.csv"
    summary_path = output_dir / "summary.json"

    output_detail = detail_df.copy()
    output_detail["vote_distribution"] = output_detail["vote_distribution"].apply(
        lambda value: json.dumps(value, sort_keys=True)
    )
    output_detail["human_label_options"] = output_detail["human_label_options"].apply(
        lambda value: json.dumps(value)
    )
    output_detail.to_csv(detail_path, index=False)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    return {
        "detail_csv": detail_path,
        "summary_json": summary_path,
    }


def evaluate_userstudy_intensity(
    csv_path: str | Path,
    dataset_root: str | Path,
    history_root: str | Path,
    reference_root: str | Path,
    artifacts_dir: str | Path,
    output_dir: str | Path,
    *,
    device: str | None = None,
    model: str = DEFAULT_MODEL_NAME,
    image_batch_size: int = DEFAULT_IMAGE_BATCH_SIZE,
    human_top_k: int = DEFAULT_HUMAN_TOP_K,
    predictor: PredictorCallback | None = None,
) -> dict[str, Any]:
    _validate_human_top_k(human_top_k)
    cleaned_df = load_and_clean_module_b_results(csv_path, dataset_root)
    cohort_users = sorted(cleaned_df["user_id_norm"].dropna().unique())
    human_df = build_human_preference_table(
        cleaned_df,
        cohort_users=cohort_users,
        human_top_k=human_top_k,
    )

    predictor_callback = predictor or predict_userstudy_preferences
    predicted_df = predictor_callback(
        Path(dataset_root),
        Path(history_root),
        Path(reference_root),
        Path(artifacts_dir),
        cohort_users,
        device or default_device(),
        model,
        image_batch_size,
    )

    detail_df = build_detail_report(cohort_users, human_df, predicted_df)
    summary = build_summary(detail_df, cohort_users)
    paths = write_evaluation_outputs(detail_df, summary, output_dir)

    return {
        "cleaned_rows": cleaned_df,
        "human_preferences": human_df,
        "predictions": predicted_df,
        "detail": detail_df,
        "summary": summary,
        "paths": paths,
    }


def print_summary(summary: dict[str, Any], output_paths: Mapping[str, Path]) -> None:
    accuracy = summary["overall_accuracy"]
    accuracy_text = "n/a" if accuracy is None else f"{accuracy:.2%}"
    print(
        f"[userstudy_intensity_eval] top_k={summary['human_vote_top_k']} "
        f"users={summary['cohort_user_count']} "
        f"max_pairs={summary['max_user_platform_pairs']} "
        f"compared={summary['compared_pairs']} "
        f"correct={summary['correct_pairs']} "
        f"accuracy={accuracy_text}"
    )
    for platform in PLATFORMS:
        metrics = summary["per_platform"][platform]
        platform_accuracy = metrics["accuracy"]
        platform_accuracy_text = "n/a" if platform_accuracy is None else f"{platform_accuracy:.2%}"
        print(
            f"  - {platform}: compared={metrics['compared_pairs']} "
            f"correct={metrics['correct_pairs']} accuracy={platform_accuracy_text}"
        )
    print(f"  - summary_json: {output_paths['summary_json']}")
    print(f"  - detail_csv: {output_paths['detail_csv']}")
