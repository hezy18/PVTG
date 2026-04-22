#!/usr/bin/env python3
"""Run the user-study intensity evaluation pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modules.userstudy_intensity_eval import (
    DEFAULT_IMAGE_BATCH_SIZE,
    DEFAULT_HUMAN_TOP_K,
    DEFAULT_MODEL_NAME,
    MAX_HUMAN_TOP_K,
    MODEL_REGISTRY,
    default_device,
    evaluate_userstudy_intensity,
    print_summary,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate predicted edit intensity against user-study top-1 preferences.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--csv-path",
        default="output/moduleB_result/moduleB_original_result.csv",
    )
    parser.add_argument(
        "--dataset-root",
        default="imgs/UserStudy",
    )
    parser.add_argument(
        "--history-root",
        default="imgs/UserStudy_hisclick",
    )
    parser.add_argument(
        "--reference-root",
        default="imgs/thumbnail_ref",
    )
    parser.add_argument(
        "--artifacts-dir",
        default="artifacts/intensity_predictor",
    )
    parser.add_argument(
        "--output-dir",
        default="output/moduleB_result/intensity_eval",
    )
    parser.add_argument(
        "--device",
        default=default_device(),
    )
    parser.add_argument(
        "--model",
        choices=list(MODEL_REGISTRY),
        default=DEFAULT_MODEL_NAME,
    )
    parser.add_argument(
        "--image-batch-size",
        type=int,
        default=DEFAULT_IMAGE_BATCH_SIZE,
    )
    parser.add_argument(
        "--human-top-k",
        type=int,
        choices=range(1, MAX_HUMAN_TOP_K + 1),
        default=DEFAULT_HUMAN_TOP_K,
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    result = evaluate_userstudy_intensity(
        csv_path=args.csv_path,
        dataset_root=args.dataset_root,
        history_root=args.history_root,
        reference_root=args.reference_root,
        artifacts_dir=args.artifacts_dir,
        output_dir=args.output_dir,
        device=args.device,
        model=args.model,
        image_batch_size=args.image_batch_size,
        human_top_k=args.human_top_k,
    )
    print_summary(result["summary"], result["paths"])


if __name__ == "__main__":
    main()
