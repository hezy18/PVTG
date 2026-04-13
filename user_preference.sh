#!/usr/bin/env bash
set -euo pipefail

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/predict_and_select.py \
    --stage offline \
    --exp-name VideoThumbnailGen_2303

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/predict_and_select.py \
    --stage online \
    imgs/UserStudy \
    --exp-name VideoThumbnailGen_2303

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/predict_and_select.py \
    --stage online \
    imgs/original_dataset \
    --exp-name VideoThumbnailGen_2303
