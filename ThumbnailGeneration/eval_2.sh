#!/usr/bin/env bash
set -euo pipefail

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mpl}"
export CUDA_VISIBLE_DEVICES=1

.venv/bin/python -m eval.evaluate \
  --manifests-dir "eval/manifests/orignal_dataset/Tiktok/ablation/intensity_selection" \
  --metrics nima clip_iqa lpips dino_sim iud \
  --exp-output-root "output/VideoThumbnailGen_original/Tiktok" \
  --output "eval/results_ablation/Tiktok/intensity_selection"

.venv/bin/python -m eval.evaluate \
  --manifests-dir "eval/manifests/orignal_dataset/Tiktok/ablation" \
  --metrics nima clip_iqa lpips dino_sim iud \
  --methods VideoThumbnailGen_original_k1 \
  --exp-output-root "output/VideoThumbnailGen_original_k1/Tiktok" \
  --output "eval/results_ablation/Tiktok/VideoThumbnailGen_original_k1"

.venv/bin/python -m eval.evaluate \
  --manifests-dir "eval/manifests/orignal_dataset/Tiktok/ablation" \
  --metrics nima clip_iqa lpips dino_sim iud \
  --methods VideoThumbnailGen_original_k5 \
  --exp-output-root "output/VideoThumbnailGen_original_k5/Tiktok" \
  --output "eval/results_ablation/Tiktok/VideoThumbnailGen_original_k5"
