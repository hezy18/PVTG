#!/usr/bin/env bash
set -euo pipefail

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mpl}"

export CUDA_VISIBLE_DEVICES=1

for platform in Tiktok Youtube; do
  .venv/bin/python -m eval.evaluate \
    --manifests-dir "eval/manifests/orignal_dataset/${platform}" \
    --metrics cpa_clip cpa_style \
    --methods Ours-edited hecate hpcvtg klive posterO showme \
    --output "eval/results_Style_Personalization/${platform}"
done
