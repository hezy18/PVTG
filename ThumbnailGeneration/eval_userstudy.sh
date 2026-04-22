#!/usr/bin/env bash
set -euo pipefail

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mpl}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"

write_manifest_alias() {
  local src_path="$1"
  local dst_path="$2"
  local method_name="$3"

  .venv/bin/python - "$src_path" "$dst_path" "$method_name" <<'PY'
import json
import sys
from pathlib import Path

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
method = sys.argv[3]

payload = json.loads(src.read_text())
payload["method"] = method
dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
PY
}

QUALITY_ROOT="eval/results_thumbnail_quality/UserStudy"
HIGHLIGHT_ROOT="eval/results_highlight_relevance/UserStudy"
IUD_ROOT="eval/results_IUD/UserStudy"

for platform in Tiktok Youtube; do
  dataset_root="imgs/UserStudy/${platform}"
  manifests_dir="eval/manifests/UserStudy/${platform}"
  quality_platform_dir="${QUALITY_ROOT}/_per_platform/${platform}"
  highlight_platform_dir="${HIGHLIGHT_ROOT}/_per_platform/${platform}"
  iud_platform_dir="${IUD_ROOT}/_per_platform/${platform}"

  mkdir -p "${manifests_dir}"

  .venv/bin/python -m eval.convert \
    --gt "${dataset_root}/sampled_vids.json" \
    --source-dir "${dataset_root}" \
    --baselines-dir "imgs/baselines/UserStudy" \
    --output-dir "${manifests_dir}" \
    --methods hecate hpcvtg initial klive posterO showme

  write_manifest_alias \
    "output/UserIntensityPrediction/UserStudy/${platform}/manifest.json" \
    "${manifests_dir}/Ours.json" \
    "Ours"

  write_manifest_alias \
    "output/UserIntensityPrediction/UserStudy/${platform}/manifest_edited.json" \
    "${manifests_dir}/Ours-edited.json" \
    "Ours-edited"

  .venv/bin/python -m eval.evaluate \
    --manifests-dir "${manifests_dir}" \
    --gt "${dataset_root}/sampled_vids.json" \
    --source-dir "${dataset_root}" \
    --baselines-dir "imgs/baselines/UserStudy" \
    --exp-output-root "output/VideoThumbnailGen_2303/${platform}" \
    --metrics iud \
    --methods Ours Ours-edited hecate hpcvtg initial klive posterO showme \
    --output "${iud_platform_dir}"

  .venv/bin/python -m eval.evaluate \
    --manifests-dir "${manifests_dir}" \
    --gt "${dataset_root}/sampled_vids.json" \
    --source-dir "${dataset_root}" \
    --hisclick-dir "imgs/UserStudy_hisclick/${platform}" \
    --captions-file "${dataset_root}/video_captions.json" \
    --baselines-dir "imgs/baselines/UserStudy" \
    --exp-output-root "output/VideoThumbnailGen_2303/${platform}" \
    --ours-edited-manifest "${manifests_dir}/Ours-edited.json" \
    --metrics nima clip_iqa \
    --methods Ours-edited hecate hpcvtg initial klive posterO showme \
    --output "${quality_platform_dir}"

  .venv/bin/python -m eval.evaluate \
    --manifests-dir "${manifests_dir}" \
    --gt "${dataset_root}/sampled_vids.json" \
    --source-dir "${dataset_root}" \
    --hisclick-dir "imgs/UserStudy_hisclick/${platform}" \
    --captions-file "${dataset_root}/video_captions.json" \
    --baselines-dir "imgs/baselines/UserStudy" \
    --exp-output-root "output/VideoThumbnailGen_2303/${platform}" \
    --ours-edited-manifest "${manifests_dir}/Ours-edited.json" \
    --metrics dino_sim lpips \
    --methods Ours hecate hpcvtg initial klive posterO showme \
    --output "${highlight_platform_dir}"
done

.venv/bin/python scripts/aggregate_eval_results.py \
  --input-dirs "${QUALITY_ROOT}/_per_platform/Tiktok" "${QUALITY_ROOT}/_per_platform/Youtube" \
  --output-dir "${QUALITY_ROOT}"

.venv/bin/python scripts/aggregate_eval_results.py \
  --input-dirs "${HIGHLIGHT_ROOT}/_per_platform/Tiktok" "${HIGHLIGHT_ROOT}/_per_platform/Youtube" \
  --output-dir "${HIGHLIGHT_ROOT}"

.venv/bin/python scripts/aggregate_eval_results.py \
  --input-dirs "${IUD_ROOT}/_per_platform/Tiktok" "${IUD_ROOT}/_per_platform/Youtube" \
  --output-dir "${IUD_ROOT}"
