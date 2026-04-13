#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/scripts/pipeline-python.sh}"
IMG_ROOT="${IMG_ROOT:-$ROOT_DIR/imgs}"

DATASET_NAME="${1:-${DATASET_NAME:-}}"
VIDEO_ID="${2:-${VIDEO_ID:-}}"

SEED="${SEED:-42}"
GUIDANCE_SCALE="${GUIDANCE_SCALE:-7.5}"
NUM_CANDIDATES="${NUM_CANDIDATES:-1}"
MAX_RETRIES="${MAX_RETRIES:-3}"
STAGE="${STAGE:-${START_STAGE:--1}}"
SKIP_METRICS="${SKIP_METRICS:-0}"
FORCE="${FORCE:-0}"

VLLM_PORT="${VLLM_PORT:-8000}"
VLLM_CUDA_DEVICES="${VLLM_CUDA_DEVICES:-0,1}"
VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.85}"
VLLM_STARTUP_TIMEOUT="${VLLM_STARTUP_TIMEOUT:-900}"

if [[ -z "${HF_HOME:-}" ]]; then
  HF_HOME="${XDG_CACHE_HOME:-$HOME/.cache}/huggingface"
fi

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Missing python interpreter: $PYTHON_BIN" >&2
  exit 1
fi

if [[ ! -d "$IMG_ROOT" ]]; then
  echo "Missing image root: $IMG_ROOT" >&2
  exit 1
fi

timestamp="$(date +%Y%m%d_%H%M%S)"
workdir="${WORKDIR:-$ROOT_DIR/test_runs/smoke_${timestamp}}"
fixture_root="$workdir/imgs"

mkdir -p "$workdir"

"$PYTHON_BIN" - "$IMG_ROOT" "$fixture_root" "$DATASET_NAME" "$VIDEO_ID" "$workdir/selection.env" <<'PY'
import json
import shutil
import sys
from pathlib import Path

img_root = Path(sys.argv[1]).resolve()
fixture_root = Path(sys.argv[2]).resolve()
requested_dataset = sys.argv[3].strip()
requested_video = sys.argv[4].strip()
selection_env = Path(sys.argv[5]).resolve()

datasets = sorted(
    path for path in img_root.iterdir()
    if path.is_dir() and not path.name.startswith(".")
)
if not datasets:
    raise SystemExit(f"No dataset directories found under {img_root}")

if requested_dataset:
    dataset_dir = img_root / requested_dataset
    if not dataset_dir.is_dir():
        raise SystemExit(f"Dataset '{requested_dataset}' not found under {img_root}")
else:
    candidates = [
        path for path in datasets
        if (path / "sampled_vids.json").exists()
        and (path / "video_captions.json").exists()
        and (path / "vids").is_dir()
    ]
    if not candidates:
        raise SystemExit("No dataset with sampled_vids.json, video_captions.json, and vids/ found")
    dataset_dir = candidates[0]

sampled_path = dataset_dir / "sampled_vids.json"
captions_path = dataset_dir / "video_captions.json"
vids_dir = dataset_dir / "vids"

if not sampled_path.exists():
    raise SystemExit(f"Missing {sampled_path}")
if not captions_path.exists():
    raise SystemExit(f"Missing {captions_path}")
if not vids_dir.is_dir():
    raise SystemExit(f"Missing {vids_dir}")

sampled = json.loads(sampled_path.read_text())
captions = json.loads(captions_path.read_text())

if requested_video:
    video_id = requested_video
    if video_id not in sampled:
        raise SystemExit(f"Video '{video_id}' is not present in {sampled_path}")
    if video_id not in captions:
        raise SystemExit(f"Video '{video_id}' is not present in {captions_path}")
    if not (vids_dir / video_id).is_dir():
        raise SystemExit(f"Video directory '{vids_dir / video_id}' does not exist")
else:
    video_id = ""
    for candidate in sampled:
        if candidate in captions and (vids_dir / candidate).is_dir():
            video_id = candidate
            break
    if not video_id:
        raise SystemExit("Could not auto-select a video that exists in sampled_vids.json, video_captions.json, and vids/")

dst_dataset = fixture_root / dataset_dir.name
dst_vids_root = dst_dataset / "vids"
dst_vid_dir = dst_vids_root / video_id
dst_vids_root.mkdir(parents=True, exist_ok=True)

if dst_vid_dir.exists():
    shutil.rmtree(dst_vid_dir)
shutil.copytree(vids_dir / video_id, dst_vid_dir)

(dst_dataset / "sampled_vids.json").write_text(
    json.dumps({video_id: sampled[video_id]}, indent=2, ensure_ascii=False)
)
(dst_dataset / "video_captions.json").write_text(
    json.dumps({video_id: captions[video_id]}, indent=2, ensure_ascii=False)
)

selection_env.write_text(
    f"DATASET_NAME={dataset_dir.name}\n"
    f"VIDEO_ID={video_id}\n"
)
PY

source "$workdir/selection.env"

ln -s "$ROOT_DIR/prompts" "$workdir/prompts"
mkdir -p "$workdir/output"

exp_name="${EXP_NAME:-smoke_${DATASET_NAME}_${VIDEO_ID}_${timestamp}}"
log_file="$workdir/pipeline_${exp_name}.log"

cmd=(
  "$PYTHON_BIN"
  "$ROOT_DIR/pipeline.py"
  "imgs"
  "--seed" "$SEED"
  "--guidance-scale" "$GUIDANCE_SCALE"
  "--num-candidates" "$NUM_CANDIDATES"
  "--max-retries" "$MAX_RETRIES"
  "--stage" "$STAGE"
  "--exp-name" "$exp_name"
  "--vlm-port" "$VLLM_PORT"
  "--vlm-cuda-devices" "$VLLM_CUDA_DEVICES"
)

if [[ "$SKIP_METRICS" == "1" ]]; then
  cmd+=("--skip-metrics")
fi

if [[ "$FORCE" == "1" ]]; then
  cmd+=("--force")
fi

if [[ -n "${VLLM_BASE_URL:-}" ]]; then
  cmd+=("--vlm-base-url" "$VLLM_BASE_URL")
fi

echo "Smoke-test fixture"
echo "  workdir:    $workdir"
echo "  dataset:    $DATASET_NAME"
echo "  video_id:   $VIDEO_ID"
echo "  exp_name:   $exp_name"
echo "  log_file:   $log_file"
echo "  img_root:   $fixture_root"
echo "  candidates: $NUM_CANDIDATES"
echo "  retries:    $MAX_RETRIES"
echo "  stage:      $STAGE"
echo "  metrics:    $([[ "$SKIP_METRICS" == "1" ]] && echo skip || echo run)"
echo "  vllm mem:   $VLLM_GPU_MEMORY_UTILIZATION"
echo "  vllm wait:  $VLLM_STARTUP_TIMEOUT"

(
  cd "$workdir"
  export VLLM_GPU_MEMORY_UTILIZATION
  export VLLM_STARTUP_TIMEOUT
  if [[ -n "${HF_HOME:-}" ]]; then
    export HF_HOME
  fi
  "${cmd[@]}" |& tee "$log_file"
)

echo
echo "Done."
echo "Outputs: $workdir/output/$exp_name/$DATASET_NAME"
