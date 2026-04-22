#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${VLLM_RUNTIME:-local}" == "apptainer" ]]; then
  exec "$ROOT_DIR/scripts/vllm-launch.sh" "$@"
fi

PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/scripts/pipeline-python.sh}"

detect_backend() {
  if compgen -G "/dev/nvidia*" >/dev/null 2>&1 || command -v nvidia-smi >/dev/null 2>&1; then
    printf 'nvidia\n'
    return 0
  fi
  if [[ -e /dev/kfd ]]; then
    printf 'rocm\n'
    return 0
  fi
  printf 'cpu\n'
}

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3.5-27B}"
PORT="${PORT:-8000}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.85}"
DTYPE="${DTYPE:-bfloat16}"
GPU_BACKEND="${VLLM_GPU_BACKEND:-auto}"

if [[ "$GPU_BACKEND" == "auto" ]]; then
  GPU_BACKEND="$(detect_backend)"
fi

tp_size="$(awk -F',' '{print NF}' <<<"$CUDA_VISIBLE_DEVICES")"

cmd=(
  "$PYTHON_BIN" -m vllm.entrypoints.cli.main serve "$MODEL_ID"
  --port "$PORT"
  --tensor-parallel-size "$tp_size"
  --max-model-len 32768
  --reasoning-parser qwen3
  --enable-prefix-caching
  --gpu_memory_utilization "$GPU_MEMORY_UTILIZATION"
)

if [[ -n "$DTYPE" ]]; then
  cmd+=(--dtype "$DTYPE")
fi

case "$GPU_BACKEND" in
  rocm)
    exec env HIP_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" ROCR_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" "${cmd[@]}"
    ;;
  *)
    exec env CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" "${cmd[@]}"
    ;;
esac
