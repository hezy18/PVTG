#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REQ_FILE="$ROOT_DIR/requirements/pipeline-runtime.txt"

NVIDIA_IMAGE="vllm/vllm-openai:v0.17.1"
ROCM_IMAGE="vllm/vllm-openai-rocm:v0.17.1"

HF_CACHE_DIR="${HF_CACHE_DIR:-$ROOT_DIR/.cache/huggingface}"
PIP_CACHE_DIR="${PIP_CACHE_DIR:-$ROOT_DIR/.cache/pip}"
APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-$ROOT_DIR/.cache/apptainer}"
APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-${TMPDIR:-/tmp}/$USER/thumbnail_generation/apptainer-tmp}"

die() {
  printf 'error: %s\n' "$*" >&2
  exit 1
}

require_cmd() {
  command -v "$1" >/dev/null 2>&1 || die "Missing required command: $1"
}

detect_backend() {
  if compgen -G "/dev/nvidia*" >/dev/null 2>&1 || command -v nvidia-smi >/dev/null 2>&1; then
    printf 'nvidia\n'
    return 0
  fi
  if [[ -e /dev/kfd ]]; then
    printf 'rocm\n'
    return 0
  fi
  die "Could not auto-detect a supported GPU backend. Set PIPELINE_GPU_BACKEND=nvidia or rocm."
}

require_cmd apptainer
[[ -f "$REQ_FILE" ]] || die "Requirements file not found: $REQ_FILE"

PIPELINE_GPU_BACKEND="${PIPELINE_GPU_BACKEND:-auto}"
if [[ "$PIPELINE_GPU_BACKEND" == "auto" ]]; then
  PIPELINE_GPU_BACKEND="$(detect_backend)"
fi

PIPELINE_GPU_IDS="${PIPELINE_GPU_IDS:-0}"

case "$PIPELINE_GPU_BACKEND" in
  nvidia)
    default_image="$NVIDIA_IMAGE"
    apptainer_gpu_flag="--nv"
    gpu_env=(
      "APPTAINERENV_CUDA_VISIBLE_DEVICES=$PIPELINE_GPU_IDS"
    )
    ;;
  rocm)
    default_image="$ROCM_IMAGE"
    apptainer_gpu_flag="--rocm"
    gpu_env=(
      "APPTAINERENV_HIP_VISIBLE_DEVICES=$PIPELINE_GPU_IDS"
      "APPTAINERENV_ROCR_VISIBLE_DEVICES=$PIPELINE_GPU_IDS"
    )
    ;;
  *)
    die "Unsupported PIPELINE_GPU_BACKEND='$PIPELINE_GPU_BACKEND'. Use nvidia, rocm, or auto."
    ;;
esac

PIPELINE_APPTAINER_IMAGE="${PIPELINE_APPTAINER_IMAGE:-$default_image}"
PIPELINE_ENV_DIR="${PIPELINE_ENV_DIR:-$ROOT_DIR/.apptainer/pipeline-${PIPELINE_GPU_BACKEND}-venv}"
PIPELINE_ENV_MOUNT="/opt/pipeline-${PIPELINE_GPU_BACKEND}-venv"

mkdir -p "$PIPELINE_ENV_DIR" "$HF_CACHE_DIR" "$PIP_CACHE_DIR" "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"

apptainer_env=(
  "APPTAINER_CACHEDIR=$APPTAINER_CACHEDIR"
  "APPTAINER_TMPDIR=$APPTAINER_TMPDIR"
  "APPTAINERENV_HF_HOME=/root/.cache/huggingface"
  "APPTAINERENV_PIP_CACHE_DIR=/root/.cache/pip"
  "APPTAINERENV_PIPELINE_ENV_MOUNT=$PIPELINE_ENV_MOUNT"
)

if [[ -n "${HF_TOKEN:-}" ]]; then
  apptainer_env+=(
    "APPTAINERENV_HF_TOKEN=$HF_TOKEN"
    "APPTAINERENV_HUGGING_FACE_HUB_TOKEN=$HF_TOKEN"
  )
fi

install_cmd=$(cat <<'EOF'
set -euo pipefail

if [[ -d "$PIPELINE_ENV_MOUNT" ]]; then
  if [[ ! -f "$PIPELINE_ENV_MOUNT/pyvenv.cfg" ]] || ! grep -q '^include-system-site-packages = true$' "$PIPELINE_ENV_MOUNT/pyvenv.cfg"; then
    find "$PIPELINE_ENV_MOUNT" -mindepth 1 -maxdepth 1 -exec rm -rf -- {} +
  fi
fi

if [[ ! -x "$PIPELINE_ENV_MOUNT/bin/python" ]]; then
  python3 -m venv --system-site-packages "$PIPELINE_ENV_MOUNT"
fi

"$PIPELINE_ENV_MOUNT/bin/python" -m pip install --upgrade 'pip<26.1' 'setuptools<80' wheel
"$PIPELINE_ENV_MOUNT/bin/python" -m pip install -r /workspace/requirements/pipeline-runtime.txt
EOF
)

exec env \
  "${apptainer_env[@]}" \
  "${gpu_env[@]}" \
  apptainer exec --cleanenv "$apptainer_gpu_flag" \
  --bind "$ROOT_DIR:/workspace:rw" \
  --bind "$PIPELINE_ENV_DIR:$PIPELINE_ENV_MOUNT:rw" \
  --bind "$HF_CACHE_DIR:/root/.cache/huggingface:rw" \
  --bind "$PIP_CACHE_DIR:/root/.cache/pip:rw" \
  --pwd /workspace \
  "docker://$PIPELINE_APPTAINER_IMAGE" \
  bash -lc "$install_cmd"
