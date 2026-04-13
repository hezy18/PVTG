#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROFILE_DIR="$ROOT_DIR/config/vllm/profiles"

NVIDIA_IMAGE="vllm/vllm-openai:v0.17.1"
ROCM_IMAGE="vllm/vllm-openai-rocm:v0.17.1"

usage() {
  cat <<'EOF'
Usage: scripts/vllm-launch.sh [-- extra vllm serve args]

Launch an external vLLM server from an official OCI image through Apptainer.

Environment:
  VLLM_GPU_BACKEND            auto | nvidia | rocm
  VLLM_PROFILE                smoke | qwen27b-bf16 | qwen27b-fp8
  VLLM_PORT                   API port, default 8000
  VLLM_GPU_IDS                Comma-separated GPU ids, default 0
  VLLM_TENSOR_PARALLEL_SIZE   Defaults to the number of GPU ids
  HF_CACHE_DIR                Host cache mount, default <repo>/.cache/huggingface
  HF_TOKEN                    Required Hugging Face token
EOF
}

die() {
  printf 'error: %s\n' "$*" >&2
  exit 1
}

resolve_hf_token() {
  local token=""
  local token_file=""

  if [[ -n "${HF_TOKEN:-}" ]]; then
    printf '%s\n' "$HF_TOKEN"
    return 0
  fi
  if [[ -n "${HUGGING_FACE_HUB_TOKEN:-}" ]]; then
    printf '%s\n' "$HUGGING_FACE_HUB_TOKEN"
    return 0
  fi

  for token_file in \
    "${HF_TOKEN_PATH:-}" \
    "${HF_HOME:-$HOME/.cache/huggingface}/token" \
    "$HOME/.huggingface/token"; do
    [[ -n "$token_file" ]] || continue
    if [[ -f "$token_file" ]]; then
      token="$(tr -d '[:space:]' < "$token_file")"
      if [[ -n "$token" ]]; then
        printf '%s\n' "$token"
        return 0
      fi
    fi
  done

  return 1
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
  die "Could not auto-detect a supported GPU backend. Set VLLM_GPU_BACKEND=nvidia or rocm."
}

count_csv_items() {
  local csv="${1:-}"
  local item=""
  local count=0
  local entries=()

  IFS=',' read -r -a entries <<< "$csv"
  for item in "${entries[@]}"; do
    item="${item//[[:space:]]/}"
    if [[ -n "$item" ]]; then
      count=$((count + 1))
    fi
  done

  (( count > 0 )) || die "VLLM_GPU_IDS must contain at least one GPU id."
  printf '%s\n' "$count"
}

check_port_free() {
  local port="$1"
  if ! command -v ss >/dev/null 2>&1; then
    return 0
  fi
  if ss -ltn "( sport = :${port} )" 2>/dev/null | grep -q LISTEN; then
    die "Port ${port} is already in use. Stop the existing service or choose another VLLM_PORT."
  fi
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

require_cmd apptainer

VLLM_GPU_BACKEND="${VLLM_GPU_BACKEND:-auto}"
if [[ "$VLLM_GPU_BACKEND" == "auto" ]]; then
  VLLM_GPU_BACKEND="$(detect_backend)"
fi

case "$VLLM_GPU_BACKEND" in
  nvidia|rocm) ;;
  *)
    die "Unsupported VLLM_GPU_BACKEND='${VLLM_GPU_BACKEND}'. Use 'auto', 'nvidia', or 'rocm'."
    ;;
esac

default_profile="qwen27b-bf16"
if [[ "$VLLM_GPU_BACKEND" == "rocm" ]]; then
  default_profile="qwen27b-fp8"
fi

VLLM_PROFILE="${VLLM_PROFILE:-$default_profile}"
profile_file="$PROFILE_DIR/${VLLM_PROFILE}.env"
[[ -f "$profile_file" ]] || die "Profile not found: $profile_file"

declare -A profile_env_overrides=()
while IFS='=' read -r name value; do
  if [[ "$name" == VLLM_* ]]; then
    profile_env_overrides["$name"]="$value"
  fi
done < <(env)

set -a
source "$profile_file"
set +a

for name in "${!profile_env_overrides[@]}"; do
  printf -v "$name" '%s' "${profile_env_overrides[$name]}"
  export "$name"
done

VLLM_PORT="${VLLM_PORT:-8000}"
VLLM_HOST="${VLLM_HOST:-0.0.0.0}"
VLLM_GPU_IDS="${VLLM_GPU_IDS:-0}"
VLLM_TENSOR_PARALLEL_SIZE="${VLLM_TENSOR_PARALLEL_SIZE:-$(count_csv_items "$VLLM_GPU_IDS")}"
VLLM_WORKSPACE_DIR="${VLLM_WORKSPACE_DIR:-$ROOT_DIR}"
HF_CACHE_DIR="${HF_CACHE_DIR:-$ROOT_DIR/.cache/huggingface}"
APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-$ROOT_DIR/.cache/apptainer}"
APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-${TMPDIR:-/tmp}/$USER/thumbnail_generation/apptainer-tmp}"

HF_TOKEN="$(resolve_hf_token || true)"
[[ -n "$HF_TOKEN" ]] || die "No Hugging Face token found. Set HF_TOKEN or HUGGING_FACE_HUB_TOKEN, or run 'huggingface-cli login'."
[[ -d "$VLLM_WORKSPACE_DIR" ]] || die "Workspace directory does not exist: $VLLM_WORKSPACE_DIR"

mkdir -p "$HF_CACHE_DIR" "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
check_port_free "$VLLM_PORT"

case "$VLLM_GPU_BACKEND" in
  nvidia)
    apptainer_gpu_flag="--nv"
    image="$NVIDIA_IMAGE"
    gpu_env=(
      "APPTAINERENV_CUDA_VISIBLE_DEVICES=$VLLM_GPU_IDS"
    )
    ;;
  rocm)
    apptainer_gpu_flag="--rocm"
    image="$ROCM_IMAGE"
    gpu_env=(
      "APPTAINERENV_HIP_VISIBLE_DEVICES=$VLLM_GPU_IDS"
      "APPTAINERENV_ROCR_VISIBLE_DEVICES=$VLLM_GPU_IDS"
    )
    ;;
esac

serve_args=(
  serve "$VLLM_MODEL"
  --host "$VLLM_HOST"
  --port "$VLLM_PORT"
  --tensor-parallel-size "$VLLM_TENSOR_PARALLEL_SIZE"
  --gpu-memory-utilization "$VLLM_GPU_MEMORY_UTILIZATION"
)

if [[ -n "${VLLM_MAX_MODEL_LEN:-}" ]]; then
  serve_args+=(--max-model-len "$VLLM_MAX_MODEL_LEN")
fi
if [[ "${VLLM_ENABLE_PREFIX_CACHING:-0}" == "1" ]]; then
  serve_args+=(--enable-prefix-caching)
fi
if [[ -n "${VLLM_REASONING_PARSER:-}" ]]; then
  serve_args+=(--reasoning-parser "$VLLM_REASONING_PARSER")
fi
if [[ -n "${VLLM_DTYPE:-}" && "${VLLM_DTYPE}" != "auto" ]]; then
  serve_args+=(--dtype "$VLLM_DTYPE")
fi

profile_extra_args=()
if [[ -n "${VLLM_EXTRA_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  profile_extra_args=( $VLLM_EXTRA_ARGS )
fi

forwarded_args=("$@")
if [[ "${forwarded_args[0]:-}" == "--" ]]; then
  forwarded_args=("${forwarded_args[@]:1}")
fi

apptainer_env=(
  "APPTAINER_CACHEDIR=$APPTAINER_CACHEDIR"
  "APPTAINER_TMPDIR=$APPTAINER_TMPDIR"
  "APPTAINERENV_HF_HOME=/root/.cache/huggingface"
  "APPTAINERENV_HF_TOKEN=$HF_TOKEN"
  "APPTAINERENV_HUGGING_FACE_HUB_TOKEN=$HF_TOKEN"
)
apptainer_env+=("${gpu_env[@]}")

launch_cmd=(
  apptainer exec
  --cleanenv
  "$apptainer_gpu_flag"
  --bind "$VLLM_WORKSPACE_DIR:/workspace"
  --bind "$HF_CACHE_DIR:/root/.cache/huggingface"
  --pwd /workspace
  "docker://$image"
  vllm
)
launch_cmd+=("${serve_args[@]}")
launch_cmd+=("${profile_extra_args[@]}")
launch_cmd+=("${forwarded_args[@]}")

printf 'Launching vLLM via Apptainer\n'
printf '  backend:      %s\n' "$VLLM_GPU_BACKEND"
printf '  profile:      %s\n' "$VLLM_PROFILE"
printf '  model:        %s\n' "$VLLM_MODEL"
printf '  port:         %s\n' "$VLLM_PORT"
printf '  gpu ids:      %s\n' "$VLLM_GPU_IDS"
printf '  base url:     http://localhost:%s/v1\n' "$VLLM_PORT"
printf '\n'

exec env "${apptainer_env[@]}" "${launch_cmd[@]}"
