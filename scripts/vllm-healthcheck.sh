#!/usr/bin/env bash
set -euo pipefail

die() {
  printf 'error: %s\n' "$*" >&2
  exit 1
}

require_cmd() {
  command -v "$1" >/dev/null 2>&1 || die "Missing required command: $1"
}

normalize_base_url() {
  local raw="${1%/}"
  if [[ "$raw" == */v1 ]]; then
    printf '%s\n' "$raw"
  else
    printf '%s/v1\n' "$raw"
  fi
}

extract_model_ids() {
  grep -o '"id"[[:space:]]*:[[:space:]]*"[^"]*","object"[[:space:]]*:[[:space:]]*"model"' \
    | sed -E 's/.*"id"[[:space:]]*:[[:space:]]*"([^"]*)".*/\1/'
}

join_lines() {
  paste -sd ',' - | sed 's/,/, /g'
}

require_cmd curl

BASE_URL_INPUT="${1:-${VLLM_BASE_URL:-http://localhost:${VLLM_PORT:-8000}/v1}}"
BASE_URL="$(normalize_base_url "$BASE_URL_INPUT")"
MODELS_URL="${BASE_URL}/models"
TIMEOUT="${VLLM_HEALTHCHECK_TIMEOUT:-900}"
INTERVAL="${VLLM_HEALTHCHECK_INTERVAL:-5}"
EXPECTED_MODEL="${VLLM_EXPECTED_MODEL:-}"

deadline=$((SECONDS + TIMEOUT))
while (( SECONDS < deadline )); do
  if body="$(curl -fsS --max-time 5 "$MODELS_URL" 2>/dev/null)"; then
    model_ids="$(printf '%s\n' "$body" | extract_model_ids || true)"
    observed_models="$(printf '%s\n' "$model_ids" | sed '/^$/d' | join_lines || true)"
    [[ -n "$observed_models" ]] || observed_models="<none>"

    if [[ -n "$EXPECTED_MODEL" ]] && ! printf '%s\n' "$model_ids" | grep -Fx -- "$EXPECTED_MODEL" >/dev/null 2>&1; then
      printf 'error: vLLM reachable at %s but expected model is not served.\n' "$MODELS_URL" >&2
      printf 'expected model: %s\n' "$EXPECTED_MODEL" >&2
      printf 'observed models: %s\n' "$observed_models" >&2
      exit 1
    fi

    printf 'vLLM is ready: %s\n' "$MODELS_URL"
    if [[ -n "$model_ids" ]]; then
      printf 'served models: %s\n' "$observed_models"
    else
      printf 'response: %s\n' "$body"
    fi
    exit 0
  fi
  sleep "$INTERVAL"
done

die "Timed out after ${TIMEOUT}s waiting for ${MODELS_URL}"
