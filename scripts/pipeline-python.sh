#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

die() {
  printf 'error: %s\n' "$*" >&2
  exit 1
}

runtime="${PIPELINE_RUNTIME:-auto}"

case "$runtime" in
  apptainer)
    exec "$ROOT_DIR/scripts/pipeline-apptainer-python.sh" "$@"
    ;;
  venv)
    [[ -x "$ROOT_DIR/.venv/bin/python" ]] || die "Missing local virtualenv python: $ROOT_DIR/.venv/bin/python"
    exec "$ROOT_DIR/.venv/bin/python" "$@"
    ;;
  uv)
    command -v uv >/dev/null 2>&1 || die "uv is not installed but PIPELINE_RUNTIME=uv was requested"
    exec uv run python "$@"
    ;;
  system)
    if command -v python3 >/dev/null 2>&1; then
      exec python3 "$@"
    fi
    command -v python >/dev/null 2>&1 || die "No system python interpreter found"
    exec python "$@"
    ;;
  auto)
    if [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
      exec "$ROOT_DIR/.venv/bin/python" "$@"
    fi
    if command -v uv >/dev/null 2>&1; then
      exec uv run python "$@"
    fi
    if command -v python3 >/dev/null 2>&1; then
      exec python3 "$@"
    fi
    command -v python >/dev/null 2>&1 || die "Could not find a usable Python runtime"
    exec python "$@"
    ;;
  *)
    die "Unsupported PIPELINE_RUNTIME='$runtime'. Use auto, venv, uv, system, or apptainer."
    ;;
esac
