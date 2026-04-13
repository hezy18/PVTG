#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/scripts/pipeline-python.sh}"

usage() {
  cat <<'EOF'
Usage: ./run_pipeline.sh <img_dir> [pipeline args]

Examples:
  ./run_pipeline.sh imgs/original_dataset/Tiktok --exp-name thumbnail_demo
  ./run_pipeline.sh imgs/UserStudy --exp-name userstudy_run --auto-intensity
EOF
}

if [[ $# -lt 1 ]]; then
  usage >&2
  exit 1
fi

exec "$PYTHON_BIN" "$ROOT_DIR/pipeline.py" "$@"
