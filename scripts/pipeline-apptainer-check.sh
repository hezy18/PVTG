#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/scripts/pipeline-apptainer-python.sh}"

"$PYTHON_BIN" - <<'PY'
import diffusers
import lpips
import openai
import PIL
import piq
import torch
import torchmetrics
import transformers

try:
    from torchmetrics.multimodal import CLIPImageQualityAssessment
except ImportError:
    from torchmetrics.image import CLIPImageQualityAssessment

print("=== Pipeline Runtime Check ===")
print(f"torch: {torch.__version__}")
print(f"diffusers: {diffusers.__version__}")
print(f"transformers: {transformers.__version__}")
print(f"torchmetrics: {torchmetrics.__version__}")
print(f"piq: {piq.__version__}")
print(f"openai: {openai.__version__}")
print(f"Pillow: {PIL.__version__}")
print(f"clip_iqa_class: {CLIPImageQualityAssessment.__module__}.{CLIPImageQualityAssessment.__name__}")
print(f"cuda_available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"device: {torch.cuda.get_device_name(0)}")
PY

"$PYTHON_BIN" "$ROOT_DIR/pipeline.py" --help >/dev/null
printf 'pipeline.py imports verified\n'
