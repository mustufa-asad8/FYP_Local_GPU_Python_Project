#!/usr/bin/env bash
set -euo pipefail

# Resolve the project root from this script so it can be launched from any directory.
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
# Isolate project dependencies and install the consolidated setup manifest.
"$PYTHON_BIN" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r setup/requirements.txt

# Keep CUDA wheel selection explicit because compatible builds depend on the host driver.
cat <<'END'

Python project dependencies installed.
For GPU training, install matching torch/torchvision from:
  https://pytorch.org/get-started/locally/
For InsightFace CUDA, install onnxruntime-gpu instead of onnxruntime.
Verify GPU providers with:
  python setup/gpu_check.py
Run the dashboard with:
  python main.py dashboard
END
