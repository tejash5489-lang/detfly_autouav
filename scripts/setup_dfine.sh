#!/usr/bin/env bash
# Get the official D-FINE code at a fixed commit and add our modules and configs to it.
#
#   bash scripts/setup_dfine.sh [DFINE_DIR] [DATA_DIR]
#
#   DFINE_DIR  where to put the D-FINE checkout   (default: ./D-FINE next to this package)
#   DATA_DIR   the prepared Det-Fly folder         (default: ./data/detfly next to this package)
#
# Set SKIP_PIP=1 to skip installing Python packages. Safe to run more than once.
set -euo pipefail

PKG="$(cd "$(dirname "$0")/.." && pwd)"
DFINE_DIR="${1:-$PKG/D-FINE}"
DATA_DIR="${2:-$PKG/data/detfly}"
COMMIT=956d1709314c2c6a4df6f34de232054578a7449f   # D-FINE main, 19 Aug 2026

if [ ! -d "$DFINE_DIR/.git" ]; then
  git clone https://github.com/Peterande/D-FINE.git "$DFINE_DIR"
fi
git -C "$DFINE_DIR" checkout -q "$COMMIT"
echo "D-FINE at $(git -C "$DFINE_DIR" rev-parse --short HEAD) in $DFINE_DIR"

if [ "${SKIP_PIP:-0}" != "1" ]; then
  # Keep the machine's own CUDA build of torch/torchvision; install the rest.
  grep -v -E '^(torch|torchvision)([<>=!~ ]|$)' "$DFINE_DIR/requirements.txt" > "$DFINE_DIR/.req_no_torch.txt"
  python -m pip install -q -r "$DFINE_DIR/.req_no_torch.txt"
  # pycocotools: torchvision's CocoDetection needs it but D-FINE's list leaves it out.
  python -m pip install -q pycocotools onnx onnxruntime
fi

# Our modules go next to D-FINE's own model code and are registered on import.
cp "$PKG"/dfine_ext/sr_branch.py "$PKG"/dfine_ext/mkcd_fpn.py "$DFINE_DIR/src/zoo/dfine/"
INIT="$DFINE_DIR/src/zoo/dfine/__init__.py"
grep -q "sr_branch" "$INIT" || cat >> "$INIT" <<'EOF'

# Added by setup_dfine.sh (AutoUAVFormer-style extensions)
from .sr_branch import DFINESR, DFINECriterionSR
from .mkcd_fpn import HybridEncoderMKCD
EOF

mkdir -p "$DFINE_DIR/configs/dfine/detfly"
cp "$PKG"/configs/*.yml "$DFINE_DIR/configs/dfine/detfly/"
cp "$PKG"/scripts/evaluate.py "$PKG"/scripts/export_onnx.py "$PKG"/scripts/smoke_test.py "$DFINE_DIR/tools/"

mkdir -p "$DFINE_DIR/data"
if [ -d "$DATA_DIR" ]; then
  ln -sfn "$(cd "$DATA_DIR" && pwd)" "$DFINE_DIR/data/detfly"
  echo "Linked $DFINE_DIR/data/detfly -> $DATA_DIR"
else
  echo "NOTE: $DATA_DIR does not exist yet. Prepare Det-Fly, then run this script again to link it."
fi
echo "Setup done."
