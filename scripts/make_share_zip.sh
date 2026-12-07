#!/usr/bin/env bash
# Pack this folder for the GPU machine as detfly_autouav.zip (top folder: detfly_autouav/).
#
#   bash scripts/make_share_zip.sh               # code only (a few hundred KB)
#   bash scripts/make_share_zip.sh --with-data   # also data/detfly (prepared Det-Fly, a few GB)
#
# The zip is written next to this folder. Raw data, the D-FINE checkout, training
# outputs and old result zips are never included.
set -euo pipefail
PKG="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$(dirname "$PKG")/detfly_autouav.zip"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
ln -s "$PKG" "$STAGE/detfly_autouav"

EXCLUDES=(
  "detfly_autouav/D-FINE/*" "detfly_autouav/output/*" "detfly_autouav/detfly_raw/*"
  "detfly_autouav/runs/*" "detfly_autouav/results_to_send*.zip" "*/__pycache__/*" "*.DS_Store"
)
if [ "${1:-}" != "--with-data" ]; then
  EXCLUDES+=("detfly_autouav/data/*")
fi

rm -f "$OUT"
(cd "$STAGE" && zip -qr "$OUT" detfly_autouav -x "${EXCLUDES[@]}")
echo "Wrote $OUT ($(du -h "$OUT" | cut -f1))"
unzip -l "$OUT" | tail -1
