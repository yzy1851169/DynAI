#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HBF_DIR="$(cd "$DIR/.." && pwd)"
ASTRA="$(cd "$HBF_DIR/../../astra-sim-alibabacloud" && pwd)"
PYTHON="${PYTHON:-python3}"
PY_INC="$("$PYTHON" -c "import sysconfig; print(sysconfig.get_path('include'))")"
EXT_SUFFIX="$("$PYTHON" -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")"
OUT="$HBF_DIR/_dataflow_replay_cpp${EXT_SUFFIX}"
TMP="$(mktemp "${OUT}.XXXXXX")"
trap 'rm -f "$TMP"' EXIT

g++ -O3 -std=c++17 -shared -fPIC -Wall -Wextra -Werror \
  -I"$PY_INC" -I"$DIR" -I"$ASTRA" \
  "$DIR/dataflow_replay_core.cc" \
  "$DIR/dataflow_compile.cc" \
  "$DIR/dataflow_replay_py.cc" \
  "$ASTRA/astra-sim/system/memory/HbmCalibratedModel.cc" \
  -o "$TMP"

chmod 755 "$TMP"
mv -f "$TMP" "$OUT"
echo "Built $OUT"
