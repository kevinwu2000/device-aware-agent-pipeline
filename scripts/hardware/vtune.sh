#!/usr/bin/env bash
# Project-local install. VT_ROOT contains bin64/vtune and sdk. No kernel changes.
set -euo pipefail
: "${VT_ROOT:?}" "${OUT:?}" "${UNTIL:?}"
export PYTHONPATH="$PWD/scripts:${PYTHONPATH:-}"
V="$VT_ROOT/bin64/vtune"
mkdir "$OUT/vtune"
export ITT_GATE="$OUT/vtune/gate.so"
cc -x c -fPIC -shared -I"$VT_ROOT/sdk/include" - -x none "$VT_ROOT/sdk/lib64/libittnotify.a" -ldl -pthread -o "$ITT_GATE" <<'C'
#include <ittnotify.h>
void begin_region(void) { __itt_resume(); }
void end_region(void) { __itt_pause(); }
C
for spec in "decode idle i4scw" "decode npu i4scw" "prefill idle i4scw" "decode idle i4full" "decode idle i4s128" "decode idle i4full128" "decode idle fp16"; do
    read -r phase mode model <<< "$spec"
    tag="$phase-$mode-$model"
    left=$(( $(date -d "$UNTIL" +%s) - $(date +%s) - 30 ))
    (( left >= 180 )) || exit 124
    echo "$(date -Is) $tag"
    timeout -k 5 150 python -m hardware.collect "$OUT" "$phase" "$mode" "$model" > "$OUT/vtune/$tag.log" 2>&1
done
