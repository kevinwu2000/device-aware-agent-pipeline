#!/usr/bin/env bash
# Run with a fresh output directory, absolute path and explicit slot end.
set -eu
: "${OUT:?}" "${UNTIL:?}"
export PYTHONPATH="$PWD/scripts:${PYTHONPATH:-}"
run() {
    local seconds=$(( $(date -d "$UNTIL" +%s) - $(date +%s) - 30 ))
    ((seconds > 30)) || exit 124
    echo "$(date -Is) $*"
    timeout -k 8 "$seconds" "$@"
}
run python -m hardware.quant "$OUT/fixture.ndjson" --freeze 48
for d in GPU NPU split CPU; do
    extra=()
    if [ "$d" != GPU ]; then extra=(--batches 20); fi
    run python -m hardware.encoders "$OUT/enc-$d.ndjson" --device "$d" "${extra[@]}" --reps 12
    run python -m hardware.encoders "$OUT/profile-$d.ndjson" --device "$d" "${extra[@]}" --profile --reps 2
done
run python -m hardware.sweep "$OUT" --until "$UNTIL" --stages quant profiles compat
