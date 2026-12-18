#!/usr/bin/env bash
# Profile the compressed projection, the full-layer exports and the fixed padding guard.
set -eu
: "${OUT:?}" "${UNTIL:?}"
run() {
    local seconds=$(( $(date -d "$UNTIL" +%s) - $(date +%s) - 30 ))
    ((seconds > 30)) || exit 124
    echo "$(date -Is) $*"
    timeout -k 8 "$seconds" "$@"
}
run python -m hardware.projection "$OUT/projection.ndjson"
for model in i4full i4full128; do
    run python -m hardware.generation "$OUT/direct-$model.ndjson" --model "$model" --reps 5 --steps 32
    run python -m hardware.generation "$OUT/ops-$model.ndjson" --model "$model" --profile --reps 1 --steps 16
done
run python -m hardware.ablate "$OUT/confirm.ndjson" --confirm
for mode in shared reversed; do
    run python -m hardware.ablate "$OUT/confirm-$mode.ndjson" --confirm --instances "$mode"
done
