#!/usr/bin/env bash
# Additional intervention experiments. Each writes to its own previously unused path.
set -eu
: "${OUT:?}" "${UNTIL:?}" "${FIXTURE:?}"
run() {
    local seconds=$(( $(date -d "$UNTIL" +%s) - $(date +%s) - 30 ))
    ((seconds > 30)) || exit 124
    echo "$(date -Is) $*"
    timeout -k 8 "$seconds" "$@"
}
fail=0
run bash scripts/hardware/vtune.sh || { echo "VTune failed" >&2; fail=1; }
run bash scripts/hardware/timelines.sh || { echo "Timeline export failed" >&2; fail=1; }
run python -m hardware.ablate "$OUT/ablate.ndjson" || { echo "Ablation failed" >&2; fail=1; }
run python -m hardware.checks "$OUT/checks.ndjson" --fixture "$FIXTURE" || { echo "Check failed" >&2; fail=1; }
for seed in 0 1 2; do
    order="i4scw i4full i4s128 i4full128"
    if (( seed == 1 )); then order="i4full128 i4s128 i4full i4scw"; fi
    for name in $order; do
        extra=()
        if (( seed == 0 )); then extra=(--fixture "$FIXTURE"); fi
        run python -m hardware.quant "$OUT/head-$name-$seed.ndjson" --model "$name" --round "$seed" --stress "${extra[@]}"
    done
done
# Calibrate task-level CPU counters separately from wall-time trials.
for mode in idle npu; do
    run perf stat -x , -e task-clock,context-switches,cpu-migrations,cycles,instructions,cache-references,cache-misses \
        -o "$OUT/perf-$mode.csv" -- python -m hardware.generation "$OUT/perf-$mode.ndjson" \
        --reps 3 --steps 64 --modes "$mode"
done
run python -m hardware.e2e "$OUT/e2e" --ablation "$OUT/ablate.ndjson" --fixture "$FIXTURE" --until "$UNTIL"
exit "$fail"
