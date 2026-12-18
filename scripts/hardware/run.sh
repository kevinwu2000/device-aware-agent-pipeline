#!/usr/bin/env bash
# Run from the repository root after activating the configured environment.
set -euo pipefail
: "${UNTIL:?Specify the end of the machine reservation with its UTC offset}"
source scripts/hardware/environment.sh
python -c 'from datetime import datetime; import sys; d=datetime.fromisoformat(sys.argv[1]); assert d.tzinfo is not None and d.timestamp()>datetime.now().timestamp()+60' "$UNTIL"
OUT="$(python -c 'from rag_common import new_run_dir; print(new_run_dir("hardware"))')"
test -n "$OUT" && test -d "$OUT" || exit 1
export OUT
export FIXTURE="$OUT/fixture.ndjson"
echo "Saving under $OUT"
cp -r scripts config.yaml phase2_profile.json "$OUT/"
mkdir -p "$OUT/results/phase2/corrected-placement"
cp results/phase2/corrected-placement/frozen.json "$OUT/results/phase2/corrected-placement/"
python -m pip freeze > "$OUT/packages.txt"
git rev-parse HEAD > "$OUT/revision.txt"
run() {
    local seconds=$(( $(date -d "$UNTIL" +%s) - $(date +%s) - 30 ))
    ((seconds > 30)) || exit 124
    timeout -k 8 "$seconds" "$@"
}
run python -m hardware.meter > "$OUT/inventory.json"
run python -m hardware.export fp16 int8 i4scw i4acw i4s128 i4a128 i4s64 i4a64 i4full i4full128
python - <<'PY' > "$OUT/export.json"
import json
from hardware.export import FORMATS, weights
print(json.dumps({tag: json.loads((weights(tag)/"export.json").read_text()) for tag in FORMATS},indent=2))
PY
run python -m hardware.ceilings "$OUT/reference.ndjson"
run python -m hardware.generation "$OUT/scale.ndjson" --reps 7 --sweep --steps 32
for round in 0 1 2; do
    run python -m hardware.generation "$OUT/paired-$round.ndjson" --round "$round" --reps 3 --steps 96 \
        --modes idle npu npu_half stream cache tokenize
done
fail=0
bash scripts/hardware/stages.sh || fail=1
bash scripts/hardware/extra.sh || fail=1
bash scripts/hardware/confirm.sh || fail=1
run python -m hardware.e2e "$OUT/sequential" --scenarios sequential --ablation "$OUT/ablate.ndjson" \
    --fixture "$FIXTURE" --until "$UNTIL" || fail=1
run python -m hardware.e2e "$OUT/fixed-output" --fixed-output --ablation "$OUT/ablate.ndjson" \
    --fixture "$FIXTURE" --until "$UNTIL" || fail=1
run python -m hardware.verify "$OUT" > "$OUT/verification.json" || fail=1
exit "$fail"
