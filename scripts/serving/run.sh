#!/usr/bin/env bash
# From a project snapshot with the lab venv active. No package installation.
set -euo pipefail
: "${R:?Set R to a new team run folder}" "${UNTIL:?Set UNTIL to an ISO timestamp with time zone}"
source scripts/hardware/environment.sh
python - "$UNTIL" <<'PY'
from datetime import datetime
import sys,time
end=datetime.fromisoformat(sys.argv[1])
if end.tzinfo is None or end.timestamp()-time.time()<180:
    raise SystemExit('Need a future, timezone-aware reservation deadline')
PY
mkdir -p "$TMPDIR"
mkdir "$R"
mkdir "$R/serve"
cp -R scripts config.yaml phase2_profile.json "$R/serve/"
mkdir -p "$R/serve/results/phase2/corrected-placement" "$R/serve/results/integrated"
cp results/phase2/corrected-placement/{frozen.json,cohort-ids.csv} "$R/serve/results/phase2/corrected-placement/"
cp results/phase2/{nov29,dec02}-cohort-ids.csv "$R/serve/results/phase2/"
cp results/integrated/{PLAN.md,selected.json} "$R/serve/results/integrated/"
cd "$R/serve"
export PYTHONPATH="$T/lib:$PWD/scripts"
remaining=$(( $(date -d "$UNTIL" +%s) - $(date +%s) - 30 ))
python -m pip freeze > "$R/packages.txt"
timeout -k 5s "$remaining" python -B scripts/placement_cohort.py --n 144 --seed 2911217 \
  --exclude results/phase2/nov29-cohort-ids.csv --exclude results/phase2/dec02-cohort-ids.csv \
  --exclude results/phase2/corrected-placement/cohort-ids.csv --out "$R/cohort"
python - "$R" <<'PY'
import json, pathlib, sys
r=pathlib.Path(sys.argv[1])
q=[json.loads(x) for x in (r/'cohort/questions.jsonl').read_text().splitlines()]
(r/'ids.json').write_text(json.dumps([x['qid'] for x in q],indent=2)+'\n')
PY
(cd "$R" && sha256sum cohort/* > cohort.sha256)
python -Bu -m serving.campaign "$R" matrix --until "$UNTIL"
bash scripts/serving/advance.sh
remaining=$(( $(date -d "$UNTIL" +%s) - $(date +%s) - 30 ))
((remaining>0)) || exit 124
timeout -k 5s "$remaining" python -B -m serving.check_answer "$R"
python -B -m serving.cpu_repeat "$R"
python -Bu -m serving.campaign "$R" cpu-repeat --until "$UNTIL" --plan "$R/cpu-repeat.json"
python -B -m serving.fixed "$R"
python -Bu -m serving.campaign "$R" fixed --until "$UNTIL" --plan "$R/fixed.json"
