#!/usr/bin/env bash
set -euo pipefail
: "${R:?}" "${UNTIL:?}"
python -B -m serving.design "$R" matrix
python -Bu -m serving.campaign "$R" screen --until "$UNTIL" --plan "$R/screen.json"
python -B -m serving.design "$R" screen
python -B -m serving.supplement "$R"
python -B -m serving.controls "$R"
python -Bu -m serving.campaign "$R" test --until "$UNTIL" --plan "$R/test.json"
python -Bu -m serving.campaign "$R" cpu --until "$UNTIL" --plan "$R/cpu.json"
python -Bu -m serving.campaign "$R" load --until "$UNTIL" --plan "$R/load.json"
python -Bu -m serving.campaign "$R" controls --until "$UNTIL" --plan "$R/controls.json"
python -B -m serving.capacity "$R"
python -Bu -m serving.campaign "$R" capacity --until "$UNTIL" --plan "$R/capacity.json"
