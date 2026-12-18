#!/usr/bin/env bash
# VTune writes the timeline report to stdout, even with -report-output.
set -euC
: "${OUT:?}" "${VT_ROOT:?}"
for path in "$OUT"/vtune/decode-* "$OUT"/vtune/prefill-*; do
    [ -d "$path" ] || continue
    name="$(basename "$path")"
    "$VT_ROOT/bin64/vtune" -report timeline -r "$path" -report-knob column-by=GPUComputeTaskTime \
        -format csv -csv-delimiter comma > "$OUT/timeline-$name.csv"
done
