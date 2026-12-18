"""Launch only the targeted GPU process under VTune. Run NPU work as a sibling."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from hardware.generation import competitor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("phase")
    parser.add_argument("mode")
    parser.add_argument("model")
    a = parser.parse_args()
    tag = f"{a.phase}-{a.mode}-{a.model}"
    result = a.out / "vtune" / tag
    vt = str(Path(os.environ["VT_ROOT"]) / "bin64/vtune")
    with competitor(a.mode) as stats:
        subprocess.run([vt, "-collect", "gpu-hotspots", "-start-paused", "-mrte-mode=native",
                        "-knob", "dump-compute-task-binaries=false", "-result-dir", str(result), "--",
                        sys.executable, "-m", "hardware.trace", str(a.out / f"trace-{tag}.ndjson"),
                        "--phase", a.phase, "--model", a.model, "--mode", a.mode], check=True)
    print(json.dumps(stats))
    subprocess.run([vt, "-report", "hotspots", "-group-by", "computing-task", "-format", "csv",
                    "-csv-delimiter", "comma", "-r", str(result), "-report-output",
                    str(a.out / f"kernels-{tag}.csv")], check=True)


if __name__ == "__main__":
    main()
