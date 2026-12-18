"""Run isolated trials, including NPU compatibility failures, under a hard deadline."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time

from hardware.export import BASES


def matrix(stage):
    variants = list(BASES)
    if stage == "quant":
        for seed in range(3):
            names = variants.copy()
            random.Random(291+seed).shuffle(names)
            for name in names:
                args = ["--model", name, "--round", str(seed), "--stress"]
                if seed == 0:
                    args += ["--fixture", "fixture.ndjson"]
                yield f"gpu-{name}-{seed}", "quant", args
        yield "cpu", "quant", ["--device", "CPU", "--reps", "3"]
    elif stage == "compat":
        for name in variants:
            yield f"npu-{name}", "quant", ["--device", "NPU", "--model", name,
                                         "--lengths", "256", "--reps", "2"]
    elif stage == "profiles":
        for name in variants:
            yield f"ops-{name}", "generation", ["--model", name, "--profile", "--reps", "1",
                                                 "--steps", "16"]
            yield f"direct-{name}", "generation", ["--model", name, "--reps", "5", "--steps", "32"]
    else:
        raise ValueError(stage)


def execute(cmd, log, seconds):
    with log.open("x") as handle:
        proc = subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return proc.wait(timeout=seconds)
        except BaseException as e:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            if isinstance(e, subprocess.TimeoutExpired):
                return 124
            raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--until", type=datetime.fromisoformat, required=True)
    p.add_argument("--stages", nargs="+", choices=["quant", "compat", "profiles"], required=True)
    a = p.parse_args()
    if a.until.tzinfo is None:
        p.error("--until needs a timezone")
    os.chdir(a.out)
    failures = []
    for stage in a.stages:
        with Path(stage + "-status.ndjson").open("x") as status:
            for label, module, args in matrix(stage):
                budget = min(300, a.until.timestamp()-time.time()-15)
                if budget < 30:
                    raise TimeoutError("Deadline reached")
                cmd = [sys.executable, "-m", "hardware."+module, label+".ndjson", *args]
                t = time.time()
                print(datetime.now().isoformat(timespec="seconds"), label, flush=True)
                rc = execute(cmd, Path(label + ".log"), budget)
                print(json.dumps(dict(name=label, cmd=cmd[1:], code=rc, duration=time.time()-t)),
                      file=status, flush=True)
                if rc:
                    # The compile probe is itself an experiment. Preserve stack logs for known
                    # unsupported exports, and still reject unrelated failures or timeouts.
                    expected = stage == "compat" and label in ("npu-i4a64", "npu-i4a128")
                    if expected and rc == 1 and "ZE_RESULT_ERROR_INVALID_ARGUMENT" in Path(label+".log").read_text():
                        print("Unsupported on this driver:", label, flush=True)
                    else:
                        failures.append(label)
    if failures:
        raise SystemExit("Check failed trials: " + ", ".join(failures))


if __name__ == "__main__":
    main()
