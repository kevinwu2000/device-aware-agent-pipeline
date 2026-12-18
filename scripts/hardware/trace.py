"""Use ITT to exclude loading, warmup, prefills and aggressor setup from decode traces."""
import argparse
import ctypes
import os
from pathlib import Path

import numpy as np

from hardware.generation import inputs, prepare, prompt_ids, step
from hardware.meter import CLOCK, NPU, number, dump


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--phase", choices=["decode", "prefill"], default="decode")
    p.add_argument("--model", default="i4scw")
    p.add_argument("--mode", choices=["idle", "npu"], default="idle")
    a = p.parse_args()
    itt = ctypes.CDLL(os.environ["ITT_GATE"]) if os.environ.get("ITT_GATE") else None
    compiled, meta = prepare(a.model)
    req = compiled.create_infer_request()
    x = inputs(prompt_ids(1024, 1, 11))
    seq = [inputs(np.zeros((1, 1), dtype=np.int64), 1024+i) for i in range(96)]
    token = step(req, x)
    step(req, seq[0])
    req.reset_state()
    with a.output.open("x") as out:
        if a.phase == "decode":
            token = step(req, x)
        dump(out, phase=a.phase, model=a.model, mode=a.mode, runtime=meta)
        spans = []
        before = number(NPU / "npu_busy_time_us")
        if itt:
            itt.begin_region()
        for i in range(96 if a.phase == "decode" else 10):
            if a.phase == "decode":
                data = seq[i]
                data["input_ids"] = token
            else:
                req.reset_state()
                data = inputs(prompt_ids(1024, 1, 12+i))
            start = CLOCK()
            token = step(req, data)
            spans.append([start, CLOCK(), int(token[0, 0])])
        if itt:
            itt.end_region()
        after = number(NPU / "npu_busy_time_us")
        dump(out, steps=spans, npu_us=after-before if None not in (before, after) else None)


if __name__ == "__main__":
    main()
