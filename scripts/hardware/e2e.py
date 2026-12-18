"""Re-run strong baselines on the same questions with independently loaded models."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import random
import sys
import time

from hardware.export import ROOT
from hardware.sweep import execute


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--until", type=datetime.fromisoformat, required=True)
    p.add_argument("--n", type=int, default=32)
    p.add_argument("--scenarios", nargs="+", choices=["sequential", "two-client"], default=["two-client"])
    p.add_argument("--fixed-output", action="store_true", help="control output length across GPU exports")
    p.add_argument("--ablation", type=Path, required=True)
    p.add_argument("--fixture", type=Path, required=True)
    a = p.parse_args()
    if a.until.tzinfo is None:
        p.error("timezone required")
    from hardware.comparisons import ablation, records
    from rag_common import load_questions
    chosen = {x["qid"] for x in load_questions("eval")[312:312+a.n]}
    if len(chosen) != a.n or chosen.intersection(r["qid"] for r in records(a.fixture)):
        raise ValueError("Held-out overlap or incomplete block")
    dev = ablation(a.ablation)
    eligible = [r for r in dev if r["strategy"].startswith("compact")
                and r["max_abs"] < 0.1 and r["matched"] == r["n"]]
    if not eligible:
        raise ValueError("No compact option preserved dev rankings")
    candidate = min(eligible, key=lambda r:r["mean_change_pct"])["strategy"]
    a.out.mkdir(exist_ok=False)
    (a.out / "selection.json").write_text(json.dumps(dict(candidate=candidate, dev=dev), indent=2))
    profile = ROOT / "results/phase2/corrected-placement/frozen.json"
    strategies = {"gpu": ["gpu"], "fixed": ["5-short-adaptive-raw"],
                  "policy": ["policy", "--profile", str(profile)], "compact": [candidate], "guarded": ["guarded"],
                  "group": ["gpu", "--llm-export", "i4s128"],
                  "head": ["gpu", "--llm-export", "i4full128"]}
    if a.fixed_output:
        strategies = {k: [*strategies[k], "--fixed-output"] for k in ("gpu","group","head")}
    with (a.out / "runs.ndjson").open("x") as status:
        for seed in (71, 72, 73):
            order = list(strategies)
            random.Random(seed).shuffle(order)
            for scenario in a.scenarios:
                for method in order:
                    name = f"{scenario}-{method}-{seed}"
                    budget = min(300, a.until.timestamp()-time.time()-20)
                    if budget < 40:
                        raise TimeoutError("Reservation ending")
                    cmd = [sys.executable, str(ROOT / "scripts/placement.py"), "--scenario", scenario,
                           "--split", "eval", "--n", str(a.n), "--offset", "312", "--seed", str(seed),
                           "--strategy", *strategies[method], "--out", str(a.out / (name+".ndjson"))]
                    print(datetime.now().isoformat(timespec="seconds"), name, flush=True)
                    rc = execute(cmd, a.out / (name+".log"), budget)
                    print(json.dumps(dict(name=name, code=rc, args=cmd[2:])), file=status, flush=True)
                    if rc:
                        raise RuntimeError(f"Check {name}.log")


if __name__ == "__main__":
    main()
