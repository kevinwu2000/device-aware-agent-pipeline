"""Run the corrected-placement sweep and freeze workload-specific and fixed rules."""
import argparse
import csv
import json
import random
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from compare_placement import FIXED, MODES, read_trial, summarize
from placement import PROFILE

STRATEGIES = (*FIXED, "npu")
HERE = Path(__file__).resolve().parent


def choose(dev, results, run_name):
    lookup = {(r["mode"], r["strategy"], r["seed"]): r for r in dev}
    board = {}
    for mode in MODES:
        for tag in STRATEGIES:
            pairs = [(lookup[mode, tag, seed], lookup[mode, "gpu", seed]) for seed in (31, 32)]
            recall = statistics.mean(row["recall"] - ref["recall"] for row, ref in pairs)
            f1 = statistics.mean(row["f1"] - ref["f1"] for row, ref in pairs)
            p95 = statistics.mean(row["p95_ms"] / ref["p95_ms"] for row, ref in pairs)
            board[mode, tag] = dict(relative_p95=p95, recall_delta=recall, f1_delta=f1,
                                    eligible=recall >= -.010000001 and f1 >= -.020000001)

    candidates = [tag for tag in STRATEGIES if all(board[m, tag]["eligible"] for m in MODES)]
    fixed = min(candidates, key=lambda tag: statistics.mean(board[m, tag]["relative_p95"] for m in MODES))
    winners = {}
    for mode in MODES:
        candidates = [tag for tag in STRATEGIES if board[mode, tag]["eligible"]]
        winners[mode] = min(candidates, key=lambda tag: board[mode, tag]["relative_p95"])

    profile = json.loads(PROFILE.read_text())
    profile.update(source_run=run_name, bursty_default="gpu",
                   frozen_policy={m: winners[m] for m in ("sequential", "two-client")},
                   bursty_rates={str(float(m.split("-")[1])): winners[m] for m in MODES if m.startswith("bursty")})
    selection = dict(fixed=fixed, winners=winners, dev_seeds=[31, 32])
    for filename, data in [("frozen.json", profile), ("selection.json", selection)]:
        path = results / filename
        if path.exists() and json.loads(path.read_text()) != data:
            raise ValueError(f"Selection differs from frozen file: {path}")
        path.write_text(json.dumps(data, indent=2) + "\n")
    with (results / "development-selection.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=["mode", "strategy", *next(iter(board.values())).keys()])
        writer.writeheader()
        for (mode, tag), values in board.items():
            writer.writerow(dict(mode=mode, strategy=tag, **values))
    return fixed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--until", type=datetime.fromisoformat, required=True)
    args = parser.parse_args()
    if args.until.tzinfo is None:
        parser.error("--until requires a timezone offset")
    root = args.out.resolve()
    for folder in ("raw", "logs", "results"):
        (root / folder).mkdir(parents=True, exist_ok=True)

    def sweep(split, seed, tags):
        jobs = [(mode, tag) for mode in MODES for tag in tags]
        random.Random(seed * 718 + 17).shuffle(jobs)
        n = 32 if split == "dev" else 48
        trials = []
        for mode, tag in jobs:
            name = f"{split}-{mode}-{tag}-r{seed}"
            path = root / "raw" / (name + ".jsonl")
            if not path.exists():
                remaining = args.until.timestamp() - time.time() - 15
                if remaining < 45:
                    raise TimeoutError("Reservation deadline reached")
                scenario = "bursty" if mode.startswith("bursty") else mode
                cmd = [sys.executable, "-B", str(HERE / "placement.py"), "--scenario", scenario,
                       "--strategy", tag, "--split", split, "--seed", str(seed), "--n", str(n),
                       "--out", str(path)]
                if scenario == "bursty":
                    cmd.extend(["--rate", mode.split("-")[1]])
                if split == "dev":
                    cmd.extend(["--offset", "400"])
                else:
                    cmd.extend(["--cohort", str(args.cohort.resolve())])
                if tag == "policy":
                    cmd.extend(["--profile", str(root / "results/frozen.json")])
                print(datetime.now().isoformat(timespec="seconds"), name, flush=True)
                with (root / "logs" / (name + ".log")).open("a") as log:
                    subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT,
                                   check=True, timeout=min(240, remaining))
            rows, summary = read_trial(path, n)
            trials.append(dict(split=split, mode=mode, strategy=tag, seed=seed, **summarize(rows, summary)))
        return trials

    dev = sweep("dev", 31, STRATEGIES) + sweep("dev", 32, STRATEGIES)
    fixed = choose(dev, root / "results", root.name)
    sweep("eval", 41, (*STRATEGIES, "policy"))
    primary = tuple(dict.fromkeys(("policy", "gpu", fixed)))
    for seed in (42, 43):
        sweep("eval", seed, primary)
    for seed in (42, 43):
        sweep("eval", seed, [t for t in STRATEGIES if t not in primary])


if __name__ == "__main__":
    main()
