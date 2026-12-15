"""Verify a corrected-placement run and report the predeclared deployment decision."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from compare_corrected_placement import MODES, STRATEGIES
from compare_placement import read_trial, summarize


def write_table(path, rows):
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def plot_comparison(output, fixed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    with (output / "paired-comparisons.csv").open() as f:
        rows = list(csv.DictReader(f))
    colors = ("#007188", "#b05325")
    candidates = [("policy", "Workload policy")]
    if fixed != "gpu":
        candidates.append((fixed, "Development-selected fixed"))
    fig, ax = plt.subplots(figsize=(7.4, 3.4), layout="constrained")
    for i, (tag, label) in enumerate(candidates):
        for x, mode in enumerate(MODES):
            vals = [float(r["p95_pct"]) for r in rows
                    if r["mode"] == mode and r["candidate"] == tag and r["baseline"] == "gpu"]
            center = x + (i - (len(candidates)-1)/2) * .24
            ax.scatter(center + np.linspace(-.045, .045, len(vals)), vals,
                       color=colors[i], s=19, alpha=.65, zorder=3)
            ax.plot([center-.095, center+.095], [mean(vals)]*2, color=colors[i], lw=3,
                    label=label if x == 0 else None, zorder=4)
    ax.axhline(0, color="#333333", lw=1)
    ax.set_xticks(range(4), ["One client", "Two clients", "Poisson\n1.0 req/s", "Poisson\n2.5 req/s"])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0f}%" if v else "0%"))
    ax.set_ylabel("p95 change vs. all-iGPU")
    ax.set_title("Held-out response time by workload", loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=.18)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.20), ncol=2)
    fig.savefig(output / "heldout-p95.png", dpi=175)
    plt.close(fig)


def analyze(root, output, allow_incomplete=False):
    selection = json.loads((root / "results/selection.json").read_text())
    fixed = selection["fixed"]
    trials = {}
    reference = {}
    cohorts = {}
    responses = defaultdict(list)
    rankings = {}
    incomplete = []
    for split, seeds, n in [("dev", (31, 32), 32), ("eval", (41, 42, 43), 48)]:
        tags = STRATEGIES if split == "dev" else (*STRATEGIES, "policy")
        for seed in seeds:
            for mode in MODES:
                for tag in tags:
                    path = root / "raw" / f"{split}-{mode}-{tag}-r{seed}.jsonl"
                    if not path.exists():
                        continue
                    if allow_incomplete:
                        lines = path.read_bytes().splitlines()
                        try:
                            last = json.loads(lines[-1]) if lines else {}
                        except (UnicodeDecodeError, json.JSONDecodeError):
                            last = {}
                        if not last.get("summary"):
                            incomplete.append(path.name)
                            continue
                    rows, end = read_trial(path, n)
                    actual = selection["winners"][mode] if tag == "policy" else tag
                    devices = end["exec"]["S2"]
                    devices = [devices] if isinstance(devices, str) else devices
                    expected = {actual.upper()} if actual in ("gpu", "npu") else {"GPU", "NPU"}
                    assert {d.split(".")[0] for d in devices} == expected, path
                    assert (end["chosen_strategy"], end["requested_strategy"], end["seed"], end["split"]) == (actual, tag, seed, split), path
                    if tag == "policy":
                        assert end["profile"] == root.name, path
                    scenario = "bursty" if mode.startswith("bursty") else mode
                    assert end["scenario"] == scenario and end["clients"] == (2 if scenario == "two-client" else 1), path
                    rate = float(mode.split("-")[1]) if scenario == "bursty" else None
                    assert end["rate"] == rate, path
                    order = [(r["qi"], r["qid"], tuple(r["candidate_ids"])) for r in sorted(rows, key=lambda r: r["qi"])]
                    # Every method and every workload uses the same candidates for a seed.
                    assert order == reference.setdefault((split, seed), order), path
                    assert all(len(set(r["candidate_ids"])) == 20 and len(set(r["top3_ids"])) == 3 and set(r["top3_ids"]) <= set(r["candidate_ids"]) for r in rows), path
                    qids = {r["qid"] for r in rows}
                    assert qids == cohorts.setdefault(split, qids), path
                    key = split, mode, tag, seed
                    rankings[key] = {r["qid"]: tuple(r["top3_ids"]) for r in rows}
                    trials[key] = dict(split=split, mode=mode, strategy=tag, seed=seed, **summarize(rows, end),
                                       mean_rerank_ms=mean(r["s2_ms"] for r in rows),
                                       mean_generate_ms=mean(r["s3_ms"] for r in rows))
                    responses[split, mode, tag].extend(r["e2e_ms"] for r in rows)

    assert all(("dev", m, t, s) in trials for m in MODES for t in STRATEGIES for s in (31, 32))
    assert not cohorts["dev"] & cohorts["eval"]
    quality = []
    for (split, mode, tag, seed), ranks in rankings.items():
        baseline = rankings.get((split, mode, "gpu", seed))
        if baseline is not None:
            quality.append(dict(split=split, mode=mode, strategy=tag, seed=seed, questions=len(ranks),
                                same_top3_order=sum(top == baseline[q] for q, top in ranks.items()),
                                same_top3_set=sum(set(top) == set(baseline[q]) for q, top in ranks.items())))
    groups = []
    for split, mode, tag in responses:
        rows = [r for (s, m, t, _), r in trials.items() if (s, m, t) == (split, mode, tag)]
        ratios = [r["p95_ms"] / trials[split, mode, "gpu", r["seed"]]["p95_ms"]
                  for r in rows if (split, mode, "gpu", r["seed"]) in trials]
        groups.append(dict(split=split, mode=mode, strategy=tag, seeds=" ".join(str(r["seed"]) for r in rows),
                           trials=len(rows), requests=sum(r["n"] for r in rows),
                           pooled_p95_ms=np.quantile(responses[split, mode, tag], .95),
                           paired_gpu_trials=len(ratios),
                           mean_paired_p95_vs_gpu_pct=100*(mean(ratios)-1) if ratios else None,
                           mean_qps=mean(r["qps"] for r in rows), recall=mean(r["recall"] for r in rows),
                           f1=mean(r["f1"] for r in rows), em=mean(r["em"] for r in rows),
                           peak_rss_gib=max(r["peak_rss_gib"] for r in rows)))

    complete = [seed for seed in (41, 42, 43)
                if all(("eval", m, t, seed) in trials for m in MODES for t in ("gpu", fixed, "policy"))]
    if not complete:
        raise ValueError("No complete primary held-out round")
    comparisons = []
    checks = []
    for candidate, baseline in dict.fromkeys([("policy", "gpu"), ("policy", fixed), (fixed, "gpu")]):
        by_mode = defaultdict(list)
        seed_means = {}
        for seed in complete:
            seed_changes = []
            for mode in MODES:
                a = trials["eval", mode, candidate, seed]
                b = trials["eval", mode, baseline, seed]
                row = dict(mode=mode, seed=seed, candidate=candidate, baseline=baseline,
                           p95_pct=100 * (a["p95_ms"] / b["p95_ms"] - 1),
                           qps_pct=100 * (a["qps"] / b["qps"] - 1),
                           recall_pp=100 * (a["recall"] - b["recall"]), f1_pp=100 * (a["f1"] - b["f1"]))
                comparisons.append(row)
                by_mode[mode].append(row)
                seed_changes.append(row["p95_pct"])
            seed_means[seed] = mean(seed_changes)
        quality_ok = all(mean(r["recall_pp"] for r in rs) >= -1.000001 and
                         mean(r["f1_pp"] for r in rs) >= -2.000001 for rs in by_mode.values())
        checks.append(dict(candidate=candidate, baseline=baseline, per_seed_mean_p95_pct=seed_means,
                           quality_ok=quality_ok, passes=quality_ok and all(v <= -2 for v in seed_means.values())))
    passes = {(r["candidate"], r["baseline"]): r["passes"] for r in checks}
    choice = "gpu"
    if passes["policy", "gpu"] and passes["policy", fixed]:
        choice = "policy"
    elif fixed != "gpu" and passes[fixed, "gpu"]:
        choice = fixed

    coverage = []
    for split, seeds in [("dev", (31, 32)), ("eval", (41, 42, 43))]:
        tags = STRATEGIES if split == "dev" else (*STRATEGIES, "policy")
        for mode in MODES:
            for tag in tags:
                finished = [s for s in seeds if (split, mode, tag, s) in trials]
                coverage.append(dict(split=split, mode=mode, strategy=tag,
                                     completed=len(finished), planned=len(seeds),
                                     completed_seeds=" ".join(map(str, finished))))
    summary = dict(development_fixed=fixed, development_choices=selection["winners"],
                   completed_primary_seeds=complete, heldout_rule_checks=checks, recommended=choice,
                   counts={s:sum(r["split"]==s for r in trials.values()) for s in cohorts},
                   timed_requests=sum(r["n"] for r in trials.values()), matched_candidates_and_order=True,
                   incomplete_files=incomplete)
    output.mkdir(exist_ok=True, parents=True)
    write_table(output / "trials.csv", list(trials.values()))
    write_table(output / "workload-results.csv", groups)
    write_table(output / "paired-comparisons.csv", comparisons)
    write_table(output / "ranking-agreement.csv", quality)
    write_table(output / "coverage.csv", coverage)
    deployment = json.loads((root / "results/frozen.json").read_text())
    if choice != "policy":
        deployment.update(frozen_policy={m: choice for m in ("sequential", "two-client")},
                          bursty_rates={k: choice for k in deployment["bursty_rates"]}, bursty_default="gpu")
    (output / "deployment.json").write_text(json.dumps(deployment, indent=2) + "\n")
    (output / "verification.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="record interrupted trials without a summary and exclude them from all comparisons")
    parser.add_argument("--plot", action="store_true", help="also render the held-out p95 comparison")
    args = parser.parse_args()
    summary = analyze(args.run, args.out, args.allow_incomplete)
    if args.plot:
        plot_comparison(args.out, summary["development_fixed"])
    print(json.dumps(summary, indent=2))
