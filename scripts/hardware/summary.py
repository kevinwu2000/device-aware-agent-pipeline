"""Reduce raw records. Runs offline, with NumPy only. No profiler output is imputed."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, median, pstdev

import numpy as np

from hardware.bounds import estimate
from hardware.comparisons import (ablation, end_to_end, projection, quantization, speculative, summarize_trials,
                                  verify_logits)


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def grouped(rows, *keys):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    return groups


def series(vals, key):
    return [x[key] for x in vals]


def stats(values, unit="ms"):
    return {f"p50_{unit}": median(values), f"p95_{unit}": float(np.quantile(values, .95)),
            f"sd_{unit}": pstdev(values)}


def write(root, name, rows):
    if not rows:
        return
    with (root / (name+".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, lineterminator="\n", fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def reference(raw, out):
    rows = read(raw / "reference.ndjson")
    result = []
    for size in (64, 256, 1024, 2048, 4096):
        group = [r for r in rows if r.get("mib", r.get("n")) == size]
        if len(group) != 7:
            raise ValueError("Incomplete microbenchmark")
        values = [r["payload_bytes"]/r["window_ms"]/1e6 if size < 1000 else
                  r["flops"]/r["ns"]/1000 for r in group]
        result.append(dict(test=group[0]["test"], dimension=size, n=len(group),
                           **stats(values, "rate"), imc_gbs=median(series(group, "dram_gbs"))))
    write(out, "reference", result)
    return result[1]["p50_rate"]


def stages(raw, out):
    enc, ops = [], []
    for path in sorted(raw.glob("enc-*.ndjson")):
        groups = grouped([r for r in read(path) if r["rep"] >= 0], "device", "stage", "batch")
        for (device, kind, batch), g in groups.items():
            def med(k):
                return median(series(g, k)) if k in g[0] else None
            enc.append(dict(device=device, stage=kind, batch=batch, n=len(g), **stats(series(g, "elapsed_ms")),
                            items_s=1000*batch/mean(series(g, "elapsed_ms")), tokenize_ms=med("tokenize_ms"),
                            infer_ms=med("infer_ms"), in_bytes=med("input_bytes"), out_bytes=med("output_bytes"),
                            back_wait_ms=med("wait_after_gpu_ms"), imc_gbs=med("dram_gbs"), cpu_cores=med("cpu_cores"),
                            ccs_pct=med("ccs_busy_pct"), load_s=med("load_s"), rss_gib=max(series(g,"peak_rss_gb")),
                            npu_pct=median([r["npu_busy_us"]/10/r["window_ms"] for r in g])))
    for path in sorted(raw.glob("profile-*.ndjson")):
        for r in read(path):
            if r["rep"] < 0:
                continue
            for key in ("ops", "gpu_ops", "npu_ops"):
                if key not in r:
                    continue
                times = defaultdict(float)
                for _, kind, executor, us, _ in r[key]:
                    times[kind, executor] += us
                for (kind, executor), us in sorted(times.items(), key=lambda item:-item[1]):
                    ops.append(dict(device=r["device"], stage=r["stage"], batch=r["batch"], branch=key,
                                    rep=r["rep"], kind=kind, executor=executor, reported_us=us))
    write(out, "encoders", enc)
    write(out, "operators", ops)
    decoder = []
    for path in sorted(raw.glob("ops-*.ndjson")):
        for row in read(path):
            if "pre_ops" not in row:
                continue
            for phase in ("pre_ops", "dec_ops"):
                groups = defaultdict(list)
                for node, kind, executor, us, cpu in row[phase]:
                    key = "lm_head" if "lm_head" in node else kind
                    groups[key, executor].append((us, cpu))
                for (kind, executor), samples in sorted(groups.items()):
                    decoder.append(dict(model=row["model"], phase=phase, op=kind, executor=executor,
                                        count=len(samples), reported_us=sum(v[0] for v in samples),
                                        host_us=sum(v[1] for v in samples)))
    write(out, "decoder-operators", decoder)


def contention(raw, out):
    records = [r for f in sorted(raw.glob("paired-*.ndjson")) for r in read(f) if "decode_ns" in r]
    paired = grouped(records, "trial", "rep")
    modes = {"idle", "npu", "npu_half", "cache", "stream", "tokenize"}
    if len(paired) != 9:
        raise ValueError("Expected nine complete matched cases")
    for g in paired.values():
        if len(g) != len(modes) or set(series(g, "mode")) != modes or len(set(series(g, "ids_hash"))) != 1:
            raise ValueError("Unpaired observations")
        if len({str(r["tokens"]) for r in g}) != 1:
            raise ValueError("Token mismatch")
    result = []
    for (tag,), g in grouped(records, "mode").items():
        d = [r["dec"] for r in g]
        dt = [r["decode_ns"]/1e6/r["steps"] for r in g]
        freqs = [s[1] for v in d for s in v["samples"] if s[1] is not None]
        result.append(dict(mode=tag, n=len(g), **stats(dt), pre_ms=median([r["pre_ns"]/1e6 for r in g]),
                           imc_gbs=median(series(d,"dram_gbs")), ccs_pct=median(series(d,"ccs_busy_pct")),
                           npu_pct=median([v["npu_busy_us"]/10/v["window_ms"] for v in d]),
                           gpu_mhz=median(freqs), min_mhz=min(freqs), cpu_cores=median(series(d,"cpu_cores")),
                           switches_s=median([v["context_switches"]*1000/v["window_ms"] for v in d]),
                           throttled_samples=sum(s[2] == 1 for v in d for s in v["samples"]),
                           tokens_s=1000/mean(dt)))
    write(out, "contention", sorted(result,key=lambda r:r["p50_ms"]))


def roofline(raw, out, stream):
    points = []
    sizes = {p.stem[4:-2]:read(p)[0]["storage"] for p in raw.glob("gpu-*-0.ndjson") if p.stat().st_size}
    sizes.update({p.stem[5:-2]:read(p)[0]["storage"] for p in raw.glob("head-*-0.ndjson")})
    sizes["deployed"] = sizes["i4scw"]
    for path in [raw/"scale.ndjson", *sorted(raw.glob("direct-*.ndjson"))]:
        rows = [r for r in read(path) if "decode_ns" in r]
        for (model, length, batch), g in grouped(rows, "model", "length", "batch").items():
            for phase in ("prefill", "decode"):
                # One deliberately optimistic compute reference for mixed-precision work.
                peak = 20.0704 if model == "fp16" else 40.1408
                estimates = [estimate(r, phase, stream, peak, sizes[model]) for r in g]
                times = [r["pre_ns"]/1e6 if phase == "prefill" else r["decode_ns"]/1e6/r["steps"] for r in g]
                points.append(dict(model=model, phase=phase, length=length, batch=batch, n=len(g),
                                   **stats(times), tokens_s=1000*batch*(length if phase=="prefill" else 1)/mean(times),
                                   **{k:median(series(estimates,k)) for k in estimates[0]}))
    write(out, "roofline", points)


def kernels(raw, out):
    results = []
    for path in sorted(raw.glob("kernels-*.csv")):
        with path.open() as handle:
            tasks = list(csv.DictReader(handle))
        for r in sorted(tasks, key=lambda x:-float(x["Computing Task:Total Time"]))[:12]:
            def val(name):
                return float(r[name]) if r[name] else None
            results.append(dict(trace=path.stem[8:], task=r["Computing Task"], size=r["Work Size:Global"],
                                calls=val("Computing Task:Instance Count"), ms=1e3*val("Computing Task:Total Time"),
                                active=val("XVE Array:Active(%)"), stalled=val("XVE Array:Stalled(%)"),
                                idle=val("XVE Array:Idle(%)"), l3_miss=val("GPU L3:Miss Ratio(%)"),
                                read_gbs=val("GPU Memory Bandwidth, GB/sec:Read"),
                                write_gbs=val("GPU Memory Bandwidth, GB/sec:Write")))
    write(out, "kernels", results)


def width_bins(raw, out):
    rows=read(raw/"ablate.ndjson")
    baseline={(r["qid"],r["seed"]):r["ms"] for r in rows if r["strategy"]=="gpu"}
    buckets=defaultdict(list)
    for r in rows:
        if r["strategy"].startswith("compact"):
            buckets[r["strategy"],mean(r["widths"])].append(r)
    result=[]
    for (method,width),g in sorted(buckets.items()):
        gpu=mean(baseline[r["qid"],r["seed"]] for r in g)
        compact=mean(r["ms"] for r in g)
        result.append(dict(method=method, mean_width=width, n=len(g), baseline_ms=gpu,
                           compact_ms=compact, mean_change_pct=100*(compact/gpu-1)))
    write(out,"widths",result)


def device_probes(raw, out):
    results = []
    status = raw/"compat-status.ndjson"
    failures = {r["name"]: r["code"] for r in read(status)} if status.is_file() else {}
    files = [raw/"cpu.ndjson"] + [raw/(name+".ndjson") for name in failures]
    for path in files:
        if failures.get(path.stem):
            results.append(dict(probe=path.stem, code=failures[path.stem]))
            continue
        if not path.is_file():
            continue
        data = read(path)
        speed = [r for r in data if r["kind"]=="speed"]
        control, = [r for r in data if r["kind"]=="warmup"]
        load, = [r for r in data if r["kind"]=="load"]
        for (length,), g in grouped(speed, "length").items():
            results.append(dict(probe=path.stem, code=0, n=len(g), length=length, load_s=load["load_s"],
                                sanity=control["text"].strip(), ttft_ms=median(series(g,"ttft_ms")),
                                tpot_ms=median(series(g,"tpot_ms")), wall_ms=1e3*median(series(g,"wall_s")),
                                npu_busy_pct=median(r["npu_busy_us"]/10/r["window_ms"] for r in g),
                                peak_rss_gib=max(series(g, "peak_rss_gb")),
                                peak_npu_mib=max(series(g,"peak_npu_mem_mb"))))
    write(out,"devices",results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    raw, out = args.raw, args.out
    out.mkdir(parents=True, exist_ok=True)
    stream = reference(raw, out)
    stages(raw, out)
    contention(raw, out)
    roofline(raw, out, stream)
    kernels(raw, out)
    device_probes(raw, out)
    width_bins(raw, out)
    for prefix in ("gpu", "head"):
        write(out, prefix, quantization(raw, prefix))
    for src, name, reducer in [("ablate.ndjson", "ablation", ablation), ("checks.ndjson", "logits", verify_logits),
                               ("confirm-reversed.ndjson", "confirm-reversed", ablation),
                               ("confirm-shared.ndjson", "confirm-shared", ablation),
                               ("confirm.ndjson", "confirm", ablation), ("projection.ndjson", "projection", projection)]:
        if (raw/src).exists():
            write(out, name, reducer(raw/src))
    trials = []
    for folder in ("e2e", "sequential"):
        if (raw / folder).is_dir():
            trials.extend(end_to_end(raw/folder))
    if trials:
        write(out, "e2e", trials)
        write(out, "e2e-summary", summarize_trials(trials))
    if (raw/"spec").is_dir():
        write(out, "speculative", speculative(raw/"spec"))
    if (raw/"fixed-output").is_dir():
        control = end_to_end(raw/"fixed-output", fixed=True)
        write(out, "fixed-output", control)
        write(out, "fixed-output-summary", summarize_trials(control))


if __name__ == "__main__":
    main()
