"""Check pairing and aggregate quality, GenAI runs, numerical checks and ablations."""
import json
from statistics import mean, median, pstdev

import numpy as np


def records(path):
    return list(map(json.loads, path.read_text().splitlines()))


def validate_pairs(groups, keys):
    reference = None
    for tag, group in groups.items():
        pairs = [tuple(r[k] for k in keys) for r in group]
        if len(set(pairs)) != len(pairs) or (reference is not None and pairs != reference):
            raise ValueError(f"Duplicate or unmatched inputs in {tag}")
        reference = pairs


def paired_f1(g, ref):
    # Resample questions once each, never the repeated timing trials.
    delta = np.array([r["f1"]-q["f1"] for r,q in zip(g, ref)])
    boot = np.random.default_rng(291).choice(delta, (10000,len(delta)), replace=True)
    return np.quantile(boot.mean(1), [.025,.975]).tolist()


def quantization(raw, prefix):
    rows = []
    speed, quality, storage, load = {}, {}, {}, {}
    for path in sorted(raw.glob(f"{prefix}-*-?.ndjson")):
        items = records(path)
        if not items or items[-1].get("kind") != "end" or items[-1]["mode"] != "npu":
            raise ValueError(f"Incomplete {path}")
        label = items[0]["model"]
        key = (label, items[0]["trial"])
        if items[0]["hash"] != json.loads((raw / "export.json").read_text())[label]["weights_sha256"]:
            raise ValueError(f"Weight hash mismatch in {path}")
        if key in speed or path.stem != f"{prefix}-{label}-{key[1]}":
            raise ValueError(f"Duplicated or mislabeled trial {path}")
        if any(r["model"] != label or r["trial"] != key[1] or r["device"] != "GPU" for r in items):
            raise ValueError(f"Inconsistent trial metadata {path}")
        storage[label] = items[0]["storage"]
        load[key] = items[1]
        speed[key] = [r for r in items if r["kind"] == "speed"]
        if key[1] == 0:
            quality[label] = [r for r in items if r["kind"] == "quality"]
        if len(speed[key]) != 15 or any(x["out_tokens"] != 32 for x in speed[key]):
            raise ValueError(f"Incomplete token run {key}")
    if not speed:
        return []
    labels = sorted(storage)
    if len(labels) != (8 if prefix == "gpu" else 4) or len(speed) != len(labels)*3:
        raise ValueError("Missing quantization cells")
    if set(quality) != set(labels):
        raise ValueError("Missing QA trial")
    validate_pairs(quality, ["rep", "prompt_sha", "in_tokens"])
    if any(len(g) != 48 for g in quality.values()):
        raise ValueError("Quality set is incomplete")
    for i in range(3):
        validate_pairs({l:speed[l, i] for l in labels}, ["mode", "length", "rep", "prompt_sha", "in_tokens"])
    for tag in labels:
        g = quality[tag]
        ref = quality["fp16" if prefix == "gpu" else ("i4s128" if tag.endswith("128") else "i4scw")]
        lo,hi = paired_f1(g,ref)
        for mode, length in (("idle", 256), ("idle", 1024), ("npu", 1024)):
            rounds = [[r for r in speed[tag, i] if r["mode"] == mode and r["length"] == length]
                      for i in range(3)]
            if any(len(values) != 5 for values in rounds):
                raise ValueError(f"Incorrect speed cell size for {tag} {mode} {length}")
            data = sum(rounds, [])
            loads = [load[tag, i]["load_s"] for i in range(3)]
            def med(k):
                return median(r[k] for r in data)
            def p95(k):
                return float(np.quantile([r[k] for r in data], .95))
            rows.append(dict(model=tag, mode=mode, target=length, n=len(data), storage=storage[tag],
                             load_s=median(loads), load_sd=pstdev(loads),
                             peak_rss_gib=max(r["peak_rss_gb"] for r in data),
                             peak_gtt_mib=max(r["peak_gpu_gtt_mb"] for r in data),
                             inputs=med("in_tokens"), ttft_ms=med("ttft_ms"), p95_ttft_ms=p95("ttft_ms"),
                             prefill_tok_s=median(1e3*r["in_tokens"]/r["ttft_ms"] for r in data),
                             tpot_ms=med("tpot_ms"), p95_tpot_ms=p95("tpot_ms"),
                             seed_sd_ms=pstdev(median(r["tpot_ms"] for r in v) for v in rounds),
                             decode_tok_s=median(1e3/r["tpot_ms"] for r in data),
                             wall_ms=1e3*med("wall_s"), p95_wall_ms=1e3*p95("wall_s"),
                             request_imc_gbs=med("dram_gbs"), ccs_pct=med("ccs_busy_pct"),
                             npu_pct=median(r["npu_busy_us"]/10/r["window_ms"] for r in data),
                             em=mean(r["em"] for r in g), f1=mean(r["f1"] for r in g),
                             f1_delta_lo=lo, f1_delta_hi=hi,
                             qa_mean_tokens=mean(r["out_tokens"] for r in g),
                             qa_hit_limit=sum(r["out_tokens"]==32 for r in g),
                             same_answers=sum(x["text"]==y["text"] for x,y in zip(g,ref))))
    return rows


def ablation(path):
    data = records(path)
    groups = {}
    for item in data:
        key = item["strategy"]
        groups.setdefault(key, []).append(item)
    validate_pairs(groups, ["qid","seed"])
    result = []
    ref = groups["gpu"]
    for k, rows in groups.items():
        if any(x["ids"] != y["ids"] for x,y in zip(rows,ref)):
            raise ValueError("Candidate mismatch")
        times = [x["ms"] for x in rows]
        ref_ms = [x["ms"] for x in ref]
        result.append(dict(strategy=k, n=len(rows), p50_ms=median(times), p95_ms=float(np.quantile(times,.95)),
                           sd_ms=pstdev(times), queries_s=1000/mean(times),
                           mean_change_pct=100*(mean(times)/mean(ref_ms)-1),
                           matched=sum(x["top"]==y["top"] for x,y in zip(rows,ref)),
                           recall=mean(x["recall"] for x in rows),
                           max_abs=float(np.max(np.abs(np.array([x["scores"] for x in rows])-
                                                       np.array([x["scores"] for x in ref])))),
                           imc_gb=median(x["total_bytes"] for x in rows)/1e9,
                           ccs_pct=median(x["ccs_busy_pct"] for x in rows),
                           fallbacks=sum(row["widths"] == [256] for row in rows) if k == "guarded" else None,
                           mean_width=mean(mean(x["widths"]) for x in rows) if rows[0]["widths"] else None))
    return result


def verify_logits(path):
    rows = records(path)
    result = []
    for tag in sorted({r["name"] for r in rows}):
        logits = [r for r in rows if r["name"]==tag and r["kind"]=="logits"]
        layer = [r["ops"]/r["ns"]/1e3 for r in rows if r["name"]==tag and r["kind"]=="layer"]
        check, = [r for r in rows if r["name"]==tag and r["kind"]=="specialization"]
        if len(logits) != 16 or len(layer) != 7:
            raise ValueError("Incomplete model checks")
        result.append(dict(model=tag, n=len(logits), same_top1=sum(x["top1"]==x["ref"] for x in logits),
                           overlap10=mean(x["overlap10"] for x in logits), cosine=mean(x["cosine"] for x in logits),
                           rmse=mean(x["rmse"] for x in logits), layer_tops=median(layer),
                           specialization_top1=check["top1"]==check["ref"], specialization_cos=check["cosine"]))
    return result


def end_to_end(folder, fixed=False):
    data = {}
    result = []
    for job in records(folder/"runs.ndjson"):
        if job["code"]:
            raise ValueError("Failed trial")
        scenario, method, seed = job["name"].rsplit("-",2)
        rows = records(folder / (job["name"]+".ndjson"))
        summary = rows.pop()
        if not summary["summary"] or len(rows) != summary["n"] or len({r["qid"] for r in rows}) != len(rows):
            raise ValueError("Incomplete end-to-end trial")
        if fixed:
            if any(r["out_tokens"]!=32 or r.get("fixed_output_tokens")!=32 or "f1" in r for r in rows):
                raise ValueError("Invalid fixed-length trial")
        elif summary.get("fixed_output_tokens"):
            raise ValueError("Length control included in answer quality results")
        if (scenario, method, seed) in data:
            raise ValueError("Duplicate end-to-end trial")
        if any(r["scenario"] != scenario or r["seed"] != int(seed) for r in [*rows,summary]):
            raise ValueError("End-to-end metadata mismatch")
        if summary.get("llm_export") != {"group":"i4s128", "head":"i4full128"}.get(method):
            raise ValueError("Unexpected generator selection")
        data[scenario,method,seed] = (rows,summary)
    for (scenario,method,seed),(rows,s) in sorted(data.items()):
        base = data[scenario,"gpu",seed][0]
        if [(r["qid"],r["candidate_ids"]) for r in rows] != [(r["qid"],r["candidate_ids"]) for r in base]:
            raise ValueError("Input order or candidates changed")
        if fixed and any((x["top3_ids"], x["in_tokens"]) != (y["top3_ids"], y["in_tokens"])
                         for x,y in zip(rows,base)):
            raise ValueError("Changed inputs in timing control")
        lat = [r["e2e_ms"] for r in rows]
        tail = float(np.quantile(lat,.95))
        result.append(dict(scenario=scenario, method=method, seed=seed, n=len(rows), chosen=s["chosen_strategy"],
                           p50_ms=median(lat), p95_ms=tail, qps=s["qps"], rss_gib=s["peak_rss_gb"],
                           p95_change=100*(tail/np.quantile([r["e2e_ms"] for r in base],.95)-1),
                           recall=mean(x["recall_top"] for x in rows), f1=None if fixed else mean(x["f1"] for x in rows),
                           em=None if fixed else mean(x["em"] for x in rows), rerank_ms=mean(x["s2_ms"] for x in rows),
                           rerank_p95_ms=float(np.quantile([r["s2_ms"] for r in rows], .95)),
                           gen_ms=mean(x["s3_ms"] for x in rows), load_s=sum(s["load_s"].values()),
                           wait_ms=mean(x.get("wait_back_ms",0) for x in rows),
                           output_tokens=mean(x["out_tokens"] for x in rows),
                           gpu_gtt_mib=s["peak_gpu_gtt_mb"], npu_mib=s["peak_npu_mem_mb"],
                           active_gpu_cycles=s["active_gpu_cycles"], active_npu_ms=s["active_npu_ms"],
                           pred_matches=None if fixed else sum(x["pred"]==y["pred"] for x,y in zip(rows,base)),
                           matched=sum(x["top3_ids"]==y["top3_ids"] for x,y in zip(rows,base))))
    return result


def summarize_trials(trials):
    """Each trial gets equal weight. Keep seed ranges and individual rows available."""
    groups = {}
    for row in trials:
        groups.setdefault((row["scenario"], row["method"]), []).append(row)
    result = []
    for (scenario, method), group in sorted(groups.items()):
        if {str(r["seed"]) for r in group} != {"71", "72", "73"} or len(group) != 3:
            raise ValueError("Expected three order seeds")
        def values(k):
            return [r[k] for r in group]
        stats = {k:mean(values(k)) if group[0][k] is not None else None for k in ("p50_ms", "p95_ms", "p95_change", "qps", "load_s",
                  "rerank_ms", "gen_ms", "wait_ms", "output_tokens", "f1", "em", "recall")}
        result.append(dict(scenario=scenario, method=method, trials=len(group),
                           requests=sum(values("n")), **stats,
                           p95_min=min(values("p95_ms")), p95_max=max(values("p95_ms")),
                           p95_sd=pstdev(values("p95_ms")), qps_sd=pstdev(values("qps")),
                           peak_rss_gib=max(values("rss_gib")), peak_gpu_mib=max(values("gpu_gtt_mib")),
                           peak_npu_mib=max(values("npu_mib")), top3_matches=sum(values("matched")),
                           pred_matches=None if group[0]["pred_matches"] is None else sum(values("pred_matches"))))
    return result


def projection(path):
    records_by_key = {}
    for row in records(path):
        records_by_key.setdefault((row["n"], row["name"]), []).append(row)
    result = []
    for (n,name), rows in sorted(records_by_key.items()):
        times = [r for r in rows if r["kind"] == "time"]
        if len(times)!=9 or {r["rep"] for r in times} != set(range(9)):
            raise ValueError("Missing projection run")
        profile, = [r for r in rows if r["kind"] == "profile"]
        check, = [r for r in rows if r["kind"] == "check"]
        latency = [r["ns"]/r["count"]/1e3 for r in times]
        result.append(dict(rows=n, config=name, windows=len(times), median_us=median(latency),
                           p95_us=float(np.quantile(latency, .95)), sd_us=pstdev(latency),
                           imc_mb=median((r["read_bytes"]+r["write_bytes"])/r["count"]/1e6 for r in times),
                           rel_l2=check["rel_l2"], dynamic_group=profile["dynamic_group"],
                           executors=" | ".join(o[2] for o in profile["ops"])))
    return result


def speculative(folder):
    """Compare identical prompts and decode budgets, keeping acceptance counters optional."""
    jobs = records(folder/"runs.ndjson")
    methods = ("ar", "lookup", "gpu", "cpu")
    expected = {f"{m}-{s}" for m in methods for s in range(3)}
    if len(jobs) != len(expected) or {j["tag"] for j in jobs if j["code"]==0} != expected:
        raise ValueError("Missing speculative decoding results")
    data = {m:[] for m in methods}
    for tag in sorted(expected):
        method, seed = tag.split("-")
        rows = records(folder/(tag+".ndjson"))
        if rows[-1]["kind"]!="end" or rows[-1]["mode"]!="npu" or rows[0]["backend"]!="PA":
            raise ValueError(f"Bad trial boundaries in {tag}")
        timed = [r for r in rows if r["kind"]=="generation"]
        if len(timed)!=10:
            raise ValueError(f"Missing requests in {tag}")
        for r in timed:
            if r["method"]!=method or r["seed"]!=int(seed) or r["wall_ms"]<=r["ttft_ms"]:
                raise ValueError(f"Bad trial metadata or timing in {tag}")
            if len(r["infer_us"])<2 or r["ccs_busy_pct"]<=0:
                raise ValueError(f"Incomplete inference counters in {tag}")
            if r["mode"]=="npu" and r["npu_busy_us"]<=0:
                raise ValueError("NPU was idle")
            if method in ("cpu","gpu"):
                if r["proposed"]!=r["accepted"]+r["rejected"] or not 0<=r["accepted"]<=r["count"]:
                    raise ValueError(f"Invalid acceptance counts in {tag}")
            data[method].append(r)
    validate_pairs(data, ["seed","mode","task","case","count","in_tokens","prompt_sha"])
    groups = {}
    for method,rows in data.items():
        for r,ref in zip(rows,data["ar"]):
            r["same"] = r["output_sha"]==ref["output_sha"]
            groups.setdefault((r["mode"],r["task"],r["count"],method), []).append(r)
    result = []
    for (mode,task,count,method),g in sorted(groups.items()):
        if len(g)!=(6 if mode=="idle" else 3):
            raise ValueError("Incomplete paired cell")
        def med(k):
            return median(x[k] for x in g) if k in g[0] else None
        def total(k):
            return sum(x[k] for x in g) if k in g[0] else None
        accepted, proposed = total("accepted"), total("proposed")
        post_prefill = sum(len(x["infer_us"])-1 for x in g)
        times = [x["wall_ms"] for x in g]
        result.append(dict(mode=mode,task=task,tokens=count,method=method,n=len(g),
                           matched=sum(x["same"] for x in g),wall_ms=median(times),
                           p95_ms=float(np.quantile(times,.95)),sd_ms=pstdev(times),
                           ttft_ms=med("ttft_ms"), tok_s=median(1000*(count-1)/(x["wall_ms"]-x["ttft_ms"]) for x in g),
                           request_tok_s=median(1000*count/x["wall_ms"] for x in g),
                           accepted=accepted,proposed=proposed,acceptance=accepted/proposed if proposed else None,
                           post_prefill_events=post_prefill,
                           accepted_per_event=accepted/post_prefill if proposed else None,
                           target_ms=med("target_ms"),draft_ms=med("draft_ms"),verify_ms=med("verify_ms"),
                           imc_gbs=med("dram_gbs"),ccs_pct=med("ccs_busy_pct"),
                           peak_rss_gib=max(x["peak_rss_gb"] for x in g),
                           peak_gtt_mib=max(x["peak_gpu_gtt_mb"] for x in g)))
    if len(result)!=24:
        raise ValueError("Missing comparison group")
    return result
