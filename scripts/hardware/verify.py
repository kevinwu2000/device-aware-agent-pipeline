"""Fail closed on incomplete, mismatched or incorrectly labeled hardware evidence."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from hardware.comparisons import ablation, end_to_end, quantization, verify_logits, records, projection, summarize_trials, speculative


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def verify(raw):
    result = {}
    hashes = json.loads((raw/"export.json").read_text())
    require(len({v["source_sha256"] for v in hashes.values()}) == 1, "Source revisions differ")
    require(len(hashes)==10 and len({r["weights_sha256"] for r in hashes.values()})==10,
            "Expected ten distinct exports")
    require(all(len(v["source_sha256"])==64 and len(v["weights_sha256"])==64 for v in hashes.values()),
            "Malformed model digest")
    result["exports"] = len(hashes)
    require(records(raw/"cpu.ndjson")[0]["hash"] == hashes["i4scw"]["weights_sha256"],
            "Channel-wise export differs from deployed weights")
    refs = records(raw/"reference.ndjson")
    copies = [r for r in refs if r["test"]=="copy"]
    require(len(copies)==14 and all(abs((r["read_bytes"]+r["write_bytes"])/r["payload_bytes"]-1)<.05
                                    for r in copies), "IMC payload calibration failed")
    require(sum(r["test"]=="gemm" for r in refs)==21,"Incomplete GEMM calibration")
    scale = [r for r in records(raw/"scale.ndjson") if "steps" in r]
    require(Counter((r["length"],r["batch"]) for r in scale) ==
            Counter({key:7 for key in [(128,1),(512,1),(1024,1),(2048,1),(512,2),(512,4),(512,8)]}),
            "Missing scaling cell")
    require(all(len(r["tokens"])==r["batch"] and all(len(t)==33 for t in r["tokens"]) for r in scale),
            "Incomplete scaling output")
    result.update(copy_windows=len(copies), gemm_windows=21, scaling_requests=len(scale))
    fixture = records(raw/"fixture.ndjson")
    require(len({r["qid"] for r in fixture}) == len(fixture) == 48,"Duplicate fixture rows")
    prompts = {r["qid"]:r["sha"] for r in fixture}
    for prefix in ("gpu","head"):
        data = quantization(raw,prefix)
        require(data, f"Missing {prefix} results")
        files = list(raw.glob(prefix+"-*-?.ndjson"))
        count = Counter()
        for f in files:
            rows=records(f)
            for r in rows:
                count[r["kind"]] += 1
                if r["kind"]=="quality":
                    require(prompts[r["rep"]]==r["prompt_sha"],f"Changed prompt in {f}")
                if r["kind"]=="speed":
                    require(r["device"]=="GPU" and r["ccs_busy_pct"]>1, f"No GPU activity in {f}")
                    if r["mode"]=="npu":
                        require(r["npu_busy_us"]>0, f"No competing NPU work in {f}")
        result[prefix] = dict(trials=len(files), timed=count["speed"], quality=count["quality"])
    for stage, expected in [("quant",25),("profiles",16),("compat",8)]:
        status = records(raw / (stage+"-status.ndjson"))
        require(len(status)==expected and len(set(r["name"] for r in status))==expected,stage)
        failed = [r["name"] for r in status if r["code"]]
        require(stage=="compat" or not failed, f"Failed trials {failed}")
        result[stage+"_failures"] = failed
        if stage == "compat":
            for row in status:
                tag=row["name"]
                if row["code"]:
                    require(tag in ("npu-i4a64","npu-i4a128") and row["code"]==1 and
                            "ZE_RESULT_ERROR_INVALID_ARGUMENT" in (raw/(tag+".log")).read_text(),
                            f"Unexpected failure in {tag}")
                else:
                    output=records(raw/(tag+".ndjson"))
                    ok=[r for r in output if r["kind"]=="speed" and r["npu_busy_us"]>0]
                    require(len(ok)==2 and output[-1]["kind"]=="end", f"Incomplete NPU probe {tag}")
    cells = Counter()
    for path in sorted(raw.glob("enc-*.ndjson")):
        for r in records(path):
            if r["rep"]<0:
                continue
            cells[r["device"], r["stage"], r["batch"]] += 1
            if r["device"] in ("NPU","split"):
                require(r["npu_busy_us"]>0,"Missing NPU encoder activity")
            if r["device"] in ("GPU","split"):
                require(r["ccs_busy_pct"]>0,"Missing GPU encoder activity")
    require(len(cells)==10 and set(cells.values())=={12}, "Incomplete encoder data")
    result["encoder_requests"]=sum(cells.values())
    direct = [r for f in raw.glob("direct-*.ndjson") for r in records(f) if "decode_ns" in r]
    require(Counter(r["model"] for r in direct)==Counter({k:5 for k in hashes})
            and len(set(x["ids_hash"] for x in direct))==5, "Direct probe inputs")
    for tag in hashes:
        ops = records(raw/("ops-"+tag+".ndjson"))
        require(ops[1]["pre_ops"] and ops[1]["dec_ops"], f"No operator profile for {tag}")
    result["direct_requests"]=len(direct)
    for i in range(3):
        data=[r for r in records(raw/f"paired-{i}.ndjson") if "decode_ns" in r]
        require(len(data)==18,"Incomplete contention round")
        for rep in range(3):
            paired = [x for x in data if x["rep"]==rep]
            require({r["mode"] for r in paired} == {"idle","npu","npu_half","cache","stream","tokenize"},
                    "Missing contention control")
            require(all(r["dec"]["npu_busy_us"]>0 for r in paired if r["mode"].startswith("npu")),
                    "No NPU activity under stress")
            require(len({r["ids_hash"] for r in paired})==1,"Changed input")
            require(len({str(r["tokens"]) for r in paired})==1,"Changed token")
    result["contention_requests"]=54
    traces = {}
    for f in sorted(raw.glob("trace-*.ndjson")):
        meta, detail = records(f)
        require(len(detail["steps"])==(10 if meta["phase"]=="prefill" else 96), "Trace length")
        tag=f.stem[6:]
        with (raw/f"kernels-{tag}.csv").open() as handle:
            tasks=list(csv.DictReader(handle))
        require(any(float(t["XVE Array:Stalled(%)"] or 0)>0 for t in tasks), "Missing hardware metrics")
        if meta["mode"]=="npu":
            require(detail["npu_us"]>0,"Trace did not overlap")
        log=(raw/"vtune"/(tag+".log")).read_text()
        require("vtune: Error:" not in log and "Assertion failed" not in log and "GPU Time:" in log,
                f"Unclean VTune collection for {tag}")
        with (raw/f"timeline-{tag}.csv").open() as handle:
            require(len(list(csv.DictReader(handle)))>1, "Empty GPU timeline")
        traces[tag]=len(tasks)
    require(len(traces)==7,"Missing VTune reports")
    result["vtune_kernel_groups"]=traces
    dev=ablation(raw/"ablate.ndjson")
    require(len(dev)==5 and all(row["n"]==96 for row in dev),"Missing ablation")
    confirm=ablation(raw/"confirm.ndjson")
    require(len(confirm)==3 and all(row["n"]==96 for row in confirm),"Missing guard test")
    for order in ("shared", "reversed"):
        extra = ablation(raw/f"confirm-{order}.ndjson")
        require(len(extra)==3 and all(r["n"]==96 for r in extra), "Incomplete instance control")
        require({r["instances"] for r in records(raw/f"confirm-{order}.ndjson")}=={order},
                "Unexpected instance control")
        confirm.extend(extra)
    for r in dev + confirm:
        if r["strategy"] not in ("split","gpu"):
            require(r["matched"]==r["n"] and r["max_abs"] < .1, "Reranking drift")
    result["reranker_calls"]=sum(row["n"] for row in dev+confirm)
    probes = projection(raw/"projection.ndjson")
    require(len(probes)==6 and all(r["rel_l2"]<.1 for r in probes),"Missing or invalid projection probes")
    result["projection_windows"]=sum(r["windows"] for r in probes)
    checks=verify_logits(raw/"checks.ndjson")
    require(len(checks)==10,"Numerical checks missing")
    require(all(r["specialization_top1"] and r["specialization_cos"]>.99 for r in checks),
            "Last-position specialization drift")
    result["logit_comparisons"]=sum(row["n"] for row in checks)
    e2e=[]
    ids={r["qid"] for r in records(raw/"confirm.ndjson")}
    require(len(ids)==32 and not ids.intersection(prompts), "Question sets overlap")
    for scenario, folder in (("two-client","e2e"),("sequential","sequential")):
        subset = end_to_end(raw/folder)
        require(len(subset)==21 and all(row["n"]==32 and row["scenario"]==scenario for row in subset),
                "Missing end-to-end trials")
        require({row["method"] for row in subset}=={"gpu","fixed","policy","compact","guarded","group","head"},
                "Incomplete strategy set")
        for row in subset:
            if row["method"] in ("compact","guarded"):
                require(row["matched"]==32, "GPU candidate selection changed")
            if row["method"] in ("fixed","policy"):
                require(row["active_npu_ms"]>0, "Inactive NPU for split")
        for f in (raw/folder).glob(scenario+"-*.ndjson"):
            require({r["qid"] for r in records(f) if "qid" in r}==ids, "Different held-out questions")
        e2e.extend(subset)
    require(len(summarize_trials(e2e))==14,"Incomplete methods or seeds")
    controlled = end_to_end(raw/"fixed-output", fixed=True)
    require(len(summarize_trials(controlled))==3 and len(controlled)==9 and
            all(t["n"]==32 and t["matched"]==32 for t in controlled), "Incomplete fixed-output controls")
    for row in controlled:
        path = "two-client-"+row["method"]+"-"+row["seed"]+".ndjson"
        ref = records(raw/"e2e"/path)[:-1]
        data = records(raw/"fixed-output"/path)[:-1]
        require([(r["qid"],r["top3_ids"]) for r in ref] == [(r["qid"],r["top3_ids"]) for r in data],
                "Natural and fixed output controls diverged")
    result.update(fixed_length_trials=len(controlled),fixed_length_requests=sum(r["n"] for r in controlled))
    result.update(heldout_questions=len(ids),e2e_trials=len(e2e),e2e_requests=sum(r["n"] for r in e2e))
    if (raw/"spec").is_dir():
        draft=json.loads((raw/"spec"/"draft.json").read_text())
        require(draft["source"]=="Qwen/Qwen2.5-0.5B-Instruct" and
                draft["args"]==hashes["i4full128"]["args"], "Unexpected draft export")
        spec=speculative(raw/"spec")
        result.update(speculative_requests=sum(r["n"] for r in spec),
                      speculative_text_matches={m:sum(r["matched"] for r in spec if r["method"]==m)
                                                for m in ("ar","gpu","cpu","lookup")})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw",type=Path)
    path=parser.parse_args().raw
    print(json.dumps(verify(path),indent=2))
