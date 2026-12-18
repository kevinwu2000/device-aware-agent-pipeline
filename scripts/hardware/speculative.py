"""Optional, separate greedy paged-attention experiment with long outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time

from hardware.export import digest, draft_weights, weights
from hardware.sweep import execute

METHODS = ("ar", "lookup", "gpu", "cpu")


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def prompts(seed):
    from rag_common import Index
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(weights("i4full128"))
    draft = AutoTokenizer.from_pretrained(draft_weights())
    if tok.get_vocab() != draft.get_vocab() or tok.all_special_ids != draft.all_special_ids:
        raise RuntimeError("Tokenizers differ")
    texts = list(Index().text.values())
    cases = []
    for i in range(4):
        tokens = []
        start = seed*3011 + i*207
        for text in texts[start:start+80]:
            tokens.extend(tok.encode(text + "\n\n"))
            if len(tokens)>=512:
                break
        if len(tokens)<512:
            raise ValueError("Incomplete context")
        passage = tok.decode(tokens[:512])
        task = "summary" if i%2==0 else "copy"
        instruction = ("Write a detailed summary of the following passages in 150 words."
                       if task=="summary" else "Copy the following passages exactly, starting with the first word.")
        cases.append((i,task,instruction+"\n\n"+passage+"\n\nResponse:\n"))
    return cases


def trial(path, method, seed):
    import openvino_genai as genai
    from hardware.generation import competitor
    from hardware.meter import Meter, dump, CLOCK
    from rag_common import ResourceMonitor

    cases = prompts(seed)
    options = {"ATTENTION_BACKEND":"PA"}
    monitor, meter = ResourceMonitor(), Meter()
    t0 = CLOCK()
    if method == "lookup":
        options["prompt_lookup"] = True
    if method in ("cpu", "gpu"):
        options["draft_model"] = genai.draft_model(str(draft_weights()), method.upper())
    pipe = genai.LLMPipeline(str(weights("i4full128")), "GPU", **options)
    load_s = (CLOCK()-t0)/1e9

    def generate(prompt, count):
        cfg = genai.GenerationConfig(max_new_tokens=count, ignore_eos=True, do_sample=False)
        if method != "ar":
            cfg.num_assistant_tokens = 4
        if method == "lookup":
            cfg.max_ngram_size = 3
        return pipe.generate([prompt], cfg)

    generate("Explain the role of caches in a computer system.", 32)
    with path.open("x") as out:
        dump(out, kind="setup", method=method, seed=seed, target="i4full128", load_s=load_s,
             backend="PA", **monitor.take())
        for mode in ("idle","npu"):
            with competitor(mode) as counts:
                time.sleep(.2)
                jobs = [(i, task, prompt, count) for i,task,prompt in cases for count in (32,128)
                        if mode=="idle" or (i<2 and count==128)]
                random.Random(291+seed).shuffle(jobs)
                for i,task,prompt,count in jobs:
                    monitor.take()
                    start = meter.snapshot()
                    t = CLOCK()
                    res = generate(prompt,count)
                    ms = (CLOCK()-t)/1e6
                    hardware = meter.end(start)
                    m, more = res.perf_metrics, res.extended_perf_metrics
                    if m.get_num_generated_tokens() != count:
                        raise ValueError("Wrong generation length")
                    stats = {}
                    if method in ("cpu","gpu"):
                        target, draft = more.main_model_metrics, more.draft_model_metrics
                        stats.update(proposed=more.get_num_draft_tokens(), accepted=more.get_num_accepted_tokens(),
                                     rejected=more.get_num_rejected_tokens(),
                                     draft_processed=more.get_num_draft_processed_tokens(),
                                     draft_ms=draft.get_inference_duration().mean,
                                     target_ms=target.get_inference_duration().mean,
                                     verify_ms=target.get_latency().mean)
                    dump(out, kind="generation", seed=seed, method=method, mode=mode, task=task, case=i,
                         count=count, in_tokens=m.get_num_input_tokens(), prompt_sha=sha(prompt),
                         output_sha=sha(res.texts[0]), wall_ms=ms, ttft_ms=m.get_ttft().mean,
                         infer_us=m.raw_metrics.token_infer_durations, **stats, **hardware, **monitor.take())
            dump(out, kind="end", mode=mode, competitor=counts)
    meter.close()
    monitor.stop()


def main():
    from datetime import datetime
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--until", type=datetime.fromisoformat, required=True)
    p.add_argument("--method", choices=METHODS)
    p.add_argument("--seed", type=int)
    a = p.parse_args()
    if a.until.tzinfo is None or a.until.timestamp()-time.time()<30:
        p.error("Require an active reservation and UTC offset")
    if a.method:
        trial(a.out,a.method,a.seed)
        return
    a.out.mkdir(exist_ok=True, parents=True)
    for model in (weights("i4full128"), draft_weights()):
        info=json.loads((model/"export.json").read_text())
        if info["weights_sha256"]!=digest(model/"openvino_model.bin"):
            raise ValueError(f"Unexpected export in {model}")
    manifest=a.out/"draft.json"
    if not manifest.exists():
        manifest.write_text((draft_weights()/"export.json").read_text())
    elif manifest.read_bytes()!=(draft_weights()/"export.json").read_bytes():
        raise ValueError("Draft manifest changed")
    with (a.out/"runs.ndjson").open("x") as status:
        for seed in range(3):
            order = list(METHODS)
            random.Random(2914+seed).shuffle(order)
            for method in order:
                remaining = min(240,a.until.timestamp()-time.time()-30)
                if remaining<60:
                    raise TimeoutError("Slot ending")
                tag = f"{method}-{seed}"
                print(datetime.now().isoformat(timespec="seconds"),tag,flush=True)
                cmd = [sys.executable, "-m", "hardware.speculative", str(a.out/(tag+".ndjson")),
                       "--until", a.until.isoformat(), "--method", method, "--seed", str(seed)]
                rc = execute(cmd,a.out/(tag+".log"),remaining)
                print(json.dumps(dict(tag=tag,code=rc)),file=status,flush=True)
                if rc:
                    raise RuntimeError(f"Check {tag}.log")


if __name__=="__main__":
    main()
