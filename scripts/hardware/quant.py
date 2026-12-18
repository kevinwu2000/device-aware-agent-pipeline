"""Measure unmodified GenAI and compare matched answers with fixed retrieval."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np
import openvino_genai as genai
from transformers import AutoTokenizer

from hardware.export import FORMATS, weights, digest
from hardware.generation import competitor
from hardware.meter import Meter, dump
from harness import make_prompt
from rag_common import (LLM, Index, Embedder, Reranker, ResourceMonitor, QUERY_PREFIX,
                        load_questions, em_f1, qa_prompt, model_path)


def fingerprint(text):
    return hashlib.sha256(text.encode()).hexdigest()


def fixture(path, n):
    idx = Index()
    embed = Embedder("GPU")
    rr = Reranker("GPU")
    qs = load_questions("eval")
    with path.open("x") as out:
        for qi in np.random.default_rng(291216).permutation(len(qs))[:n]:
            q = qs[qi]["question"]
            candidates = idx.search(embed.embed([QUERY_PREFIX+q])[0], 20)
            scores = rr.score(q, [idx.text[p] for p in candidates])
            top = [candidates[i] for i in np.argsort(-scores)[:3]]
            prompt = qa_prompt(q, [idx.text[p] for p in top])
            dump(out, qid=qs[qi]["qid"], top=top, sha=fingerprint(prompt))


def prompts(fixture_path, lengths, reps, seed):
    idx = Index()
    tok = AutoTokenizer.from_pretrained(model_path("llm"))
    texts = list(idx.text.values())
    for r in range(reps):
        for i, length in enumerate(lengths):
            # No common text prefix across successive calls.
            start = (seed*4001 + r*201 + i*47) % (len(texts)-200)
            yield "speed", length, r, make_prompt(tok, texts, length, start), None
    if fixture_path:
        qs = {q["qid"]: q for q in load_questions("eval")}
        for line in fixture_path.read_text().splitlines():
            row = json.loads(line)
            q = qs[row["qid"]]
            prompt = qa_prompt(q["question"], [idx.text[p] for p in row["top"]])
            if fingerprint(prompt) != row["sha"]:
                raise ValueError("Fixture inputs changed")
            yield "quality", None, q["qid"], prompt, q["answers"]


def ir_info(path):
    tree = ET.parse(path / "openvino_model.xml")
    hist = Counter()
    for layer in tree.iter("layer"):
        if layer.get("type") == "Const":
            data = layer.find("data")
            hist[data.get("element_type")] += int(data.get("size"))
    return dict(storage=(path/"openvino_model.bin").stat().st_size, constants=hist,
                hash=digest(path/"openvino_model.bin"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--freeze", type=int)
    p.add_argument("--fixture", type=Path)
    p.add_argument("--model", choices=[*FORMATS, "deployed"], default="deployed")
    p.add_argument("--device", choices=["CPU", "GPU", "NPU"], default="GPU")
    p.add_argument("--lengths", nargs="+", type=int, default=[256, 1024])
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--round", type=int, default=0)
    p.add_argument("--stress", action="store_true")
    a = p.parse_args()
    if a.freeze:
        fixture(a.out, a.freeze)
        return
    if a.device == "NPU" and a.stress:
        p.error("NPU generation is a separate compatibility probe")
    path = weights(a.model)
    items = list(prompts(a.fixture, a.lengths, a.reps, a.round))
    info = ir_info(path)
    mon = ResourceMonitor()
    with a.out.open("x") as out:
        base = dict(model=a.model, device=a.device, trial=a.round)
        dump(out, kind="ir", **base, **info, **mon.now())
        # Use exactly the production generate() wrapper with a selectable export.
        options = dict(MAX_PROMPT_LEN=1152, MIN_RESPONSE_LEN=64) if a.device == "NPU" else {}
        llm = LLM.__new__(LLM)
        t = time.perf_counter()
        llm.pipe = genai.LLMPipeline(str(path), a.device, **options)
        load_s = time.perf_counter()-t
        dump(out, kind="load", load_s=load_s, **base, **mon.take())
        meter = Meter()
        warm = llm.generate("What is the capital of France? Reply with one word.", max_new_tokens=12)
        dump(out, kind="warmup", **base, **warm, **mon.take())
        for mode in (["idle", "npu"] if a.stress else ["idle"]):
            with competitor(mode) as stats:
                time.sleep(.2)
                for kind, length, rep, prompt, golds in items:
                    if mode == "npu" and (kind != "speed" or length != max(a.lengths)):
                        continue
                    mon.take()
                    start = meter.snapshot()
                    r = llm.generate(prompt, max_new_tokens=a.tokens if kind == "speed" else 32,
                                     ignore_eos=kind == "speed")
                    metrics = meter.end(start)
                    peaks = mon.take()
                    if kind == "speed" and r["out_tokens"] != a.tokens:
                        raise RuntimeError(f"Unexpected token count {r['out_tokens']}")
                    if golds:
                        r["em"], r["f1"] = em_f1(r["text"], golds)
                    dump(out, kind=kind, mode=mode, rep=rep, length=length, prompt_sha=fingerprint(prompt),
                         **base, **r, **metrics, **peaks)
            dump(out, kind="end", **base, mode=mode, competitor=stats)
        meter.close()
    mon.stop()


if __name__ == "__main__":
    main()
