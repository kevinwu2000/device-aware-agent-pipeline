"""Matched reranking replay with a shuffled order within every question."""
import argparse
from copy import copy
import json
from pathlib import Path
import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from hardware.compact import CompactReranker
from hardware.meter import CLOCK, Meter, dump
from placement import SplitReranker, ADAPTIVE, PROFILE
from rag_common import (Reranker, Index, Embedder, QUERY_PREFIX, load_questions, ResourceMonitor)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--split", choices=["dev", "eval"], default="dev")
    p.add_argument("--confirm", action="store_true", help="Compare guard on the end-to-end evaluation block")
    p.add_argument("--instances", choices=["independent", "reversed", "shared"], default="independent",
                   help="control compiled model instances in the guard check")
    p.add_argument("--n", type=int, default=32)
    p.add_argument("--rounds", type=int, default=3)
    a = p.parse_args()
    if a.instances != "independent" and not a.confirm:
        p.error("--instances requires --confirm")
    idx, emb = Index(), Embedder("GPU")
    samples = []
    offset = 312 if a.confirm else 200
    for q in load_questions("eval" if a.confirm else a.split)[offset:offset+a.n]:
        text = q["question"]
        ids = idx.search(emb.embed([QUERY_PREFIX + text])[0], 20)
        samples.append((q, ids, [idx.text[k] for k in ids]))
    if len(samples) != a.n:
        raise ValueError("Incomplete sample")
    del idx, emb
    with ThreadPoolExecutor(1) as pool, a.out.open("x") as out:
        meter, mon = Meter(), ResourceMonitor()
        if a.instances == "shared":
            # No concurrent calls here. Both paths use exactly the same request per shape.
            guarded = CompactReranker(guarded=True)
            compact = copy(guarded)
            compact.fallback = None
            models = {"gpu": guarded.fallback, "compact5": compact, "guarded": guarded}
        elif a.instances == "reversed":
            baseline = Reranker("GPU")
            guarded = CompactReranker(guarded=True)
            models = {"gpu": baseline, "compact5": CompactReranker(5), "guarded": guarded}
        elif a.confirm:
            models = {"gpu": Reranker("GPU"), "compact5": CompactReranker(5),
                      "guarded": CompactReranker(guarded=True)}
        else:
            models = {"gpu": Reranker("GPU"), "fixed5": CompactReranker(5, False),
                      "compact5": CompactReranker(5), "compact10": CompactReranker(10),
                      "split": SplitReranker(ADAPTIVE, json.loads(PROFILE.read_text()), pool, Reranker)}
        for model in models.values():
            model.score("warmup", ["test"]*20)
        tags = list(models)
        for seed in range(a.rounds):
            rng = random.Random(2910 + seed)
            rng.shuffle(samples)
            for q, ids, passages in samples:
                rng.shuffle(tags)
                for name in tags:
                    model = models[name]
                    start = meter.snapshot()
                    t = CLOCK()
                    scores = model.score(q["question"], passages)
                    ms = (CLOCK()-t)/1e6
                    metrics = meter.end(start)
                    if not np.isfinite(scores).all():
                        raise ValueError("Non-finite reranker scores")
                    top = [ids[i] for i in np.argsort(-scores)[:3]]
                    gold = set(q["gold_pids"])
                    dump(out, instances=a.instances, seed=seed, qid=q["qid"], strategy=name, scores=scores.tolist(),
                         ids=ids, top=top, recall=len(gold.intersection(top))/len(gold),
                         widths=getattr(model, "widths", None), ms=ms, **metrics, **mon.take())
        meter.close()
        mon.stop()


if __name__ == "__main__":
    main()
