"""Time resident encoders and the corrected split on real retrieved candidates."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
from pathlib import Path

import numpy as np

import rag_common as rag
from hardware.device import verify_device
from hardware.generation import profile
from hardware.meter import CLOCK, Meter, dump
from placement import ADAPTIVE, PROFILE, SplitReranker


@contextmanager
def profiling(enabled):
    old = rag.compile_props
    if enabled:
        rag.compile_props = lambda device, cold=False: dict(old(device, cold), PERF_COUNT=True)
    try:
        yield
    finally:
        rag.compile_props = old


class TraceReranker(rag.Reranker):
    """Production split with per-branch monotonic host timestamps."""
    def infer(self, enc):
        start = CLOCK()
        result = super().infer(enc)
        self.last = [start, CLOCK(), self.batch, self.seq]
        return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--device", choices=["GPU", "CPU", "NPU", "split"], default="GPU")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--batches", nargs="+", type=int, default=[1, 5, 10, 20])
    p.add_argument("--reps", type=int, default=12)
    a = p.parse_args()
    idx = rag.Index()
    emb = rag.Embedder("GPU")
    samples = []
    for q in rag.load_questions("dev")[100:101+a.reps]:
        text = q["question"]
        ids = idx.search(emb.embed([rag.QUERY_PREFIX + text])[0], 20)
        samples.append((text, [idx.text[i] for i in ids]))
    del emb, idx
    m, mon = Meter(), rag.ResourceMonitor()
    with a.output.open("x") as out, profiling(a.profile), ThreadPoolExecutor(1) as pool:
        for batch in ([20] if a.device == "split" else [0, *a.batches]):
            if a.device == "split":
                model = SplitReranker(ADAPTIVE, json.loads(PROFILE.read_text()), pool, TraceReranker)
            elif batch:
                model = rag.Reranker(a.device, batch, 256)
            else:
                model = rag.Embedder(a.device)
            if a.device != "split":
                verify_device(model.exec_devices, a.device)
            meta = dict(stage="rerank" if batch else "embed", batch=batch or 1, device=a.device,
                        exec_devices=model.exec_devices, load_s=model.load_s, profile=a.profile)
            mon.take()
            for rep, (q, docs) in enumerate(samples, -1):
                metrics = {}
                if a.device == "split":
                    start = m.snapshot()
                    t = CLOCK()
                    scores = model.score(q, docs)
                    end = CLOCK()
                    for key, group in (("gpu", model.gpu), ("npu", model.npu)):
                        used = next(x for x in group.values() if x.last[0] >= t)
                        metrics[key] = used.last
                        if a.profile:
                            metrics[key + "_ops"] = profile(used.req)
                    metrics["wait_after_gpu_ms"] = (end - metrics["gpu"][1])/1e6
                else:
                    texts = [q]*batch if batch else [rag.QUERY_PREFIX+q]
                    pairs = docs[:batch] if batch else None
                    start = m.snapshot()
                    t = CLOCK()
                    enc, _ = model.tokenize(texts, pairs)
                    t1 = CLOCK()
                    scores = model.infer(enc)
                    end = CLOCK()
                    metrics.update(tokenize_ms=(t1-t)/1e6, infer_ms=(end-t1)/1e6,
                                   sizes=enc["attention_mask"].sum(1).tolist(),
                                   input_bytes=sum(enc[k].nbytes for k in model.names),
                                   output_bytes=scores.nbytes)
                counters = m.end(start)
                if a.profile and a.device != "split":
                    metrics["ops"] = profile(model.req)
                if not np.isfinite(scores).all():
                    raise ValueError("Non-finite output")
                dump(out, **meta, rep=rep, elapsed_ms=(end-t)/1e6, **metrics, **counters, **mon.take())
            del model
    m.close()
    mon.stop()


if __name__ == "__main__":
    main()
