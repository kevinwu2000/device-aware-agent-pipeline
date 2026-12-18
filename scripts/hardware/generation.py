"""Stage-isolated OpenVINO probes. Deployment timings use GenAI separately."""
import argparse
from contextlib import contextmanager
import hashlib
import multiprocessing as mp
from pathlib import Path
import random
import time

import numpy as np
import openvino as ov

from hardware.export import weights
from hardware.device import verify_device
from hardware.meter import CLOCK, Meter, dump


def profile(req):
    return [[x.node_name, x.node_type, x.exec_type, round(x.real_time.total_seconds()*1e6, 3),
             round(x.cpu_time.total_seconds()*1e6, 3)] for x in req.profiling_info
            if x.status == ov.ProfilingInfo.Status.EXECUTED]


def prompt_ids(length, batch, rep):
    # Uniform non-special tokens for dense work only. Quality uses real RAG prompts.
    return np.random.default_rng(291000 + rep).integers(500, 15000, (batch, length), dtype=np.int64)


def prepare(name, profiling=False):
    core = ov.Core()
    model = core.read_model(weights(name) / "openvino_model.xml")
    head = model.output().get_node().input_value(0).get_node()
    if head.get_type_name() != "MatMul" or "lm_head" not in head.friendly_name:
        raise ValueError("Unknown LM head")
    # Only the last position predicts a new token. Leave all KV state updates intact.
    last = ov.opset13.gather(head.input_value(0), np.array([-1], "i8"), np.array(1, "i8"))
    head.input(0).replace_source_output(last.output(0))
    model.validate_nodes_and_infer_types()
    cfg = {"PERF_COUNT": profiling, "INFERENCE_PRECISION_HINT": "f16", "KV_CACHE_PRECISION": "f16"}
    compiled = core.compile_model(model, "GPU", cfg)
    verify_device(compiled.get_property("EXECUTION_DEVICES"), "GPU")
    meta = {k: str(compiled.get_property(k)) for k in ("EXECUTION_DEVICES", "KV_CACHE_PRECISION",
            "INFERENCE_PRECISION_HINT", "DYNAMIC_QUANTIZATION_GROUP_SIZE")}
    return compiled, meta


def inputs(ids, offset=0):
    b, n = ids.shape
    return dict(input_ids=ids, attention_mask=np.ones((b, offset+n), "i8"),
                position_ids=np.tile(np.arange(offset, offset+n, dtype="i8"), (b, 1)),
                beam_idx=np.arange(b, dtype="i4"))


def step(req, data):
    req.infer(data, share_inputs=True, share_outputs=True)
    logits = req.get_output_tensor(0).data[:, -1, :]
    return logits.argmax(axis=-1).reshape(-1, 1)


def run(req, meter, ids, steps, profiled=False):
    req.reset_state()
    b, length = ids.shape
    data = inputs(ids)
    feed = [inputs(np.zeros((b, 1), "i8"), length+i) for i in range(steps)]
    start = meter.snapshot()
    t = CLOCK()
    token = step(req, data)
    pre_ns = CLOCK() - t
    pre = meter.end(start)
    pre_ops = profile(req) if profiled else []
    if not np.isfinite(req.get_output_tensor(0).data).all():
        raise ValueError("Nonfinite prefill")
    tokens = [token]
    start = meter.snapshot()
    t = CLOCK()
    for data in feed:
        data["input_ids"] = tokens[-1]
        tokens.append(step(req, data))
    decode_ns = CLOCK() - t
    dec = meter.end(start)
    if not np.isfinite(req.get_output_tensor(0).data).all():
        raise ValueError("Nonfinite decode")
    return dict(batch=b, length=length, steps=steps, pre_ns=pre_ns, decode_ns=decode_ns,
                pre=pre, dec=dec, ids_hash=hashlib.sha256(ids.tobytes()).hexdigest(),
                tokens=np.hstack(tokens).tolist(), pre_ops=pre_ops, dec_ops=profile(req) if profiled else [])


def worker(conn, mode):
    """Dedicated competing process. Signal only after warmup. No IPC in the hot loop."""
    if mode.startswith("npu") or mode == "tokenize":
        from rag_common import Reranker, model_path
        from transformers import AutoTokenizer
        if mode == "tokenize":
            tok = AutoTokenizer.from_pretrained(model_path("rerank"))
            def work():
                tok(["Why?"]*20, ["The sample text is here. "*36]*20, padding="max_length",
                    max_length=256, truncation="only_second", return_tensors="np")
        else:
            rr = Reranker("NPU", 20, 256)
            verify_device(rr.exec_devices, "NPU")
            enc, _ = rr.tokenize(["Why?"]*20, ["The sample text is here. "*36]*20)
            def work():
                rr.infer(enc)
                if mode == "npu_half":
                    time.sleep(.16)
    elif mode in ("stream", "cache"):
        n = 2**26 if mode == "stream" else 2**14
        x, y = np.ones(n, "f"), np.empty(n, "f")
        def work():
            np.copyto(y, x)
    else:
        raise ValueError(mode)
    work()
    conn.send("ready")
    while conn.recv() == "start":
        work()
        conn.send("running")
        count = 0
        t = CLOCK()
        while not conn.poll():
            work()
            count += 1
        assert conn.recv() == "stop"
        conn.send([count, (CLOCK()-t)/1e9])


@contextmanager
def competitor(mode):
    if mode == "idle":
        yield {}
        return
    ctx = mp.get_context("spawn")
    conn, child = ctx.Pipe()
    proc = ctx.Process(target=worker, args=(child, mode), daemon=True)
    proc.start()
    child.close()
    try:
        if not conn.poll(240) or conn.recv() != "ready":
            raise RuntimeError("Competing process failed")
        conn.send("start")
        if not conn.poll(30) or conn.recv() != "running":
            raise RuntimeError("Competing process failed to start")
        stats = {}
        yield stats
        conn.send("stop")
        if not conn.poll(30):
            raise RuntimeError("Competing process stalled")
        stats["iterations"], stats["seconds"] = conn.recv()
        conn.send("quit")
        proc.join(10)
        if proc.exitcode != 0:
            raise RuntimeError("Competing process did not exit normally")
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(5)
        conn.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--model", default="deployed")
    p.add_argument("--modes", nargs="+", default=["idle"])
    p.add_argument("--profile", action="store_true")
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--round", type=int, default=0)
    a = p.parse_args()
    compiled, meta = prepare(a.model, a.profile)
    req, meter = compiled.create_infer_request(), Meter()
    with a.output.open("x") as out:
        dump(out, model=a.model, runtime=meta, profiling=a.profile, pmu_errors=meter.errors)
        cells = [(1024, 1)] if not a.sweep else [(128, 1), (512, 1), (1024, 1), (2048, 1),
                                                (512, 2), (512, 4), (512, 8)]
        modes = list(a.modes)
        random.Random(291+a.round).shuffle(modes)
        for n, b in cells:
            run(req, meter, prompt_ids(n, b, 800), 3)
            for mode in modes:
                print(n, b, mode, flush=True)
                with competitor(mode) as stats:
                    time.sleep(.25)
                    for rep in range(a.reps):
                        ids = prompt_ids(n, b, 100*a.round+rep)
                        row = run(req, meter, ids, a.steps, a.profile)
                        dump(out, mode=mode, rep=rep, model=a.model, trial=a.round, **row)
                dump(out, mode=mode, competitor=stats, batch=b, length=n)
    meter.close()


if __name__ == "__main__":
    main()
