"""Numerical checks and a layer-specific throughput reference for each GPU export."""
import argparse
import json
from pathlib import Path

import numpy as np
import openvino as ov
from transformers import AutoTokenizer

from hardware.export import FORMATS, weights
from hardware.device import verify_device
from hardware.generation import inputs, prepare, profile
from hardware.meter import CLOCK, dump
from rag_common import Index, load_questions, qa_prompt


def layer(core, name, out):
    model = core.read_model(weights(name) / "openvino_model.xml")
    target, = [op for op in model.get_ordered_ops() if op.get_type_name() == "MatMul"
               and "layers.0.mlp.up_proj/" in op.get_friendly_name()]
    n, k, width = 2048, 1536, 8960
    inp = ov.opset13.parameter([1, n, k], target.input_value(0).get_element_type())
    target.input(0).replace_source_output(inp.output(0))
    sub = ov.Model([target], [inp])
    sub.validate_nodes_and_infer_types()
    if list(sub.output().shape) != [1, n, width]:
        raise ValueError("Unexpected layer")
    data = np.random.default_rng(291).normal(0, .2, (1, n, k)).astype("f")
    for trace in (True, False):
        c = core.compile_model(sub, "GPU", {"PERF_COUNT": trace, "INFERENCE_PRECISION_HINT": "f16"})
        verify_device(c.get_property("EXECUTION_DEVICES"), "GPU")
        r = c.create_infer_request()
        r.get_input_tensor(0).data[:] = data
        for _ in range(4):
            r.infer()
        if trace:
            dump(out, kind="layer_profile", name=name, ops=profile(r))
            continue
        for rep in range(7):
            start = CLOCK()
            for _ in range(12):
                r.infer()
            ns = CLOCK()-start
            dump(out, kind="layer", name=name, rep=rep, ops=12*2*n*k*width, ns=ns)
        if not np.isfinite(r.get_output_tensor(0).data).all():
            raise ValueError("Nonfinite layer outputs")


def compare(data, ref):
    x, y = data.astype("d").flatten(), ref.astype("d").flatten()
    if not np.isfinite(x).all() or x.size != 151936:
        raise ValueError("Invalid logits")
    return dict(cosine=float((x@y)/(np.linalg.norm(x)*np.linalg.norm(y))),
                rmse=float(np.mean((x-y)**2)**.5), top1=int(x.argmax()), ref=int(y.argmax()),
                overlap10=len(set(np.argpartition(x, -10)[-10:]) & set(np.argpartition(y, -10)[-10:])))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--fixture", type=Path, required=True)
    a = p.parse_args()
    idx = Index()
    qs = {q["qid"]: q for q in load_questions("eval")}
    tok = AutoTokenizer.from_pretrained(weights("fp16"))
    cases = []
    for line in a.fixture.read_text().splitlines()[:16]:
        row = json.loads(line)
        text = qa_prompt(qs[row["qid"]]["question"], [idx.text[i] for i in row["top"]])
        cases.append(inputs(np.array([tok.encode(text)], dtype=np.int64)))
    core = ov.Core()
    ref = []
    with a.out.open("x") as out:
        for name in FORMATS:
            print(name, flush=True)
            compiled, meta = prepare(name)
            req = compiled.create_infer_request()
            for i, data in enumerate(cases):
                req.reset_state()
                req.infer(data, share_outputs=True)
                y = req.get_output_tensor(0).data[0,-1].copy()
                if name == "fp16":
                    ref.append(y)
                dump(out, kind="logits", name=name, case=i, **compare(y, ref[i]))
                if i == 0:
                    # Verify last-position specialization against the original, full-logit IR.
                    original = core.compile_model(weights(name) / "openvino_model.xml", "GPU",
                                                  {"KV_CACHE_PRECISION": "f16", "INFERENCE_PRECISION_HINT": "f16"})
                    check = original.create_infer_request()
                    check.infer(data, share_outputs=True)
                    z = check.get_output_tensor(0).data[0, -1].copy()
                    dump(out, kind="specialization", name=name, **compare(y, z))
                    del check, original
            del req, compiled
            layer(core, name, out)


if __name__ == "__main__":
    main()
