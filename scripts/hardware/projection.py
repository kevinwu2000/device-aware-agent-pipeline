"""Compare packed and pre-expanded copies of the same Qwen up projection on GPU."""
import argparse
from pathlib import Path
import random

import numpy as np
import openvino as ov

from hardware.device import verify_device
from hardware.export import weights
from hardware.generation import profile
from hardware.meter import CLOCK, Meter, dump


def projection(core, length):
    model = core.read_model(weights("i4s128") / "openvino_model.xml")
    target, = [op for op in model.get_ordered_ops() if op.get_type_name() == "MatMul"
               and "layers.0.mlp.up_proj/" in op.get_friendly_name()]
    x = ov.opset13.parameter([1, length, 1536], target.input_value(0).get_element_type())
    w = target.input_value(1)
    # Resolve only the fixed weights on CPU, before GPU compilation or timing.
    const = core.compile_model(ov.Model([w], []), "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
    expanded = const({})[0].copy()
    if expanded.size != 8960*1536 or not np.isfinite(expanded).all():
        raise ValueError("Unexpected projection weights")
    attrs = target.get_attributes()
    def graph(weight):
        node = ov.opset13.matmul(x, weight, attrs["transpose_a"], attrs["transpose_b"])
        graph = ov.Model([node], [x])
        if list(graph.output().shape) != [1, length, 8960]:
            raise ValueError("Unexpected projection shape")
        return graph
    return graph(w), graph(ov.opset13.constant(expanded))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    core, meter = ov.Core(), Meter()
    with a.out.open("x") as out:
        for n, repeats in [(1, 300), (1024, 12)]:
            packed, expanded = projection(core, n)
            data = np.random.default_rng(291).normal(0, .2, (1,n,1536)).astype("f")
            requests = {}
            for name, model in [("expanded", expanded), ("packed_dq_off", packed), ("packed_auto", packed)]:
                cfg = {"INFERENCE_PRECISION_HINT": "f16"}
                if name == "packed_dq_off":
                    cfg["DYNAMIC_QUANTIZATION_GROUP_SIZE"] = 0
                for trace in (True, False):
                    c = core.compile_model(model, "GPU", dict(cfg, PERF_COUNT=trace))
                    verify_device(c.get_property("EXECUTION_DEVICES"), "GPU")
                    r = c.create_infer_request()
                    r.get_input_tensor(0).data[:] = data
                    for _ in range(5):
                        r.infer()
                    if trace:
                        dump(out, kind="profile", n=n, name=name, ops=profile(r), config=cfg,
                             dynamic_group=c.get_property("DYNAMIC_QUANTIZATION_GROUP_SIZE"))
                    else:
                        requests[name] = r
            ref = requests["expanded"].get_output_tensor(0).data.astype("d")
            for name, req in requests.items():
                value = req.get_output_tensor(0).data.astype("d")
                rel_error = np.linalg.norm(value-ref)/np.linalg.norm(ref)
                if not np.isfinite(rel_error) or rel_error > .1:
                    raise ValueError(f"Invalid {name} relative error: {rel_error}")
                dump(out, kind="check", n=n, name=name, rel_l2=float(rel_error))
            order = list(requests)
            for rep in range(9):
                random.Random(291+rep).shuffle(order)
                for name in order:
                    req = requests[name]
                    start = meter.snapshot()
                    t = CLOCK()
                    for _ in range(repeats):
                        req.infer()
                    ns = CLOCK()-t
                    dump(out, kind="time", n=n, name=name, rep=rep, count=repeats, ns=ns,
                         **meter.end(start))
    meter.close()


if __name__ == "__main__":
    main()
