"""Validate IMC against payload and measure large-buffer copy and FP16 GEMM."""
import argparse
import time
from pathlib import Path

import numpy as np
import openvino as ov
import pyopencl as cl

from hardware.meter import CLOCK, Meter, dump


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    device, = [d for p in cl.get_platforms() for d in p.get_devices(cl.device_type.GPU)
               if d.vendor_id == 0x8086]
    ctx = cl.Context([device])
    q = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)
    program = cl.Program(ctx, """
    kernel void stream(global const float4 *a, global float4 *b) {
        size_t i = get_global_id(0);
        b[i] = a[i];
    }
    """).build()
    kernel = cl.Kernel(program, "stream")
    rng = np.random.default_rng(291)
    m = Meter()
    with args.output.open("x") as out:
        dump(out, test="device", device=device.name, driver=device.driver_version,
             cl_mhz=device.max_clock_frequency, units=device.max_compute_units, errors=m.errors)
        for size in [64, 256]:
            x = rng.random(size * 2**18, dtype=np.float32)
            a = cl.Buffer(ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=x)
            b = cl.Buffer(ctx, cl.mem_flags.WRITE_ONLY, x.nbytes)
            def copy():
                return kernel(q, (x.size // 4,), None, a, b)
            copy().wait()
            y = np.empty_like(x)
            cl.enqueue_copy(q, y, b).wait()
            np.testing.assert_array_equal(y, x)
            for rep in range(7):
                if rep == 0:
                    start = m.snapshot()
                    time.sleep(.35)
                    dump(out, test="idle", **m.end(start))
                count = 8192 // size
                start = m.snapshot()
                events = [copy() for _ in range(count)]
                events[-1].wait()
                metrics = m.end(start)
                durations = [e.profile.end - e.profile.start for e in events]
                dump(out, test="copy", mib=size, rep=rep, payload_bytes=2*x.nbytes*count,
                     kernel_ns=durations, **metrics)
        for n in [1024, 2048, 4096]:
            a, b = [ov.opset13.parameter([n, n], ov.Type.f16) for _ in range(2)]
            model = ov.Model([ov.opset13.matmul(a, b, False, False)], [a, b])
            compiled = ov.Core().compile_model(model, "GPU", {"INFERENCE_PRECISION_HINT": "f16"})
            req = compiled.create_infer_request()
            x, y = [rng.uniform(-.1, .1, (n, n)).astype(np.float16) for _ in range(2)]
            req.get_input_tensor(0).data[:] = x
            req.get_input_tensor(1).data[:] = y
            for _ in range(3):
                req.infer()
            actual = req.get_output_tensor(0).data[:8, :8].copy()
            ref = x[:8].astype("f") @ y[:, :8].astype("f")
            np.testing.assert_allclose(actual, ref, atol=.003, rtol=.01)
            for rep in range(7):
                count = max(5, int(1.0e12 / (2*n**3)))
                start = m.snapshot()
                t0 = CLOCK()
                for _ in range(count):
                    req.infer()
                ns = CLOCK() - t0
                dump(out, test="gemm", n=n, rep=rep, count=count, ns=ns, flops=2*n**3*count,
                     max_sample_error=float(abs(actual - ref).max()), device=compiled.get_property("EXECUTION_DEVICES"),
                     **m.end(start))
    m.close()


if __name__ == "__main__":
    main()
