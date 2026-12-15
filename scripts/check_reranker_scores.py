"""Check raw iGPU/NPU reranker scores on identical inputs and shuffled rows."""
import argparse

import numpy as np

from rag_common import Reranker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", type=int, default=128, choices=(128, 256))
    args = parser.parse_args()
    query = "Which city is the capital of France?"
    passages = [
        "Paris is the capital of France.",
        "Lyon is a city in France.",
        "Rome is the capital of Italy.",
        "Paris is the largest city in France.",
        "Berlin is the capital of Germany.",
    ]
    batch = len(passages)
    gpu = Reranker("GPU", batch, args.seq)
    npu = Reranker("NPU", batch, args.seq)
    inputs, _ = gpu.tokenize([query] * batch, passages)
    reference = gpu.infer(inputs)[:, 0]
    # Rotate every passage through all physical rows. Also repeat one passage
    # across the entire batch to isolate row effects from passage differences.
    orders = [np.roll(np.arange(batch), n) for n in range(batch)]
    orders.append(np.zeros(batch, dtype=int))
    worst = 0.0
    for order in orders:
        actual = npu.infer({k: v[order] for k, v in inputs.items()})[:, 0]
        error = np.abs(actual - reference[order])
        worst = max(worst, float(error.max()))
        np.testing.assert_allclose(actual, reference[order], rtol=0, atol=0.1,
                                   err_msg=f"NPU scores for rows {order.tolist()}")
    print(f"Passed {len(orders)} layouts at {batch} x {args.seq}. "
          f"Maximum absolute raw score difference from iGPU: {worst:.5f}")


if __name__ == "__main__":
    main()
