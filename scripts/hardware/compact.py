"""Opt-in all-GPU reranker. Preserve each 256-token input and original candidate ID."""
import time
import numpy as np


def partition(lengths, block=5, compact=True):
    lengths = np.asarray(lengths)
    if lengths.shape != (20,) or not (np.all(lengths > 0) and np.all(lengths <= 256)):
        raise ValueError("Expected 20 lengths in [1, 256]")
    if block not in (5, 10):
        raise ValueError("block must be 5 or 10")
    order = np.argsort(lengths, kind="stable")
    for ids in order.reshape(-1, block):
        longest = int(lengths[ids[-1]])
        width = max(128, 64*((longest+63)//64)) if compact else 256
        yield ids, width


class CompactReranker:
    """Length buckets on one GPU, without shortened truncation or changing devices."""
    def __init__(self, block=5, compact=True, factory=None, guarded=False):
        from hardware.device import verify_device
        if factory is None:
            from rag_common import Reranker
            factory = Reranker
        self.block = block
        self.compact = compact
        start = time.perf_counter()
        self.models = {}
        for width in ([128, 192, 256] if compact else [256]):
            model = factory("GPU", batch=block, seq=width)
            verify_device(model.exec_devices, "GPU")
            model.score("warmup", ["test"]*block)
            self.models[width] = model
        self.fallback = None
        if guarded:
            if block != 5 or not compact:
                raise ValueError("Guard calibrated only on compact groups of five")
            self.fallback = factory("GPU", batch=20, seq=256)
            verify_device(self.fallback.exec_devices, "GPU")
            self.fallback.score("warmup", ["test"]*20)
        self.exec_devices = self.models[256].exec_devices
        self.load_s = time.perf_counter() - start
        self.tok = self.models[256].tok
        if self.tok.padding_side != "right":
            raise ValueError("Right padding required")

    def score(self, query, passages):
        if len(passages) != 20:
            raise ValueError("Expected 20 passages")
        enc = self.tok([query]*20, passages, max_length=256, padding="max_length",
                       truncation="only_second", return_tensors="np")
        lengths = enc["attention_mask"].sum(axis=1)
        plan = list(partition(lengths, self.block, self.compact))
        # The 240 and 256 mean-width bins did not repay the extra launches on dev.
        if self.fallback is not None and sum(width for _,width in plan) > 224*len(plan):
            self.widths = [256]
            scores = self.fallback.infer(enc)[:, 0]
            if not np.isfinite(scores).all():
                raise ValueError("Non-finite logits")
            return scores
        self.widths = []
        scores = np.empty(20, dtype=np.float32)
        for ids, width in plan:
            model = self.models[width]
            self.widths.append(width)
            inputs = {name: enc[name][ids, :width] for name in model.names}
            scores[ids] = model.infer(inputs)[:, 0]
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite logits")
        return scores
