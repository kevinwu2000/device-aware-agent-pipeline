"""Qwen2.5-1.5B useful dense operations. These are estimates, not instruction counts."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Decoder:
    layers: int = 28
    hidden: int = 1536
    intermediate: int = 8960
    heads: int = 12
    kv_heads: int = 2
    vocab: int = 151936

    @property
    def kv(self):
        return self.hidden * self.kv_heads // self.heads

    @property
    def linear(self):
        # per-layer Q,K,V,O plus gate, up and down projections
        h = self.hidden
        return self.layers * (2*h*h + 2*h*self.kv + 3*h*self.intermediate)

    def work(self, phase, batch, length, steps):
        if min(batch, length, steps) <= 0:
            raise ValueError("Positive dimensions required")
        if phase == "prefill":
            positions, heads = length, 1
            attended = length*(length+1)//2
            kv_entries = length  # writes only. QK/AV internal reads are implementation-dependent
        elif phase == "decode":
            positions = heads = steps
            attended = steps*length + steps*(steps+1)//2
            kv_entries = attended  # previous positions read and one new entry written
        else:
            raise ValueError(phase)
        projections = 2*batch*(positions*self.linear + heads*self.hidden*self.vocab)
        attention = 4*batch*self.layers*self.hidden*attended
        return dict(ops=projections+attention, output_positions=batch*positions,
                    logical_kv_bytes=4*batch*self.layers*self.kv*kv_entries,
                    residual_interface_bytes=4*batch*positions*self.layers*self.hidden,
                    logits_bytes=4*batch*heads*self.vocab)


def estimate(row, phase, stream_gbs, peak_tops, weight_bytes):
    """Combine estimated useful work with measured IMC bytes for the same window."""
    if row.get("mode", "idle") != "idle":
        raise ValueError("Contended IMC traffic cannot be attributed to a single model")
    steps = row["steps"]
    work = Decoder().work(phase, row["batch"], row["length"], steps)
    prefix = {"prefill": "pre", "decode": "dec"}[phase]
    metrics = row[prefix]
    traffic = metrics["read_bytes"] + metrics["write_bytes"]
    ms = metrics["window_ms"]
    if min(ms, traffic, stream_gbs, peak_tops) <= 0:
        raise ValueError("Invalid roofline denominator")
    mem_ms = traffic/(stream_gbs*1e6)
    math_ms = work["ops"]/(peak_tops*1e9)
    return dict(**work, window_ms=ms, imc_bytes=traffic, ops_byte=work["ops"]/traffic,
                useful_tops=work["ops"]/ms/1e9, effective_gbs=traffic/ms/1e6,
                storage_pass_bytes=weight_bytes*(steps if phase == "decode" else 1),
                stream_ms=mem_ms, compute_ms=math_ms, peak_tops=peak_tops,
                reference_pct=100*max(mem_ms, math_ms)/ms)
