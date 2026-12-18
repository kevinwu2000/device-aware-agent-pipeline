# Hardware-aware RAG serving on an Intel NUC

**Cheng-Yang Wu**

How quickly can one shared-memory computer answer questions accurately as load increases? I extended an earlier retrieval-augmented generation (RAG) pipeline to measure how model compression, device placement and request queues affect response time and answer quality.

**The selected system uses symmetric group-128 INT4 Qwen on the integrated GPU and reranks 15 passages on GPU and five on NPU.** On 96 previously unseen HotpotQA questions, it lowered mean paired p95 by **48.0%**, raised throughput by **55.4%** and improved answer F1 from **0.355 to 0.551** versus the original all-GPU baseline across one and two clients. Recall@3 stayed at 0.844. The cost was 3.80 GiB of warm process memory versus 1.67 GiB. The new profile is opt-in.

[Technical report](docs/serving/report.pdf) · [Plan and selection criteria](results/integrated/PLAN.md) · [Measurements and reproduction](results/integrated/README.md) · [Hardware setup](docs/setup.md)

![Request flow through the two queues, embedding, CPU search, reranker, generator and shared DRAM](results/integrated/figures/architecture.png)

## What improved

The full study recorded **36,576 timed requests in 303 windows**. It used 48 development questions and 96 held-out questions. The primary comparison repeated those 96 in three orders with warm models. Each closed client submits its next question only after its previous answer. The table gives means of per-trial p95 values and throughputs. Peak process RSS is the largest sampled value. The 48.0% headline is calculated from paired ratios within workloads and seeds.

| Generator and reranking | One-client p95 | Two-client p95 | Two-client req/s | F1 | Peak RSS |
|---|---:|---:|---:|---:|---:|
| Original all-CPU reference | 4,163 ms | — | — | .334 | 4.51 GiB |
| Original channel-wise INT4, GPU | 586 ms | 1,068 ms | 3.01 | .355 | 1.67 GiB |
| Original, corrected startup policy | 579 ms | 1,036 ms | 3.17 | .355 | 3.78 GiB |
| Group 128, GPU | 318 ms | 564 ms | 4.48 | .551 | 1.66 GiB |
| **Group 128, fixed 15/5** | **312 ms** | **542 ms** | **4.73** | **.551** | **3.80 GiB** |
| Group 128, fixed 10/10 | 335 ms | 534 ms | 4.83 | .551 | 2.64 GiB |
| Group 128, corrected startup policy | 313 ms | 536 ms | 4.82 | .551 | 3.81 GiB |
| Full group 128, GPU | 305 ms | 532 ms | 4.64 | .515 | 1.68 GiB |

At one client the CPU, original GPU and selected system served 0.288, 2.93 and 4.51 requests/s. The selected system reached 15.7 times the CPU rate.

**Why the latency fell.** Answers averaged 13.71 tokens on the original model and 5.02 on the selected system. At exactly 32 generated tokens, two-client p95 was 1,204 versus 1,213 ms. Most of the natural improvement came from earlier stopping with better answers. The smaller full group-128 export gave a genuine equal-length improvement to 1,147 ms but missed the test quality guard. [Trial data](results/integrated/tables/trials.csv) · [Question-level comparisons](results/integrated/tables/verification.json)

![Natural and equal-length two-client p95](results/integrated/figures/ablation.png)

## How the evidence led to this design

1. **Choose where to look.** The [27 original placements](results/phase1/coverage_full.csv) favored GPU execution of all three neural models for sequential work. Exact CPU search stayed fixed. Reranking provided 20 independent pairs, making it the practical split point.
2. **Check that offloading is correct.** A split originally lost six recall points. Repeating the same rows localized a discrepancy to the NPU execution path. [Folding a redundant embedding lookup](results/phase2/DEC13_CORRECTNESS.md) recovered all 100 ordered top threes on the original check. Pre-fix timing and recall belong to the historical implementation.
3. **Identify the limiting resource.** The GPU stayed over 99.9% busy while concurrent NPU work increased isolated decode from 15.54 to 24.32 ms/token. Memory-controller bandwidth rose from 60.08 to 76.00 GB/s near a 77.06 GB/s streaming reference. VTune showed more vector stalls. [Controls](results/hardware/tables/contention.csv) support memory pressure as a contributor. The [roofline](results/hardware/figures/roofline.png) uses estimated useful work and measured traffic.
4. **Improve the generator.** On a separate 48-prompt fixture, moving from channel-wise to group-128 weights recovered F1 from .238 to .520 at 14.03 versus 14.38 ms/token. [Compressing the tied vocabulary table](results/hardware/tables/head.csv) cut grouped decode to 12.94 from 14.40 ms/token in a matched repeat. These are model probes. The final choice uses task performance.
5. **Retest placement.** The [development matrix](results/integrated/raw/matrix/) crossed three generators and three fixed placements. A configuration had to retain retrieval and generation quality, fit 5 GiB RSS and preserve throughput. The [frozen choice](results/integrated/raw/frozen.json) passed all three independent primary orders. Against the same grouped model on GPU, 15/5 reduced equal-workload p95 by 2.46%, 2.58% and 3.86%. The conditional rule failed to beat fixed 15/5 by 2% consistently. Use grouped GPU when process memory matters more.
6. **Test real load.** The [queue runner](scripts/serving/queueing.py) drives closed clients and scheduled Poisson arrivals. The [paged backend](scripts/serving/paged.py) admits individual prompts between OpenVINO GenAI steps. A fixed-length benefit did not carry over to short-answer quality. Compact GPU reranking and speculative decoding remain [research experiments](docs/hardware/report.pdf).

## Where the system saturates

With the selected configuration, throughput rose from 4.51 to 4.73 requests/s from one to two clients, then stayed near 4.74 through sixteen. Mean waiting rose from 88 ms at two to 2.89 s at sixteen while mean service remained around 333 ms. At 4.7 offered requests/s, independent arrivals gave 4.75 s p95 and a mean 22 requests still outstanding at the last arrival. In [longer 576-request windows](results/integrated/raw/capacity/), 4.3 offered requests/s was the highest tested rate that passed both the completion-rate and backlog guards on every seed. It still produced 4.67 s mean p95. A tighter latency objective needs a lower offered rate.

![Measured scaling from one to sixteen clients](results/integrated/figures/scaling.png)

**What batching changed.** With eight clients and 32 forced outputs, 15/5 serving improved from 1.74 to 2.44 requests/s using four paged slots and a 20 ms coalescing window. GPU-only batching reached 2.75. On natural answers, the 15/5 batch candidate reached 4.76 versus 4.74 requests/s, raised p95 from 1.98 to 2.04 s and lowered F1 from .551 to .515. This candidate stays experimental. The earlier 74 to 410 tokens/s result measured a static model batch.

## Run and verify

**Offline checks.** The first two commands print the selected and historical profiles using only Python. Use Python 3.12 or later for the complete test suite and analysis. No model downloads or NUC access are required.

```bash
PYTHONPATH=scripts python3 -B -m serving.answer --show
python3 scripts/placement.py --scenario two-client --show
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-analysis.txt
make test
make reproduce
```

The tests verify both measurement archives. Rebuilt tables go to `scratch/reproduced/` so the published results stay intact.

**Hardware inference.** On a [configured NUC](docs/setup.md), activate the inference environment, ensure the [pinned export and index](results/integrated/README.md#repeat-on-the-nuc) exist and supply newline-delimited questions. The opt-in process defaults to the base corpus. Pass the measured supplement for matching results.

```bash
source /data/project-01/.venv/bin/activate
export T=/data/project-01/scratch/hardware-dec15
source scripts/hardware/environment.sh
printf '%s\n' '{"id":1,"question":"Which country is Paris in?"}' | \
  python -B -m serving.answer --cohort /data/project-01/runs/2026-12-17_0052-integrated/cohort
```

The [reproduction guide](results/integrated/README.md) covers the complete offline reduction, trial schema and a fresh hardware run. The system uses OpenVINO on one Intel Core Ultra 7 356H, with local in-process clients. It has no network front end, production SLO or online placement switching. All performance claims apply to the documented warm workloads.

## Read the project

| Area | Entry points |
|---|---|
| Project guides | [Code](scripts/README.md) · [Reports](docs/README.md) · [Results](results/README.md) |
| Selected implementation | [Answer interface](scripts/serving/answer.py) · [Configuration](results/integrated/selected.json) · [Measured runner](scripts/serving/trial.py) · [Policy guard](scripts/serving/policy.py) |
| Data and tools | [Trial summaries](results/integrated/tables/summary.csv) · [Raw NDJSON](results/integrated/raw/) · [Tests](tests/) · [Report source](docs/serving/report.tex) |
| Earlier work | [Archived overview](docs/baseline.md) · [Original placement study](docs/placement/final_report.pdf) · [Corrected study](results/phase2/corrected-placement/README.md) · [Hardware report](docs/hardware/report.pdf) |

## Project history

I developed the hardware profiling and serving experiments as an independent extension of the original device placement study. Ting-Yu Yu, Cheng-Yang Wu, Jonas Tsai and Vincent Chen built and evaluated the original pipeline together. The [earlier study](docs/placement/final_report.pdf) documents that baseline.
