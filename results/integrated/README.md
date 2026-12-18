# Reproducing the integrated serving study

[Decision protocol](PLAN.md) · [Unified report](../../docs/serving/report.pdf) · [Raw data](raw/) · [Summary](tables/summary.csv) · [Per trial](tables/trials.csv) · [Checks](tables/verification.json)

The [archive manifest](SHA256SUMS) covers 248 files, including the excluded smoke tests and the rejected template pilot. The analysis includes **106 successful process blocks, 303 windows and 36,576 timed requests**. These are repeat measurements on 48 development and 96 held-out questions. The separate service replay matched all 96 answers, top-three rankings and output lengths. The [regression tests](../../tests/test_serving.py) check the archive, interrupted runs, the decision and all 12 longer arrival tests.

## Evidence map

| Level | What it can establish | Evidence and disposition |
|---|---|---|
| Device placement | Where the original models ran fastest on 100 SQuAD questions | [27 mappings](../phase1/coverage_full.csv). Historical, sequential. The true all-CPU row has a 3,860 ms median. |
| Reranker correctness | Why the original 15/5 split lost recall | [Archived results](../phase2/DEC02_RESULTS.md) and [graph audit](../phase2/DEC13_CORRECTNESS.md). Keep pre-fix timings separate. |
| Startup placement | Does the original generator benefit from moving pairs to the NPU? | [Corrected eight-way comparison](../phase2/corrected-placement/). The 172 trials use a different cohort. Preserve the earlier all-GPU default. |
| Kernel and operator | Which engines and memory resources limit progress? | [Hardware report](../../docs/hardware/report.pdf), [counters](../hardware/tables/contention.csv), [kernel traces](../hardware/tables/kernels.csv), [roofline](../hardware/tables/roofline.csv). Work and KV estimates are analytical. |
| Generator | Which precision variants trade bytes for answer quality? | [Matched QA and speed](../hardware/tables/gpu.csv), [vocabulary ablation](../hardware/tables/head.csv) and [logits](../hardware/tables/logits.csv). Separate speed prompts from natural QA. |
| Earlier end-to-end | Does a smaller generator improve p95 at equal output length? | [Natural](../hardware/tables/e2e-summary.csv) and [forced](../hardware/tables/fixed-output-summary.csv) on 32 questions. Grouped models only had GPU reranking. |
| Research alternatives | When do fewer padded tokens or speculative drafts disappoint? | [Compact shapes](../hardware/tables/confirm-shared.csv) and [draft verification](../hardware/tables/speculative.csv). No deployment. |
| Integrated serving | How does a frozen model and split perform on unseen questions and different arrival traces? | [Current evidence](tables/summary.csv), [paired checks](tables/agreement.csv) and [selected configuration](selected.json). Use these rows for the final system. |

## Rebuild locally from measurements

Run from the repository root. The serving reducer needs only Python 3.11+ standard library. Plotting uses Matplotlib. The original hardware tests additionally use NumPy. LaTeX uses the same packages as the hardware report. Preserve the raw directory.

```bash
shasum -a 256 -c results/integrated/SHA256SUMS
export PYTHONPATH="$PWD/scripts"
python3 -B -m serving.report results/integrated/raw results/integrated/tables
python3 -B -m serving.figures
python3 -B -m unittest discover -s tests -v
(cd docs/serving && pdflatex -halt-on-error report.tex && pdflatex -halt-on-error report.tex)
```

[analysis.py](../../scripts/serving/analysis.py) checks complete processes, unique request indices, exact seeded order, arrival times, bounded concurrency, event causality, valid rankings, output length, finite quality and PMU coverage. [report.py](../../scripts/serving/report.py) recomputes the selection, compares it to the frozen data, rebuilds the prescribed test plan, checks traces and reports the held-out decision. The optional answer replay is separate from all performance timing. No timing or score from the earlier project is concatenated into this cohort.

## Repeat on the NUC

The measured root was `/data/project-01/runs/2026-12-17_0052-integrated`. Its original checkout remained untouched. The first development matrix used a snapshot under `code/`. The later runner under `serve/` added separate executions of the corrected startup profile and the paged engine. The retained project source consolidates the stages. Paths below assume the original lab environment, the corrected encoder export, prebuilt index and datasets described in [the earlier setup](../../docs/setup.md) and [the hardware instructions](../hardware/README.md). The pinned exports are under `/data/project-01/models/qwen25_15b_989aa798/`. Check the [runtime package record](raw/packages.txt). Pinned generation weights are checked before each launch.

Use a new run directory inside the project and supply an explicit time-zone-aware reservation deadline. The launcher runs one process block at a time, excludes model load from the timed windows, and limits each process to the remaining reservation with a safety buffer. The full campaign takes several hours. The paths for results, models, caches and datasets come from the lab setup. A different machine may require different counter paths and device plugins.

```bash
source /data/project-01/.venv/bin/activate
export T=/data/project-01/scratch/hardware-dec15
export R="/data/project-01/runs/$(date +%Y-%m-%d_%H%M%S)-integrated"
export UNTIL="$RESERVATION_END_ISO8601"
bash scripts/serving/run.sh
```

To inspect or run the selected path independently, activate that environment, source `scripts/hardware/environment.sh`, and run the following. The first command also works without OpenVINO when `PYTHONPATH=scripts`. The second reads one JSON object per line, returning an ID, answer, passage IDs and timing. It uses the base index unless the optional cohort supplement is supplied. With a different corpus the answers can differ. This is a local process with backpressure and no HTTP listener.

```bash
PYTHONPATH=scripts python -B -m serving.answer --show
printf '%s\n' '{"id":"demo","question":"What is the capital of France?"}' | \
  python -B -m serving.answer --cohort "$R/cohort"
```

### Resume at a block boundary

The capacity campaign paused between seeds 301 and 302. The launcher’s elapsed time for seed 301 includes that pause. Only in-process window clocks are used for throughput or latency. For a stopped campaign with a complete prefix and a fresh deadline, pass `--resume` with its exact plan. Check that the earlier launcher has exited first.

```bash
python -B -m serving.campaign "$R" capacity --plan "$R/capacity.json" --until "$UNTIL" --resume
```

A failed or partial block is not a valid checkpoint. The resume path validates the ordered prefix and opens each new block exclusively. Preserve any incomplete attempt separately for diagnosis. Continue subsequent stages from [the driver](../../scripts/serving/advance.sh) after the resumed stage finishes.

## Read a trial

A block filename gives the seed, export, reranker and active cap. A policy process has a workload suffix because it resolves the placement before loading models. Cap 0 means a standard single-prompt LLMPipeline. Cap 1 means the paged backend with one active request. In workload names, `c8` means eight logical closed clients, `f8` uses the same concurrency with exactly 32 output tokens, and `p4.7*2@20` means Poisson arrivals targeting 4.7 requests/s over two shuffled passes, with a maximum initial coalescing delay of 20 ms. The timer starts when the first prompt becomes ready, only when idle. It never holds an active step intentionally.

| Directory | Construction | Role |
|---|---|---|
| [matrix](raw/matrix/) | 48 questions × three generators × three placements × two loads × two seeds | Choose the generator and placement. The startup candidate reuses the appropriate cells during development. |
| [screen](raw/screen/) | Same 48 questions, new orders, two placements, standard and paged backends | Choose a batching candidate. [Latency freeze](raw/frozen.json) and [batch freeze](raw/batch.json) precede the test. |
| [test](raw/test/) | 96 held-out questions, seeds 201–203, paired conditions, 192 arrivals per open window | Independent decisions, ablations and scaling. Each policy row is a separate launch. |
| [cpu](raw/cpu/) and [repeats](raw/cpu-repeat/) | One initial matched 96-question sequential CPU trial and two later orders | Full CPU reference. The summary combines these three trials. |
| [load](raw/load/) | Missing high-load placement cells on the same arrivals | Complete the descriptive three-way deployment comparison. Later block, subject to drift. |
| [controls](raw/controls/) | Same cap with and without a 20 ms wait and matched eight-client controls | Separate the runtime, concurrency, timer and reranker. |
| [capacity](raw/capacity/) | Six passes of 96 per window, seeds 301–303 | Follow-up after the primary results, with longer streams. No new selection. |
| [fixed](raw/fixed/) | Two clients, fixed 32 outputs, original model and both splits | Execution-only placement control. Mean p95 was 1,176 ms for 15/5 and 1,175 ms for 10/10 versus 1,204 ms for GPU. |
| [answer](raw/answer/) | Local user-facing interface replay | Check output parity with the selected configuration. No timing claims. |
| [excluded-template](raw/excluded-template/) | First attempted screen, stopped after detecting missing template | Diagnostic only. The paged path initially bypassed 29 template tokens. Excluded along with top-level smoke files. |

The supplemental index uses [these IDs](raw/ids.json), 48 then 96, and [these asset hashes](raw/cohort.sha256). The corpus remains on the lab host. Regenerate it with the first step of [run.sh](../../scripts/serving/run.sh). Checksum drift can occur if the embedding backend changes. The raw NDJSON records keep model digests, complete answer text or length-only controls, passage order, timings, counters and sample windows. No benchmark response was discarded to improve a percentile.

## Accounting and interpretation

- Each window gets its own interpolated response p50, p95 and p99. The aggregate is a **mean of trial percentiles**. Placement effects use the mean of paired ratios with equal weights across one and two clients. A p99 from 96 requests is descriptive. Peak memory and queue fields are maxima over trials. Decimal GB is used for bandwidth and binary GiB for RSS.
- The runner subtracts scheduled arrival from completion. Front wait includes submission lateness. The ready wait ends on admission. Front and generation residence sum to request service time. Overlapping residence is not additive device time. TTFT from arrival adds queue waits and front service to generator TTFT. The ordinary path reports GenAI metrics and the paged path timestamps returned token IDs. TPOT excludes undefined intervals. No client network latency is included.
- Throughput equals completions divided by elapsed time through drain. Open-loop realized rate equals count divided by the last scheduled offset, including the first random interval. At that offset divide completions by elapsed time for the in-window rate. A stream passes only if at least 95% of its realized rate is achieved through drain and at most 5% of requests remain at the last arrival, **for every seed**. This is a finite-window engineering test. There is no promise of indefinite queue stability.
- Mean recall is the per-question fraction of gold passages in the top three. F1 and EM use the historical scorer. The QA bootstrap resamples question-level paired differences 10,000 times with seed 291 after averaging repeated orders. Timing repeats never become additional independent questions. Prompt order, answer text, recall and F1 can disagree in different ways.
- Model binary size, driver-reported memory and process RSS describe different, potentially overlapping storage. GPU busy uses Xe compute ticks. NPU busy uses device microseconds. DRAM traffic sums both controllers' read and write bytes. These counters include unrelated system activity. No energy, per-device DRAM attribution or production reliability claim is supported.
