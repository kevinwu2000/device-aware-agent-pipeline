# Hardware experiments on the Intel Core Ultra 7 356H

[Study and figures](../../docs/hardware/report.pdf) · [Starting point and priorities](AUDIT.md) · [Raw evidence](raw/) · [Derived tables](tables/) · [Analysis code](../../scripts/hardware/) · [Verification](tables/verification.json)

## Rebuild the evidence offline

The seven VTune text logs use the placeholder `benchmark-host` for the machine name. Their checksums cover these published copies. All timing records, counter values and model identifiers are unchanged.

Run from the repository root with Python 3.12 or later, NumPy and matplotlib. The PDF also needs pdfLaTeX with Latin Modern, microtype, geometry, booktabs, graphics, xcolor, fancyhdr and hyperref. The regression suite uses the standard library and NumPy, without a GPU. It tests device reporting, bucket boundaries, ordering, spurious input matches, the operation model and measured counter consistency.

```bash
shasum -a 256 -c results/hardware/SHA256SUMS
python -B -m unittest discover -s tests -v
export PYTHONPATH="$PWD/scripts"
python -B -m hardware.verify results/hardware/raw
python -B -m hardware.summary results/hardware/raw results/hardware/tables
python -B -m hardware.plots results/hardware
(cd docs/hardware && pdflatex -halt-on-error report.tex && pdflatex -halt-on-error report.tex)
```

## Run on the NUC

Use an authorized slot and the team's configured environment. The [setup guide](../../docs/setup.md) covers the original data, models and index. Keep the model, cache, scratch and run paths in `config.yaml` within the team directory. The scripts assume Linux x86-64, bash, GNU coreutils, the Xe driver and the NPU runtime. [Runtime inventory](raw/inventory.json) and [Python environment](raw/packages.txt) record the machine used here. Avoid exporting or compiling other models during measurements.

1. Activate the project's virtual environment. Set `T` to a new project-local scratch directory. For a repeat on this NUC, the existing tools at `$PWD/scratch/hardware-dec15` can be reused from the team checkout. Skip setup when reusing them.
2. For a new tool directory, run the setup below. It needs HTTPS, git, cmake, a compiler, dpkg-deb, the system libdrm runtime, and libdrm-dev available through apt. It extracts VTune locally, verifies the package digest and builds pinned Intel Metrics Discovery and Metrics Library revisions. It installs PyOpenCL and its additional dependencies in the scratch directory. No system package, kernel setting or driver is changed.
3. Set `UNTIL` to the actual reservation end in ISO 8601 with an offset. The controller uses fresh outputs and leaves a shutdown buffer. Keep enough disk space for the source, ten exports, compiler caches and profile databases. Check free space before starting. The previous exports are verified by SHA-256 before reuse.

```bash
source .venv/bin/activate
export T="$PWD/scratch/hardware-tools"
bash scripts/hardware/setup_tools.sh   # once, in a fresh T
source scripts/hardware/environment.sh
: "${UNTIL:?Set UNTIL to the authorized slot end including its UTC offset}"
bash scripts/hardware/run.sh
```

The runner prints its new output path. Set aside at least one hour for a repeat with cached models. The first download, exports and tool builds depend on network speed. All clocks use monotonic time for intervals. Source files, package list, version, model hashes and progress records accompany the timings. Each model trial starts in a new process. A nonzero exit deserves inspection. The two known NPU compilation failures are recorded in the status file and accepted only when their matching driver error is present. Keep any incomplete attempt separate and rerun that command with a new output path.

### Independent commands

After sourcing the environment, set `OUT` to a fresh absolute output directory and `FIXTURE` to its fixture path. Use the same reservation limit as above. These are the component commands for targeted repeats.

```bash
python -m hardware.meter > "$OUT/inventory.json"
python -m hardware.export fp16 int8 i4scw i4acw i4s128 i4a128 i4s64 i4a64 i4full i4full128
python -m hardware.ceilings "$OUT/reference.ndjson"
python -m hardware.generation "$OUT/scale.ndjson" --sweep --steps 32 --reps 7
for i in 0 1 2; do
  python -m hardware.generation "$OUT/paired-$i.ndjson" --round "$i" --steps 96 --reps 3 \
    --modes idle npu npu_half stream cache tokenize
done
python -m hardware.quant "$FIXTURE" --freeze 48
python -m hardware.encoders "$OUT/enc-GPU.ndjson" --device GPU --reps 12
python -m hardware.encoders "$OUT/profile-GPU.ndjson" --device GPU --profile --reps 2
python -m hardware.sweep "$OUT" --until "$UNTIL" --stages quant profiles compat
bash scripts/hardware/vtune.sh
bash scripts/hardware/timelines.sh
python -m hardware.checks "$OUT/checks.ndjson" --fixture "$FIXTURE"
python -m hardware.ablate "$OUT/ablate.ndjson"
for dir in e2e sequential fixed-output; do
  flags=()
  if [ "$dir" = sequential ]; then flags=(--scenarios sequential); fi
  if [ "$dir" = fixed-output ]; then flags=(--fixed-output); fi
  python -m hardware.e2e "$OUT/$dir" --ablation "$OUT/ablate.ndjson" --fixture "$FIXTURE" --until "$UNTIL" "${flags[@]}"
done
bash scripts/hardware/confirm.sh
```

The full controller also runs CPU, NPU, corrected 15/5, compression ablations and perf controls. Use the full controller for the complete manifest and verifier. See [stages.sh](../../scripts/hardware/stages.sh) and [extra.sh](../../scripts/hardware/extra.sh).

### Optional speculative decoding

After verifying the primary campaign, run a separate comparison with the same pinned GPU target. Use a fresh directory. The export script downloads a pinned Qwen2.5-0.5B-Instruct checkpoint. Each trial checks the vocabulary and special-token IDs against the target. The primary controller does not require this additional model.

```bash
python -m hardware.export --draft i4full128
python -m hardware.speculative "$OUT/spec" --until "$UNTIL"
python -m hardware.verify "$OUT"
```

The four methods use paged attention, greedy selection and 32 or 128 output tokens with EOS ignored. OpenVINO rejected the SDPA backend for this Qwen GPU draft pair. The [prompt lookup implementation](https://github.com/openvinotoolkit/openvino.genai/blob/master/samples/python/text_generation/prompt_lookup_decoding_lm.py) uses at most three matching tokens and four proposed tokens. The learned drafts also propose up to four tokens. Each seed samples two new summary contexts and two copy contexts of 512 source tokens apiece. Repeating each prompt at two output lengths can reuse state. Method order varies by seed. A separate stress block repeats one long prompt per task while the NPU continuously reranks.

The [raw records](raw/spec/) store prompt and full decoded text SHA-256 hashes. See the [speculative comparison](tables/speculative.csv). The table checks equality against autoregressive results at the same length, seed and load. Decode rate is (output length minus one) divided by wall time after TTFT. The runtime reports offered, accepted and rejected draft tokens and per-model inference durations for learned drafts only. The target latency getter averages later inferences, excluding the first two. Accepted tokens per recorded post-prefill event use the count of timed iterations minus one. This is a proxy for verification passes. Prompt lookup exposes no draft acceptance count here. A blank field means unavailable. The speed experiment does not score forced text as QA.

### Run an individual comparison

For the deployed baseline omit `--llm-export`. Use an unused path under the current run for each trial. The placement runner needs the team environment and the same index. For the fixed-length timing control append `--fixed-output`. It omits EM, F1 and answer text because generation continues past EOS.

```bash
python scripts/placement.py --strategy gpu --scenario two-client --split eval --offset 312 \
  --seed 71 --n 32 --llm-export i4full128 --out "$OUT/full128-71.ndjson"
```

### Recorded run and provenance

The measured run was saved under `/data/project-01/runs/2026-12-15_2239-hardware` on the NUC. Its `code/` snapshot uses the December 14 fork as a base. The checkout on the machine was left alone. The fixed-length control and additional instance tests used `fixed-code/`. The checked-in runner consolidates these incremental experiments into one fresh output tree. Per-trial files and arguments are retained.

| Location on the NUC | Evidence copied here |
|---|---|
| `raw/` and project-local package list | Inventory, scale, paired interference, CPU and encoder data, GPU matrix, NPU attempts and status logs. The ten-export manifest supersedes the initial partial list. |
| `more/` | Projection compression repeats, numerical checks, perf counters, development ablation and two-client trials in `e2e/`. |
| `native/` | Seven final kernel reports, GPU time bins, host step timestamps, VTune logs and original native-mode databases. Binary databases remain on the NUC in `native/vtune/`. |
| `confirm/` | Two additional direct probes with operator profiles, standalone projection comparisons and three reranker instance controls. |
| `sequential/`, `fixed-output/` | Full one-client replays and matched 32-token two-client controls respectively. |
| `spec/` | Optional paged-attention comparison, 0.5B export manifest, text hashes and per-model runtime measurements. |

The initial managed-code VTune collection produced a collector assertion during setup. Its kernel results were excluded. All seven replacements used native mode, a warm ITT-gated region and a competing process outside the instrumented process tree. The remaining warnings concern missing symbol files. The exploratory `probe.ndjson` and `vt-gen.csv` include instrumentation or setup and do not enter the paper tables. The profiling drivers, compiled caches, model files and extracted toolchain remain in the team tree. Do not add the large binary databases or models to Git.

## How to read the measurements

| File pattern | Meaning |
|---|---|
| `inventory.json`, `export.json` | Reported runtime capabilities, DIMM and PMU metadata, source revision, export arguments and SHA-256 hashes. |
| `reference.ndjson` | Two idle windows, seven GPU copy windows per buffer size, seven FP16 matrix multiplication windows per size. OpenCL event intervals are in ns. The payload counts reads plus writes once. |
| `scale.ndjson`, `paired-*.ndjson`, `direct-*.ndjson` | Stateful direct OpenVINO calls. The full prompt populates KV state. A gather immediately before the LM head keeps only the last logit position. Reset state between prompts. Fixed random non-special IDs define synthetic work. The shared first 32 or 96 decode steps include argmax and submission. Quality uses natural prompts separately. |
| `enc-*.ndjson`, `profile-*.ndjson`, `ops-*.ndjson` | Encoder calls on retrieved passages, host branch intervals and separate profiling runs. Rep −1 is warmup. Operator arrays contain name, type, execution implementation and plugin-reported real and CPU microseconds. They can be fused, accumulated, averaged, stale from a different shape or overlapping. Do not sum them into end-to-end latency. |
| `kernels-*.csv`, `trace-*.ndjson` | VTune computing-task views with global/local shape, transfer fields, XVE activity, stalls, cache and bandwidth estimates. Host records retain per-step monotonic start and end times and selected tokens. Instrumented durations stay separate. |
| `gpu-*.ndjson`, `head-*.ndjson`, `cpu.ndjson`, `npu-*.ndjson` | Production GenAI timing and answers. The IR row records constant bytes by storage type. GPU TTFT includes runtime and tokenization. Input tokens divided by TTFT is a prefill proxy. TPOT is GenAI's reported time per output token. Model loading includes compilation and can use driver caches. Peak RSS and resident GPU GTT may overlap on this unified memory machine. |
| `fixture.ndjson`, `checks.ndjson` | Matched question IDs, ordered top three and SHA-256 digests. First-token logit comparisons use the first 16 cases. Layer probes reuse the first MLP up projection of each IR. |
| `projection.ndjson`, `ops-*.ndjson` | Isolated up projection using packed weights, the same weights expanded before GPU compilation, and a run disabling activation quantization. The separate operator profiles identify the projection and activation implementation. |
| `confirm*.ndjson` | Guarded and compact rerankers on the same 32 evaluation questions. The controls reverse model creation order and share compiled requests across paths. |
| `perf-*.csv`, `perf-*.ndjson` | Process tree counters and direct probes. These include startup and any child process. Hybrid-core event percentages differ, so they cannot be summed into a victim-only cache or IPC estimate. |
| `ablate.ndjson`, `e2e/`, `sequential/`, `fixed-output/` | Interleaved resident reranker replays and independent full-pipeline trials. The former keep several models resident and cannot establish an isolated memory footprint. The latter include the actual policy decision, peak RSS, answer metrics and matched candidate IDs. |

**Scope.** IMC reads and writes, Xe compute-engine ticks and NPU busy time are system-wide. The `samples` columns are monotonic ns, GPU MHz, throttle status, NPU MHz and RSS bytes. The sampler aims for 20 ms intervals, so short calls can have no samples. GPU busy is active ticks divided by total ticks on compute engine 0. Busy includes stalls. It does not establish useful arithmetic occupancy. CPU cores are process CPU time divided by elapsed time. Compare absolute clock values only inside the same run.

**Clock and precision controls.** The direct path explicitly requests FP16 inference and KV cache. The compiler may still dynamically quantize activations inside compressed matrix multiplies. The stock GenAI path keeps the production defaults. Its cache precision is runtime-selected and was not independently exposed. Model labels describe stored weights. See [OpenVINO's GPU memory guidance](https://docs.openvino.ai/2026/openvino-workflow/running-inference/optimize-inference/managing-igpu-memory-usage.html) and [Optimum inference settings](https://docs.openvino.ai/2026/openvino-workflow-generative/inference-with-optimum-intel.html).

**Tool support.** Intel lists the [356H](https://www.intel.com/content/www/us/en/products/sku/245532/intel-core-ultra-7-processor-356h-18m-cache-up-to-4-70-ghz/specifications.html) with four Xe cores. The [Series 3 datasheet, section 22](https://cdrdv2-public.intel.com/872188/872188-001.pdf#page=189) identifies Xe3. [Advisor's GPU Roofline support list](https://www.intel.com/content/www/us/en/developer/articles/system-requirements/advisor-system-requirements.html) omits this integrated GPU. The charts therefore use [VTune](https://www.intel.com/content/www/us/en/developer/articles/release-notes/vtune-profiler/current.html), [Metrics Discovery](https://github.com/intel/metrics-discovery/tree/bd0a8f79afcc421833114f8cc895ff81b0629036), OpenVINO and Linux measurements. A root-only RAPL interface and an implausible perf package-energy reading preclude power or energy claims.

## Analysis conventions and limits

- [Reference rates](tables/reference.csv) use decimal GB/s and TFLOP/s. Binary memory allocations are labeled MiB or GiB. Controller reads and writes are scaled from sysfs. In every copy window the measured total was within 5% of known payload. Copy speed is a sustained reference for this access pattern. Different read/write mixes can exceed it.
- [Roofline](tables/roofline.csv) uses median derived values over repeated windows. For decode, latency is per step, while work, IMC bytes, compute time and streaming time cover all 32 steps. For prefill they cover one complete request. The reference fraction uses the larger of the two time bounds divided by measured window duration. The FLOP model omits elementwise work and kernel-specific padding. A storage pass uses file size as a proxy. It is separate from measured DRAM traffic.
- [GPU trials](tables/gpu.csv) shuffle eight variants within each of three launches per model. The [head ablation](tables/head.csv) uses a separate series in forward, reverse and forward order. Each trial has a short warmup, five prompts per target length and five long requests with a continuously busy NPU. Isolation always precedes the stress block. The 48-question quality set runs once per variant and allows early stopping. Delta intervals resample the paired question differences 10,000 times using seed 291. The primary reference is FP16. The head ablation uses the standard export at the matching group size.
- [Reranker development](tables/ablation.csv) uses 32 SQuAD questions, starting at offset 200. The four-batch guard requires average width at most 224. Only three of 96 held-out calls used its fallback. Reversing creation order reversed the faster variant. [Sharing the compiled requests](tables/confirm-shared.csv) removed most of the difference. No broad speedup claim rests on the faster instance.
- [Natural answers](tables/e2e.csv) use 32 HotpotQA items at evaluation offset 312 and order seeds 71–73. They are disjoint from the 48 fixed generation prompts, but come from the existing index. The frozen policy and fixed comparator are from the earlier project. The full pipeline loads each configuration independently. Two-client latency includes queueing. The summary uses arithmetic means over trial medians, trial p95s and trial throughputs. Percent changes are averaged within-seed differences relative to the GPU control. The [length control](tables/fixed-output.csv) holds the 32 output tokens fixed. Per-seed ranges are descriptive.
- The original harness scores normalized answers against all gold aliases. Removing articles can produce empty strings. One held-out answer, “The The”, normalized to empty on both sides. The unchanged scorer gave EM 1 and F1 0 for that case, so average EM can slightly exceed F1. The retained predictions in the original pipeline are truncated to 100 characters. Match counts refer to that recorded field. QA scores were computed before truncation.
- VTune time bins and host timestamps use different origins. The report shows only intervals with a common clock. XVE idle is the sampled vector engine state for a task. Compute-engine busy, XVE utilization and whole-device occupancy are different metrics. Missing debug symbols limit host source attribution. The integration exposes neither a reliable NPU cache-miss counter nor a reliable breakdown of physical host/device copies for the shared-memory GPU. Tensor sizes, NPU DMA tasks and controller traffic are separate observations.
