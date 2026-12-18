# Setup for hardware measurements

Run commands from the repository root. The [offline checks](../README.md#run-and-verify) do not need the hardware stack.

Tested on an Intel Core Ultra 7 356H (Arc iGPU, NPU, 96 GB DDR5) with Ubuntu 24.04, kernel 7.0 and NPU driver 1.33.0.

```bash
python3 -m venv .venv
source .venv/bin/activate
.venv/bin/pip install openvino==2026.4.1 openvino-genai==2026.4.1.0 openvino-tokenizers==2026.4.1.0 \
  optimum-intel==2.2.0 nncf==3.4.0 transformers==5.5.4 datasets==5.0.1 numpy pandas matplotlib pyyaml
```

These commands install the main inference dependencies. See the [recorded package list](../results/integrated/raw/packages.txt) for the measured environment. The original installation used a virtual environment in the project directory.

`config.yaml` uses absolute paths under `/data/project-01`. Change them to run elsewhere.

**Original models.** These commands reproduce the historical setup. For pinned Qwen exports use [the hardware exporter](../scripts/hardware/export.py). A historical asymmetric generator gave incorrect NPU answers. The new [compatibility probes](../results/hardware/tables/devices.csv) show that support and speed depend on the exact export.

```bash
.venv/bin/optimum-cli export openvino -m BAAI/bge-small-en-v1.5 --task feature-extraction --weight-format fp16 models/bge_small_en_v15_ov_fp16
.venv/bin/optimum-cli export openvino -m BAAI/bge-reranker-base --task text-classification --weight-format fp16 models/bge_reranker_base_ov_fp16
.venv/bin/optimum-cli export openvino -m Qwen/Qwen2.5-1.5B-Instruct --weight-format int4 --sym --ratio 1.0 --group-size -1 models/qwen25_1_5b_ov_int4_sym_cw
```

**Data.** Place the SQuAD v1.1 training and validation Parquet files in `datasets/rag-squad/raw/plain_text/` and the HotpotQA distractor validation file in `datasets/rag-hotpotqa/raw/distractor/`. Then build the 25,880-passage corpus and its index. Follow the [hardware guide](../results/hardware/README.md) for pinned model exports and the [serving guide](../results/integrated/README.md) for the held-out supplement.

```bash
.venv/bin/python scripts/build_corpus.py
.venv/bin/python scripts/build_index.py GPU
```

## Running

### Phase 1: profiling

```bash
# One stage on one device
.venv/bin/python scripts/harness.py stage S2 --device NPU --cands 20

# End to end: sequential, overlapped, or under load
.venv/bin/python scripts/harness.py e2e --map S1=GPU,S2=GPU,S3=GPU
.venv/bin/python scripts/harness.py e2e --map S1=GPU,S2=NPU,S3=GPU --overlap
.venv/bin/python scripts/harness.py e2e --map S1=GPU,S2=GPU,S3=GPU --arrival poisson --rate 2.0

# S3 decode next to a reranker on another device
.venv/bin/python scripts/harness.py contend --device GPU --agg-device NPU --aggressor rerank --mode process

# Full experiments and analysis. Set RUN_DIR to the new run folder after the sweep.
bash scripts/phase1/run_phase1.sh
.venv/bin/python scripts/phase1/analyze_phase1.py "$RUN_DIR"
```

Results are JSONL rows, written to `scratch/` unless `--out` is set. Run scripts create `runs/<date>_<host>_<name>/` with the code snapshot, environment and raw results; treat these folders as write-once.

### Phase 2: placement

Inspect a decision on any machine. `--show` prints the chosen strategy without loading models and needs only the standard library. Bursty traffic needs an offered rate.

```bash
python3 scripts/placement.py --scenario sequential --show
python3 scripts/placement.py --scenario two-client --show
python3 scripts/placement.py --scenario bursty --rate 2.5 --show
```

Run one trial on the NUC, either with the policy or with a fixed strategy (`gpu`, `npu`, `2-short-fixed-raw`, `2-long-fixed-boundary`, `4-short-packed`, `5-short-adaptive-raw`, `8-short-fixed-raw`, `10-short-fixed-raw`):

```bash
.venv/bin/python scripts/placement.py --scenario two-client --strategy policy --seed 11 --out scratch/placement-11.jsonl
```

The full December 2 comparison takes three commands: `placement_cohort.py` builds the fresh held-out cohort, `compare_placement.py` runs the development sweep, freezes the fixed comparator and executes the matched held-out trials, and `report_placement.py` checks and summarizes them. For a single `placement.py` trial, `--split eval` without `--cohort` uses the original HotpotQA evaluation questions; the December comparison passes the fresh cohort explicitly. The [Phase 2 experiment guide](../results/phase2/README.md#reproduce-on-the-lab-nuc) has the exact commands and the cache and environment variables needed on the NUC.

## Known issue

An NPU `LLMPipeline` and any other NPU model in one process fail at first inference (`zeMemAllocHost`, `ZE_RESULT_ERROR_INVALID_NULL_HANDLE`). This worked on Oct 27 and the cause of the change is unknown. As a workaround, `harness.py e2e --s3-process auto` runs S3 in its own process when needed, which adds 0.4–0.6 ms per call.
