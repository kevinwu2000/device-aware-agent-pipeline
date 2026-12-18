# Code guide

Run commands from the repository root. For Python modules use `PYTHONPATH=scripts`. The [offline checks](../README.md#run-and-verify) work without a device runtime. For inference, follow the [hardware setup](../docs/setup.md).

## Follow one request

1. [`serving/answer.py`](serving/answer.py) validates the [selected profile](../results/integrated/selected.json), loads the models and accepts one JSON object per input line.
2. [`rag_common.py`](rag_common.py) embeds the question, searches the index and formats the evidence. [`placement.py`](placement.py) scores candidates on the configured devices and restores candidate order before ranking.
3. The answer path overlaps preparation and generation. For controlled experiments [`serving/trial.py`](serving/trial.py) records request and device timing. [`serving/queueing.py`](serving/queueing.py) drives closed or independently scheduled arrivals. [`serving/paged.py`](serving/paged.py) implements the experimental batching backend.

## Experiments and analysis

| Area | Entry points | Responsibilities |
|---|---|---|
| Serving | [Run](serving/run.sh) · [Design](serving/design.py) · [Selection](serving/policy.py) · [Reduction](serving/report.py) | Freeze the model and split, compare controls, validate matched traces and compute paired effects. |
| Hardware | [Run](hardware/run.sh) · [Counters](hardware/meter.py) · [Model exports](hardware/export.py) · [Verification](hardware/verify.py) · [Summary](hardware/summary.py) | Capture hardware measurements and compare operators, precision variants and model behavior. |
| Placement | [Cohorts](placement_cohort.py) · [Comparison](compare_corrected_placement.py) · [Report](report_corrected_placement.py) | Repeat the corrected placement study with the original generator. |
| Original profiling | [Harness](harness.py) · [Drivers and analyses](phase1/) | Measure individual stages and all CPU, GPU and NPU assignments. |
| Data and setup | [Corpus](build_corpus.py) · [Index](build_index.py) · [Device smoke test](smoke.py) | Prepare reusable inputs and verify runtime support. |

[Hardware tests](../tests/test_hardware.py) check the device, operator and model evidence. [Serving tests](../tests/test_serving.py) cover queue ownership, failure handling, recovery, regression checks and the frozen decision.
