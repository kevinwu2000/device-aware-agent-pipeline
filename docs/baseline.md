# Original placement study

Ting-Yu Yu, Cheng-Yang Wu, Jonas Tsai and Vincent Chen evaluated the original pipeline. These measurements predate the independent [hardware](../docs/hardware/report.pdf) and [serving](../docs/serving/report.pdf) studies. Use the [results index](../results/README.md) to choose a comparison.

```
Query → S1 embed → vector search → S2 rerank → S3 generate
```

| Stage | Model | Format |
|---|---|---|
| S1 | bge-small-en-v1.5 | OpenVINO FP16, static shape `[b, 64]` |
| Search | exact cosine similarity (numpy, CPU, about 4 ms) | not a placement choice |
| S2 | bge-reranker-base | OpenVINO FP16, 256-token static shapes. Adaptive 15/5 can use 128 tokens when its assigned pairs fit. |
| S3 | Qwen2.5-1.5B-Instruct | OpenVINO INT4, symmetric channel-wise |

**December 2 placement results.** Both phases have run on the ASUS NUC 16 Pro. Phase 1 assigned each whole model to one device and found all-iGPU fastest for sequential requests. In Phase 2 the runner picks a placement when the workload starts and can split the reranker's 20 candidates between the iGPU and NPU. On 100 fresh HotpotQA questions, the policy reached **81.5%** supporting-passage recall versus **75.5%** for the best fixed split chosen on development data. Across four equally weighted workloads it had **2.38% higher throughput** and **0.75% higher p95** response time than that split.

A [December 13 correctness audit](../results/phase2/DEC13_CORRECTNESS.md) traced the original 15/5 recall loss to the compiled NPU reranker path. The corrected split matched all-iGPU on the 100 held-out questions. The published timing comparison used the original implementation.

**Corrected placement result, December 14.** Testing eight placements in four workloads selected adaptive 15/5 for one client and both Poisson rates, and 10/10 for two clients. On fresh questions this policy lowered p95 by 3.11% versus all-iGPU and 0.12% versus fixed 15/5, averaged equally across workloads and seeds. The conservative deployment rule retains all-iGPU. The tested conditional alternative can be run with `--profile results/phase2/corrected-placement/frozen.json`. [Selection matrix, held-out comparisons and reproduction](../results/phase2/corrected-placement/README.md)

## Final report and supporting results

| What to review | Where to find it |
|---|---|
| Final project report | [Placement report](../docs/placement/final_report.pdf) · [editable LaTeX](../docs/placement/final_report.tex) |
| Phase 1 stage times and whole-stage placements | [Profiling report](../docs/profiling/phase1_report.pdf) · [all 27 measured placements](../results/phase1/coverage_full.csv) |
| Phase 2 development sweep and baseline eligibility | [All seven implementations](../results/phase2/dec02-fixed-baseline.json) · [trial measurements](../results/phase2/dec02-trials.csv) |
| Held-out results, figures and uncertainty | [Per-workload results](../results/phase2/DEC02_RESULTS.md) · [absolute measurements](../results/phase2/dec02-groups.csv) · [paired comparisons and intervals](../results/phase2/dec02-policy-comparisons.csv) |
| Earlier split experiments, NUC reproduction and validation | [Experiment guide and run locations](../results/phase2/README.md) · [final verification record](../results/phase2/dec02-verification.json) |

The final report embeds its tables and figures in the LaTeX source. To rebuild the PDF, run `pdflatex final_report.tex` twice from `docs/placement/`.

## Phase 1 results: whole-stage placement

Report: [`docs/profiling/phase1_report.pdf`](../docs/profiling/phase1_report.pdf).

Sequential end-to-end runs on 100 SQuAD dev questions (20 candidates, top-3 passages, S1 on the iGPU):

| S2 | S3 | Median (ms) | q/s | recall@3 | F1 |
|---|---|---:|---:|---:|---:|
| iGPU | iGPU | **437** | **2.23** | 0.87 | 0.36 |
| NPU | iGPU | 573 | 1.73 | 0.82 | 0.34 |
| iGPU | NPU | 843 | 1.19 | 0.87 | 0.38 |
| iGPU | CPU | 1866 | 0.52 | 0.87 | 0.34 |
| CPU | CPU | 3845 | 0.26 | 0.87 | 0.34 |

- All 9 stage × device pairs run with no silent fallback, and all 27 mappings were measured.
- All-iGPU had the highest sequential throughput. Across the three embedding devices, the largest spread in median latency with the other stages fixed was 28 ms.
- An NPU reranker lowers recall@3 and helps only near saturation: +4% closed-loop throughput, with the same Poisson capacity within noise (about 2.4 q/s).
- Concurrent NPU reranking slowed iGPU decoding by 58% in both the thread and process controls, consistent with contention for shared hardware resources.
- Quality differences come from 100 questions and have no confidence intervals. Energy was not measured.

## December 2 results: original workload-aware placement

Phase 2 keeps embedding and generation on the iGPU and exact search on the CPU, and decides where the reranker scores its 20 candidate passages. A split of 18/2 means 18 passages on the iGPU and two on the NPU; the top three passages form the generation context. [`scripts/placement.py`](../scripts/placement.py) chooses once per workload, before model initialization, using the rules and score calibration frozen in [the November profile](../results/phase2/nov29-policy.json).

| Scenario | Reranking placement chosen by the policy |
|---|---|
| One client (`sequential`) | Send the two longest tokenized pairs to the NPU and the other 18 to the iGPU. Calibrate the two NPU scores, then recheck offloaded passages close to the third-place cutoff on the iGPU. |
| Two closed-loop clients (`two-client`) | Send the two shortest pairs to the NPU and the other 18 to the iGPU. Merge the scores in original candidate order. |
| Poisson arrivals (`bursty`) | Keep all 20 passages on the iGPU. |

**Final comparison (December 2).** A development sweep of seven fixed strategies, all-iGPU plus six split implementations (56 trials, 60 SQuAD questions) selected **15 GPU / 5 shortest NPU** (`5-short-adaptive-raw`) as the best single fixed strategy. The policy and the fixed strategies then ran 60 held-out trials (6,000 requests) on 100 new HotpotQA questions with three paired order/arrival seeds. Changes below are policy minus that fixed winner; negative p95 changes are faster.

| Workload | Policy reranking | p95 change | Throughput change | Recall@3 change | Answer F1 change |
|---|---|---:|---:|---:|---:|
| One client | 18 iGPU / 2 longest NPU, iGPU recheck | +0.5% | +4.4% | +6.0 pp | +4.3 pp |
| Two clients | 18 iGPU / 2 shortest NPU | +0.1% | +4.3% | +6.0 pp | +3.8 pp |
| Poisson, 1 request/s | All-iGPU | −2.2% | −0.0% | +6.0 pp | +3.8 pp |
| Poisson, 2.5 requests/s | All-iGPU | +4.6% | +0.8% | +6.0 pp | +3.8 pp |

- **Quality, not speed, separates the policy from the fixed winner.** Offloading five passages lowered Recall@3 to 75.5%; every policy placement kept 81.5%. Equal-weight means: +2.38% throughput, +0.75% p95.
- **All-iGPU is nearly as good.** It also reached 81.5% recall. The policy's NPU splits raised throughput over all-iGPU by only 1.2% (one client) and 1.5% (two clients), at a memory cost: peak process RSS of 3.40 vs 2.05 GiB for one client.
- **Whole-stage NPU offload hurt.** In the November 27 study, moving the entire reranker to the NPU at high load raised held-out p95 by 10.9% and lowered recall.
- **A possible better bursty rule, found after the fact.** At 2.5 requests/s the fixed 18/2-longest split had a lower pooled p95 than the policy's all-iGPU choice (6.49 s vs 7.21 s) with more memory (3.54 vs 2.11 GiB). The published policy is still the one frozen before evaluation.
- **Limitations.** One NUC, warm requests, 20 rerank candidates, 100 held-out questions and three timing seeds. Energy was not measured.

Full tables with absolute p95, throughput and memory: [`results/phase2/DEC02_RESULTS.md`](../results/phase2/DEC02_RESULTS.md).

### How Phase 2 got there

| Study | What it showed |
|---|---|
| Nov 27, whole-stage policy | Choosing the NPU for the whole reranker at high load raised p95 by 10.9% on 150 held-out questions. |
| Nov 28, split reranking | Splitting candidates across both devices worked; 15/5 raised two-client throughput about 5% but cost about 5.8 pp recall. |
| Nov 29, scores and quality | Development screening found the two 18/2 rules. On 200 new questions, offloading the two shortest passages raised two-client throughput 1.5% and kept the same top three passages on every question. |
| Dec 2, policy vs best fixed | The final held-out comparison above. |

Details, protocol and saved evidence for each study: [Phase 2 experiment guide](../results/phase2/README.md).
