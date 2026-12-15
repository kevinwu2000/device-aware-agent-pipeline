# December 13 NPU reranker correctness audit

On the ASUS NUC 16 Pro, the December 2 fixed 15/5 split lost six Recall@3 points because of the NPU inference path for the exported reranker. After simplifying one embedding lookup before NPU compilation, the same split matched the iGPU baseline on all 100 held-out questions. These are correctness measurements. The December timing tables and frozen policy describe the original implementation.

## Isolating the cause

We loaded the saved November token IDs and attention masks directly into OpenVINO. For four groups of five equal-length pairs at a static shape of 5 × 128, we repeated each batch, reversed it, rotated it and filled all five rows with copies of the same pair. We restored the original row order before comparing the scores.

The largest within-batch score spread on five copies of the same pair was 7.2598 on the NPU. The baseline repeated consistently with the same inputs. The CPU and iGPU gave matching scores across identical rows. This control bypassed retrieval, the split runner, score calibration, and top-three selection.

The XLM-R reranker export builds token-type indices and gathers from a one-row embedding table. Every legal index selects the same learned vector. The fix supplies that vector directly to the embedding addition and lets it broadcast across batch rows and tokens. It operates in memory before NPU compilation for the reranker. The exported weights on disk are unchanged. Applying the same graph substitution on CPU gave exactly the same scores as the original CPU export on these controls. On NPU the duplicate-row spread fell to zero; the largest absolute difference from iGPU across all tested layouts fell from 7.4908 to 0.01341. This isolates a graph-level workaround on the tested runtime and driver. It does not identify a particular compiler pass or hardware fault.

## Held-out verification

We reused the December 2 cohort, index supplement and sequential seed 11. First we replayed its original candidate IDs through the archived code. Both the original split and all-iGPU reproduced their archived **ordered** top threes on all 100 questions. Substituting iGPU scores for just the five NPU scores (same candidate indices and tensor shapes) restored the iGPU ranking on all 100. On 59 questions the five-row branch used 128 tokens; on the other 41 it used 256.

We then ran the corrected production entry point from retrieval through generation. Question IDs and all 20 retrieved candidates matched the original runs for every question.

| Sequential, seed 11 | Recall@3 | Mean answer F1 | Exact match | Same ordered top three as all-iGPU |
|---|---:|---:|---:|---:|
| Archived all-iGPU | 81.5% | 0.31069 | 14% | 100/100 |
| Archived 15 iGPU / 5 shortest NPU | 75.5% | 0.27271 | 12% | 64/100 |
| Corrected 15 iGPU / 5 shortest NPU | 81.5% | 0.31069 | 14% | 100/100 |

The original six-point gap measured the behavior of the original export/runtime path. It is not an inherent cost of splitting independent passages. The single corrected run does not establish a new performance ranking or a new deployment rule.

The corrected whole-NPU reranker and both original 18/2 rules also matched the iGPU's ordered top three on all 100 questions in reranker-only replays. The original whole-NPU reranker returned a Level Zero inference error in this audit, so there is no new matched before/after estimate for that configuration. The standalone regression failed on the archived code and passed on the corrected NPU at both 5 × 128 and 5 × 256, with maximum absolute score differences from iGPU of 0.02020. [Machine-readable checks](dec13-verification.json)

## Reproducing the checks

On the configured NUC, from the checkout and with the usual team cache settings:

```bash
/data/project-01/.venv/bin/python scripts/check_reranker_scores.py --seq 128
/data/project-01/.venv/bin/python scripts/check_reranker_scores.py --seq 256
/data/project-01/.venv/bin/python scripts/placement.py --scenario sequential \
  --strategy 5-short-adaptive-raw --split eval --n 100 --seed 11 \
  --cohort /data/project-01/runs/2026-12-02_2154_phase2-final/fresh-dec02 \
  --out "$RUN/fixed-e2e.jsonl"
```

Use a new output path. The regression check rotates five pairs and tests duplicate rows against raw iGPU scores (absolute tolerance 0.1 for this fixture). The original December code and logs remain under `/data/project-01/runs/2026-12-02_2154_phase2-final/`. The audit scripts, raw logits, per-question reranker replays and full corrected trial are in `/data/project-01/runs/2026-12-13_2132-score-audit/`.
