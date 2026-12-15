# Choosing a reranker placement after the NPU score correction

We tested whether choosing a different reranker placement for different traffic patterns lowers the time a user waits for an answer. Every run uses the same ASUS NUC 16 Pro. The iGPU embeds the question, the CPU retrieves 20 passages, the reranker scores them, and the iGPU generates an answer from the top three. Only the reranking implementation varies.

The complete campaign recorded **172 trials and 7,232 timed requests**. All eight placements ran in all four workloads for both development seeds. All eight placements and the executable policy ran in all four workloads for all three held-out seeds. Verification matched the request order and all 20 candidate IDs across strategies within every seed. [Coverage by cell](coverage.csv)

## Why repeat the original experiment?

The November policy used one development timing round to pick between shortlisted methods for one and two clients. It used all-iGPU for open-loop traffic after a limited comparison with the packed 16/4 placement. The December 2 development sweep subsequently measured all seven then-enabled implementations in all four workloads, but selected one fixed comparator across workloads. Only five strategies went on to the December 2 held-out test. The empty confidence-interval columns in the November 28 CSV occur in 20 development rows. All 116 December 2 trial rows have complete timing fields.

The [correctness audit](../DEC13_CORRECTNESS.md) subsequently found that identical rows could receive different scores on the NPU. It verified a correction on the original 100 held-out questions. We repeated the placement search with that correction and added a whole-NPU reranker.

## What each candidate does

| iGPU / NPU passages | Method |
|---|---|
| 20 / 0 | Score all 20 on the iGPU. |
| 18 / 2 shortest | Offload the two shortest tokenized pairs. |
| 18 / 2 longest | Offload the two longest, apply the original score calibration, and recheck NPU scores near the top-three cutoff on the iGPU. |
| 16 / 4 packed | Offload the four shortest into four designated slots in a static NPU batch of ten. |
| 15 / 5 adaptive | Offload the five shortest. Each branch uses a 128-token input if every assigned pair fits, otherwise 256. |
| 12 / 8 shortest | Offload the eight shortest. |
| 10 / 10 shortest | Offload the ten shortest. |
| 0 / 20 | Score all 20 on the NPU. Embedding and generation still run on the iGPU. |

## Workloads, selection and validation

With **one client**, the next question starts after the last answer finishes. With **two clients**, each client independently waits for its previous answer. The pipeline can generate one answer while processing the next question. In the two **open-loop workloads**, new requests arrive independently of completion, with exponentially distributed interarrival times at either 1.0 or 2.5 offered requests/s. The same seed supplies the same ordered questions and scheduled arrivals to every strategy within a workload. The runner selects a placement once from the supplied workload and rate.

The primary metric is warm end-to-end p95 response time, including queueing for open-loop arrivals. About 95% of queries receive an answer within that time. Setup time is recorded separately. Recall@3 measures the fraction of gold supporting passages present in the top three. Answer F1 measures word overlap with a reference answer. We used both as correctness checks while optimizing latency.

1. **Select on SQuAD.** Run every placement in every workload with the same 32 development questions in two shuffled orders. In each workload, a candidate must stay within one percentage point of all-iGPU on recall and two points on F1. Among eligible candidates, pick the smallest mean of the two paired p95 ratios to all-iGPU. To pick a single fixed comparator, require eligibility in all four workloads and average the four ratios with equal weight.
2. **Freeze both choices.** Write each workload's selected placement and the best single fixed placement before opening the held-out results. The executable policy reads the frozen table, including a separate entry for each tested Poisson rate.
3. **Validate on fresh questions.** Evaluate the eight placements and independently execute the policy on 48 disjoint HotpotQA questions. Prioritize additional paired rounds of the policy, all-iGPU and the selected fixed comparator. Changing the seed changes the order and arrivals. It does not create new independent questions.
4. **Decide what to deploy.** Adopt the conditional policy only if its quality passes in every workload and its equal-weight mean p95 improves by at least 2% against *both* comparators on every completed primary seed. Otherwise choose the fixed comparator if it clears the same requirement against all-iGPU, or use all-iGPU. The 2% margin was a practical deployment decision specified before the run. The [original protocol](protocol.txt) records it.

## Development results

Each cell is the mean change in p95 relative to all-iGPU over the two paired seeds. Negative is faster. All 32 cells had exactly the same Recall@3 and F1 as their matched iGPU controls.

| iGPU / NPU | One client | Two clients | Poisson 1.0/s | Poisson 2.5/s |
|---|---:|---:|---:|---:|
| 20 / 0 | 0% | 0% | 0% | 0% |
| 18 / 2 shortest | −0.3% | −1.4% | −1.4% | −2.9% |
| 18 / 2 longest + recheck | −0.4% | −1.0% | −0.3% | −0.6% |
| 16 / 4 packed | +8.5% | +1.6% | +7.7% | +12.3% |
| 15 / 5 adaptive | **−1.1%** | −1.3% | **−3.9%** | **−5.3%** |
| 12 / 8 shortest | +3.4% | −3.0% | −3.2% | −4.6% |
| 10 / 10 shortest | +6.8% | **−3.2%** | −3.2% | −3.7% |
| 0 / 20 | +21.4% | −2.4% | +1.2% | −2.8% |

Adaptive 15/5 had the lowest p95 averaged across workloads, 2.9% below all-iGPU. The conditional candidate changes only the two-client case to 10/10, where its p95 was 3.15% below all-iGPU and 15/5 was 1.30% below. With four equally weighted workloads, that one substitution improved the development average by less than half a percentage point versus fixed 15/5. [Full precision and quality checks](development-selection.csv) · [Frozen candidate profile](frozen.json)

## Held-out result and deployment

**The workload policy reduced p95 by 3.11% versus all-iGPU and by 0.12% versus fixed 15/5.** These are equal-weight averages of paired percentage changes across four workloads and three seeds. In the two-client workload, the only case where the policies actually choose different placements, switching to 10/10 was 0.39% slower on average than staying at 15/5. In the other three workloads, independent executions of the same 15/5 implementation illustrate timing variability.

| Held-out workload | Conditional choice | Policy p95 vs iGPU | Fixed 15/5 p95 vs iGPU | Policy p95 vs fixed 15/5 |
|---|---|---:|---:|---:|
| One client | 15/5 adaptive | −0.46% | +0.57% | −0.99% |
| Two clients | 10/10 shortest | −2.11% | −2.48% | +0.39% |
| Poisson 1.0/s | 15/5 adaptive | −3.57% | −3.06% | −0.52% |
| Poisson 2.5/s | 15/5 adaptive | −6.29% | −6.91% | +0.67% |

At the higher offered rate both split strategies helped more relative to all-iGPU. Adaptive 15/5 improved p95 by an average 6.91% at 2.5 requests/s, versus 3.06% at 1.0. The cost was a second resident accelerator model. At 2.5/s, peak process memory was 4.25 GiB for fixed 15/5 and 2.08 GiB for all-iGPU. The offered rate is supplied at startup. The experiment supplies evidence at these two rates only.

![Paired held-out p95 changes relative to all-iGPU](heldout-p95.png)

Each dot is one matched seed and each bar is the mean of those three percentage changes. The zero line marks all-iGPU. Negative values indicate faster responses.

| Equal-workload mean p95 change | Seed 41 | Seed 42 | Seed 43 | Clears 2% in all three? |
|---|---:|---:|---:|---|
| Workload policy vs all-iGPU | −2.10% | −3.51% | −3.71% | Yes |
| Workload policy vs fixed 15/5 | −0.97% | +0.15% | +0.48% | No |
| Fixed 15/5 vs all-iGPU | −1.11% | −3.63% | −4.17% | No |

**The deployment rule therefore selects all-iGPU.** The 2% per-seed margin was set before testing. The conditional rule cleared it against all-iGPU, but had no repeatable advantage over fixed 15/5. Fixed 15/5 improved on all-iGPU in each seed, but by only 1.11% in the first. All-iGPU is the conservative default under that rule. Fixed 15/5 is the strongest development-selected alternative, especially for the higher tested arrival rate. Three timing seeds on one machine and 48 distinct held-out questions limit the precision of these comparisons. The NUC ran its ordinary desktop processes during the measurements.

Every placement achieved **88.54% Recall@3** on this cohort. All six split implementations matched the iGPU's ordered top three on 48/48 questions in every trial. Whole-NPU reranking matched on 47/48. For the remaining question, all three devices returned both gold passages in the first two positions. The iGPU assigned two competing passages scores of −1.9416 and −1.9471. The NPU assigned them −1.9375 and −1.9326, reversing their order. The CPU selected the same third passage as the NPU. A small difference around the cutoff changed the context, while supporting-passage recall stayed intact. The fresh cohort has different questions and its absolute recall is separate from the 81.5% measured on December 2. [All 20 raw scores on three devices](heldout-boundary.json)

### Every fixed placement on the held-out workloads

Each cell uses all three timing seeds and gives the mean paired p95 change versus all-iGPU. The bold entry is the fastest fixed placement observed within that column. This table was opened after freezing the candidates.

| iGPU / NPU | One client | Two clients | Poisson 1.0/s | Poisson 2.5/s |
|---|---:|---:|---:|---:|
| 20 / 0 | 0% | 0% | 0% | 0% |
| 18 / 2 shortest | **−0.5%** | −0.7% | −1.4% | −3.0% |
| 18 / 2 longest + recheck | −0.4% | −0.7% | +0.1% | −0.3% |
| 16 / 4 packed | +7.1% | +2.0% | +9.7% | +13.6% |
| 15 / 5 adaptive | +0.6% | **−2.5%** | **−3.1%** | **−6.9%** |
| 12 / 8 shortest | +3.6% | −1.8% | −0.9% | −5.6% |
| 10 / 10 shortest | +5.7% | −2.0% | +1.0% | −4.5% |
| 0 / 20 | +20.0% | +0.2% | +9.0% | −4.4% |

The [per-trial measurements](trials.csv), [workload aggregates](workload-results.csv), [paired differences](paired-comparisons.csv), [top-three agreement](ranking-agreement.csv), [coverage by placement and seed](coverage.csv) and [deployment decision](verification.json) give the underlying measurements and checks.

To inspect the recommended default, run `python3 scripts/placement.py --scenario two-client --show`. To inspect or run the measured conditional alternative, pass `--profile results/phase2/corrected-placement/frozen.json`. Use `--strategy 5-short-adaptive-raw` to force fixed 15/5. The [deployment profile](deployment.json) is also installed as the checkout's default `phase2_profile.json`.

## Reproduction

The raw per-question JSONL, logs, frozen profile and code snapshot are under `/data/project-01/runs/2026-12-14_0110-corrected-placement/`. From the configured NUC checkout, with the team environment active, use a new output directory and set `DEADLINE` to the end of the new reservation in ISO format with its UTC offset.

```bash
python -B scripts/placement_cohort.py --n 48 --seed 2911214 \
  --exclude results/phase2/nov29-cohort-ids.csv \
  --exclude results/phase2/dec02-cohort-ids.csv --out "$RUN/cohort"
python -B scripts/compare_corrected_placement.py --out "$RUN" \
  --cohort "$RUN/cohort" --until "$DEADLINE"
python -B scripts/report_corrected_placement.py --run "$RUN" --out "$RUN/results" --plot
```

The cohort builder also excludes the original 500 HotpotQA questions and checks normalized question text. The [48 selected question IDs](cohort-ids.csv) identify the expected sample. The supplement added 463 passages, yielding an index of 26,343 passages.
