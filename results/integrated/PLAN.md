# Integrated experiment plan • 17 December 2026

## Audit and scope

The [original team study](../../docs/placement/final_report.tex) and December 14 revision establish the RAG system and CPU/GPU/NPU baselines. The [corrected sweep](../phase2/corrected-placement/) fixes an NPU scoring error and chooses between placements for the original generator. The [hardware study](../hardware/) explains why concurrent work competes for DRAM. Its 48-question precision fixture and separate 32-question comparison show better answers from grouped INT4 and a faster output head, but only with GPU reranking. No recorded experiment crossed both grouped models with both splits, measured the capacity of those combinations, or admitted live requests into the static decode batch. Retain the earlier data, including the flawed pre-fix split, as separate evidence.

## Predeclared decisions

1. Keep the production profile untouched. Use the existing three exports (deployed, symmetric group 128, full group 128). Screen fixed GPU, adaptive-width 15/5 and fixed-width 10/10 with one and two clients. The previous corrected startup rule maps these workloads to 15/5 and 10/10. Score its choices from the same cells and independently retest the original strategy on held-out traffic. No extrapolation of that rule to new loads.
2. Draw 144 distinct new distractor HotpotQA questions (seed 2911217), excluding the original 500 and all three saved later cohorts. Use a common augmented index. Rows 0–47 are for development and rows 48–143 for final testing only. Rotate execution order, warm each process and pair permutations by seed. Repeated passes lengthen timing windows without increasing the question count. Preserve natural stopping for quality and use exactly 32 new tokens as a separate execution control.
3. Optimize equal-weight paired p95 for one and two clients, subject to throughput and quality. For each workload require mean recall within 0.01 of the original GPU and mean answer F1 within 0.02 of **both** the original and standard grouped GPU. Cap measured serving RSS at 5 GiB per process. The 48-prompt historical quality difference between the two grouped models motivates the second reference. It does not decide the new independent test. These are engineering tolerances on observed means, not statistical noninferiority. Require complete matching of questions and arrival schedules, no failed requests and finite scores.
4. Pick the lowest mean paired p95 ratio among eligible fixed configurations with no more than 2% throughput loss versus the original in either workload. Prefer GPU over a split unless the split also saves at least 2% in the equal-weight average on **each** seed relative to the same export on GPU, without losing more than 2% throughput per workload. Require the same practical margin over the strongest fixed choice before adding the conditional rule. Freeze before reading final results. Validate the selected option against its comparators again on three held-out seeds. A failed gate keeps the validated default. No automatic deployment.
5. Measure scaling at 1, 2, 4, 8 and 16 closed clients. Screen bounded GenAI admission against both the standard runtime and one active sequence on the same backend. Vary concurrency, wait and placement on development data before advancing a batched candidate. Use the unbatched closed-loop plateau to center common open-loop rates below, near and above saturation. Report achieved rates including drain, in-window completions, backlog and tail delay. Treat a rate as sustained in these finite trials only with at least 95% of realized arrivals completed per second including drain and no more than 5% remaining at the last arrival on every seed. Report latency separately. A point with a growing queue is not a capacity guarantee. Batch modes are experiments, separate from the latency default.

## Architecture

One FIFO worker owns embedding, search and reranking. A split dispatches the shortest pairs to a resident NPU model and joins by original index. A second worker owns generation and all KV state. Closed clients replenish on completion. An independent producer schedules open arrivals. Use one sequence in the reference path and allow bounded admission between decoding iterations in the experimental path. Capture request timestamps, token and answer records, trial-wide PMU windows and memory peaks. The [earlier evidence map](../hardware/AUDIT.md) explains the lower-level measurements.

### High-load placement check

Before examining the independent test, add a descriptive supplement for the frozen export. Fill missing GPU, 15/5 and 10/10 cells for four, eight and sixteen clients, fixed two and eight, and all three common Poisson rates. Preserve the original selection and its primary tests. This supplement runs in a separate time block so small placement differences can include time drift. Rank the batching screen on eight-client natural throughput subject to the same 0.01 retrieval, 0.02 F1 and 5 GiB guards relative to unbatched GPU on that export. Compare caps 2 and 4, plus a 20 ms initial coalescing window at cap 4. Include standard and paged single-sequence controls. Carry one diagnostic candidate even if all fail, marking it ineligible. Set offered rates to 65%, 95% and 120% of development eight-client throughput rounded to tenths. The test requires at least 2% primary paired p95 reduction against the original on every seed before accepting an upgrade.

### Separate admission from the wait timer

The first development round showed that a 20 ms timer can change actual overlap. Before entering the held-out phase, specify a separate control block to complete the eight-client comparisons of caps two and four with no wait, plus cap four at 20 ms, on both GPU and 15/5 with natural and forced lengths. If a nonzero wait advances, replay its open-loop rates with the same cap and zero wait. Retain the original selection and report this control separately. No test results enter the screen.

### Descriptive follow-up after the primary test

The three primary seeds sustained a 3.2/s target but missed the finite-window guard at 4.7/s. Without changing the frozen decision, run the selected unbatched configuration over six passes per window at 3.8, 4.3, 4.7 and 5.2/s with new arrival seeds 301–303. Report all 12 windows separately. Each has 576 arrivals from the same 96 questions. This follow-up narrows the observed saturation interval and checks sensitivity to window length. It is neither additional independent quality data nor a new selection set.

### CPU replication

After the first 96-question CPU comparison and the frozen accelerator decision, repeat the same CPU reference on the remaining two matched orders for a three-seed summary. Report both blocks. The repetitions do not enter selection.

### Equal-length placement controls

Complete the two-client 32-token comparison for the original generator with forced 15/5 and 10/10, using the same three orders. The latter matches the earlier policy's resolved choice. The actual policy itself was executed separately with natural stopping. These additional cells identify whether a split helps when generation length is held constant. They do not affect the frozen choice.
