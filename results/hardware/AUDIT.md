# What the hardware study adds

The starting point was the [December 14 revision](https://github.com/kevinwu2000/device-aware-agent-pipeline/commit/044142ce10cbdb39f9a67fced27e2dcd3dcc9277). The study used an isolated snapshot of this revision with the original models and index.

## Evidence reviewed before the extension

| Area | Existing evidence and reusable code | Gap addressed here |
|---|---|---|
| Corpus and retrieval | The build scripts create a 25,880-passage index and SQuAD/HotpotQA evaluation sets. The fresh December 14 cohort adds 463 passages. | Freeze ordered passage IDs and hash the actual prompt for each precision comparison. Use the original index for the new experiments. |
| Stage measurements | The Phase 1 drivers, analyses and [27-placement CSV](../phase1/coverage_full.csv) cover model loading, warm latency, throughput, process memory, hardware activity and a host-tensor copy control. The corrected prompt driver varies prefixes. | Attribute time to operators, observe the memory controllers, sample frequencies, calibrate traffic and measure prefill and decode in separate windows. |
| Contention | The October controls observed 14.0 versus 22.1 ms/token. Moving the aggressor out of Python's thread did not eliminate the penalty. | Vary NPU duty, compare cache-sized and large copies, record traffic, engine activity, CPU use and GPU kernel stalls. |
| Correctness | The [December 13 audit](../phase2/DEC13_CORRECTNESS.md) fixed an NPU batch-position error in a redundant token-type lookup. The original 75.5% versus 81.5% recall comparison predates this fix. | Retain the guarded graph rewrite in every NPU reranker. Compare ordered rankings and raw logits. Verify generator outputs independently. |
| Placement | The [corrected controller](../phase2/corrected-placement/README.md) ran 64 development and 108 evaluation trials. The 172 trial records sum to 7,232 timed requests. All-iGPU is the deployment default. Adaptive 15/5 is the fixed comparator. The frozen policy uses 10/10 for two clients. | Compare these strategies directly. Evaluate same-device length buckets separately from the existing cross-device split. |
| Reports | The tracked final report documents the earlier campaign. The separately supplied revised report includes the corrected experiment and explicitly leaves the mechanism of contention unresolved. | Keep both historical reports intact. Add a hardware study with its own protocols, figures, limits and raw evidence. |
| Generation | Only one INT4 generator was deployed. Its original export command was reconstructed in project notes. | Re-export one pinned source, compare hashes, inspect IR weight types, quantify F1, EM and logit differences, and check NPU compatibility separately. |

## Priority and decision criteria

1. **Measure the actual machine.** Confirm local software and data, disk headroom and device names. Start with perf, Xe, NPU sysfs and OpenVINO. Build the missing Intel metrics libraries privately for VTune. Use known-size transfers to validate controller units. Exclude failed counters.
2. **Separate resource limits.** Measure copy bandwidth and FP16 matrix multiplication. Estimate dense operations separately from read and write counts. Match token IDs across competing loads. Check clocks, CPU activity and memory traffic before attributing a slowdown.
3. **Compare exports.** Keep source, tokenizer, accelerator, generation settings and QA context fixed. Compare channel-wise and grouped INT4 against FP16 and INT8. Run generation compatibility checks on the NPU in separate processes.
4. **Test only motivated changes.** Measure short-shape GPU reranking against both an unsplit batch and identical small batches without shortening. Test compressing the shared embedding/output weights because the vocabulary projection takes a material part of each decode step. Repeat with group size 128 after the channel-wise quality loss.
5. **Validate on separate questions.** Screen GPU buckets on SQuAD. Require identical ordered top threes and maximum absolute logit drift below 0.1. Among qualifying compact candidates, take the lowest mean latency. Compare the selected implementation and precision choices on 32 HotpotQA questions disjoint from the 48-question generator study. Use identical order seeds. Leave deployment unchanged.

The earlier 2% rule applies to the December 14 placement campaign. The hardware extension is an exploratory comparison on one device. It does not relabel the earlier evaluation or count repeated timing seeds as additional independent questions. After the primary verification passed, a separate optional experiment tested paged-attention decoding with prompt lookup and CPU or GPU drafts. Its generated text and timing are excluded from all earlier tables.
