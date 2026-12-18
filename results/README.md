# Experiment results

Start with the [frozen decision and paired comparisons](integrated/tables/verification.json) and [summary by configuration](integrated/tables/summary.csv). The primary comparison uses 96 held-out questions with three request orders and one or two closed clients. Counts include repeated requests. The earlier cohorts answer separate questions.

| Question | Measurement | How to read it |
|---|---|---|
| What did the serving system improve? | [Per-trial metrics](integrated/tables/trials.csv) · [Answer and prompt agreement](integrated/tables/agreement.csv) | Compare `c1` and `c2` for natural answers. Use `f2` to hold generation at 32 tokens. |
| Where does throughput saturate? | [Scaling](integrated/figures/scaling.png) · [Poisson arrivals](integrated/figures/arrivals.png) · [Longer runs](integrated/raw/capacity/) | Compare completions with arrivals, backlog and latency through drain. |
| Why did device overlap matter? | [Contention](hardware/tables/contention.csv) · [Kernel traces](hardware/tables/kernels.csv) · [Roofline](hardware/tables/roofline.csv) | Controller traffic covers the machine. Useful operation counts are estimates. |
| Which compression changes helped? | [Model trials](hardware/tables/gpu.csv) · [Output projection](hardware/tables/head.csv) · [Speculation](hardware/tables/speculative.csv) | These probes isolate individual mechanisms. The serving trials determine the final choice. |
| Where did the placement candidates come from? | [27 original mappings](phase1/coverage_full.csv) · [Scoring correction](phase2/DEC13_CORRECTNESS.md) · [Corrected policy](phase2/corrected-placement/README.md) | The original split lost recall before the NPU graph fix. Use the corrected results for policy comparisons. |

## Reproduce the results

The [serving guide](integrated/README.md) and [hardware guide](hardware/README.md) describe the experimental protocol, data schema, and commands. Each study keeps recorded measurements under `raw/`, derived statistics under `tables/` and plots under `figures/`. The manifests cover [248 serving files](integrated/SHA256SUMS) and [198 hardware files](hardware/SHA256SUMS).

Run `make test` at the repository root to check the archives and regression suite. Run `make reproduce` to rebuild both sets of tables in `scratch/reproduced/`. Model weights, the original corpora and native profiler databases are excluded. See [hardware setup](../docs/setup.md) for new measurements.
