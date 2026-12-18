# Reports and setup

Start with the [serving report](serving/report.pdf). Pages 1–3 describe the pipeline, pages 4–6 explain the hardware evidence, and pages 7–14 cover model selection, serving experiments and the decision.

| Study | PDF | LaTeX | Reproduction and evidence |
|---|---|---|---|
| Integrated RAG serving | [14 pages](serving/report.pdf) | [Source](serving/report.tex) | [Selection, replay and load tests](../results/integrated/README.md) |
| GPU profiling and inference optimization | [8 pages](hardware/report.pdf) | [Source](hardware/report.tex) | [Operator, model and system measurements](../results/hardware/README.md) |
| Original placement policy | [5 pages](placement/final_report.pdf) | [Source](placement/final_report.tex) | [Original trials](../results/phase2/README.md) and [subsequent correction](../results/phase2/DEC13_CORRECTNESS.md) |
| Original device characterization | [4 pages](profiling/phase1_report.pdf) | [Source](profiling/phase1_report.tex) | [All 27 mappings](../results/phase1/coverage_full.csv) |

The last two reports describe the original team study. The [baseline history](baseline.md) separates its original NPU observations from the later graph correction. Each experiment used its own cohort and timing protocol.

## Rebuilding the reports

Run pdfLaTeX twice from the directory containing the chosen source file. Relative figure paths use the checked-in results. For example, from the repository root run the following.

```bash
(cd docs/serving && pdflatex -halt-on-error report.tex && pdflatex -halt-on-error report.tex)
```

[Hardware setup](setup.md) · [Code guide](../scripts/README.md) · [Results index](../results/README.md)
