PYTHON ?= python3
export PYTHONPATH := $(CURDIR)/scripts
export PYTHONDONTWRITEBYTECODE := 1

.PHONY: test profile reproduce

test:
	$(PYTHON) -m unittest discover -s tests -v

profile:
	$(PYTHON) -m serving.answer --show

# Keep the archived tables unchanged when repeating the analysis.
reproduce:
	mkdir -p scratch/reproduced/hardware scratch/reproduced/integrated
	$(PYTHON) -m hardware.verify results/hardware/raw > scratch/reproduced/hardware/verification.json
	$(PYTHON) -m hardware.summary results/hardware/raw scratch/reproduced/hardware
	$(PYTHON) -m serving.report results/integrated/raw scratch/reproduced/integrated
