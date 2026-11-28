# Short commands for this project. Run `make` to see them.
# use the project's .venv if there is one
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python)

help:
	@echo "make setup        create .venv and install the project"
	@echo "make test         run the tests (no patient data needed)"
	@echo "make check-split  check your prepared data gives the committed split"
	@echo "make baseline-a   re-score Baseline A on both test sets (a few minutes)"
	@echo "make x5           re-score X5 on both test sets (on the cluster, needs its weights)"

setup:
	python3 -m venv .venv
	.venv/bin/pip install -r requirements.txt
	.venv/bin/pip install -e .

test:
	$(PYTHON) -m pytest -q

check-split:
	$(PYTHON) -m glaucoma_project.shared.data.common_split --check

baseline-a:
	$(PYTHON) -m glaucoma_project.baselines.measurements_model.final_evaluation

x5:
	$(PYTHON) -m glaucoma_project.family3_fusion_measurement.robust_final configs/x5.yaml score \
		--out runs/reproduce/x5_$$(date +%Y%m%d_%H%M%S)

.PHONY: help setup test check-split baseline-a x5
