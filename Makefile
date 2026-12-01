# Short commands for this project. Run `make` to see them.
# use the project's .venv if there is one
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python)

help:
	@echo "make setup                 create .venv and install the project"
	@echo "make test                  run the tests (no patient data needed)"
	@echo "make weights               download the trained models from the GitHub release (the other commands do this too)"
	@echo "make check_split           check your prepared data gives the committed split"
	@echo "make measurement_baseline  re-score measurement_baseline on both test sets (a few minutes)"
	@echo "make robust_segmentation   re-score robust_segmentation on both test sets (about 2 minutes)"
	@echo "make predict CASE=<id>     score one photo with the main model and save a picture of its outlines"
	@echo "make failure_case          the same for the model's worst PAPILA miss, picked by a fixed rule"
	@echo "make case_figure           redraw the report's figure of expert and model outlines"

setup:
	python3 -m venv .venv
	.venv/bin/pip install -r requirements.txt
	.venv/bin/pip install -e .

test:
	$(PYTHON) -m pytest -q

check_split:
	$(PYTHON) -m glaucoma_project.shared.data.common_split --check

weights:
	$(PYTHON) scripts/get_weights.py

measurement_baseline: weights
	$(PYTHON) -m glaucoma_project.baselines.measurements_model.final_evaluation

robust_segmentation: weights
	$(PYTHON) -m glaucoma_project.family3_fusion_measurement.robust_final configs/robust_segmentation.yaml score \
		--out runs/reproduce/robust_segmentation_$$(date +%Y%m%d_%H%M%S)

case_figure: weights
	$(PYTHON) -m glaucoma_project.shared.report_figures --cases

predict:
	@test -n "$(CASE)" || { echo "Usage: make predict CASE=<image_id from splits/all.csv>"; exit 1; }
	$(PYTHON) scripts/get_weights.py
	$(PYTHON) -m glaucoma_project.family3_fusion_measurement.predict_case $(CASE)

failure_case: weights
	$(PYTHON) -m glaucoma_project.family3_fusion_measurement.predict_case --failure-case

.PHONY: help setup test weights check_split measurement_baseline robust_segmentation predict failure_case
