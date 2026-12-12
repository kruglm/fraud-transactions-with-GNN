PYTHON ?= python3
TECTONIC ?= tectonic
TEX_FLAGS ?=
RUNS ?= results/runs/architecture-search
FINAL_RUNS ?= results/runs/final
RESULTS := results/architecture_search
BOOTSTRAP_REPEATS ?= 5000
FULL_SEEDS ?= 42

.PHONY: all paper slides figures tables analyze report experiment relation-audit smoke \
        architecture-experiment architecture-report check-course package

all: paper slides

# All typesetting inputs are public. No training, API credentials or GPU required.
tables:
	"$(PYTHON)" scripts/paper_data.py

figures:
	"$(PYTHON)" scripts/paper_figures.py

report: tables figures
	"$(PYTHON)" scripts/check_paper_evidence.py
	"$(PYTHON)" scripts/check_course.py

paper: report
	cd paper && "$(TECTONIC)" $(TEX_FLAGS) main.tex

slides: report
	cd slides && "$(TECTONIC)" $(TEX_FLAGS) main.tex
	cd slides && "$(TECTONIC)" $(TEX_FLAGS) five_minutes.tex
	cd slides && "$(TECTONIC)" $(TEX_FLAGS) m_talk.tex
	cd slides && "$(TECTONIC)" $(TEX_FLAGS) o_slide.tex

check-course: all
	"$(PYTHON)" scripts/check_course.py --pdf

package: check-course
	"$(PYTHON)" scripts/package_paper.py

# Clean, CUDA-enabled checkout with accepted IEEE-CIS data, e.g. on Colab.
experiment:
	@set -e; for s in 42 43 44; do \
		"$(PYTHON)" scripts/final_controls.py --output "$(FINAL_RUNS)" --seed $$s; done
	"$(PYTHON)" scripts/final_intervals.py --output "$(FINAL_RUNS)"
	@set -e; for s in $(FULL_SEEDS); do \
		"$(PYTHON)" scripts/final_controls.py --output "$(FINAL_RUNS)" --full --seed $$s; done
	"$(PYTHON)" scripts/final_intervals.py --output "$(FINAL_RUNS)" --full --seeds $(FULL_SEEDS)

smoke:
	@set -e; temp=$$(mktemp -d); \
		"$(PYTHON)" scripts/final_controls.py --smoke --output "$$temp"; \
		"$(PYTHON)" scripts/final_intervals.py --output "$$temp" --seeds 42 --repeats 25; \
		echo "Synthetic results: $$temp"

architecture-experiment:
	"$(PYTHON)" scripts/run_architecture_search.py --output "$(RUNS)"

relation-audit:
	"$(PYTHON)" scripts/audit_architecture_relations.py --run "$(RUNS)/C/locked/seed_42" \
		--out "$(RUNS)/relation_sensitivity.json"

analyze:
	"$(PYTHON)" scripts/report_architecture_search.py --runs "$(RUNS)" --out $(RESULTS) --bootstrap-repeats $(BOOTSTRAP_REPEATS)
	@if test -f "$(RUNS)/relation_sensitivity.json"; then cp "$(RUNS)/relation_sensitivity.json" $(RESULTS)/; fi

architecture-report: analyze
	"$(PYTHON)" scripts/render_architecture_paper_results.py --screening
	"$(PYTHON)" scripts/render_architecture_paper_results.py --if-complete
	mode=$$("$(PYTHON)" scripts/render_architecture_paper_results.py --figure-mode) && \
	"$(PYTHON)" scripts/generate_course_figures.py $$mode
