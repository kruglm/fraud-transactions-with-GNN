PYTHON ?= python3
TECTONIC ?= tectonic
TEX_FLAGS ?=
RUNS ?= results/runs/architecture-search
RESULTS := results/architecture_search
BOOTSTRAP_REPEATS ?= 5000

.PHONY: all paper slides figures tables analyze report experiment relation-audit

all: paper slides

# Use the local, public aggregates to build documents without model training.
tables:
	"$(PYTHON)" scripts/render_architecture_paper_results.py --screening
	"$(PYTHON)" scripts/render_architecture_paper_results.py --if-complete

figures:
	mode=$$("$(PYTHON)" scripts/render_architecture_paper_results.py --figure-mode) && \
	"$(PYTHON)" scripts/generate_course_figures.py $$mode

paper: tables figures
	cd paper && "$(TECTONIC)" $(TEX_FLAGS) main.tex

slides: figures
	cd slides && "$(TECTONIC)" $(TEX_FLAGS) main.tex
	cd slides && "$(TECTONIC)" $(TEX_FLAGS) m_talk.tex
	cd slides && "$(TECTONIC)" $(TEX_FLAGS) o_slide.tex

# Real IEEE-CIS experiments run in the Colab T4 environment, or another CUDA runner.
experiment:
	"$(PYTHON)" scripts/run_architecture_search.py --output "$(RUNS)"

relation-audit:
	"$(PYTHON)" scripts/audit_architecture_relations.py --run "$(RUNS)/C/locked/seed_42" \
		--out "$(RUNS)/relation_sensitivity.json"

analyze:
	"$(PYTHON)" scripts/report_architecture_search.py --runs "$(RUNS)" --out $(RESULTS) --bootstrap-repeats $(BOOTSTRAP_REPEATS)
	@if test -f "$(RUNS)/relation_sensitivity.json"; then cp "$(RUNS)/relation_sensitivity.json" $(RESULTS)/; fi

report: analyze
	$(MAKE) tables figures
