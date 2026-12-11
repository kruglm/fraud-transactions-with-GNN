# Reproducibility

The experiments and manuscript use the same IEEE-CIS transaction ordering, configuration profiles, and saved results. Run the commands from the repository root in Bash. Use the synthetic CPU run for a local check and a Tesla T4 Colab runtime for the full IEEE-CIS study. Reproducing numerical results requires the same source revision, resolved configuration, input bytes, and hardware/software environment recorded in the corresponding manifest.

## 1. Create a CPU environment and run the smoke test

The CPU dependency lock targets Linux x86-64 with Python 3.11. The smoke profile generates a small synthetic dataset, fits a one-epoch GraphSAGE model, and scores its chronological validation and test splits. This checks installation, fitting, artifact creation, and reporting independently of Kaggle and CUDA.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r code/requirements-cpu.lock
python scripts/check_configs.py
python -m unittest discover -s tests -v

work=$(mktemp -d)
python run.py --config configs/smoke.yaml \
  --set "data.path=$work/raw" --set "data.cache=$work/cache" --output "$work/runs"
python scripts/report.py --runs "$work/runs" --out "$work/report"
```

The run directory contains `summary.json`, `config.yaml`, `environment.json`, and the checkpoint and prediction files. The report directory contains `runs.csv`, `seed_summary.csv`, and `coursework_comparison.csv`. The latter lists historical coursework reference rows separately. [CPU requirements](../code/requirements-cpu.lock) · [Smoke profile](../configs/smoke.yaml) · [GitHub Actions workflow](../.github/workflows/research-ci.yml)

## 2. Obtain and prepare IEEE-CIS

Use your own Kaggle account to accept the competition rules. Configure Kaggle authentication outside the repository. The labeled study uses `train_transaction.csv` and `train_identity.csv` from the official release. Follow the competition terms for the source files and store data, derived row-level artifacts, and credentials outside published Git history. [Dataset](https://www.kaggle.com/competitions/ieee-fraud-detection/data) · [Competition rules](https://www.kaggle.com/competitions/ieee-fraud-detection/rules) · [Kaggle authentication](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md#authentication)

Use the CUDA-enabled Python environment provided by the T4 runtime. Record the output of the device check when reproducing timings. The project dependencies extend the existing PyTorch install. The CPU lock in Section 1 selects a CPU build. [Colab T4 setup](colab_t4.md)

```bash
nvidia-smi
python -c 'import torch; print(torch.__version__); assert torch.cuda.is_available()'
python -m pip install -e '.[download,gpu-metrics]'
python scripts/download_data.py
python scripts/analyze.py --config configs/base.yaml --out artifacts/ieee-analysis
```

If you already have the official archives, pass one combined archive or both per-file archives to the same download command. An alternative is to place the two extracted CSVs directly in `data/raw/ieee-cis/`.

```bash
python scripts/download_data.py --archive /path/to/ieee-fraud-detection.zip
```

The analyzer writes dataset and graph statistics and fills the preparation cache under `data/cache/`. Each run also prepares data from scratch if the required cache is absent. The pipeline uses a left join on `TransactionID`, assigns train, validation, and test in chronological order, and fits preprocessing on the applicable training prefix. The architecture search may fill an additional cache for a separate training-prefix fit. [IEEE-CIS profile](../configs/data/ieee.yaml) · [Dataset statistics](../results/analysis/data_statistics.json) · [Split and feature protocol](protocol.md)

## 3. Run a baseline and the architecture search

Real-data runs require a clean checkout. Use the `environment.commit` and `environment.code_sha256` for the relevant run when matching a published setting. Manifests may refer to different revisions for different stages. A new complete run uses the current profile and a fresh output directory. [Architecture search manifest](../results/architecture_search/manifest.json) · [Earlier temporal message-passing manifest](../results/message_passing/manifest.json)

```bash
git status --short
python run.py --config configs/colab_t4.yaml --set evaluation.test=false \
  --output results/runs/baseline-sage
python scripts/run_architecture_search.py --config configs/architecture_search/profile.yaml \
  --output results/runs/architecture-search
make relation-audit
```

The baseline command scores validation with a standalone GraphSAGE profile. The main runner creates resolved plans for each search group, verifies completed cohorts, and writes the model selection files before exploratory test scoring. Use `--until core`, `--until screening`, or `--until refinement` to stop at a planned boundary. Resuming with the same revision, configuration, and output directory verifies the completed work and reruns incomplete seed directories. [Baseline profile](../configs/colab_t4.yaml) · [Search profile](../configs/architecture_search/profile.yaml)

| Search stage | Exact training labels | Seeds | Evaluation used |
| --- | ---: | --- | --- |
| A · Screening | 16,384 | 42 | 8,192 early validation transactions |
| B · Refinement | 32,768 | 42–44 | 12,288 early validation transactions |
| C · Locked comparison | 65,536 | 42–46 | Two later validation windows and the reused IEEE-CIS test |

Within each stage, all candidates use the same recorded training IDs. The 65,536-label cohort includes 32,768 selected labels from each of two disjoint chronological blocks of 212,594 and 141,730 available training transactions. Root-only, Entity-only, Neighbor-only, and Full GNN vary the input channels. A matched comparison shares the architecture and learning configuration wherever the input channels allow. Tuned variants and tabular baselines accompany the matched controls. The first chronological validation half supports AP-based selection, checkpoint monitoring, calibration, and alert thresholds. The remaining two validation quarters are held out. Timestamp ties stay in the same window and every message comes from a strictly earlier transaction. The historical IEEE-CIS test remains exploratory. [Search design](architecture_search_report.md) · [Locked variants](../results/architecture_search/architecture_lock.json)

## 4. Verify outputs and regenerate tables and figures

Save private run outputs before ending the Colab runtime. Restore the complete run tree before generating the report. The verification command checks stage budgets, exact cohort alignment, configuration locks, provenance, and scores. The report calculates AP on logits and paired block intervals from aligned predictions. Pass a new output directory to keep the published aggregation intact.

```bash
python scripts/report_architecture_search.py --runs results/runs/architecture-search \
  --out artifacts/architecture-search --bootstrap-repeats 5000

cp results/runs/architecture-search/relation_sensitivity.json artifacts/architecture-search/
python scripts/render_architecture_paper_results.py --results artifacts/architecture-search \
  --out artifacts/architecture-search/paper_final_results.tex

mkdir -p artifacts/course-slides
python scripts/generate_course_figures.py --results artifacts/architecture-search \
  --out artifacts/course-figures --slides artifacts/course-slides --final
```

The relation-sensitivity file comes from the post-fit masking audit. For a reproduction without that optional audit, omit the copy command. Use `make report` to refresh the published aggregation in place after rebuilding the private runs. The manuscript renderer and final figures require the checked five-seed C series. For results through B, pass `--screening` to the manuscript renderer and omit `--final` from the figure command. Reporting reads saved scores and metadata. The plotting stage reads aggregate CSV and JSON files. [Report script](../scripts/report_architecture_search.py) · [Published aggregates](../results/architecture_search/) · [Earlier study reproduction](temporal_message_passing.md)

### Artifact hierarchy

| Location | Role |
| --- | --- |
| `results/runs/architecture-search/{A,B,C}/` | Private run trees with stage plans, resolved configurations, model profiles, and applicable prediction and checkpoint files |
| `transaction_ids.npz` and prediction archives within a run | Exact cohort IDs, ordered logits, labels, timestamps, and calibrated probabilities for saved scoring outputs |
| `environment.json` and `research_summary.json` within a run | Commit, source/data hashes, package versions, hardware, cohort boundaries, metrics, and resource use |
| [`results/architecture_search/`](../results/architecture_search/) | Published aggregate tables, exact configurations, lock, recorded run metadata, and artifact SHA-256 values |
| [`results/message_passing/`](../results/message_passing/) and [`results/confirmatory/`](../results/confirmatory/) | Versioned numerical records from earlier experiments |
| [`figures/`](../figures/), [`paper/`](../paper/), [`slides/`](../slides/) | Course figures, manuscript and presentation sources, and rendered PDFs |

Training histories record learning rate, training loss, validation loss, and AP for each epoch. Final active parameter counts measure coordinates with a nonzero finite data gradient on the first pass through the training cohort. Run-level and model-level resource fields distinguish graph preparation, historical features, fitting, and inference. For published audit hashes, compare the saved file bytes with `files_sha256` and check chronological IDs against the recorded ordered `int64` hashes. CUDA kernels can introduce small run-to-run changes, especially for Transformer backpropagation. Use per-seed scores and paired variability to interpret repeated runs. [Manifest](../results/architecture_search/manifest.json) · [Learning curves](../results/architecture_search/learning_curves.csv)

## 5. Build the manuscript and slides

The repository includes the article template, bibliographic records, and the figures and tables needed to rebuild the PDFs. Install `make`, Tectonic, and Liberation fonts. The first Tectonic build may download the TeX bundle. Building from the published aggregates requires neither Kaggle access nor model fitting.

```bash
make paper
make slides
```

Pass `PYTHON=/path/to/python` and `TECTONIC=/path/to/tectonic` to use tools outside your shell path. The default destinations are `paper/main.pdf` and `slides/main.pdf`. [Article PDF](../paper/main.pdf) · [Article source](../paper/main.tex) · [Presentation PDF](../slides/main.pdf) · [Bibliography](../paper/references.bib) · [Literature review](../linkreview.md)
