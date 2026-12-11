# Временные графовые сообщения для выявления мошеннических транзакций

*Temporal Graph Message Passing for Fraud Detection*

GBDT–GNN Research Project · Scientific supervisor V. V. Kitov

Payment fraud detection ranks new transactions for review under severe class imbalance. On IEEE-CIS, we test whether messages from related past transactions improve ranking beyond the current transaction, entity embeddings, and explicit summaries of transaction history. The study compares temporal and classical graph neural networks with matched neural controls and strong tree-based models.

[Paper PDF](paper/main.pdf) · [Final talk](slides/main.pdf) · [Intermediate talk](slides/m_talk.pdf) · [One-slide talk](slides/o_slide.pdf) · [Experimental report](docs/experimental_report.md) · [Reproduction guide](docs/reproducibility.md)

## Research objectives

- Isolate the contribution of temporal messages with a factorial comparison that varies messages independently of the entity-embedding and historical-count bundle.
- Compare graph models, multilayer perceptrons, CatBoost, and LightGBM with historical aggregates using identical labeled transactions within each stage.
- Measure how sampling, time encoding, aggregation, depth, width, and regularization affect graph model performance.
- Report performance and inference cost across chronological windows, label budgets, and groups with different amounts of history.

## Dataset

The study uses **590,540 labeled transactions** from the IEEE-CIS Fraud Detection competition. The target `isFraud` is positive for **20,663 transactions (3.50%)**. Transaction fields include relative time, amount, product, card and address attributes, email domains, and anonymized numerical features. The identity table is joined by `TransactionID` when a match is available. The project partitions the labeled release in chronological order. [Data and competition rules](https://www.kaggle.com/competitions/ieee-fraud-detection/rules) · [Dataset files](https://www.kaggle.com/competitions/ieee-fraud-detection/data)

| Chronological split | Transactions | Fraud cases |
| --- | ---: | ---: |
| Training pool | 354,324 | 11,988 |
| Validation | 118,108 | 4,611 |
| Exploratory test | 118,108 | 4,064 |

Use your own Kaggle account to accept the competition terms and obtain `train_transaction.csv` and `train_identity.csv`. Keep credentials outside the checkout. The repository distributes code, configurations, aggregate metrics, and artifact hashes. Data access and redistribution remain subject to the competition terms. [Kaggle CLI authentication](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md#authentication)

## Methodology

The graph connects transactions to typed entity values through card, address, product, and email relations. For each scoring target at time $t_v$, a message can use a matching transaction $u$ only when $t_u < t_v$. This cutoff also applies at every deeper hop. Historical counts, amount statistics, and recency use the same rule. Preprocessing fits on training rows. The evaluation assumes that the released transaction fields are available at scoring time.

![The current transaction and matching earlier events feed comparable models evaluated on the same chronological cohorts.](figures/causal_method.png)

The architecture search uses **16,384** labels and one seed for screening, **32,768** labels and three seeds for refinement, and **65,536** labels and five seeds for the locked comparison. The first chronological validation window supports checkpoint and configuration selection. The final protocol evaluates two later validation windows and the previously explored IEEE-CIS test. Average precision (AP) is the primary ranking metric. Paired comparisons report variation across seeds and time blocks. [Vector figure](figures/causal_method.pdf) · [Experimental protocol](docs/protocol.md) · [Architecture search design](docs/architecture_search_report.md#протокол)

## Main results

The locked stage evaluated 13 models on 65,536 common training labels and five seeds. The table shows mean AP and sample standard deviation. Test scoring time covers all 118,108 transactions. The primary contrast is Neighbor-only minus matched Root-only, with mean AP changes -0.0037 and -0.0032 on the holdouts and -0.0083 on the exploratory test. [All models and paired results](results/architecture_search/report.md)

| Locked Stage C model | Holdout 1 AP | Holdout 2 AP | Exploratory test AP | Test scoring (s) |
| --- | ---: | ---: | ---: | ---: |
| CatBoost | 0.6103 ± 0.0084 | 0.4530 ± 0.0123 | 0.4533 ± 0.0030 | 2.36 |
| LightGBM + history | 0.5721 ± 0.0019 | 0.4123 ± 0.0074 | 0.4105 ± 0.0079 | 2.28 |
| Full temporal GNN | 0.5215 ± 0.0087 | 0.3694 ± 0.0033 | 0.3884 ± 0.0136 | 4.04 |
| MLP | 0.5310 ± 0.0031 | 0.3602 ± 0.0120 | 0.3853 ± 0.0073 | 1.16 |
| Matched Root-only | 0.5141 ± 0.0081 | 0.3445 ± 0.0059 | 0.3765 ± 0.0125 | 1.32 |
| Neighbor-only | 0.5104 ± 0.0090 | 0.3413 ± 0.0172 | 0.3683 ± 0.0154 | 3.61 |

The earlier validation and historical results below document architecture selection and measurements under a separate protocol.

Screening covered 113 configurations. Refinement covered 34 configurations across seeds 42–44. In screening at 16,384 training labels, the one-hop Neighbor-only model with fixed decay scored 0.4852 AP and took 5.15 s to fit on one seed. The table shows selected results from the common refinement window of 12,288 transactions. [Per-trial results](results/architecture_search/trials.csv) · [Selection and locked finalists](results/architecture_search/architecture_lock.json)

| Stage B model with 32,768 training labels | Mean validation AP ± SD | Seeds | Mean fit (s) | Mean inference (s) |
| --- | ---: | ---: | ---: | ---: |
| MLP on current features | 0.5078 ± 0.0026 | 3 | 5.47 | 0.83 |
| Entity-only | 0.5054 ± 0.0111 | 3 | 8.93 | 1.02 |
| Neighbor-only, one hop with weighted mean | 0.5039 ± 0.0013 | 3 | 14.14 | 1.22 |
| Root-only | 0.4997 ± 0.0046 | 3 | 5.85 | 0.92 |
| Full temporal GNN | 0.4983 ± 0.0055 | 3 | 17.14 | 1.08 |

The earlier capacity comparison used 65,536 training labels, three seeds, and all 118,108 transactions on the exploratory IEEE-CIS test. Timings are run measurements from the Colab T4 environment, with tree fitting on CPU. [Earlier matched comparison](results/message_passing/capacity/matched_test_summary.csv)

| Earlier capacity comparison | Mean exploratory test AP ± SD | Seeds | Mean fit (s) | Mean inference (s) |
| --- | ---: | ---: | ---: | ---: |
| CatBoost on current features | 0.4532 ± 0.0037 | 3 | 140.67 | 1.88 |
| LightGBM with history | 0.4114 ± 0.0047 | 3 | 15.09 | 2.73 |
| Neighbor-only, width 64 | 0.3816 ± 0.0078 | 3 | 118.48 | 9.07 |

The adaptive graph study extends this comparison to all 354,324 training labels and tests compound keys, rarity-based links, learned neighbor weighting, and residual correction of CatBoost. It pairs each graph with explicit history features computed over its selected edges. [Research report in Russian](docs/adaptive_graph_research_report.md) · [Metrics, configurations, and figures](results/adaptive_graph/report.md)

## Repository structure

| Path | Contents |
| --- | --- |
| [`code/fraudgnn/`](code/fraudgnn/) and [`tests/`](tests/) | Data, causal graph sampling, models, training, metrics, and regression tests |
| [`configs/`](configs/) and [`scripts/`](scripts/) | YAML experiment profiles, workflow entry points, verification, and plotting |
| [`results/`](results/) and [`figures/`](figures/) | Machine-readable aggregates, manifests, and research figures |
| [`paper/`](paper/), [`slides/`](slides/), and [`docs/`](docs/) | Manuscript, presentation, methodology, reproducibility, and project history |

## Reproduction

Use Bash from the repository root. The following CPU smoke test creates synthetic data in a temporary directory, trains one GraphSAGE model, and generates a table from the saved run. It requires Python 3.11 on Linux x86-64.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r code/requirements-cpu.lock
work=$(mktemp -d)
python run.py --config configs/smoke.yaml \
  --set "data.path=$work/raw" --set "data.cache=$work/cache" --output "$work/runs"
python scripts/report.py --runs "$work/runs" --out "$work/report"
```

In the authorized Colab environment, use the CUDA installation and IEEE-CIS inputs described in the reproduction guide. The analysis command prepares the data cache and summarizes the dataset. The baseline uses the chronological GraphSAGE profile in validation mode. The search command completes the staged comparison and saves the validation-based finalist lock. [Colab T4 guide](docs/colab_t4.md) · [Reproduction guide](docs/reproducibility.md)

```bash
python -m pip install -e '.[download]'
python scripts/download_data.py
python scripts/analyze.py --config configs/base.yaml --out artifacts/ieee-analysis
python run.py --config configs/colab_t4.yaml --set evaluation.test=false \
  --output results/runs/baseline-sage
python scripts/run_architecture_search.py --output results/runs/architecture-search
make relation-audit
```

Generate the architecture report, tables and plots from saved runs with `make report`. The document targets use the published aggregates in the checkout.

```bash
python scripts/report_architecture_search.py --runs results/runs/architecture-search \
  --out artifacts/architecture-search
cp results/runs/architecture-search/relation_sensitivity.json artifacts/architecture-search/
mkdir -p artifacts/course-slides
python scripts/generate_course_figures.py --results artifacts/architecture-search \
  --out artifacts/course-figures --slides artifacts/course-slides --final
make paper
make slides
```

## References and citation

The models build on GraphSAGE, temporal graph attention, and gradient-boosted decision trees. The literature review maps these mechanisms to matched experiments on transaction data. [GraphSAGE](https://arxiv.org/abs/1706.02216) · [Temporal Graph Attention](https://arxiv.org/abs/2002.07962) · [LightGBM](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html) · [CatBoost](https://proceedings.neurips.cc/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html)

For an English citation, use *Temporal Graph Message Passing for Fraud Detection*, GBDT–GNN Research Project, 2026, and include the commit used for the result. [Paper source](paper/main.tex) · [Bibliography](paper/references.bib) · [Literature review](linkreview.md) · [Software license](LICENSE)

```bibtex
@misc{gbdtgnn2026temporal,
  title = {Temporal Graph Message Passing for Fraud Detection},
  author = {{GBDT--GNN Research Project}},
  year = {2026},
  howpublished = {Course research manuscript and reproducibility repository},
  url = {https://github.com/kruglm/fraud-transactions-with-GNN}
}
```

[Course template and decisions](docs/course_materials.md) · [Internal review](reviews/review.md) · [Project history in Russian](docs/project_history_ru.md)
