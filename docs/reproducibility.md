# Воспроизведение итоговой работы

[Рукопись](../paper/main.pdf) · [Численная сводка](experimental_report.md) · [Профиль](../configs/adaptive_graph/profile.yaml) · [Точка входа](../Makefile)

## Что запускается одной командой

| Команда из корня | Данные и результат |
|---|---|
| `make smoke` | Малый синтетический опыт на центральном процессоре. Генерирует данные, обучает обе версии стекинга, G0/G2/G4, перцептрон с историей, CatBoost с дополнительной разметкой и калибровкой. Проверяет ранги и парный бутстрэп. Печатает путь к приватной временной папке. |
| `make experiment` | Финальный сценарий на Colab T4 с размеченными данными IEEE-CIS. Последовательно обучает заранее зафиксированные модели, пересчитывает ранги и интервалы. Записывает в игнорируемый `results/runs/final/`. |
| `make tables` | По опубликованным CSV и JSON заново строит [числа и таблицы](../results/final/numbers.tex) для статьи и слайдов. |
| `make figures` | Строит [векторные рисунки](../figures/final/) и PNG для README. |
| `make report` | Обновляет таблицы и рисунки, сверяет когорты, версии, конфигурации, контрасты, ранги, ссылки LaTeX на рисунки и библиографию. |
| `make paper`, `make slides` | Собирают статью и три презентации с помощью Tectonic. |
| `make package` | Собирает и проверяет PDF, формирует `artifacts/final-paper.zip` с исходниками, рисунками, стилем, таблицами, PDF и BibTeX. В архиве сохранены относительные пути. |
| `make architecture-experiment`, `make architecture-report` | Исторические обучение и отчёт поиска архитектуры. Подробности ниже. |

### Документы без доступа к персональным данным

Для рисунков и таблиц достаточно Python 3.12, NumPy 2.4.4 и Matplotlib 3.10.9. Проверенная сборка использует Tectonic 0.17.0, шрифты Liberation Serif, Sans и Mono, Poppler с утилитой `pdftotext` и GNU Make. При первом запуске Tectonic загружает пакеты. Для повторной сборки с уже заполненным кэшем задайте `TEX_FLAGS=--only-cached`. Пакет скомпилированных материалов также доступен как артефакт `course-materials` успешной задачи `documents` в [GitHub Actions](https://github.com/kruglm/fraud-transactions-with-GNN/actions/workflows/research-ci.yml).

```bash
python3.12 -m venv .venv-docs
source .venv-docs/bin/activate
python -m pip install numpy==2.4.4 matplotlib==3.10.9
make package TEX_FLAGS="--keep-logs"
```

Сборка использует только публичные агрегаты. Контрольные суммы самого PDF могут различаться из-за дат создания и шрифтов. Сверяйте числа, тексты и графики. Для переносимого комплекта распакуйте архив в пустую папку и выполните `cd paper && tectonic main.tex`. Каталог `results/final` должен остаться рядом с каталогами `paper` и `figures`.

### Точечные проверки на IEEE-CIS

Используйте чистый клон на T4, два виртуальных ядра процессора и доступ к официальным данным. Разделы 1 и 2 ниже описывают среды по отдельности. Для Colab сохраните установленную CUDA-версию PyTorch, установите зависимости проекта, затем поместите два файла в `data/raw/ieee-cis/`. Не добавляйте авторизационные файлы в клон. Перед запуском `git status --short` должен быть пустым. Для реальных запусков код проверяет наличие коммита и отсутствие незакоммиченных изменений.

```bash
python scripts/check_configs.py
make experiment
```

В [сценарии](../scripts/final_controls.py) используются фиксированные финалисты из [реестра](../results/architecture_search/architecture_lock.json). Малый протокол использует состояния 42, 43 и 44. Полный протокол выполнен один раз с состоянием 42. В полном протоколе границы равны 60, 72 и 100 %, при оценке выбираются те же последние 20 %. Выбор эпохи идёт по первым 25 % нового блока валидации, регрессия обучается по следующим 25 %. Тестовые метки не выбирают параметры. Модели и гиперпараметры фиксированы заранее, но прежние анализы этого теста исключают независимую проверку. Порядок экспериментов, точные размеры и интервалы приведены в [сводном отчёте](experimental_report.md).

- Исходная реализация расчёта контролей зафиксирована в [58f95d5](https://github.com/kruglm/fraud-transactions-with-GNN/commit/58f95d584a7e978f67a8d279de73cd28ad378dee). Для воспроизведения всех этапов одной командой используйте актуальную ветку с [добавленным расчётом интервалов](../scripts/final_intervals.py). Хеш всего проекта зависит от коммита.
- На каждый повтор создаются каталог с контрольными точками, идентификаторами и логитами и соседний JSON с агрегатами. [Опубликованные сводки](../results/final/controls/) содержат полный профиль, параметры ветвей, эпохи, хеши, платформу, библиотеки, попадания и метрики. У исходных серий отдельный [манифест](../results/adaptive_graph/manifest.json). Название `augmented` у когорты означает объединение базовых и дополнительных меток. На полном бюджете эта когорта вычисляется для учёта, модель для неё не подгонялась.
- Пример повторного вычисления статистики без обучения приведён ниже. Путь к CSV берётся из настроек запуска. Параметр `--seeds` должен перечислять реально сохранённые состояния. Скрипт проверяет хеш CSV, совпадение ID, конфигурацию и точное воспроизведение AP и числа находок при всех лимитах.

```bash
python scripts/final_intervals.py --output results/runs/final --seeds 42 43 44
python scripts/final_intervals.py --output results/runs/final --full --seeds 42
```

Результаты повторения остаются в приватной папке. Сравните ключи `cohorts`, `data_sha256`, `results.*.ap`, `results.*.hits` и `ap_delta` с опубликованными. Времена зависят от загрузки виртуальной машины. При отличиях библиотек и оборудования возможны численные различия. На прежней и новой сериях совпадение хешей теста само по себе не даёт права считать обучающие когорты равными.

### Как восстановить приватные материалы

Владелец данных с доступом к приватному хранилищу может использовать локальные архивы. Они не входят в Git и не скачиваются при клонировании. Проверены контрольные суммы пяти архивов предыдущих серий, 15 файлов резервной копии стекинга и [нового архива](../results/final/private_archive.sha256) с четырьмя обучающими запусками. Архив `mmp-final-private.tar.gz` распаковывается в папку `final/`. Все шесть сводных файлов JSON сверены побайтно с публичными копиями. Архивы не содержат универсального снимка всех 190 поздних запусков. Восстановление отсутствующих прогнозов требует нового расчёта по [командам серии](adaptive_graph_research_report.md) с правом использовать конкурсные данные.

```bash
cd results/runs
for manifest in ../*/private_archive.sha256 ../message_passing/*/private_archive.sha256; do
    sha256sum --check "$manifest" || exit 1
done
(cd adaptive-graph-recovery && sha256sum --check SHA256SUMS)
tar -tzf architecture-search-artifacts.tar.gz | head
```

Перед распаковкой проверьте доступное место и структуру доверенного архива. Извлекайте в новый каталог на томе с достаточной ёмкостью. Пример для одной серии после проверки SHA-256 в `results/runs` приведён ниже.

```bash
restore=$(mktemp -d)
tar --no-same-owner -xzf architecture-search-artifacts.tar.gz -C "$restore"
```

В резервной копии `adaptive-graph-recovery/seed_42` и аналогичных каталогах состояний 43 и 44 сохранены базовые CatBoost, сеть, оценки бустинга на валидации и индексы. Для точного восстановления парного опыта также нужны сохранённые `report.json`, `hybrid_lock.json`, конфигурация и исходные данные. Восстановите файлы в соответствующий каталог `hybrids/65536/catboost_union/seed_*` приватного дерева серии. Проверку проводит `fit_ensemble_control` в [скрипте гибридов](../scripts/run_adaptive_hybrid_study.py). Не загружайте недоверенные сериализованные модели.

### Предыдущие серии

[Адаптивные графы и гибриды](adaptive_graph_research_report.md) · [Поиск архитектуры](architecture_search_report.md) · [Временные сообщения](temporal_message_passing.md) · [История запусков](project_history_ru.md). В этих документах сохраняются исторические команды. Имена актуальных целей Make приведены выше.

## Appendix. Environment, source data and historical architecture search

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

The relation-sensitivity file comes from the post-fit masking audit. For a reproduction without that optional audit, omit the copy command. Use `make architecture-report` to refresh the historical architecture aggregation in place after rebuilding the private runs. The earlier architecture tables and figures require the checked five-seed C series. For results through B, pass `--screening` to the manuscript renderer and omit `--final` from the figure command. Reporting reads saved scores and metadata. The plotting stage reads aggregate CSV and JSON files. [Report script](../scripts/report_architecture_search.py) · [Published aggregates](../results/architecture_search/) · [Earlier study reproduction](temporal_message_passing.md)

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
