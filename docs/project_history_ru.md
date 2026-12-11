# Поиск мошеннических транзакций с помощью GNN

Архив русскоязычного README и команд предыдущих серий. [Актуальное описание проекта](../README.md)

Экспериментальная инфраструктура для IEEE-CIS Fraud Detection. Проект сравнивает табличные модели и GNN при одинаковом временном разбиении. Основной протокол ограничивает графовую окрестность информацией, доступной к моменту целевой транзакции. Отдельный диагностический профиль использует полный граф для приближения к экспериментам курсовой.

## Установка и проверка

Запускайте команды из корня репозитория в Python 3.11 или 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
python -m unittest discover -s tests -v
python run.py --plan configs/experiments/smoke.yaml
```

Последняя команда обучает и оценивает все 22 конфигурации на маленькой синтетической выборке. PyTorch выбирает CUDA при наличии совместимого GPU для нейросетей, CPU — в остальных случаях. Вычислительное устройство, число потоков, seed и параметры модели можно задать в YAML или через `--set`. Для установки CPU-сборки самого PyTorch используйте официальный индекс PyTorch и затем установите проект.

Проверяемое CPU-окружение GitHub Actions закреплено в `code/requirements-cpu.lock` для Linux x86-64 и Python 3.11. CI загружает его, разрешает все YAML-планы, запускает unit-тесты и проверяет точные когорты семи методов в синтетическом smoke test.

```bash
python -m pip install -r code/requirements-cpu.lock
python scripts/check_configs.py
python -m unittest discover -s tests -v
python scripts/run_hybrids.py --config configs/confirmatory/smoke.yaml --output artifacts/confirmatory-smoke
python scripts/check_confirmatory_run.py artifacts/confirmatory-smoke/seed_42 --test-targets 60
```

## Данные

Войдите в Kaggle, примите условия соревнования IEEE-CIS Fraud Detection и настройте официальные учётные данные вне проекта. [Соревнование IEEE-CIS](https://www.kaggle.com/c/ieee-fraud-detection/rules) · [Настройка Kaggle CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md)

```bash
pip install -e '.[download]'
python scripts/download_data.py
python scripts/analyze.py --config configs/base.yaml --out artifacts/analysis
```

Если файлы уже скачаны, положите два CSV в `data/raw/ieee-cis/` или используйте `python scripts/download_data.py --archive /path/to/ieee-fraud-detection.zip`. Отдельные официальные `train_transaction.csv.zip` и `train_identity.csv.zip` также можно положить в эту папку и читать напрямую. Кэш числового массива и остальных признаков занимает около 1 ГБ на вариант предобработки.

## Google Colab T4

Для дальнейших GPU-экспериментов используйте [проверенный сценарий запуска из терминала](colab_t4.md). Профиль `configs/colab_t4.yaml` использует FP32, переносит подготовленную матрицу признаков на GPU один раз за запуск и оценивает validation. Короткая проверка `scripts/check_t4.py` генерирует синтетические данные с 395 числовыми полями и сравнивает перенос по батчам, кэш на GPU и FP16.

## Запуск экспериментов

```bash
# Один эксперимент, основной протокол
python run.py --config configs/homo_sage.yaml
python run.py --config configs/hetero_gin.yaml --seeds 42 43 44

# Короткий пилот GNN на CPU при необходимости
python run.py --plan configs/experiments/gnn_cpu_pilot.yaml

# Архивный диагностический профиль со всеми 18 конфигурациями
python run.py --plan configs/experiments/reproduction.yaml

# Смена графового протокола при одинаковом train-only fit
python run.py --plan configs/experiments/protocols.yaml

# Контроль источника графового сигнала
python run.py --plan configs/experiments/controls.yaml

# Сетка качества и эффективности на валидации
python run.py --plan configs/experiments/efficiency.yaml

# Построение таблиц и графиков из готовых запусков
python scripts/report.py --runs results/runs --out artifacts/report
```

Для CPU-пилота используются уменьшенные размерности, батчи и число эпох. Этот профиль использует тот же train-only fit, что и основной, при открытой графовой окрестности. Настройки, близкие к курсовой, находятся в `configs/coursework.yaml`. Для отдельной абляции пропусков используйте план `configs/experiments/missing_edges.yaml`.

Для каждой конфигурации создаётся отдельный каталог с настройками, версиями библиотек, историей, итоговыми метриками, checkpoint и CSV предсказаний. В `summary.json` указываются источник данных, времена, пиковая память и лучшая эпоха. Дополнительную информацию сохраняют `config.json` и `environment.json`. Скрипт отчётности объединяет источники, группирует повторы, вычисляет отклонения от исторической таблицы и строит диаграмму Парето из завершённых запусков сетки эффективности.

## Исследование гибридов GBDT–GNN

```bash
python scripts/run_hybrids.py --config configs/experiments/hybrid_smoke.yaml --output artifacts/hybrid-smoke
python scripts/run_hybrids.py --config configs/experiments/hybrid_t4.yaml --output results/runs/hybrid
python scripts/research_report.py --runs results/runs --out artifacts/research
```

Первая команда выполняет синтетическую проверку. Вторую запускают в Colab с IEEE-CIS. Она сохраняет разбиение A/B, конфигурацию, артефакты каждого метода и фиксирует тестовые финалисты по validation. Построение таблиц и рисунков использует сохранённые результаты. [Экспериментальный отчёт](experimental_report.md)

## Подтверждающая серия

На IEEE-CIS используйте чистый Git checkout и T4-профили из `configs/confirmatory/`. Все временные границы закреплены в протоколе. Ранний энкодер преобразует входы в схеме A, вторая стадия использует словарь A+B. Контрольные модели получают точное объединение сохранённых обучающих TransactionID.

Основная серия использует 65 536 меток и все 118 108 тестовых объектов. В пяти запусках средняя AP составила 0,4125 у LightGBM с историей, 0,4083 у гибрида с GraphSAGE и 0,4077 у контроля с энкодером без сообщений. Исторический бустинг также обошёл графовый гибрид во всех трёх walk-forward фолдах. [Отчёт](experimental_report.md#подтверждающее-исследование) · [Сводные результаты](../results/confirmatory/)

```bash
python run.py --plan configs/confirmatory/screen.yaml --output results/runs/confirmatory/screen
python scripts/select_temporal_graphs.py results/runs/confirmatory/screen results/runs/temporal_tuning.yaml --phase tune
python run.py --plan results/runs/temporal_tuning.yaml --output results/runs/confirmatory/graph-tuning
python scripts/select_temporal_graphs.py results/runs/confirmatory/graph-tuning results/runs/temporal_final.yaml --phase final
python run.py --plan results/runs/temporal_final.yaml --output results/runs/confirmatory/graph-final
python scripts/run_hybrids.py --config configs/confirmatory/matched.yaml --seeds 42 43 44 45 46 --output results/runs/confirmatory/matched
python scripts/check_confirmatory_run.py results/runs/confirmatory/matched/seed_42 --test-targets 118108
python scripts/confirmatory_report.py --runs results/runs/confirmatory --out artifacts/confirmatory-report
```

Каждый запуск сохраняет полный `config.yaml`, кодовую версию, окружение, хеши исходников и фактические ID. Прогнозы и ID входят в закрытый архив вместе с метаданными, а публичный манифест содержит их SHA-256. Сводка качества отдельно показывает разброс по seed и парные временные интервалы по 5000 повторениям. [Протокол исследования](protocol.md#подтверждающий-протокол-ab)

## Материалы

- [Состояние проекта и результаты](../AGENT_HANDOFF.md)
- [Обзор литературы](../linkreview.md)
- [Анализ исходной курсовой](coursework_analysis.md)
- [Протоколы и определения метрик](protocol.md)
- [Журнал исследования](research_log.md)
- [Историческая таблица 1](../results/coursework/table1.csv)
- [Статья](../paper/confirmatory_study.pdf), [слайды](../slides/confirmatory.pdf) и [трёхминутный сценарий](../slides/talk.md)

## Временные сообщения и явная история

В новой серии отдельно включаются эмбеддинги вершин сущностей и сообщения от прошлых транзакций. Основная пара выбирается на validation при одинаковых обучающих ID. Все оценки на прежнем IEEE-CIS test имеют разведочный статус. [Протокол и журнал](temporal_message_passing.md)

При 65 536 метках средняя AP CatBoost на пяти seed составила 0,4533, LightGBM с историей — 0,4105, временной GNN ширины 32 — 0,3592. После расширенного перебора ширина 64 и два временных перехода дали AP 0,3750 на трёх общих seed. На независимом синтетическом Handbook наибольшая AP 0,2411 была у модели только с признаками корня. [Отчёт PDF](../paper/temporal_message_passing.pdf) · [LaTeX](../paper/temporal_message_passing.tex) · [Таблицы, графики и архивы](../results/message_passing/README.md)

На Colab T4 запускайте скрининг и последовательную очередь из чистого Git checkout с доступом к данным.

```bash
python scripts/run_message_study.py --phase screening --budget 16384 --output results/runs/temporal-message-passing/screening
python scripts/check_message_study.py results/runs/temporal-message-passing/screening/seed_42 --budget 16384
bash scripts/run_message_series.sh results/runs/temporal-message-passing
python scripts/check_message_study.py results/runs/temporal-message-passing --nested
python scripts/message_report.py --runs results/runs/temporal-message-passing --out results/message_passing
```

## Поиск архитектуры временной GNN

В серии сравниваются классические GNN, временные агрегаторы, отдельно настроенный Neighbor-only и модели с таблицами сущностей. Этапы A и B используют 16 384 и 32 768 меток. На этапе B лучший Neighbor-only дал среднюю AP 0,5039 при одном временном переходе и ширине 64. Финалисты зафиксированы для пяти повторов на общем бюджете 65 536 меток. [Статья PDF](../paper/architecture_search.pdf) · [LaTeX](../paper/architecture_search.tex) · [Протокол](architecture_search_report.md) · [Таблицы и графики](../results/architecture_search/)

```bash
python scripts/run_architecture_search.py --output results/runs/architecture-search
python scripts/report_architecture_search.py --runs results/runs/architecture-search --out results/architecture_search
```
