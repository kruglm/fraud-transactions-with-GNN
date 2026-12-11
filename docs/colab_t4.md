# Google Colab T4 из терминала

Профиль для следующих экспериментов — [configs/colab_t4.yaml](../configs/colab_t4.yaml). Он использует PyTorch CUDA, FP32, скрытую размерность 64, fanout [8, 8] и батчи 128/256. Числовые признаки и коды категорий переносятся на GPU один раз за запуск. Сэмплирование остаётся на CPU и сохраняет отдельный допустимый префикс для каждого корня.

## Короткая проверка

Используйте настроенный Google Colab CLI. Архив для проверки содержит код, конфигурации и тесты. Данные генерирует сам удалённый запуск. [Документация Google Colab CLI](https://github.com/googlecolab/google-colab-cli)

```bash
colab new -s fraudgnn-t4 --gpu T4
tar --exclude='__pycache__' -czf /tmp/fraudgnn-source.tgz run.py pyproject.toml code configs scripts tests
colab upload -s fraudgnn-t4 /tmp/fraudgnn-source.tgz /content/fraudgnn-source.tgz
colab exec -s fraudgnn-t4 <<'PY'
from pathlib import Path
import importlib.util
import subprocess
import sys
import tarfile

root = Path("/content/fraudgnn")
root.mkdir(exist_ok=True)
with tarfile.open("/content/fraudgnn-source.tgz") as archive:
    archive.extractall(root, filter="data")
if not importlib.util.find_spec("torch_geometric"):
    subprocess.run([sys.executable, "-m", "pip", "install", "torch-geometric>=2.6,<3"], check=True)
with subprocess.Popen(
    [sys.executable, "-u", "scripts/check_t4.py"],
    cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
) as process:
    for line in process.stdout:
        print(line, end="", flush=True)
    if process.wait():
        raise RuntimeError("The T4 check failed")
subprocess.run(
    ["tar", "-czf", "/content/fraudgnn-check.tgz", "-C", str(root / "results/runs"), "t4-check"],
    check=True,
)
PY
colab download -s fraudgnn-t4 /content/fraudgnn-check.tgz /tmp/fraudgnn-check.tgz
colab stop -s fraudgnn-t4
```

## Измерения

Проверка использовала Tesla T4 (15 360 МиБ), PyTorch 2.14.1+cu130 и 8 192 синтетические транзакции с 395 числовыми признаками. Одна эпоха, фиксированный seed и одна валидационная выборка. Значения из прогона после отдельного прогрева приведены ниже. [Машиночитаемые замеры](../results/colab_t4/check.csv)

| Модель | Признаки | Эпоха, с | Инференс validation, с | Сэмплирование за эпоху, с | CUDA peak, МиБ | Validation AP |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Homo SAGE FP32 | Перенос по батчам | 1,866 | 0,307 | 0,799 | 104,82 | 0,2157 |
| Homo SAGE FP32 | Кэш на GPU | 1,299 | 0,276 | 0,606 | 117,31 | 0,2157 |
| Homo SAGE FP16 | Кэш на GPU | 1,424 | 0,233 | 0,619 | 117,78 | 0,1964 |
| Hetero GIN FP16 | Кэш на GPU | 5,737 | 0,863 | 0,790 | 127,88 | 0,7719 |

Кэш признаков сократил время эпохи Homo SAGE примерно на 30% при совпадении всех валидационных предсказаний на этой нагрузке. FP16 немного ускорил измеренный инференс, время обучения выросло, а AP изменилась. Стартовый профиль оставляет FP32. Различия времени сэмплирования между вариантами показывают разброс коротких измерений. По ним нельзя оценить итоговое ускорение на IEEE-CIS. В полной подготовленной матрице признаки занимают около 0,95 ГиБ до учёта модели, оптимизатора и сэмплированных батчей.

## Следующий запуск на IEEE-CIS

В сессии Colab нужны два официальных файла в `/content/fraudgnn/data/raw/ieee-cis/` и учётные данные Kaggle, если загрузка выполняется внутри Colab. Кэш удобнее держать на диске runtime. Предсказания, `summary.json` и checkpoint сохраните перед остановкой VM.

```bash
colab exec -s fraudgnn-t4 <<'PYTHON'
import subprocess
import sys

subprocess.run(
    [sys.executable, "-u", "run.py", "--config", "configs/colab_t4.yaml",
     "--set", "train.epochs=1", "--set", "train.max_targets=16384",
     "--set", "evaluation.max_targets=12288"],
    cwd="/content/fraudgnn", check=True,
)
PYTHON
```

Команда запускает ограниченный validation-пилот на полных исходных таблицах. Повышайте число корней после проверки `training_sampling_s`, пиков CUDA-памяти и `features_to_device_s` в отчёте. `train.precision=fp16` и выключение GPU-кэша доступны как явные параметры.

## Гибридное исследование

Для реальных запусков требуется отдельная Colab-сессия с двумя официальными архивами IEEE-CIS и checkout GitHub. Эксперименты можно запускать последовательно на одной T4:

```bash
python run.py --plan configs/experiments/research_baselines_cpu.yaml --set evaluation.test=true --output results/runs/p0-cpu
python run.py --plan configs/experiments/research_baselines_gpu.yaml --set evaluation.test=true --set train.epochs=2 --output results/runs/p0-gpu
python scripts/run_hybrids.py --config configs/experiments/hybrid_t4.yaml --output results/runs/hybrid
python run.py --plan configs/experiments/research_reproduction.yaml --set evaluation.test=true --output results/runs/reproduction
python scripts/run_hybrids.py --config configs/experiments/hybrid_repeat.yaml --output results/runs/repeats --seeds 42 43 44
python run.py --plan configs/experiments/research_budget.yaml --output results/runs/budget
python run.py --plan configs/experiments/research_ablation.yaml --output results/runs/ablation
python run.py --plan configs/experiments/research_scaling.yaml --output results/runs/scaling
python run.py --plan configs/experiments/research_relations.yaml --output results/runs/relations
python scripts/replay_alternating.py results/runs/hybrid/seed_42 --output results/runs/alternating_replay.json
python scripts/replay_blends.py results/runs/hybrid/seed_42 --output results/runs/blend-test
python scripts/research_report.py --runs results/runs --out artifacts/research
```

Сначала запускайте подготовку кэша одним процессом. Два холодных процесса конкурируют за RAM Colab даже при свободной памяти GPU. Гибридный запуск сохраняет артефакты каждого метода, фиксацию финалистов и парные интервалы по дням. Перед закрытием runtime выгрузите `results/runs` в собственное хранилище. В публичную ветку проекта включаются сводные таблицы и рисунки. [Протокол исследования](experimental_report.md)

## Подтверждающие серии

Работайте из чистого checkout. Профили используют кэш FP32 на T4 и выполняются последовательно. Сначала наполняется кэш и собирается скрининг. Следующие конфигурации графов формируются только из validation AP. [Команды скрининга, настройки и основного сравнения](project_history_ru.md#подтверждающая-серия)

Основная серия использовала Tesla T4 с 15 360 МиБ, два потока CPU, Python 3.13.18, PyTorch 2.14.1+cu130, PyG 2.6.1 и LightGBM 4.6.0. Полный список версий зафиксирован у каждого запуска. CPU lock предназначен для CI и синтетических проверок. [Манифест окружения](../results/confirmatory/manifest.json)

```bash
python run.py --plan configs/confirmatory/features.yaml --output results/runs/confirmatory/features
python run.py --plan configs/confirmatory/convergence.yaml --set evaluation.test=true --output results/runs/confirmatory/convergence
python run.py --config configs/confirmatory/profile.yaml --set study=confirmatory_convergence \
  --set name=mlp_extended --set model.name=mlp --set train.epochs=20 --set evaluation.test=true \
  --output results/runs/confirmatory/convergence-extended

folds=('[0.35,0.45,0.55]' '[0.45,0.55,0.65]' '[0.55,0.65,0.75]')
for i in "${!folds[@]}"; do
  python scripts/run_hybrids.py --config configs/confirmatory/walk_forward.yaml \
    --output "results/runs/confirmatory/walk-$((i+1))" --set "data.split.boundaries=${folds[i]}"
done

python scripts/run_hybrids.py --config configs/confirmatory/relation_gating.yaml \
  --set evaluation.test=false --set train.epochs=2 --set train.max_targets=8192 \
  --set evaluation.max_targets=8192 --set train.early_stopping_min_epochs=1 \
  --set 'hybrid.gate_variants=[plain_gnn,risk_edges_gnn,learned_gate,mlp_risk_history]' \
  --output results/runs/confirmatory/gate-pilot
python scripts/run_hybrids.py --config configs/confirmatory/relation_gating.yaml --output results/runs/confirmatory/gate
python scripts/run_alternating_study.py --output results/runs/confirmatory/alternating
python scripts/run_hybrids.py --config configs/confirmatory/relation_repeat.yaml \
  --output results/runs/confirmatory/gate-repeat --seeds 42 43 44 45 46
python scripts/confirmatory_report.py --runs results/runs/confirmatory --out artifacts/confirmatory-report
python scripts/replay_test_logits.py --relation-runs results/runs/confirmatory/gate-repeat \
  --alternating-run results/runs/confirmatory/alternating/selected-test/seed_42 \
  --out results/runs/confirmatory/logit-replay
python scripts/archive_confirmatory.py --runs results/runs/confirmatory --archive results/runs/confirmatory-artifacts.tar.gz
```

Перед остановкой Colab проверьте число завершённых запусков, файл `manifest.json` и контрольную сумму архива. Отчётность считывает сохранённые валидационные и тестовые прогнозы. Для быстрой отладки сборки таблиц допустим `--bootstrap-repeats 0`. Итоговая отчётность использует 5000 повторений.

Проверка логитов использует checkpoint каждой выбранной модели. Она повторяет только инференс, сверяет `sigmoid` с сохранёнными вероятностями и оценивает ранжирование до округления. Запустите её, пока веса доступны в Colab. Для gate вычисляются те же парные контрасты и размеры блоков.

В типизированном блоке relation gating последний слой пропускает обновления категориальных вершин: классификационная голова и экспортируемые представления используют транзакционные вершины. Тест сверяет транзакционные выходы исходного и сокращённого вычислений. Остальные слои обновляют обе доли графа.
