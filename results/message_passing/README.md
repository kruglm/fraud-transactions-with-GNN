# When Does Temporal Graph Message Passing Add Value Beyond Tabular History?

В IEEE-CIS все оценки на test имеют разведочный статус. Основная разность AP фиксируется как временная GNN с выбранным затуханием минус LightGBM с выбранной явной историей. Выбор кандидатов сделан по validation. Значения AP в таблицах даны в долях единицы, поэтому разность 0,01 соответствует одному процентному пункту.

## Результаты экспериментов

| Файл | Содержание |
| --- | --- |
| [selection.json](selection.json), [screening_validation.csv](screening_validation.csv) | Правило и численные результаты выбора моделей по validation. |
| [metrics.csv](metrics.csv), [seed_summary.csv](seed_summary.csv) | Метрики по моделям, стадиям, seed и разбиениям. Сводка содержит средние и выборочные стандартные отклонения, если повторов больше одного. |
| [factorial.csv](factorial.csv), [factorial_capacity.json](factorial_capacity.json) | Четыре клетки абляции, парные эффекты и число параметров на основном бюджете. |
| [temporal_scales.csv](temporal_scales.csv), [relation_aggregation.csv](relation_aggregation.csv) | Сравнения масштабов и способов объединения отношений на validation. |
| [label_curves.csv](label_curves.csv), [кривая на общих seed](label_curves_common_seeds.csv), [walk_forward.csv](walk_forward.csv), [external_validation.csv](external_validation.csv) | Вложенные бюджеты, три последовательных окна и проверка на симуляторе Handbook. |
| [blocks_primary_secondary.csv](blocks_primary_secondary.csv), [blocks_seven_days.csv](blocks_seven_days.csv) | Парные интервалы по seed и размерам блоков. Семидневные интервалы вынесены отдельно из-за малого числа блоков. |
| [subgroups.csv](subgroups.csv), [alert_overlap.csv](alert_overlap.csv) | Число операций и fraud, AP, число алертов и точность по временным группам, истории и новизне, пересечение top-K. |
| [sampling.csv](sampling.csv), [relation_removal.csv](relation_removal.csv), [relation_ablation.json](relation_ablation.json) | Фактический сэмплинг на батчах и чувствительность к удалению входных сообщений на validation. |
| [cost.csv](cost.csv), [run_cost.csv](run_cost.csv) | Построение графа, история, время обучения, извлечение представлений, инференс, память и пропускная способность по моделям и запускам. |
| [capacity/trials.csv](capacity/trials.csv), [capacity/matched_test_summary.csv](capacity/matched_test_summary.csv), [capacity/width32_replay.csv](capacity/width32_replay.csv) | Перебор ширины и других настроек, сравнение расширенной сети с согласованными контролями и повтор скрининга при ширине 32. |
| [cohort_sensitivity/alignment.json](cohort_sensitivity/alignment.json), [cohort_sensitivity/comparison.csv](cohort_sensitivity/comparison.csv) | Совпадение точных архивных ID и сравнение основной пары при двух способах вычисления рангов. |

В `degree` учитываются все совпадения по отношениям. В `degree_under_fanout` применяется предел числа соседей каждого отношения. Границы исключают нижнее и включают верхнее значение, кроме отдельной нулевой степени. Пустая AP относится к подгруппам без положительных примеров или без объектов. `precision@K` в недельном срезе рассчитывается по рейтингам самих недель. Поля `global_alerts@K` и `global_alert_hits@K` показывают, как алерты общего рейтинга распределяются между неделями.

## Воспроизведение

Манифест содержит commit, SHA-256 исходников и данных, версии пакетов, устройство, контрольные суммы артефактов и размеры хронологических когорт. Точные конфигурации сохранены рядом. Манифест внешнего источника фиксирует версию и SHA-256 симулятора. [Манифест](manifest.json) · [Конфигурации](configs/) · [Handbook](handbook_source.json)

Checkpoint, списки транзакций и оценки по строкам сохранены в трёх приватных архивах в `results/runs`. Каждый файл контрольной суммы можно передать в `sha256sum --check` из этого каталога.

- `temporal-message-passing-artifacts.tar.gz`. [Контрольная сумма](private_archive.sha256)
- `temporal-message-capacity-artifacts.tar.gz`. [Контрольная сумма](capacity/private_archive.sha256)
- `temporal-message-cohort-check-artifacts.tar.gz`. [Контрольная сумма](cohort_sensitivity/private_archive.sha256)

[Методика и команды запуска](../../docs/temporal_message_passing.md) · [Отчёт PDF](../../paper/temporal_message_passing.pdf) · [Исходник LaTeX](../../paper/temporal_message_passing.tex)
