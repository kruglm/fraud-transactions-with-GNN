# Внутренняя проверка итоговой статьи

Проверена [рукопись](../paper/main.pdf) «Построение информативных временных графов и гибридных моделей для выявления мошеннических транзакций». Это проверка по коду и сохранённым данным. Независимая рецензия и согласование руководителя не получены. [Форма ответа](response_to_review.md)

| Пункт | Проверка и результат | Где перепроверить |
|---|---|---|
| A1. Актуальность | Цель ранжирования связана с лимитом проверок. Разделены AP, число находок, точность и полнота. Денежная выгода без стоимости ошибок не оценивается. | [Ранжирование](../figures/final/ranks.pdf), [рабочие точки](../figures/final/operating.pdf) |
| A2. Новизна | Вклад ограничен контролируемым сравнением структуры, сообщений и позиции в очереди. Указаны альтернативы на основе отбора соседей, временных графов, обучения структуры и сочетания деревьев с сетями. Приоритет на изобретение внимания или стекинга не заявлен. | [Сопоставление работ](../linkreview.md), разделы 1–2 |
| A3. Формализация | Строгое неравенство времени проверяется на каждом переходе. В формулах отделены популяция совпадений, пул и сообщения. Частота G4 считается по префиксу, повторные пары объединяются. Пустая окрестность даёт нуль. | [Индекс](../code/fraudgnn/adaptive_graph.py), [сеть](../code/fraudgnn/architecture.py), разделы 3–4 |
| A4. Метод | Сверены входы функции веса, преобразование давности, нормировка, остаточная связь и удаление ветви. Корень и G2 обучаются заново, размер параметров различается. Стандартизация логитов выполняется на будущем относительно базовой подгонки окне. | [Гибриды](../code/fraudgnn/adaptive_hybrids.py), [контроли](../scripts/final_controls.py) |
| A5. Когорты | Указаны разные границы 48 и 60 процентов, выбор эпохи, прежний поиск конфигураций, калибровка и обучение регрессии. Контроль с расширенным CatBoost проверяет прямую подгонку на тех же метках. Весь исследовательский бюджет больше. | [Протоколы](../docs/experimental_report.md), [отпечатки](../results/final/controls/) |
| A6. Числа | Контроль чисел отделён от вёрстки. Сравниваются исходные агрегаты, размерности, хеши и разложение AP. Скрипт с доступом к приватным данным дополнительно проверяет оценки по сохранённым логитам и идентификаторам. | [Исходная серия](../scripts/check_paper_evidence.py), [публикация](../scripts/check_course.py), [парные проверки](../scripts/final_intervals.py) |
| A7. Ошибка | Интервалы для парных разностей используют одни и те же повторно выбранные блоки по всем моделям и состояниям. Разброс обучений и условная неопределённость теста разделены. На одной траектории обучения нельзя оценить межзапусковую дисперсию. | [Кривые](../figures/final/learning.pdf), [блоки](../results/adaptive_graph/tables/paired_seed_averages.csv) |
| A8. Ограничения | Удержаны отрицательные сравнения поиска, отбора соседей и последовательной коррекции. Неизвестны задержка меток и доступность полей. Многократно изученный тест, один источник и множественные сравнения ограничивают вывод. | Разделы 5–7, [подробный отчёт](../docs/adaptive_graph_research_report.md) |
| A9. Воспроизведение | Проверяемы синтетический опыт, метаданные и сборка PDF без приватных данных. Для повторного обучения и проверки исходных прогнозов нужны права доступа. Подробно указаны пределы сохранности архивов. | [Инструкция](../docs/reproducibility.md), [задачи CI](../.github/workflows/research-ci.yml) |

Проверка библиографии включает уникальность публикаций, разрешение ключей цитирования и сверку 32 DOI по метаданным Crossref. Отдельные сайты издателей ограничивали автоматическое чтение. Наличие записи в реестре не означает свободного доступа к полному тексту.

---

## Архив проверки прежней статьи


**Manuscript:** *Временные графовые сообщения для выявления мошеннических транзакций*. This is a repository-based technical review for the course. Its findings can be checked against the public code and artifacts. Independent review remains available to the course reviewer.

| ID | Area | Finding and requested revision |
| --- | --- | --- |
| R1 | Novelty and relevance | The research question is useful in payment screening with a limited alert budget. Define novelty as a controlled comparison of message value and model complexity on a specific protocol. Anchor the controls in causal graph scoring and tabular history work. |
| R2 | Temporal argument | The same key can recur at the same timestamp and in later splits. Define the strict inequality per receiving node, how time ties are treated and when feature transformations are fitted. State the difference between selecting labeled roots and accessing unlabeled historical features. |
| R3 | Experimental design | Isolate the message switch within a matched pair, state which controls include historical counts, and track the selection windows distinctly from the prior test period. Show whether results hold across seeds and both later windows. |
| R4 | Metric definitions | Define average precision and trapezoidal area separately. Explain the scores used for ranking and how calibration is fitted for probability metrics. Distinguish seed standard deviations from block-bootstrap intervals. |
| R5 | Error analysis | Report width, depth, fanout, temporal windows and rare histories. A budget curve from a previous protocol needs a visible scope label. Treat subgroup findings as descriptive and limit claims on small positive counts. |
| R6 | Computational evidence | Distinguish model fit, graph indexing, tabular history materialization, sampling and forward scoring. Disclose the use of CPU for trees, the shared process and the size and throughput units. |
| R7 | Reproducibility | Publish enough configuration and hashes to audit row matching and model selection without exposing competition records. Document the required acquisition steps and test a command that a new reader can run. |
| R8 | Source and visual integrity | Link primary publications, use a traceable course style, keep table captions above their body and checked schema labels readable. Build the public PDFs from the aggregate data and compile the slides from source. |

The evidence supports reading this as a benchmark-based methodological study. Scope for improvement includes an independent dataset and cutoff, and a production study of feature availability at decision time.
