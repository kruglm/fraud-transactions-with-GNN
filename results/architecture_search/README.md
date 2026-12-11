# Поиск архитектуры GNN на IEEE-CIS

Скрининг содержит 113 конфигураций на 16 384 метках с seed 42. Уточнение содержит 102 обучения для 34 конфигураций на 32 768 метках. В обоих этапах AP рассчитана на ранней validation. В C проверены 13 моделей на пяти seed с общим набором 65 536 меток. Модели зафиксированы до оценки двух удержанных окон и разведочного теста. [Текущий статус](status.json) · [Протокол исследования](../../docs/architecture_search_report.md)

- [Метрики по конфигурациям](trials.csv), [эпохи обучения](learning_curves.csv), [начальный отбор семейств](screening_core.json), [полный скрининг](screening.json), [реестр уточнения](refinement.json), [зафиксированные финалисты](architecture_lock.json).
- [AP и ширина](width.pdf), [глубина](depth.pdf), [число соседей](fanout.pdf), [сравнение агрегации](aggregation.pdf), [AP и число параметров](parameter_count.pdf), [время инференса](pareto.pdf), [кривые обучения](learning_curves.pdf).
- [Полные конфигурации](configs/), [хеши результатов и когорт](manifest.json).

- [Итоговые таблицы](report.md), [показатели всех моделей и окон](finalists.csv), [парные разности](paired_differences.csv), [интервалы по временным блокам](block_intervals.csv), [срезы ошибок](subgroups.csv).
- [Чувствительность к маскированию отношений](relation_sensitivity.json), [SHA-256 приватного архива](private_archive.sha256).
