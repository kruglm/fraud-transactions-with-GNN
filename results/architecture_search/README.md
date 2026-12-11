# Поиск архитектуры GNN на IEEE-CIS

Текущий снимок содержит первые 41 сравнение на 16 384 метках с seed 42. Все AP в этом снимке рассчитаны на одной ранней validation из 8 192 объектов. [Текущий статус](status.json) · [Протокол исследования](../../docs/architecture_search_report.md)

- [Метрики по конфигурациям](trials.csv), [эпохи обучения](learning_curves.csv), [начальный отбор семейств](screening_core.json).
- [AP и ширина](width.pdf), [сравнение агрегации](aggregation.pdf), [AP и число параметров](parameter_count.pdf), [время инференса](pareto.pdf), [кривые обучения](learning_curves.pdf).
- [Полные конфигурации](configs/), [хеши результатов и когорт](manifest.json).
