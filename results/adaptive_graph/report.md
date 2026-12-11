# Адаптивные временные графы

Для выбора моделей используются внутренние хронологические окна. Ранее использованные периоды IEEE-CIS имеют разведочный статус.

[Очередь](experiment_queue.json)

[Все метрики](metrics.csv) · [Конфигурации](configs/) · [Таблицы по этапам](tables/)


[Статистики отношений на обучающем периоде](relation_statistics.csv)

## Обучение на всех метках

| Модель | Доступно меток | Период | Повторы | Средняя AP | SD | Скоринг, с |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| catboost_raw | 354 324 | test | 1 | 0.4884 | — | 2.04 |
| lightgbm_history | 354 324 | test | 1 | 0.4812 | — | 2.77 |
| lightgbm_raw | 354 324 | test | 1 | 0.4734 | — | 2.41 |
| catboost_history | 354 324 | test | 1 | 0.4686 | — | 2.38 |
| full_gnn | 354 324 | test | 1 | 0.3952 | — | 2.46 |
| legacy_temporal | 354 324 | test | 1 | 0.3931 | — | 8.53 |
| best_classical | 354 324 | test | 1 | 0.3917 | — | 14.48 |
| neighbor_only | 354 324 | test | 1 | 0.3906 | — | 2.17 |
| entity_only | 354 324 | test | 1 | 0.3702 | — | 1.91 |
| root_only | 354 324 | test | 1 | 0.3462 | — | 1.01 |
| best_mlp | 354 324 | test | 1 | 0.3440 | — | 1.18 |

## Сравнение на общих рёбрах

| Модель | Доступно меток | Период | Повторы | Средняя AP | SD | Скоринг, с |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| G0_cat | 65 536 | development_late | 1 | 0.4273 | — | — |
| G2_lgb | 65 536 | development_late | 1 | 0.4210 | — | — |
| G0_lgb | 65 536 | development_late | 1 | 0.4169 | — | — |
| G2_cat | 65 536 | development_late | 1 | 0.4164 | — | — |
| G4_lgb | 65 536 | development_late | 1 | 0.4128 | — | — |
| G4_cat | 65 536 | development_late | 1 | 0.4115 | — | — |
| G2_neighbor | 65 536 | development_late | 1 | 0.3147 | — | — |
| G4_neighbor | 65 536 | development_late | 1 | 0.3124 | — | — |
| G4_mlp | 65 536 | development_late | 1 | 0.3123 | — | — |
| G0_neighbor | 65 536 | development_late | 1 | 0.3074 | — | — |
| G4_full | 65 536 | development_late | 1 | 0.3056 | — | — |
| G2_mlp | 65 536 | development_late | 1 | 0.3053 | — | — |
| G2_full | 65 536 | development_late | 1 | 0.2971 | — | — |
| G0_full | 65 536 | development_late | 1 | 0.2956 | — | — |
| G0_mlp | 65 536 | development_late | 1 | 0.2939 | — | — |

## Скрининг графов

| Модель | Доступно меток | Период | Повторы | Средняя AP | SD | Скоринг, с |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| G4_lgb | 16 384 | development_late | 1 | 0.3691 | — | — |
| G6_lgb | 16 384 | development_late | 1 | 0.3651 | — | — |
| G1_lgb | 16 384 | development_late | 1 | 0.3631 | — | — |
| G2_lgb | 16 384 | development_late | 1 | 0.3605 | — | — |
| G3_lgb | 16 384 | development_late | 1 | 0.3595 | — | — |
| G0_lgb | 16 384 | development_late | 1 | 0.3568 | — | — |
| G2_neighbor | 16 384 | development_late | 1 | 0.2938 | — | — |
| G4_neighbor | 16 384 | development_late | 1 | 0.2911 | — | — |
| G0_neighbor | 16 384 | development_late | 1 | 0.2891 | — | — |
| G6_neighbor | 16 384 | development_late | 1 | 0.2888 | — | — |
| G3_neighbor | 16 384 | development_late | 1 | 0.2866 | — | — |
| G1_neighbor | 16 384 | development_late | 1 | 0.2743 | — | — |
| G2_full | 16 384 | development_late | 1 | 0.2705 | — | — |
| G4_full | 16 384 | development_late | 1 | 0.2635 | — | — |
| G3_full | 16 384 | development_late | 1 | 0.2634 | — | — |
| G1_full | 16 384 | development_late | 1 | 0.2621 | — | — |
| G0_full | 16 384 | development_late | 1 | 0.2571 | — | — |
| G6_full | 16 384 | development_late | 1 | 0.2563 | — | — |

## Отбор соседей

| Модель | Доступно меток | Период | Повторы | Средняя AP | SD | Скоринг, с |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| G2_neighbor_recent | 16 384 | development_late | 1 | 0.2938 | — | — |
| G2_neighbor_similarity | 16 384 | development_late | 1 | 0.2894 | — | — |
| G2_neighbor_stratified_random | 16 384 | development_late | 1 | 0.2888 | — | — |
| G2_neighbor_random | 16 384 | development_late | 1 | 0.2886 | — | — |
| G2_neighbor_soft | 16 384 | development_late | 1 | 0.2883 | — | — |
| G2_neighbor_soft_k20 | 16 384 | development_late | 1 | 0.2883 | — | — |
| G2_neighbor_soft_k10 | 16 384 | development_late | 1 | 0.2875 | — | — |
| G2_neighbor_soft_k5 | 16 384 | development_late | 1 | 0.2872 | — | — |
| G2_neighbor_matches | 16 384 | development_late | 1 | 0.2857 | — | — |
| G2_neighbor_soft_k3 | 16 384 | development_late | 1 | 0.2857 | — | — |
| G2_neighbor_specificity | 16 384 | development_late | 1 | 0.2848 | — | — |

## Состояние очереди

- `completed` — 51
- `pending` — 2
- `running` — 1
