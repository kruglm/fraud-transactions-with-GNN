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

## Зафиксированные сравнения

| Модель | Доступно меток | Период | Повторы | Средняя AP | SD | Скоринг, с |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| G0_cat | 65 536 | test | 3 | 0.4574 | 0.0048 | 1.96 |
| G2_cat | 65 536 | test | 3 | 0.4483 | 0.0216 | 2.10 |
| G2_lgb | 65 536 | test | 3 | 0.4190 | 0.0132 | 2.40 |
| G0_lgb | 65 536 | test | 3 | 0.4113 | 0.0070 | 2.45 |
| G0_full | 65 536 | test | 3 | 0.3804 | 0.0091 | 12.59 |
| G4_full | 65 536 | test | 3 | 0.3791 | 0.0175 | 9.57 |
| G4_neighbor | 65 536 | test | 3 | 0.3754 | 0.0012 | 9.34 |
| G0_neighbor | 65 536 | test | 3 | 0.3607 | 0.0202 | 10.60 |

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

## Гибриды CatBoost и графовых моделей

| Модель | Доступно меток | Период | Повторы | Средняя AP | SD | Скоринг, с |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| catboost_union | 65 536 | development_late | 1 | 0.4483 | — | — |
| lightgbm_union | 65 536 | development_late | 1 | 0.4459 | — | — |
| catboost_rare_history | 65 536 | development_late | 1 | 0.4439 | — | — |
| cat_stack_logistic | 65 536 | development_late | 1 | 0.4407 | — | — |
| cat_stack_logistic | 65 536 | test | 1 | 0.4403 | — | 9.59 |
| lightgbm_rare_history | 65 536 | development_late | 1 | 0.4400 | — | — |
| cat_blend_logit | 65 536 | test | 1 | 0.4375 | — | 9.59 |
| cat_blend_logit | 65 536 | development_late | 1 | 0.4347 | — | — |
| catboost_rare_history | 65 536 | test | 1 | 0.4280 | — | 1.93 |
| catboost_union | 65 536 | test | 1 | 0.4262 | — | 2.00 |
| adaptembed_mlp_raw_catboost | 65 536 | test | 1 | 0.4194 | — | 3.05 |
| cat_blend_probability | 65 536 | test | 1 | 0.4186 | — | 9.61 |
| cat_blend_probability | 65 536 | development_late | 1 | 0.4182 | — | — |
| adaptembed_rare_raw_lightgbm | 65 536 | development_late | 1 | 0.4178 | — | — |
| adaptembed_rare_raw_history_lightgbm | 65 536 | development_late | 1 | 0.4178 | — | — |
| adaptembed_old_raw_lightgbm | 65 536 | development_late | 1 | 0.4150 | — | — |
| adaptembed_rare_raw_history_catboost | 65 536 | development_late | 1 | 0.4134 | — | — |
| adaptembed_rare_raw_catboost | 65 536 | development_late | 1 | 0.4120 | — | — |
| adaptembed_rare_raw_logit_lightgbm | 65 536 | development_late | 1 | 0.4115 | — | — |
| adaptembed_mlp_raw_catboost | 65 536 | development_late | 1 | 0.4114 | — | — |
| adaptembed_old_raw_catboost | 65 536 | test | 1 | 0.4094 | — | 4.37 |
| adaptembed_old_raw_catboost | 65 536 | development_late | 1 | 0.4073 | — | — |
| cat_correction_history | 65 536 | development_late | 1 | 0.4067 | — | — |
| adaptembed_rare_raw_history_catboost | 65 536 | test | 1 | 0.4023 | — | 11.77 |
| adaptembed_rare_raw_logit_catboost | 65 536 | development_late | 1 | 0.4022 | — | — |
| cat_correction_rare | 65 536 | development_late | 1 | 0.3996 | — | — |
| cat_correction_compound | 65 536 | development_late | 1 | 0.3982 | — | — |
| cat_correction_old | 65 536 | development_late | 1 | 0.3981 | — | — |
| cat_correction_mlp | 65 536 | development_late | 1 | 0.3978 | — | — |
| cat_correction_rare_w05 | 65 536 | development_late | 1 | 0.3975 | — | — |
| adaptembed_rare_raw_logit_catboost | 65 536 | test | 1 | 0.3971 | — | 11.80 |
| cat_correction_gate | 65 536 | development_late | 1 | 0.3957 | — | — |
| cat_cascade_gate_100 | 65 536 | development_late | 1 | 0.3957 | — | — |
| adaptembed_entity_raw_catboost | 65 536 | development_late | 1 | 0.3940 | — | — |
| cat_cascade_gate_040 | 65 536 | development_late | 1 | 0.3927 | — | — |
| cat_cascade_gate_020 | 65 536 | development_late | 1 | 0.3893 | — | — |
| cat_cascade_random_040 | 65 536 | development_late | 1 | 0.3885 | — | — |
| cat_correction_learned | 65 536 | development_late | 1 | 0.3882 | — | — |
| adaptembed_old_raw_lightgbm | 65 536 | test | 1 | 0.3876 | — | 4.01 |
| cat_cascade_gate_010 | 65 536 | development_late | 1 | 0.3865 | — | — |
| cat_cascade_random_020 | 65 536 | development_late | 1 | 0.3859 | — | — |
| adaptembed_rare_raw_catboost | 65 536 | test | 1 | 0.3857 | — | 11.68 |
| cat_cascade_random_005 | 65 536 | development_late | 1 | 0.3851 | — | — |
| cat_cascade_gate_005 | 65 536 | development_late | 1 | 0.3842 | — | — |
| cat_cascade_random_010 | 65 536 | development_late | 1 | 0.3833 | — | — |
| catboost_A | 65 536 | development_late | 1 | 0.3831 | — | — |
| adaptembed_rare_raw_lightgbm | 65 536 | test | 1 | 0.3803 | — | 11.52 |
| adaptembed_rare_raw_logit_lightgbm | 65 536 | test | 1 | 0.3777 | — | 10.40 |
| adaptembed_rare_raw_history_lightgbm | 65 536 | test | 1 | 0.3727 | — | 11.33 |
| adaptembed_entity_raw_catboost | 65 536 | test | 1 | 0.3677 | — | 3.35 |
| catboost_A | 65 536 | test | 1 | 0.3542 | — | 2.16 |
| lightgbm_union | 65 536 | test | 1 | 0.3525 | — | 1.71 |
| cat_cascade_random_005 | 65 536 | test | 1 | 0.3480 | — | 3.46 |
| cat_ensemble_gnn | 65 536 | test | 1 | 0.3442 | — | 6.53 |
| lightgbm_rare_history | 65 536 | test | 1 | 0.3437 | — | 2.82 |
| cat_cascade_random_010 | 65 536 | test | 1 | 0.3430 | — | 3.74 |
| cat_correction_rare_w05 | 65 536 | test | 1 | 0.3384 | — | 11.62 |
| cat_cascade_random_020 | 65 536 | test | 1 | 0.3341 | — | 4.51 |
| cat_correction_old | 65 536 | test | 1 | 0.3251 | — | 4.81 |
| adaptembed_rare_embedding_only_lightgbm | 65 536 | test | 1 | 0.3218 | — | 10.12 |
| cat_ensemble_gnn | 65 536 | development_late | 1 | 0.3211 | — | — |
| cat_cascade_random_040 | 65 536 | test | 1 | 0.3196 | — | 6.07 |
| adaptembed_rare_embedding_only_catboost | 65 536 | development_late | 1 | 0.3043 | — | — |
| adaptembed_rare_embedding_only_catboost | 65 536 | test | 1 | 0.3036 | — | 9.62 |
| cat_cascade_gate_040 | 65 536 | test | 1 | 0.2998 | — | 6.29 |
| cat_correction_gate | 65 536 | test | 1 | 0.2990 | — | 11.65 |
| cat_cascade_gate_100 | 65 536 | test | 1 | 0.2990 | — | 11.17 |
| cat_cascade_gate_020 | 65 536 | test | 1 | 0.2983 | — | 4.64 |
| adaptembed_rare_embedding_only_lightgbm | 65 536 | development_late | 1 | 0.2953 | — | — |
| cat_cascade_gate_010 | 65 536 | test | 1 | 0.2935 | — | 4.05 |
| cat_cascade_gate_005 | 65 536 | test | 1 | 0.2925 | — | 3.43 |
| cat_correction_rare | 65 536 | test | 1 | 0.2818 | — | 11.64 |
| cat_correction_learned | 65 536 | test | 1 | 0.2800 | — | 9.86 |
| cat_correction_history | 65 536 | test | 1 | 0.2731 | — | 3.12 |
| cat_correction_compound | 65 536 | test | 1 | 0.2431 | — | 8.61 |
| cat_correction_mlp | 65 536 | test | 1 | 0.2411 | — | 3.07 |

## Вклад сообщений при согласованных настройках

| Модель | Доступно меток | Период | Повторы | Средняя AP | SD | Скоринг, с |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| full_entity_matched | 354 324 | test | 1 | 0.3860 | — | 1.32 |
| neighbor_root_matched | 354 324 | test | 1 | 0.3665 | — | 1.82 |

## Масштабирование по числу меток

| Модель | Доступно меток | Период | Повторы | Средняя AP | SD | Скоринг, с |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| lightgbm_history | 16 384 | test | 1 | 0.3762 | — | 2.47 |
| full_gnn | 16 384 | test | 1 | 0.3760 | — | 2.82 |
| neighbor_only | 16 384 | test | 1 | 0.3759 | — | 2.28 |
| catboost_raw | 16 384 | test | 1 | 0.3490 | — | 2.00 |
| catboost_raw | 32 768 | test | 1 | 0.4024 | — | 1.84 |
| lightgbm_history | 32 768 | test | 1 | 0.3813 | — | 1.79 |
| full_gnn | 32 768 | test | 1 | 0.3745 | — | 2.47 |
| neighbor_only | 32 768 | test | 1 | 0.3744 | — | 2.26 |
| catboost_raw | 65 536 | test | 1 | 0.4489 | — | 2.49 |
| lightgbm_history | 65 536 | test | 1 | 0.4250 | — | 2.56 |
| full_gnn | 65 536 | test | 1 | 0.3729 | — | 2.49 |
| neighbor_only | 65 536 | test | 1 | 0.3655 | — | 2.26 |
| catboost_raw | 131 072 | test | 1 | 0.4802 | — | 2.01 |
| lightgbm_history | 131 072 | test | 1 | 0.4402 | — | 1.92 |
| full_gnn | 131 072 | test | 1 | 0.3961 | — | 3.51 |
| neighbor_only | 131 072 | test | 1 | 0.2793 | — | 3.26 |
| catboost_raw | 262 144 | test | 1 | 0.4732 | — | 1.89 |
| lightgbm_history | 262 144 | test | 1 | 0.4671 | — | 2.11 |
| full_gnn | 262 144 | test | 1 | 0.3965 | — | 2.45 |
| neighbor_only | 262 144 | test | 1 | 0.3785 | — | 2.43 |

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

- `completed` — 98
- `pending` — 43
- `running` — 1
