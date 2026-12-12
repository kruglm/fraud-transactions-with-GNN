# Адаптивные временные графы

Для выбора моделей используются внутренние хронологические окна. Ранее использованные периоды IEEE-CIS имеют разведочный статус.

[Очередь](experiment_queue.json)

[Все метрики](metrics.csv) · [Конфигурации](configs/) · [Таблицы по этапам](tables/)


[Статистики отношений на обучающем периоде](relation_statistics.csv)

## Абляция правил построения графа

| Модель | Доступно меток | Период | Повторы | Средняя AP | SD | Скоринг, с |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| G6_lgb__no_similarity | 16 384 | development_late | 1 | 0.3724 | — | — |
| G4_lgb__normalized | 16 384 | development_late | 1 | 0.3698 | — | — |
| G2_lgb__device | 16 384 | development_late | 1 | 0.3695 | — | — |
| G5_lgb__distance_l2 | 16 384 | development_late | 1 | 0.3694 | — | — |
| G1_lgb__degree_64 | 16 384 | development_late | 1 | 0.3692 | — | — |
| G4_lgb__matches | 16 384 | development_late | 1 | 0.3675 | — | — |
| G2_lgb__card_address | 16 384 | development_late | 1 | 0.3646 | — | — |
| G1_lgb__min_degree_2 | 16 384 | development_late | 1 | 0.3644 | — | — |
| G3_lgb__matches_4 | 16 384 | development_late | 1 | 0.3632 | — | — |
| G1_lgb__degree_2048 | 16 384 | development_late | 1 | 0.3628 | — | — |
| G3_lgb__matches_3 | 16 384 | development_late | 1 | 0.3595 | — | — |
| G4_lgb__decay_72h | 16 384 | development_late | 1 | 0.3572 | — | — |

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
| G0_cat | 354 324 | test | 3 | 0.4795 | 0.0067 | 2.78 |
| G2_lgb | 354 324 | test | 3 | 0.4770 | 0.0039 | 2.00 |
| G0_lgb | 354 324 | test | 3 | 0.4753 | 0.0030 | 2.35 |
| G2_cat | 354 324 | test | 3 | 0.4711 | 0.0133 | 2.45 |
| G4_full | 354 324 | test | 3 | 0.3885 | 0.0174 | 9.22 |
| G0_neighbor | 354 324 | test | 3 | 0.3803 | 0.0283 | 8.48 |
| G4_neighbor | 354 324 | test | 3 | 0.3772 | 0.0223 | 11.14 |
| G0_full | 354 324 | test | 3 | 0.3665 | 0.0205 | 8.95 |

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

## Временное cross-fitting

| Модель | Доступно меток | Период | Повторы | Средняя AP | SD | Скоринг, с |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| catboost_union | 65 536 | development_late | 1 | 0.4483 | — | — |
| cat_correction_crossfit_g4 | 65 536 | development_late | 1 | 0.4449 | — | — |
| cat_correction_crossfit_mlp | 65 536 | development_late | 1 | 0.4395 | — | — |
| cat_correction_crossfit_mlp | 65 536 | test | 1 | 0.4326 | — | 5.08 |
| catboost_union | 65 536 | test | 1 | 0.4262 | — | 3.71 |
| cat_correction_crossfit_g4 | 65 536 | test | 1 | 0.4258 | — | 17.57 |

## Стекинг с согласованным корневым контролем

| Модель | Доступно меток | Период | Повторы | Средняя AP | SD | Скоринг, с |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| cat_stack_root_logistic | 65 536 | development_late | 3 | 0.4440 | 0.0055 | — |
| catboost_union | 65 536 | development_late | 3 | 0.4399 | 0.0113 | — |
| cat_stack_root_logistic | 65 536 | test | 3 | 0.4391 | 0.0066 | 5.46 |
| catboost_union | 65 536 | test | 3 | 0.4312 | 0.0075 | 3.94 |
| cat_ensemble_root | 65 536 | test | 3 | 0.3353 | 0.0147 | 1.50 |
| cat_ensemble_root | 65 536 | development_late | 3 | 0.3331 | 0.0092 | — |

## Исторические признаки для MLP

| Модель | Доступно меток | Период | Повторы | Средняя AP | SD | Скоринг, с |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| mlp_raw | 65 536 | test | 3 | 0.3939 | 0.0092 | 1.02 |
| G2_mlp | 65 536 | test | 3 | 0.3922 | 0.0084 | 1.12 |
| G4_mlp | 65 536 | test | 3 | 0.3888 | 0.0111 | 0.97 |
| G0_mlp | 65 536 | test | 3 | 0.3835 | 0.0121 | 0.97 |
| G4_mlp | 354 324 | test | 3 | 0.3926 | 0.0068 | 1.15 |
| G0_mlp | 354 324 | test | 3 | 0.3886 | 0.0164 | 1.10 |
| G2_mlp | 354 324 | test | 3 | 0.3082 | 0.0984 | 1.22 |
| mlp_raw | 354 324 | test | 3 | 0.3075 | 0.0747 | 1.00 |

## Гибриды CatBoost и графовых моделей

| Модель | Доступно меток | Период | Повторы | Средняя AP | SD | Скоринг, с |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| lightgbm_union | 65 536 | development_late | 3 | 0.4519 | 0.0054 | — |
| catboost_rare_history | 65 536 | development_late | 3 | 0.4469 | 0.0077 | — |
| lightgbm_rare_history | 65 536 | development_late | 3 | 0.4462 | 0.0071 | — |
| cat_stack_logistic | 65 536 | test | 3 | 0.4432 | 0.0038 | 10.19 |
| cat_blend_logit | 65 536 | test | 3 | 0.4420 | 0.0047 | 10.18 |
| cat_stack_logistic | 65 536 | development_late | 3 | 0.4403 | 0.0033 | — |
| catboost_union | 65 536 | development_late | 3 | 0.4399 | 0.0113 | — |
| cat_blend_logit | 65 536 | development_late | 3 | 0.4391 | 0.0058 | — |
| cat_blend_probability | 65 536 | test | 3 | 0.4312 | 0.0127 | 10.21 |
| catboost_union | 65 536 | test | 3 | 0.4312 | 0.0075 | 2.62 |
| cat_blend_probability | 65 536 | development_late | 3 | 0.4307 | 0.0122 | — |
| catboost_rare_history | 65 536 | test | 3 | 0.4296 | 0.0027 | 2.26 |
| adaptembed_mlp_raw_catboost | 65 536 | test | 1 | 0.4194 | — | 3.05 |
| adaptembed_rare_raw_lightgbm | 65 536 | development_late | 1 | 0.4178 | — | — |
| adaptembed_rare_raw_history_lightgbm | 65 536 | development_late | 1 | 0.4178 | — | — |
| adaptembed_old_raw_lightgbm | 65 536 | development_late | 1 | 0.4150 | — | — |
| adaptembed_rare_raw_history_catboost | 65 536 | development_late | 1 | 0.4134 | — | — |
| adaptembed_rare_raw_catboost | 65 536 | development_late | 1 | 0.4120 | — | — |
| adaptembed_rare_raw_logit_lightgbm | 65 536 | development_late | 1 | 0.4115 | — | — |
| adaptembed_mlp_raw_catboost | 65 536 | development_late | 1 | 0.4114 | — | — |
| adaptembed_old_raw_catboost | 65 536 | test | 1 | 0.4094 | — | 4.37 |
| adaptembed_old_raw_catboost | 65 536 | development_late | 1 | 0.4073 | — | — |
| adaptembed_rare_raw_history_catboost | 65 536 | test | 1 | 0.4023 | — | 11.77 |
| adaptembed_rare_raw_logit_catboost | 65 536 | development_late | 1 | 0.4022 | — | — |
| cat_correction_history | 65 536 | development_late | 3 | 0.4000 | 0.0078 | — |
| cat_correction_old | 65 536 | development_late | 3 | 0.3990 | 0.0033 | — |
| cat_correction_gate | 65 536 | development_late | 3 | 0.3981 | 0.0051 | — |
| cat_cascade_gate_100 | 65 536 | development_late | 3 | 0.3981 | 0.0051 | — |
| cat_correction_rare | 65 536 | development_late | 3 | 0.3981 | 0.0044 | — |
| adaptembed_rare_raw_logit_catboost | 65 536 | test | 1 | 0.3971 | — | 11.80 |
| cat_correction_rare_w05 | 65 536 | development_late | 3 | 0.3962 | 0.0013 | — |
| cat_correction_mlp | 65 536 | development_late | 3 | 0.3950 | 0.0036 | — |
| adaptembed_entity_raw_catboost | 65 536 | development_late | 1 | 0.3940 | — | — |
| cat_correction_compound | 65 536 | development_late | 3 | 0.3930 | 0.0060 | — |
| cat_correction_learned | 65 536 | development_late | 3 | 0.3882 | 0.0073 | — |
| cat_cascade_random_040 | 65 536 | development_late | 3 | 0.3878 | 0.0037 | — |
| adaptembed_old_raw_lightgbm | 65 536 | test | 1 | 0.3876 | — | 4.01 |
| cat_correction_rare_w05 | 65 536 | test | 3 | 0.3873 | 0.0424 | 12.05 |
| cat_cascade_gate_040 | 65 536 | development_late | 3 | 0.3863 | 0.0069 | — |
| adaptembed_rare_raw_catboost | 65 536 | test | 1 | 0.3857 | — | 11.68 |
| cat_cascade_random_020 | 65 536 | development_late | 3 | 0.3850 | 0.0051 | — |
| cat_cascade_gate_020 | 65 536 | development_late | 3 | 0.3842 | 0.0067 | — |
| cat_cascade_random_010 | 65 536 | development_late | 3 | 0.3825 | 0.0057 | — |
| cat_cascade_random_005 | 65 536 | development_late | 3 | 0.3825 | 0.0063 | — |
| cat_cascade_gate_010 | 65 536 | development_late | 3 | 0.3822 | 0.0074 | — |
| catboost_A | 65 536 | test | 3 | 0.3817 | 0.0238 | 2.38 |
| cat_cascade_gate_005 | 65 536 | development_late | 3 | 0.3815 | 0.0068 | — |
| catboost_A | 65 536 | development_late | 3 | 0.3810 | 0.0068 | — |
| adaptembed_rare_raw_lightgbm | 65 536 | test | 1 | 0.3803 | — | 11.52 |
| cat_cascade_random_005 | 65 536 | test | 3 | 0.3796 | 0.0274 | 3.64 |
| cat_cascade_random_010 | 65 536 | test | 3 | 0.3781 | 0.0304 | 4.19 |
| adaptembed_rare_raw_logit_lightgbm | 65 536 | test | 1 | 0.3777 | — | 10.40 |
| cat_cascade_random_020 | 65 536 | test | 3 | 0.3759 | 0.0362 | 4.83 |
| adaptembed_rare_raw_history_lightgbm | 65 536 | test | 1 | 0.3727 | — | 11.33 |
| cat_cascade_random_040 | 65 536 | test | 3 | 0.3726 | 0.0459 | 6.83 |
| cat_correction_gate | 65 536 | test | 3 | 0.3698 | 0.0615 | 11.84 |
| cat_cascade_gate_100 | 65 536 | test | 3 | 0.3698 | 0.0615 | 11.61 |
| cat_correction_old | 65 536 | test | 3 | 0.3691 | 0.0387 | 4.98 |
| adaptembed_entity_raw_catboost | 65 536 | test | 1 | 0.3677 | — | 3.35 |
| cat_cascade_gate_040 | 65 536 | test | 3 | 0.3640 | 0.0556 | 6.70 |
| cat_cascade_gate_020 | 65 536 | test | 3 | 0.3632 | 0.0562 | 5.02 |
| cat_correction_rare | 65 536 | test | 3 | 0.3619 | 0.0697 | 11.83 |
| cat_cascade_gate_010 | 65 536 | test | 3 | 0.3616 | 0.0590 | 4.36 |
| cat_cascade_gate_005 | 65 536 | test | 3 | 0.3612 | 0.0595 | 3.70 |
| cat_ensemble_gnn | 65 536 | test | 3 | 0.3605 | 0.0143 | 7.27 |
| lightgbm_rare_history | 65 536 | test | 3 | 0.3602 | 0.0296 | 2.18 |
| lightgbm_union | 65 536 | test | 3 | 0.3595 | 0.0119 | 1.64 |
| cat_correction_learned | 65 536 | test | 3 | 0.3545 | 0.0645 | 9.98 |
| cat_correction_history | 65 536 | test | 3 | 0.3467 | 0.0649 | 3.35 |
| cat_correction_compound | 65 536 | test | 3 | 0.3435 | 0.0872 | 8.97 |
| cat_correction_mlp | 65 536 | test | 3 | 0.3297 | 0.0768 | 3.31 |
| cat_ensemble_gnn | 65 536 | development_late | 3 | 0.3275 | 0.0070 | — |
| adaptembed_rare_embedding_only_lightgbm | 65 536 | test | 1 | 0.3218 | — | 10.12 |
| adaptembed_rare_embedding_only_catboost | 65 536 | development_late | 1 | 0.3043 | — | — |
| adaptembed_rare_embedding_only_catboost | 65 536 | test | 1 | 0.3036 | — | 9.62 |
| adaptembed_rare_embedding_only_lightgbm | 65 536 | development_late | 1 | 0.2953 | — | — |

## Вклад сообщений при согласованных настройках

| Модель | Доступно меток | Период | Повторы | Средняя AP | SD | Скоринг, с |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| full_entity_matched | 65 536 | test | 3 | 0.3924 | 0.0077 | 1.31 |
| neighbor_root_matched | 65 536 | test | 3 | 0.3911 | 0.0209 | 0.98 |
| full_gnn | 65 536 | test | 2 | 0.3909 | 0.0031 | 2.40 |
| neighbor_only | 65 536 | test | 2 | 0.3767 | 0.0085 | 2.62 |
| full_gnn | 354 324 | test | 2 | 0.3965 | 0.0316 | 2.85 |
| full_entity_matched | 354 324 | test | 3 | 0.3837 | 0.0171 | 1.32 |
| neighbor_root_matched | 354 324 | test | 3 | 0.3732 | 0.0215 | 1.42 |
| neighbor_only | 354 324 | test | 2 | 0.3617 | 0.0205 | 2.72 |

## Абляция стабилизации графовой поправки

| Модель | Доступно меток | Период | Повторы | Средняя AP | SD | Скоринг, с |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| cat_correction_rare_no_clip | 65 536 | development_late | 1 | 0.4009 | — | — |
| cat_correction_rare_standard_initialization | 65 536 | development_late | 1 | 0.3934 | — | — |
| cat_correction_rare_no_penalty | 65 536 | development_late | 1 | 0.3929 | — | — |
| catboost_A | 65 536 | development_late | 1 | 0.3831 | — | — |
| catboost_A | 65 536 | test | 1 | 0.3542 | — | 3.09 |
| cat_correction_rare_standard_initialization | 65 536 | test | 1 | 0.3285 | — | 16.52 |
| cat_correction_rare_no_penalty | 65 536 | test | 1 | 0.3157 | — | 16.75 |
| cat_correction_rare_no_clip | 65 536 | test | 1 | 0.2861 | — | 16.75 |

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
| G2_neighbor_matches_weighted | 16 384 | development_late | 1 | 0.2880 | — | — |
| G2_neighbor_soft_k10 | 16 384 | development_late | 1 | 0.2875 | — | — |
| G2_neighbor_soft_k5 | 16 384 | development_late | 1 | 0.2872 | — | — |
| G2_neighbor_matches | 16 384 | development_late | 1 | 0.2857 | — | — |
| G2_neighbor_soft_k3 | 16 384 | development_late | 1 | 0.2857 | — | — |
| G2_neighbor_specificity_weighted | 16 384 | development_late | 1 | 0.2852 | — | — |
| G2_neighbor_specificity | 16 384 | development_late | 1 | 0.2848 | — | — |
| G2_neighbor_recent_weighted | 16 384 | development_late | 1 | 0.2836 | — | — |
| G2_neighbor_similarity_weighted | 16 384 | development_late | 1 | 0.2808 | — | — |

## Поиск по сходству транзакций

| Модель | Доступно меток | Период | Повторы | Средняя AP | SD | Скоринг, с |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| G5_lgb | 16 384 | development_late | 1 | 0.3682 | — | — |
| G5_neighbor | 16 384 | development_late | 1 | 0.2811 | — | — |
| G5_full | 16 384 | development_late | 1 | 0.2619 | — | — |

## Состояние очереди

- `completed` — 190
