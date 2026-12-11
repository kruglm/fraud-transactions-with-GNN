# Course figures

The figures use a shared palette and vector PDF exports for the article and Beamer. The main figure also has a raster companion for the repository README. Reproduce the figures from the public aggregates with [generate_course_figures.py](../scripts/generate_course_figures.py).

| Figure | What it shows |
| --- | --- |
| [Causal comparison](causal_method.pdf) | The same chronological history supplies explicit aggregates and temporal messages. Common fields, labels and scoring windows make the results comparable. |
| [Typed graph](typed_history.pdf) | Two of the transaction–entity relation types and the temporal direction of eligible events. |
| [Neighborhood encoder](neighborhood_encoder.pdf) | The shared root path, weighted historical aggregation and optional entity tables. |
| [Chronological protocol](time_protocol_en.pdf) · [Russian version](time_protocol.pdf) | The 60/20/20 split and the use of distinct validation windows for selection and evaluation. |
| [Aggregation comparison](stage_b_aggregation.pdf) · [Model comparison](stage_b_comparison.pdf) | Three-seed means and sample standard deviations from the early validation window of stage B. |
| [Quality and inference cost](stage_b_cost.pdf) | Mean AP and elapsed scoring time for the stage-B shortlist on the same validation cohort. |
| [Width, parameter count and fanout](stage_a_sweeps.pdf) | Controlled width and first-hop fanout sweeps in stage A with 16,384 labels and seed 42. |
| [Nested label budgets](temporal_label_budget.pdf) | Exploratory test AP across three shared seeds at four label budgets in the earlier temporal-message series. |
| [Historic alert overlap](historical_alerts.pdf) | Shared and model-specific fraud detections among 100 alerts per model. The source protocol uses the exploratory IEEE-CIS test. |
| [Final model comparison](stage_c_ap.pdf) · [Final Pareto plot](stage_c_cost.pdf) | Five-seed means on the common exploratory test with 65,536 matched training labels. |
| [Final error by degree](stage_c_error.pdf) · [Final error by test week](stage_c_weekly.pdf) | Paired AP differences between Neighbor-only and matched Root-only on identical transactions. Weekly labels retain the original seven-day offsets, with fraud and total counts below each tick. |

[Stage-B data and configurations](../results/architecture_search/README.md) · [Earlier temporal-message series](../results/message_passing/README.md) · [Slide builds](../slides/README.md)
