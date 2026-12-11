# Locked architecture evaluation

Generated from the validated Stage C score, provenance, cohort and one-day bootstrap tables.
AP is the mean and sample standard deviation over seeds 42–46. The reused test is exploratory.

| Window | Rows | Fraud labels | Mean paired AP change | Positive seeds | Intervals below zero |
| --- | ---: | ---: | ---: | ---: | ---: |
| Holdout 1 | 29,527 | 1,025 | -0.0037 | 2/5 | 2/5 |
| Holdout 2 | 29,527 | 1,036 | -0.0032 | 2/5 | 1/5 |
| Test | 118,108 | 4,064 | -0.0083 | 1/5 | 3/5 |

The primary pair is Neighbor-only minus matched Root-only, using common transaction IDs.
With matched entity embeddings and historical counts, adding messages changed mean AP by 0.0058, 0.0109 and -0.0070 on the same three windows.

| Model | Holdout 1 AP | Holdout 2 AP | Exploratory test AP | Fit (s) | Score (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Neighbor-only | 0.5104 ± 0.0090 | 0.3413 ± 0.0172 | 0.3683 ± 0.0154 | 35.20 | 3.61 |
| Matched Root-only | 0.5141 ± 0.0081 | 0.3445 ± 0.0059 | 0.3765 ± 0.0125 | 14.67 | 1.32 |
| Matched Entity-only | 0.5200 ± 0.0077 | 0.3532 ± 0.0137 | 0.3805 ± 0.0099 | 24.11 | 2.04 |
| Matched Full GNN | 0.5258 ± 0.0053 | 0.3641 ± 0.0060 | 0.3735 ± 0.0107 | 40.74 | 4.34 |
| Tuned Root-only | 0.5157 ± 0.0188 | 0.3517 ± 0.0143 | 0.3776 ± 0.0275 | 13.71 | 1.40 |
| Tuned Entity-only | 0.5198 ± 0.0103 | 0.3571 ± 0.0083 | 0.3832 ± 0.0097 | 19.48 | 1.79 |
| Tuned Full GNN | 0.5215 ± 0.0087 | 0.3694 ± 0.0033 | 0.3884 ± 0.0136 | 37.56 | 4.04 |
| Relational GraphConv | 0.5138 ± 0.0100 | 0.3518 ± 0.0102 | 0.3511 ± 0.0462 | 172.40 | 21.77 |
| Legacy TemporalRelationNet | 0.5163 ± 0.0090 | 0.3572 ± 0.0156 | 0.3837 ± 0.0094 | 174.07 | 9.27 |
| MLP | 0.5310 ± 0.0031 | 0.3602 ± 0.0120 | 0.3853 ± 0.0073 | 11.29 | 1.16 |
| Size-matched Root-only | 0.5104 ± 0.0079 | 0.3454 ± 0.0155 | 0.3693 ± 0.0203 | 14.80 | 1.27 |
| LightGBM + history | 0.5721 ± 0.0019 | 0.4123 ± 0.0074 | 0.4105 ± 0.0079 | 15.41 | 2.28 |
| CatBoost | 0.6103 ± 0.0084 | 0.4530 ± 0.0123 | 0.4533 ± 0.0030 | 132.97 | 2.36 |

Time columns are means over the five seeds. The test-scoring time covers the full window.

[Finalist metrics](finalists.csv) · [Paired changes](paired_differences.csv) · [Block intervals](block_intervals.csv) · [Error subgroups](subgroups.csv) · [Cohort provenance](manifest.json)
