# Internal technical review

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
