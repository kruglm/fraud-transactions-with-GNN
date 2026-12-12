"""Summarize within-week ranking at fixed label budgets on the reused test."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from pair_adaptive_graph_study import available, score_window
from fraudgnn.metrics import ranked_indices


MODEL_NAMES = {'catboost_raw', 'lightgbm_history', 'neighbor_only', 'full_gnn'}


def summarize(runs):
    reference = None
    output = []
    for (phase, budget, seed), group in available(runs, ('baseline', 'scale')).items():
        if not MODEL_NAMES <= group.keys():
            continue
        meta, scores, digest = score_window(group, MODEL_NAMES, 'test')
        if reference is not None and not reference.equals(meta):
            raise ValueError('All scaling points must score the same test cohort')
        reference = meta
        times = meta.TransactionDT.to_numpy()
        weeks = (times-times.min()) // (7 * 86400)
        labels = meta.isFraud.to_numpy()
        ids = meta.TransactionID.to_numpy()
        for week in np.unique(weeks):
            included = weeks == week
            y = labels[included]
            for name, logits in scores.items():
                values = logits[included]
                fraud, legitimate = values[y == 1], values[y == 0]
                ranked = y[ranked_indices(values, ids[included])]
                output.append({'phase': phase, 'budget': budget, 'seed': seed, 'model': name,
                               'week': int(week)+1, 'targets': len(y), 'positives': int(y.sum()),
                               'average_precision': float(average_precision_score(y, values)) if y.any() else None,
                               'precision_at_100': float(ranked[:100].mean()),
                               'precision_at_500': float(ranked[:500].mean()),
                               'fraud_logit_median': float(np.median(fraud)) if len(fraud) else None,
                               'fraud_logit_p90': float(np.quantile(fraud, .90)) if len(fraud) else None,
                               'legitimate_logit_median': float(np.median(legitimate)) if len(legitimate) else None,
                               'legitimate_logit_p99': float(np.quantile(legitimate, .99)) if len(legitimate) else None,
                               'eval_ids_sha256': digest, 'status': 'exploratory'})
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        rows = summarize(args.runs)
    if not rows:
        parser.error('No complete scaling cohorts with aligned predictions')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix('.tmp')
    temporary.write_text(json.dumps(rows, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(args.out)
    print(f'Published {len(rows)} aggregate weekly scaling comparisons', flush=True)


if __name__ == '__main__':
    main()
