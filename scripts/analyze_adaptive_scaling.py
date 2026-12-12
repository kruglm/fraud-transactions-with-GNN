"""Summarize within-week ranking for scaling and history controls on the reused test."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from pair_adaptive_graph_study import available, score_window
from fraudgnn.metrics import ranked_indices


MODEL_NAMES = {'catboost_raw', 'lightgbm_history', 'neighbor_only', 'full_gnn'}
FEATURE_MODELS = {'mlp_raw', 'G0_mlp', 'G2_mlp', 'G4_mlp'}


def key_concentration(rows):
    result = {'false_positives': len(rows)}
    for fields, label in ((['card1'], 'card'), (['card1', 'addr1'], 'card_address')):
        counts = rows.groupby(fields, dropna=True).size()
        result[label] = {'observed': int(counts.sum()), 'distinct': len(counts),
                         'largest_group': int(counts.max()) if len(counts) else 0}
    return result


def summarize(runs, transactions=None, feature_history=False):
    reference = None
    output = []
    cards, source_hash = None, None
    if transactions is not None:
        with transactions.open('rb') as stream:
            source_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
        cards = pd.read_csv(transactions, usecols=['TransactionID', 'TransactionDT', 'card1', 'addr1'])
        cards = cards.set_index('TransactionID', verify_integrity=True)
    phases = ('feature_confirm',) if feature_history else ('baseline', 'scale')
    models = FEATURE_MODELS if feature_history else MODEL_NAMES
    for (phase, budget, seed), group in available(runs, phases).items():
        if not models <= group.keys():
            continue
        meta, scores, digest = score_window(group, models, 'test')
        if reference is not None and not reference.equals(meta):
            raise ValueError('All comparisons must score the same test cohort')
        reference = meta
        times = meta.TransactionDT.to_numpy()
        weeks = (times-times.min()) // (7 * 86400)
        labels = meta.isFraud.to_numpy()
        ids = meta.TransactionID.to_numpy()
        if cards is not None:
            study_hash = group['neighbor_only'][0]['data_sha256']['train_transaction.csv']
            if source_hash != study_hash:
                raise ValueError('The card file must match the scaling study source')
            keys = cards.loc[ids]
            if not np.array_equal(keys.TransactionDT.to_numpy(), times):
                raise ValueError('Transaction times must match the scored cohort')
        for week in np.unique(weeks):
            included = weeks == week
            y = labels[included]
            for name, logits in scores.items():
                values = logits[included]
                fraud, legitimate = values[y == 1], values[y == 0]
                order = ranked_indices(values, ids[included])
                ranked = y[order]
                result = {'phase': phase, 'budget': budget, 'seed': seed, 'model': name,
                          'week': int(week)+1, 'targets': len(y), 'positives': int(y.sum()),
                          'average_precision': float(average_precision_score(y, values)) if y.any() else None,
                          'precision_at_100': float(ranked[:100].mean()),
                          'precision_at_500': float(ranked[:500].mean()),
                          'fraud_logit_median': float(np.median(fraud)) if len(fraud) else None,
                          'fraud_logit_p90': float(np.quantile(fraud, .90)) if len(fraud) else None,
                          'legitimate_logit_median': float(np.median(legitimate)) if len(legitimate) else None,
                          'legitimate_logit_p99': float(np.quantile(legitimate, .99)) if len(legitimate) else None,
                          'eval_ids_sha256': digest, 'status': 'exploratory'}
                if cards is not None and name == 'neighbor_only':
                    false_alerts = order[:100][ranked[:100] == 0]
                    result['false_alert_concentration_at_100'] = key_concentration(keys.iloc[included].iloc[false_alerts])
                output.append(result)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--feature-history', action='store_true', help='Compare MLP on raw fields and G0, G2, G4 aggregates')
    parser.add_argument('--transactions', type=Path, help='Official IEEE-CIS transaction CSV for aggregate card-key counts')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.feature_history and args.transactions:
        parser.error('Card-key concentrations apply to the Neighbor-only scaling controls')
    with threadpool_limits(limits=1):
        rows = summarize(args.runs, args.transactions, args.feature_history)
    if not rows:
        parser.error('No complete cohorts with aligned predictions')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix('.tmp')
    temporary.write_text(json.dumps(rows, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(args.out)
    print(f'Published {len(rows)} aggregate weekly comparisons', flush=True)


if __name__ == '__main__':
    main()
