"""Summarize paired score changes and alert overlap without exposing transaction rows."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from pair_adaptive_graph_study import OUTER, available, score_window
from fraudgnn.metrics import ranked_indices


COMPARISONS = (
    ('cat_correction_mlp', 'catboost_A'),
    ('cat_correction_history', 'catboost_A'),
    ('cat_correction_old', 'catboost_A'),
    ('cat_correction_compound', 'catboost_A'),
    ('cat_correction_rare', 'catboost_A'),
    ('cat_correction_rare_w05', 'catboost_A'),
    ('cat_correction_learned', 'catboost_A'),
    ('cat_ensemble_gnn', 'catboost_union'),
    ('cat_stack_logistic', 'catboost_union'),
    ('cat_blend_logit', 'catboost_union'),
    ('catboost_rare_history', 'catboost_union'),
)
ROOT_COMPARISONS = (
    ('cat_stack_logistic', 'cat_stack_root_logistic'),
    ('cat_ensemble_gnn', 'cat_ensemble_root'),
    ('cat_stack_root_logistic', 'catboost_union'),
)
RANK_BOUNDARIES = (100, 500, 1000, 5000, 20000)


def alert_overlap(labels, left, right, cap):
    left, right = left[:cap], right[:cap]
    shared = np.intersect1d(left, right, assume_unique=True)
    shared_positive = int(labels[shared].sum())
    left_positive, right_positive = int(labels[left].sum()), int(labels[right].sum())
    return {'alerts_per_model': len(left), 'shared_alerts': len(shared), 'shared_fraud': shared_positive,
            'model_fraud': left_positive, 'reference_fraud': right_positive,
            'model_only_fraud': left_positive-shared_positive, 'reference_only_fraud': right_positive-shared_positive}


def rank_ap_contributions(labels, scores, order):
    """Partition AP by the end rank of each distinct score threshold."""
    if not len(order):
        return []
    ordered_scores = scores[order]
    ends = np.r_[np.flatnonzero(np.diff(ordered_scores)), len(order) - 1]
    hits = np.cumsum(labels[order])[ends]
    contributions = (hits / (ends + 1)) * (np.diff(hits, prepend=0) / max(1, hits[-1]))
    upper = [edge for edge in RANK_BOUNDARIES if edge < len(order)] + [len(order)]
    prefix = np.searchsorted(ends + 1, upper, side='right')
    return [(lo + 1, hi, float(contributions[start:stop].sum()))
            for lo, hi, start, stop in zip([0, *upper[:-1]], upper, np.r_[0, prefix[:-1]], prefix)]


def residual_distribution(labels, difference):
    distributions = {}
    for value, name in ((0, 'legitimate'), (1, 'fraud')):
        changes = difference[labels == value]
        if len(changes):
            distributions[name] = {'median': float(np.median(changes)), 'mean': float(changes.mean()),
                                   'p10_p90': np.quantile(changes, [.1, .9]).tolist(),
                                   'fraction_increased': float(np.mean(changes > 0))}
    return distributions


def coefficient_sensitivity(labels, base, correction, selection):
    coefficient = selection['selected']['coefficient']
    if coefficient == 0:
        return []
    delta = (correction-base)/coefficient
    result = []
    for entry in selection['coefficient_grid']:
        value = entry['coefficient']
        chosen = value == coefficient
        scores = correction if chosen else base + value*delta
        result.append({'coefficient': value, 'average_precision': float(average_precision_score(labels, scores)),
                       'frozen_choice': chosen})
    return result


def summarize(group, phase, budget, seed):
    requested = ROOT_COMPARISONS if phase == 'ensemble_control' else COMPARISONS
    comparisons = [(model, reference) for model, reference in requested if {model, reference} <= group.keys()]
    if not comparisons:
        return []
    variants = {}
    if phase == 'hybrids':
        lock = group['catboost_union'][1] / 'hybrid_lock.json'
        variants = json.loads(lock.read_text(encoding='utf-8'))['selection']['variants']
    names = {name for pair in comparisons for name in pair}
    output = []
    for window in ('development_late', *OUTER):
        if not all(window in group[name][0]['cohorts'] for name in names):
            continue
        meta, scores, cohort_hash = score_window(group, names, window)
        labels = meta.isFraud.to_numpy()
        ordered = {name: ranked_indices(values, meta.TransactionID.to_numpy()) for name, values in scores.items()}
        if phase == 'ensemble_control':
            contributions = {name: rank_ap_contributions(labels, values, ordered[name])
                             for name, values in scores.items()}
        for model, reference in comparisons:
            row = {'phase': phase, 'model': model, 'reference': reference, 'budget': budget, 'seed': seed,
                   'window': window, 'status': 'exploratory' if window in OUTER else 'development',
                   'targets': len(meta), 'fraud': int(labels.sum()), 'eval_ids_sha256': cohort_hash,
                   'top_k': {str(k): alert_overlap(labels, ordered[model], ordered[reference], k)
                             for k in (100, 500, 1000)}}
            if model.startswith('cat_correction_'):
                row['logit_change'] = residual_distribution(labels, scores[model]-scores[reference])
                if model in variants:
                    row['lambda_sensitivity'] = coefficient_sensitivity(labels, scores[reference], scores[model],
                                                                        variants[model])
            if phase == 'ensemble_control':
                row['ap_by_rank_range'] = [
                    {'rank_start': lo, 'rank_end': hi, 'model_ap_contribution': left,
                     'reference_ap_contribution': right, 'ap_delta': left - right}
                    for (lo, hi, left), (_, _, right) in zip(contributions[model], contributions[reference])]
            output.append(row)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--phase', choices=('hybrids', 'ensemble_control'), default='hybrids')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    rows = []
    with threadpool_limits(limits=1):
        for (phase, budget, seed), group in available(args.runs, (args.phase,)).items():
            rows.extend(summarize(group, phase, budget, seed))
    if not rows:
        parser.error('No completed paired hybrid predictions are available')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix('.tmp')
    temp.write_text(json.dumps(rows, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(args.out)
    print(f'Published {len(rows)} aggregate error diagnostics', flush=True)


if __name__ == '__main__':
    main()
