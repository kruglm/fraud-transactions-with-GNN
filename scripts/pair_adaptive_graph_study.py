"""Verify row-aligned scores and produce paired AP intervals without exporting row data."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))

from fraudgnn.metrics import paired_ap_effects, prediction_scores


META = ['TransactionID', 'TransactionDT', 'isFraud']
DEVELOPMENT = ('development_early', 'development_late')
OUTER = ('outer_early', 'outer_middle', 'outer_late', 'test')
HYBRID_PHASES = ('hybrids', 'crossfit', 'residual_ablation', 'ensemble_control')
DEVELOPMENT_PHASES = ('screen', 'controls', 'selectors', 'ablation', 'similarity')


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def available(runs, phase=None):
    grouped = {}
    for path in sorted(runs.rglob('report.json')):
        if '.interrupted-' in str(path):
            continue
        doc = load(path)
        plan = doc['experiment']
        comparison_source = phase and ((('ablation' in phase or 'similarity' in phase) and
                                        plan['phase'] in ('screen', 'similarity')) or
                                       ('matched_messages' in phase and plan['phase'] in ('baseline', 'scale')) or
                                       ('confirm' in phase and plan['phase'] == 'baseline') or
                                       (set(phase) & {'residual_ablation', 'ensemble_control'} and plan['phase'] == 'hybrids'))
        if plan['phase'] == 'audit' or (phase and plan['phase'] not in phase and not comparison_source):
            continue
        if path.parent.relative_to(runs).as_posix() != plan['id'] or doc['environment']['dirty']:
            raise ValueError(f'Unexpected trial provenance: {path}')
        models = [plan['model'], *doc.get('inference_replays', {})]
        key = plan['phase'], plan['budget'], plan['seed']
        group = grouped.setdefault(key, {})
        for name in models:
            if name in group:
                raise ValueError(f'Model {name} repeated within a comparison block')
            group[name] = (doc, path.parent)
    for (stage, budget, seed), group in grouped.items():
        if stage == 'residual_ablation':
            original = grouped.get(('hybrids', budget, seed), {})
            for name in ('catboost_union', 'cat_correction_rare'):
                if name in original:
                    group[name] = original[name]
        if stage == 'ensemble_control':
            original = grouped.get(('hybrids', budget, seed), {})
            for name in ('cat_stack_logistic', 'cat_ensemble_gnn', 'catboost_rare_history'):
                if name in original:
                    group[name] = original[name]
        if stage == 'matched_messages':
            source = 'baseline' if budget == 'full' else 'scale'
            reused = grouped.get((source, budget, seed), {})
            for name in ('neighbor_only', 'full_gnn'):
                if name in reused:
                    group.setdefault(name, reused[name])
        if stage == 'confirm' and budget == 'full':
            original = grouped.get(('baseline', budget, seed), {})
            for name in ('catboost_raw', 'lightgbm_raw'):
                if name in original:
                    group[name] = original[name]
        if stage not in ('ablation', 'similarity'):
            continue
        for name in list(group):
            reference = name.split('__', 1)[0] if stage == 'ablation' else name.replace('G5_', 'G0_', 1)
            original_phase = 'similarity' if stage == 'ablation' and reference.startswith('G5_') else 'screen'
            original = grouped.get((original_phase, budget, seed), {})
            if reference in original:
                group[reference] = original[reference]
    if phase:
        return {key: group for key, group in grouped.items() if key[0] in phase}
    return grouped


def pair_models(phase, names):
    if phase in ('baseline', 'scale'):
        baseline = [(name, ref) for ref in ('catboost_raw', 'root_only') for name in sorted(names)
                    if ref in names and name != ref and (ref == 'catboost_raw' or name in ('neighbor_only', 'full_gnn'))]
        history = [(f'{family}_history', f'{family}_raw') for family in ('catboost', 'lightgbm')
                   if {f'{family}_history', f'{family}_raw'} <= names]
        temporal = [(name, 'legacy_temporal') for name in ('neighbor_only', 'full_gnn')
                    if {name, 'legacy_temporal'} <= names]
        return baseline + history + temporal
    if phase == 'matched_messages':
        controls = [('neighbor_only', 'neighbor_root_matched'), ('full_gnn', 'full_entity_matched')]
        return [(name, ref) for name, ref in controls if {name, ref} <= names]
    if phase == 'feature_confirm':
        return [(name, ref) for name in ('G0_mlp', 'G2_mlp', 'G4_mlp') for ref in ('mlp_raw', 'G0_mlp')
                if name != ref and {name, ref} <= names]
    if phase in ('screen', 'controls', 'confirm', 'similarity'):
        topology = [(name, f'G0_{name.split("_", 1)[1]}') for name in sorted(names)
                    if '_' in name and not name.startswith('G0_') and f'G0_{name.split("_", 1)[1]}' in names]
        raw = {'cat': 'catboost_raw', 'lgb': 'lightgbm_raw'}
        return topology + [(name, raw[role]) for name in sorted(names) if phase == 'confirm' and '_' in name
                           and (role := name.split('_', 1)[1]) in raw and raw[role] in names]
    if phase == 'selectors':
        reference = next((name for name in sorted(names) if name.endswith('_recent')), None)
        controls = [(name, reference) for name in sorted(names) if reference and name != reference]
        reweights = [(name, unweighted) for name in sorted(names) if name.endswith('_weighted') and
                     (unweighted := name.removesuffix('_weighted')) in names and unweighted != reference]
        return controls + reweights
    if phase == 'ablation':
        return [(name, ref) for name in sorted(names) if '__' in name and
                (ref := name.split('__', 1)[0]) in names]
    if phase == 'hybrids':
        main = [(name, 'catboost_union') for name in sorted(names) if name != 'catboost_union' and 'catboost_union' in names]
        correction = [(name, ref) for name in sorted(names) if name.startswith('cat_correction_')
                      for ref in ('catboost_A', 'catboost_rare_history', 'cat_correction_mlp', 'cat_correction_history')
                      if ref in names and name != ref]
        components = [(name, 'cat_ensemble_gnn') for name in ('cat_blend_probability', 'cat_blend_logit', 'cat_stack_logistic')
                      if 'cat_ensemble_gnn' in names and name in names]
        strengthened = [(name, 'catboost_rare_history') for name in ('cat_blend_logit', 'cat_stack_logistic')
                        if {name, 'catboost_rare_history'} <= names]
        embeddings = [(name, ref) for name in sorted(names) if name.startswith('adaptembed_rare_')
                      for ref in (f'adaptembed_old_raw_{name.rsplit("_", 1)[1]}',
                                  f'adaptembed_mlp_raw_{name.rsplit("_", 1)[1]}', 'lightgbm_union')
                      if ref in names and (ref != 'lightgbm_union' or name.endswith('_lightgbm'))]
        return main + correction + components + strengthened + embeddings
    if phase == 'crossfit':
        return [(name, ref) for name in sorted(names) if name.startswith('cat_correction_crossfit_')
                for ref in ('catboost_union', 'cat_correction_crossfit_mlp') if ref in names and name != ref]
    if phase == 'residual_ablation':
        return [(name, ref) for name in sorted(names) if name.startswith('cat_correction_rare_')
                for ref in ('cat_correction_rare', 'catboost_union') if ref in names]
    if phase == 'ensemble_control':
        controls = [('cat_stack_logistic', 'cat_stack_root_logistic'), ('cat_ensemble_gnn', 'cat_ensemble_root'),
                    ('cat_stack_root_logistic', 'catboost_union'), ('cat_stack_root_logistic', 'catboost_rare_history')]
        return [(name, ref) for name, ref in controls if {name, ref} <= names]
    return []


def graph_interactions(phase, names):
    """Estimate whether topology has a different effect for neural and explicit history."""
    if phase not in ('screen', 'controls', 'confirm', 'similarity'):
        return {}
    graphs = sorted({name.split('_', 1)[0] for name in names} - {'G0'})
    effects = {}
    for kind in graphs:
        for role in ('neighbor', 'full'):
            for tree in ('lgb', 'cat'):
                new_gnn, old_gnn, new_tree, old_tree = f'{kind}_{role}', f'G0_{role}', f'{kind}_{tree}', f'G0_{tree}'
                if {new_gnn, old_gnn, new_tree, old_tree} <= names:
                    effects[(f'{new_gnn} − {old_gnn}', f'{new_tree} − {old_tree}')] = (
                        (new_gnn, 1), (old_gnn, -1), (new_tree, -1), (old_tree, 1))
    return effects


def score_window(group, names, window):
    reference_meta, scores = None, {}
    train, data = set(), set()
    public_id_hash = None
    for name in sorted(names):
        doc, directory = group[name]
        data.add(json.dumps(doc['data_sha256'], sort_keys=True))
        train.add(doc['cohorts']['train']['sha256_ordered_ids_int64_le'])
        cohort = doc['cohorts'][window]
        if public_id_hash not in (None, cohort['sha256_ordered_ids_int64_le']):
            raise ValueError(f'Cohort checksum differs for {name}')
        public_id_hash = cohort['sha256_ordered_ids_int64_le']
        raw_type = window if window == 'test' or (doc['experiment']['phase'] in HYBRID_PHASES
                                                     and window.startswith('outer_')) else 'val'
        frame = pd.read_csv(directory / f'{name}_{raw_type}_predictions.csv.gz')
        if window != 'test' or doc['experiment']['phase'] in HYBRID_PHASES:
            with np.load(directory / 'transaction_ids.npz', allow_pickle=False) as archive:
                ids = archive[window]
            index = pd.Index(frame.TransactionID)
            if not index.is_unique:
                raise ValueError(f'Duplicate transaction IDs for {name}')
            positions = index.get_indexer(ids)
            if (positions < 0).any() or (np.diff(positions) <= 0).any():
                raise ValueError(f'Cohort rows missing or out of order for {name}')
            frame = frame.iloc[positions].reset_index(drop=True)
        meta = frame[META]
        digest = hashlib.sha256(meta.TransactionID.to_numpy(dtype='<i8').tobytes()).hexdigest()
        if (digest != public_id_hash or len(meta) != cohort['n_unique']
                or int(meta.isFraud.sum()) != cohort['n_positive']):
            raise ValueError(f'Row metadata differs from the frozen cohort for {name}')
        if reference_meta is None:
            reference_meta = meta
        elif not reference_meta.equals(meta):
            raise ValueError(f'Nonpaired timestamps or labels for {name}')
        scores[name] = prediction_scores(frame)
    if len(train) != 1 or len(data) != 1:
        raise ValueError(f'Unequal available training labels or source data in {window}')
    return reference_meta, scores, public_id_hash


def block(group, key, repeats, widths):
    phase, budget, seed = key
    comparators = pair_models(phase, set(group))
    if not comparators:
        return []
    contrasts = {pair: ((pair[0], 1), (pair[1], -1)) for pair in comparators}
    contrasts.update(graph_interactions(phase, set(group)))
    names = {name for terms in contrasts.values() for name, _ in terms}
    development = phase in DEVELOPMENT_PHASES
    requested = [window for window in (DEVELOPMENT if development else OUTER)
                 if all(window in group[name][0]['cohorts'] for name in names)]
    rows = []
    for window in requested:
        meta, scores, hash_ids = score_window(group, names, window)
        for days in widths:
            results = paired_ap_effects(meta.isFraud.to_numpy(), scores, contrasts, meta.TransactionDT.to_numpy(),
                                        days * 86400, repeats, seed)
            for (name, ref), values in results.items():
                rows.append({'phase': phase, 'budget': budget, 'seed': seed, 'window': window,
                             'status': 'exploratory' if window in OUTER else 'development',
                             'model': name, 'reference': ref, 'targets': len(meta),
                             'terms': contrasts[name, ref],
                             'positive': int(meta.isFraud.sum()), 'eval_ids_sha256': hash_ids,
                             'block_days': days, **values})
    return rows


def seed_average(grouped, seeds, comparisons, repeats, widths):
    """Use common time blocks to form an interval for the mean of fixed-seed effects."""
    rows = []
    for phase, budget in dict.fromkeys((phase, budget) for phase, budget, _ in grouped):
        groups = [grouped.get((phase, budget, seed), {}) for seed in seeds]
        pairs = set.intersection(*(set(pair_models(phase, set(group))) for group in groups))
        if comparisons:
            pairs.intersection_update(comparisons)
        if not pairs:
            continue
        names = {name for pair in pairs for name in pair}
        documents = [group[name][0] for group in groups for name in names]
        if len({doc['cohorts']['train']['sha256_ordered_ids_int64_le'] for doc in documents}) != 1 or any(
                doc['data_sha256'] != documents[0]['data_sha256'] for doc in documents):
            raise ValueError(f'Seed averaging requires common training IDs and data in {phase}/{budget}')
        windows = DEVELOPMENT if phase in DEVELOPMENT_PHASES else OUTER
        effects = {pair: [(f'{name}@{seed}', sign / len(seeds))
                          for seed in seeds for name, sign in ((pair[0], 1), (pair[1], -1))]
                   for pair in sorted(pairs)}
        for window in windows:
            if not all(window in doc['cohorts'] for doc in documents):
                continue
            reference, pooled, hash_ids = None, {}, None
            for seed, group in zip(seeds, groups):
                meta, scores, digest = score_window(group, names, window)
                if reference is not None and (digest != hash_ids or not reference.equals(meta)):
                    raise ValueError(f'Seed averaging requires aligned evaluation rows in {phase}/{budget}/{window}')
                reference, hash_ids = meta, digest
                pooled.update({f'{name}@{seed}': score for name, score in scores.items()})
            labels = reference.isFraud.to_numpy()
            for days in widths:
                values = paired_ap_effects(labels, pooled, effects, reference.TransactionDT.to_numpy(),
                                           days * 86400, repeats, 42)
                for (name, ref), estimate in values.items():
                    rows.append({'phase': phase, 'budget': budget, 'training_seeds': list(seeds), 'window': window,
                                 'status': 'exploratory' if window in OUTER else 'development',
                                 'model': name, 'reference': ref, 'targets': len(labels),
                                 'positive': int(labels.sum()), 'eval_ids_sha256': hash_ids,
                                 'block_days': days, **estimate})
        print(f'Checked {phase}/{budget} across seeds {seeds}: {len(rows)} aggregate comparisons so far', flush=True)
    return rows


def scaling_growth(grouped, repeats, widths):
    """Assess how much the graph--CatBoost gap changes between the end budgets."""
    names = ('catboost_raw', 'neighbor_only', 'full_gnn', 'lightgbm_history')
    full_key = ('baseline', 'full', 42)
    if full_key not in grouped:
        return []
    full = grouped[full_key]
    subsets = sorted(key for key, group in grouped.items() if key[0] == 'scale' and key[2] == 42
                     and set(names) <= group.keys())
    if not subsets or not set(names) <= full.keys():
        return []
    low_key = subsets[0]
    low = grouped[low_key]
    # Keep sizes distinct even though both estimates use the same test cohort.
    data = {json.dumps(arms[name][0]['data_sha256'], sort_keys=True) for arms in (full, low) for name in names}
    if len(data) != 1:
        raise ValueError('Scaling budgets must use the same source data')
    preceding_ids = np.empty(0, dtype=np.int64)
    for key in (*subsets, full_key):
        _, directory = grouped[key]['catboost_raw']
        with np.load(directory / 'transaction_ids.npz', allow_pickle=False) as archive:
            ids = archive['train']
        if not np.isin(preceding_ids, ids).all():
            raise ValueError(f'Scaling training cohorts must be nested at {key}')
        preceding_ids = ids
    output = []
    low_budget = low_key[1]
    for window in OUTER:
        first, first_scores, digest = score_window(low, names, window)
        last, last_scores, last_digest = score_window(full, names, window)
        if digest != last_digest or not first.equals(last):
            raise ValueError(f'Scaling test targets or labels differ in {window}')
        scores = {f'{name}@{budget}': score for budget, source in ((low_budget, first_scores), ('full', last_scores))
                  for name, score in source.items()}
        effects = {(f'{name} − catboost_raw@full', f'{name} − catboost_raw@{low_budget}'):
                   ((f'{name}@full', 1), ('catboost_raw@full', -1),
                    (f'{name}@{low_budget}', -1), (f'catboost_raw@{low_budget}', 1))
                   for name in names if name != 'catboost_raw'}
        for days in widths:
            estimates = paired_ap_effects(first.isFraud.to_numpy(), scores, effects, first.TransactionDT.to_numpy(),
                                          days * 86400, repeats, 42)
            for (name, ref), values in estimates.items():
                output.append({'phase': 'scale_growth', 'budget': 'full', 'seed': 42, 'window': window,
                               'status': 'exploratory', 'model': name, 'reference': ref, 'targets': len(first),
                               'terms': effects[name, ref], 'positive': int(first.isFraud.sum()),
                               'eval_ids_sha256': digest, 'block_days': days, **values})
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--phase', nargs='+')
    parser.add_argument('--repeats', type=int, default=5000)
    parser.add_argument('--block-days', type=float, nargs='+', default=[1., 7.])
    parser.add_argument('--average-seeds', type=int, nargs='+', help='Estimate the mean effect for these fixed seeds')
    parser.add_argument('--comparison', nargs=2, action='append', metavar=('MODEL', 'REFERENCE'),
                        help='Limit seed averaging to these ordered model pairs')
    args = parser.parse_args()
    if args.repeats < 1 or any(not np.isfinite(day) or day <= 0 for day in args.block_days):
        parser.error('Positive repeats and block lengths are required')
    if args.average_seeds is not None and (len(args.average_seeds) < 2 or
                                          len(set(args.average_seeds)) != len(args.average_seeds)):
        parser.error('Seed averaging requires at least two distinct seeds')
    if args.comparison and args.average_seeds is None:
        parser.error('--comparison requires --average-seeds')
    with threadpool_limits(limits=2):
        grouped = available(args.runs, args.phase)
        if args.average_seeds is None:
            rows = []
            for key, group in grouped.items():
                rows.extend(block(group, key, args.repeats, args.block_days))
                print(f'Checked {key}: {len(rows)} aggregate comparisons so far', flush=True)
            rows.extend(scaling_growth(grouped, args.repeats, args.block_days))
        else:
            rows = seed_average(grouped, sorted(args.average_seeds), set(map(tuple, args.comparison or ())),
                                args.repeats, args.block_days)
    if not rows:
        parser.error('There were no paired completed predictions')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + '.tmp')
    tmp.write_text(json.dumps(rows, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(args.out)


if __name__ == '__main__':
    main()
