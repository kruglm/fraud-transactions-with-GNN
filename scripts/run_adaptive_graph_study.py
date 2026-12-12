"""Run resumable experiments on changeable graph structure and fixed chronological cohorts."""

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'code')]

from fraudgnn.config import load_config, merge
from run import assignments


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def baseline_models(base):
    lock = ROOT / base['adaptive_study']['baseline_lock']
    final = read_json(lock)['finalists']
    catalog = base['experiment']['models']
    return {
        'catboost_raw': final['catboost'],
        'lightgbm_raw': catalog['lightgbm_raw'],
        'lightgbm_history': final['lgb_history'],
        'catboost_history': merge(final['catboost'], {'features': 'legacy'}),
        **{name: final[name] for name in ('best_mlp', 'root_only', 'entity_only', 'neighbor_only',
                                         'full_gnn', 'legacy_temporal', 'best_classical')},
    }


def job(phase, name, model, budget, seed, *, priority='P0', graph=None, depends=(), selector=None):
    family = {'baseline': 'H1', 'scale': 'H1', 'matched_messages': 'H1/H7', 'selectors': 'H4',
              'feature_confirm': 'H7', 'hybrids': 'H5/H6', 'crossfit': 'H5',
              'residual_ablation': 'H5', 'ensemble_control': 'H6'}.get(phase, 'H2/H3/H7')
    config = {'model': model, 'graph': graph}
    if phase in ('scale', 'matched_messages'):
        config['label_sampling'] = 'proportional'
    if selector is not None:
        config['selector'] = selector
    return {'id': f'{phase}/{budget}/{name}/seed_{seed}', 'phase': phase, 'model': name, 'hypothesis': family,
            'priority': priority, 'budget': budget, 'seed': seed,
            'dependencies': list(depends), 'configuration': config}


def graph_models(models, selector, fanout=10):
    settings = {'method': selector, 'fanout': fanout, 'hidden': 32}
    return {
        'lgb': merge(models['lightgbm_history'], {'features': 'same_edge'}),
        'cat': merge(models['catboost_history'], {'features': 'same_edge'}),
        'mlp': merge(models['best_mlp'], {'features': 'same_edge'}),
        **{role: merge(models[f'{role}_only' if role == 'neighbor' else 'full_gnn'],
                       {'model': {'adaptive_edges': settings}, 'features': 'raw'})
           for role in ('neighbor', 'full')},
    }


def graph_job(base, phase, kind, role, budget, seed, models, selector=None, priority='P0'):
    graph = base['adaptive_study']['graph_variants'][kind]
    selection = selector or {'G3': 'matches', 'G4': 'specificity', 'G5': 'similarity',
                             'G6': 'specificity'}.get(kind, 'recent')
    return job(phase, f'{kind}_{role}' if selector is None else f'{kind}_{role}_{selector}',
               graph_models(models, selection)[role], budget, seed, priority=priority,
               graph=graph, selector=selection)


def ablation_jobs(plan, models, seed):
    from fraudgnn.adaptive_graph import DEFAULT_COMPOSITES

    variants = (
        ('G1', 'degree_64', {'max_degree': 64}, 'recent'),
        ('G1', 'degree_2048', {'max_degree': 2048}, 'recent'),
        ('G1', 'min_degree_2', {'min_degree': 2}, 'recent'),
        ('G2', 'card_address', {'composites': [list(key) for key in DEFAULT_COMPOSITES if 'P_emaildomain' not in key]}, 'recent'),
        ('G2', 'device', {'composites': [list(key) for key in DEFAULT_COMPOSITES] + [['card1', 'DeviceInfo']]}, 'recent'),
        ('G3', 'matches_3', {'min_matches': 3}, 'matches'),
        ('G3', 'matches_4', {'min_matches': 4}, 'matches'),
        ('G4', 'matches', {}, 'matches'),
        ('G4', 'decay_72h', {'specificity_decay_hours': 72}, 'specificity'),
        ('G4', 'normalized', {'specificity_normalized': True}, 'specificity'),
        ('G5', 'distance_l2', {'similarity_metric': 'l2'}, 'similarity'),
        ('G6', 'no_similarity', {'similarity_cap': 0}, 'specificity'),
    )
    budget = plan['screen_budget']
    return [job('ablation', f'{kind}_lgb__{label}', graph_models(models, selector)['lgb'], budget, seed,
                graph=merge(plan['graph_variants'][kind], overrides), selector=selector,
                priority='P2' if kind == 'G5' else 'P1',
                depends=(f'{"similarity" if kind == "G5" else "screen"}/{budget}/{kind}_lgb/seed_{seed}',))
            for kind, label, overrides, selector in variants]


def arm_scores(output, phase, required, seed):
    values = {}
    for kind, role, budget in required:
        path = output / phase / str(budget) / f'{kind}_{role}' / f'seed_{seed}' / 'report.json'
        if not path.is_file():
            raise ValueError(f'Complete the development arm before selection: {path}')
        report = read_json(path)
        if report['test_status'] is not None or report['experiment']['phase'] != phase:
            raise ValueError(f'Final selection cannot access reused evaluation periods: {path}')
        value = report['windows']['development_late']['quality']['average_precision']
        if value is None:
            raise ValueError(f'Development AP is undefined: {path}')
        values[kind, role] = value
    return values


def freeze(output, name, contents):
    path = output / name
    if path.exists() and read_json(path) != contents:
        raise ValueError(f'Refusing to overwrite an existing validation selection: {path}')
    if not path.exists():
        write_json(path, contents)
    return contents


def screen_lock(base, output):
    plan = base['adaptive_study']
    if (output / 'screen_lock.json').is_file():
        return read_json(output / 'screen_lock.json')
    kinds = [kind for kind in plan['graph_variants'] if kind != 'G5']
    roles = ('lgb', 'neighbor', 'full')
    scores = arm_scores(output, 'screen', [(kind, role, plan['screen_budget']) for kind in kinds for role in roles],
                        plan['seeds'][0])
    groups = {kind: {role: scores[kind, role] for role in roles} for kind in kinds}
    candidates = [kind for kind in kinds if kind != 'G0']
    graph = max(candidates, key=lambda kind: (sum(groups[kind][role] - groups['G0'][role] for role in roles), kind))
    return freeze(output, 'screen_lock.json', {
        'criterion': 'Mean paired model AP improvement vs G0 on development_late (LGB, Neighbor-only and Full)',
        'winner': graph, 'scores': groups, 'controls': list(dict.fromkeys(('G0', 'G2', 'G4', graph))),
    })


def confirmation_lock(base, output):
    if (output / 'confirmation_lock.json').is_file():
        return read_json(output / 'confirmation_lock.json')
    plan = base['adaptive_study']
    roles = ('lgb', 'cat', 'mlp', 'neighbor', 'full')
    kinds = screen_lock(base, output)['controls']
    scores = arm_scores(output, 'controls', [(kind, role, 65536) for kind in kinds for role in roles], plan['seeds'][0])
    graph_roles = ('neighbor', 'full')
    graph_winner = max(kinds[1:], key=lambda kind: (sum(scores[kind, role] for role in graph_roles), kind))
    tree_winner = max(kinds[1:], key=lambda kind: (sum(scores[kind, role] for role in ('cat', 'lgb')), kind))
    return freeze(output, 'confirmation_lock.json', {
        'criterion': 'Best mean development_late AP by graph or tree family on 65536 labels',
        'graph_winner': graph_winner, 'tree_winner': tree_winner,
        'scores': {kind: {role: scores[kind, role] for role in roles} for kind in kinds},
    })


def jobs(base, phase, output):
    models = baseline_models(base)
    plan = base['adaptive_study']
    seed = plan['seeds'][0]
    if phase == 'baseline':
        return [job(phase, name, spec, 'full', seed) for name, spec in models.items()]
    if phase == 'scale':
        return [job(phase, name, models[name], budget, seed,
                    depends=(f'baseline/full/{name}/seed_{seed}',))
                for budget in plan['label_budgets'] for name in plan['scale_models']]
    if phase == 'matched_messages':
        references = {'neighbor_only': 'neighbor_root_matched', 'full_gnn': 'full_entity_matched'}
        experiments = []
        for budget in ('full', 65536):
            for repeat in plan['seeds']:
                for graph, control in references.items():
                    reused_stage = 'baseline' if budget == 'full' else 'scale'
                    reused = f'{reused_stage}/{budget}/{graph}/seed_{seed}'
                    if repeat != seed:
                        experiments.append(job(phase, graph, models[graph], budget, repeat, priority='P1'))
                    ablated = merge(models[graph], {'model': {'temporal_depth': 0}})
                    experiments.append(job(phase, control, ablated, budget, repeat, priority='P0' if repeat == seed else 'P1',
                                           depends=(reused,) if repeat == seed else (f'{phase}/{budget}/{graph}/seed_{repeat}',)))
        return experiments
    if phase in ('screen', 'similarity'):
        kinds = [kind for kind in plan['graph_variants'] if (kind == 'G5') == (phase == 'similarity')]
        return [graph_job(base, phase, kind, role, plan['screen_budget'], seed, models,
                          priority='P2' if kind == 'G5' else ('P1' if kind == 'G6' else 'P0'))
                for kind in kinds for role in ('lgb', 'neighbor', 'full')]
    if phase == 'ablation':
        return ablation_jobs(plan, models, seed)
    if phase == 'controls':
        return [graph_job(base, phase, kind, role, 65536, seed, models)
                for kind in screen_lock(base, output)['controls']
                for role in ('lgb', 'cat', 'mlp', 'neighbor', 'full')]
    if phase == 'feature_confirm':
        experiments = []
        for budget in (65536, 'full'):
            for repeat in plan['seeds']:
                experiments.append(job(phase, 'mlp_raw', models['best_mlp'], budget, repeat, priority='P1'))
                experiments.extend(graph_job(base, phase, kind, 'mlp', budget, repeat, models, priority='P1')
                                   for kind in ('G0', 'G2', 'G4'))
        return experiments
    if phase == 'selectors':
        kind = screen_lock(base, output)['winner']
        runs = [graph_job(base, phase, kind, 'neighbor', plan['screen_budget'], seed, models, method, 'P1')
                for method in ('recent', 'random', 'stratified_random', 'matches', 'specificity', 'similarity', 'soft')]
        for method in ('recent', 'matches', 'specificity', 'similarity'):
            weighted = graph_models(models, method)['neighbor']
            weighted['model']['adaptive_edges']['fixed_weights'] = True
            runs.append(job(phase, f'{kind}_neighbor_{method}_weighted', weighted, plan['screen_budget'], seed,
                            priority='P1', graph=plan['graph_variants'][kind], selector=method))
        return runs
    if phase == 'confirm':
        lock = confirmation_lock(base, output)
        graph_roles, tree_roles = ('neighbor', 'full'), ('lgb', 'cat')
        pairs = [('G0', role) for role in graph_roles + tree_roles]
        pairs += [(lock['graph_winner'], role) for role in graph_roles]
        pairs += [(lock['tree_winner'], role) for role in tree_roles]
        experiments = [graph_job(base, phase, kind, role, budget, repeat, models, priority='P1')
                       for budget in plan.get('confirm_budgets', [65536, 'full'])
                       for repeat in plan['seeds'] for kind, role in pairs]
        for spec in experiments:
            edges = spec['configuration']['model'].get('model', {}).get('adaptive_edges')
            if edges is not None:
                edges['cache_training_candidates'] = True
        return experiments
    if phase == 'hybrids':
        chosen = screen_lock(base, output)['winner']
        experiments = []
        for repeat in plan['seeds']:
            trial = job(phase, 'catboost_union', models['catboost_raw'], 65536, repeat)
            trial['configuration'].update(graph_winner=chosen, graphs=plan['graph_variants'],
                                          embedding_controls=repeat == seed)
            experiments.append(trial)
        return experiments
    if phase == 'crossfit':
        trial = job(phase, 'catboost_union', models['catboost_raw'], 65536, seed, priority='P2',
                    depends=(f'hybrids/65536/catboost_union/seed_{seed}',))
        trial['configuration'].update(graph_winner=confirmation_lock(base, output)['graph_winner'],
                                      graphs=plan['graph_variants'], embedding_controls=False)
        return [trial]
    if phase == 'residual_ablation':
        reference = f'hybrids/65536/catboost_union/seed_{seed}'
        trial = job(phase, 'catboost_A', models['catboost_raw'], 65536, seed, priority='P1', depends=(reference,))
        trial['configuration'].update(reference_trial=reference, graph_winner='G4', graphs=plan['graph_variants'])
        return [trial]
    if phase == 'ensemble_control':
        chosen = screen_lock(base, output)['winner']
        experiments = []
        for repeat in plan['seeds']:
            reference = f'hybrids/65536/catboost_union/seed_{repeat}'
            trial = job(phase, 'cat_stack_root_logistic', models['catboost_raw'], 65536, repeat,
                        priority='P1', depends=(reference,))
            trial['configuration'].update(reference_trial=reference, graph_winner=chosen)
            experiments.append(trial)
        return experiments
    raise ValueError(f'Unsupported phase: {phase}')


def queue_run(base, output, phase, limit, max_attempts, stop_starting=None, deadline=None):
    output.mkdir(parents=True, exist_ok=True)
    index = output / 'experiment_queue.json'
    records = read_json(index) if index.exists() else {}
    selected = jobs(base, phase, output)
    profile_hash = hashlib.sha256(json.dumps(base, sort_keys=True).encode()).hexdigest()
    for spec in selected:
        spec["profile_sha256"] = profile_hash
        identifier = spec['id']
        if identifier in records and records[identifier]['plan'] != spec:
            raise ValueError(f'Frozen experiment changed: {identifier}')
        records.setdefault(identifier, {'plan': spec, 'status': 'pending', 'attempts': 0})
    write_json(index, records)
    attempted = 0
    for spec in selected:
        identifier = spec['id']
        state = records[identifier]
        work = output / identifier
        done = work / 'report.json'
        if done.is_file():
            report = read_json(done)
            if report['experiment'] != spec:
                raise ValueError(f'Artifact has a different experiment plan: {identifier}')
            state.update(status='completed', ended_at=report['ended_at'], result=done.relative_to(output).as_posix())
            write_json(index, records)
            continue
        if state['status'] == 'completed':
            raise ValueError(f'Completed experiment lost its report: {identifier}')
        if any(records.get(key, {}).get('status') != 'completed' for key in spec['dependencies']):
            continue
        if state['attempts'] >= max_attempts or (limit is not None and attempted >= limit):
            continue
        if stop_starting is not None and time.time() >= stop_starting:
            state.update(status='skipped', ended_at=utc_now(), reason='Session stopped starting new trials.')
            write_json(index, records)
            continue
        if work.exists():
            work.rename(work.with_name(f'{work.name}.interrupted-{time.time_ns()}'))
        work.mkdir(parents=True)
        state.update(status='running', started_at=utc_now(), attempts=state['attempts'] + 1)
        state.pop('reason', None)
        write_json(index, records)
        attempted += 1
        (work / 'trial.yaml').write_text(yaml.safe_dump({'base': base, 'trial': spec}, sort_keys=False), encoding='utf-8')
        print(f'{state["started_at"]} {identifier} attempt {state["attempts"]}', flush=True)
        timeout = None if deadline is None else max(.1, deadline-time.time())
        timed_out = False
        with (work / 'run.log').open('w', encoding='utf-8') as log:
            try:
                result = subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()), '--worker', str(work)],
                                        cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=timeout).returncode
            except subprocess.TimeoutExpired:
                timed_out, result = True, None
        state['ended_at'] = utc_now()
        if timed_out and not done.is_file():
            state.update(status='skipped', reason='Session deadline reached during training. Trial can be resumed.')
            print(f'{identifier}: {state["reason"]}', flush=True)
        elif not done.is_file() or (result not in (0, None)):
            state.update(status='failed', reason=f'Worker exit {result}. See per-trial run.log.')
            print(f'{identifier}: {state["reason"]}', flush=True)
        else:
            state.update(status='completed', result=done.relative_to(output).as_posix())
            report = read_json(done)
            development = report['windows'].get('development_late')
            metrics = (development or report['model']['val'])['quality']
            print(f'{identifier}: {"development" if development else "exploratory validation"} '
                  f'AP {metrics["average_precision"]:.6f}', flush=True)
        write_json(index, records)


def assign_labels(study, budget, sampling='balanced'):
    import numpy as np

    full = budget == 'full'
    if not full and (not isinstance(budget, int) or budget < 2 or budget % 2):
        raise ValueError('The sampled label budget must be a positive even integer')
    halves = (study.a.rows('train'), study.b.rows('train'))
    rng = np.random.default_rng(42)
    if full:
        study.a_rows, study.b_rows = halves
    else:
        total = sum(map(len, halves))
        early = (budget * len(halves[0]) + total // 2) // total if sampling == 'proportional' else budget // 2
        counts = early, budget - early
        if any(not 0 < count <= len(rows) for rows, count in zip(halves, counts)):
            raise ValueError('Requested label budget does not fit the two chronological blocks')
        study.a_rows, study.b_rows = (np.sort(rng.permutation(rows)[:count]) for rows, count in zip(halves, counts))
    study.union_rows = np.concatenate((study.a_rows, study.b_rows))


def trial_config(base, spec):
    phase = spec['phase']
    exploratory = phase in ('baseline', 'scale', 'confirm', 'matched_messages', 'feature_confirm')
    cfg = merge(base, {'seed': spec['seed'], 'resolved_device': base['device'],
                       'evaluation': {'test': exploratory, 'fixed_finalists': [spec['model']]},
                       'experiment': {'phase': 'adaptive', 'selection_lock': None}})
    if not exploratory:
        cfg['data']['split']['boundaries'] = base['adaptive_study']['development_boundaries']
        if phase in ('screen', 'similarity', 'selectors'):
            epochs = base['adaptive_study']['screen_epochs']
            cfg['train'].update(epochs=epochs, early_stopping_min_epochs=min(4, epochs))
    cfg['experiment']['models'] = {spec['model']: spec['configuration']['model']}
    return cfg, exploratory


def graph_views(study, spec):
    import numpy as np

    from fraudgnn.adaptive_graph import AdaptiveGraphIndex, same_edge_history
    from fraudgnn.message_study import history_views

    settings = spec['configuration']['graph']
    selector = spec['configuration'].get('selector')
    model = spec['configuration']['model']
    feature_set = model.get('features', 'raw')
    dataset, base_graph = study.dataset, study.graph
    if settings is None:
        views, gate = history_views(dataset, base_graph, {feature_set}, collect_slices=False)
        return views, gate, None
    start = time.monotonic()
    graph = AdaptiveGraphIndex(dataset, base_graph, settings)
    study.graph, study.graph_s = graph, study.graph_s + (time.monotonic() - start)
    # Measure the bounded pool and actual hard budget on a fixed sample from
    # the training prefix. Detailed structural statistics are computed separately.
    sample = np.linspace(0, dataset.train_end - 1, min(dataset.train_end, 4096), dtype=np.int64)
    fanout = model.get('model', {}).get('adaptive_edges', {}).get('fanout', 10)
    all_counts, selected, matched = [], [], []
    start = time.monotonic()
    for pos in range(0, len(sample), 512):
        rows = sample[pos:pos + 512]
        pool = graph.candidate_edges(rows)
        picks = pool if selector == 'soft' else graph.candidate_edges(rows, select=selector, fanout=fanout)
        all_counts.extend(np.diff(pool.indptr))
        selected.extend(np.diff(picks.indptr))
        matched.extend(picks.matches)
    graph_stats = {'sample_roots': len(sample), 'pool_max': int(np.max(all_counts)),
                   'mean_unique_candidates': float(np.mean(all_counts)),
                   'mean_messages': float(np.mean(selected)), 'fraction_without_messages': float(np.mean(np.asarray(selected) == 0)),
                   'mean_single_field_matches': float(np.mean(matched)) if matched else None,
                   'sample_candidate_s': time.monotonic() - start}
    if feature_set != 'same_edge':
        return {'raw': (None, 0.)}, None, graph_stats
    keys = {'dataset': dataset.manifest['sha256'], 'fit_end': dataset.manifest['fit_end'],
            'rows': len(dataset.ids), 'graph': settings, 'selector': selector, 'fanout': fanout,
            'implementation': hashlib.sha256((ROOT / 'code/fraudgnn/adaptive_graph.py').read_bytes()).hexdigest()}
    name = hashlib.sha256(json.dumps(keys, sort_keys=True).encode()).hexdigest()
    cache = Path(study.config['data']['cache']) / 'adaptive_history'
    cache.mkdir(parents=True, exist_ok=True)
    matrix, metadata = cache / f'{name}.npy', cache / f'{name}.json'
    if matrix.is_file() and metadata.is_file():
        history = np.load(matrix, mmap_mode='r')
        details = read_json(metadata)
        cached = True
    else:
        start = time.monotonic()
        temporary = matrix.with_suffix('.partial')
        history, names = same_edge_history(dataset, graph, select=selector, fanout=fanout, out=temporary)
        temporary.replace(matrix)
        details = {'feature_names': names, 'feature_s': time.monotonic() - start}
        write_json(metadata, details)
        cached = False
    graph_stats.update(details, history_cache_hit=cached, history_cache_key=name)
    return {'same_edge': (history, details['feature_s'])}, None, graph_stats


def fit_soft_and_replay(study, name, model):
    dataset = study.dataset
    fitted, cfg, profile = study.fit_neural(name, dataset, model_overrides=model['model'],
                                          train_rows=study.union_rows, train_overrides=model.get('train'))
    profile['training_labels'] = len(study.union_rows)
    study.register(name, 'neural', study.neural_predictor(fitted, cfg, lambda: dataset), profile, 'union')
    for k in (3, 5, 10, 20):
        derived = merge(cfg, {'model': {'adaptive_edges': {'eval_top_k': k}}})
        predict = study.neural_predictor(fitted, derived, lambda: dataset)
        study.register(f'{name}_k{k}', 'inference_replay', predict, {
            **profile, 'checkpoint_source': name, 'inference_top_k': k,
        }, 'union')


def worker(work):
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits

    from fraudgnn.artifacts import PeakMemory, sample_manifest
    from fraudgnn.data import FILES
    from fraudgnn.hybrids import HybridStudy, prepare_stages
    from fraudgnn.message_study import run_models
    from fraudgnn.metrics import calibrated_probabilities, evaluate, evaluate_operating_points
    from fraudgnn.synthetic import generate
    from fraudgnn.training import (run_environment, time_bounds, validation_window_rows, checkpoint_validation_rows,
                                   write_run_metadata)

    payload = yaml.safe_load((work / 'trial.yaml').read_text(encoding='utf-8'))
    base, spec = payload['base'], payload['trial']
    if spec['phase'] in ('hybrids', 'crossfit', 'residual_ablation', 'ensemble_control'):
        from run_adaptive_hybrid_study import run_hybrid_trial

        run_hybrid_trial(work, base, spec)
        return
    name = spec['model']
    model = spec['configuration']['model']
    cfg, exploratory = trial_config(base, spec)
    source = Path(cfg['data']['path'])
    if cfg['data']['name'] == 'synthetic' and not all((source / file).exists() for file in FILES):
        generate(source)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(cfg['threads'])
    torch.use_deterministic_algorithms(cfg['deterministic'], warn_only=True)
    environment = run_environment(cfg, cfg['device'])
    write_run_metadata(work, cfg, environment)
    started = time.monotonic()
    with PeakMemory(gpu=cfg['device'] == 'cuda') as memory, threadpool_limits(limits=cfg['threads']):
        upstream, dataset, preprocessing = prepare_stages(cfg)
        study = HybridStudy(dataset, cfg, work, upstream)
        assign_labels(study, spec['budget'], spec['configuration'].get('label_sampling', 'balanced'))
        boundaries = ({'outer_early': (0.25, 0.5), 'outer_middle': (0.5, 0.75), 'outer_late': (0.75, 1.0)}
                      if exploratory else {'development_early': (0.25, 0.5), 'development_late': (0.5, 1.0)})
        window_limit = None if exploratory else cfg['adaptive_study']['development_targets']
        windows = {label: validation_window_rows(dataset, lower, upper, limit=window_limit)
                   for label, (lower, upper) in boundaries.items()}
        cohorts = {'train_A': study.a_rows, 'train_B': study.b_rows, 'train': study.union_rows,
                   'checkpoint': checkpoint_validation_rows(dataset, cfg), 'validation': study.val, **windows}
        if exploratory:
            cohorts['test'] = dataset.rows('test')
        manifest = sample_manifest(work, dataset, **cohorts)
        views, gate, graph_stats = graph_views(study, spec)
        if spec['phase'] == 'selectors' and spec['configuration']['selector'] == 'soft':
            fit_soft_and_replay(study, name, model)
        else:
            run_models(study, [name], views, gate)
        if exploratory:
            study.finalize()
        result = study.results[name]
        from fraudgnn.metrics import prediction_scores
        from pandas import read_csv

        def summarize(model_name, fitted):
            scores = prediction_scores(read_csv(work / f'{model_name}_val_predictions.csv.gz'))
            val = fitted['val']
            metrics = {}
            for label, rows in windows.items():
                positions = np.searchsorted(study.val, rows)
                if np.any(positions >= len(study.val)) or not np.array_equal(study.val[positions], rows):
                    raise ValueError(f'{label} is not contained in the saved validation cohort')
                values = scores[positions]
                y = dataset.labels[rows]
                quality = evaluate(y, values, val['threshold'], cfg['evaluation']['top_k'],
                                   calibrated_probabilities(values, val['calibration']), dataset.ids[rows])
                metrics[label] = {'quality': quality, 'recall_at_validation_precision': evaluate_operating_points(
                    y, values, val['operating_thresholds'])}
            return metrics

        metrics = summarize(name, result)
        replays = {model_name: {'model': fitted, 'windows': summarize(model_name, fitted)}
                   for model_name, fitted in study.results.items() if model_name != name}
    write_json(work / 'report.json', {'experiment': spec, 'model': result, 'windows': metrics,
               'dataset': dataset.manifest['dataset'], 'data_sha256': dataset.manifest['sha256'],
               'time_bounds': time_bounds(dataset), 'cohorts': manifest, 'environment': environment,
               'preprocessing': preprocessing, 'graph_build_s': study.graph_s, 'graph_statistics': graph_stats,
               'inference_replays': replays, 'peak_ram_bytes': memory.rss,
               'peak_cuda_bytes': memory.gpu, 'elapsed_s': time.monotonic() - started,
               'test_status': 'exploratory_reused_ieee_cis' if exploratory else None,
               'configuration_sha256': hashlib.sha256((work / 'config.yaml').read_bytes()).hexdigest(),
               'ended_at': utc_now()})


def timestamp(value):
    parsed = datetime.fromisoformat(value)
    if parsed.utcoffset() is None:
        raise argparse.ArgumentTypeError('A session time must include a timezone offset')
    return parsed.timestamp()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/adaptive_graph/profile.yaml')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--phase', choices=('baseline', 'scale', 'matched_messages', 'screen', 'similarity', 'ablation', 'controls',
                                             'selectors', 'confirm', 'feature_confirm', 'hybrids', 'crossfit',
                                             'residual_ablation', 'ensemble_control'),
                        default='baseline')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--max-attempts', type=int, default=2)
    parser.add_argument('--stop-starting', type=timestamp, metavar='ISO_TIME')
    parser.add_argument('--deadline', type=timestamp, metavar='ISO_TIME')
    parser.add_argument('--set', action='append', default=[])
    parser.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if not args.output or args.max_attempts < 1:
        parser.error('--output and positive --max-attempts are required')
    if args.deadline is not None and args.stop_starting is not None and args.deadline < args.stop_starting:
        parser.error('--deadline must follow --stop-starting')
    base = merge(load_config(args.config), assignments(args.set))
    from filelock import FileLock

    args.output.mkdir(parents=True, exist_ok=True)
    stop_starting = args.deadline if args.stop_starting is None else args.stop_starting
    with FileLock(str(args.output.resolve() / '.controller.lock'), timeout=0):
        queue_run(base, args.output.resolve(), args.phase, args.limit, args.max_attempts, stop_starting, args.deadline)


if __name__ == '__main__':
    main()
