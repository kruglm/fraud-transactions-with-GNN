"""Fit A→B hybrids and score the fixed outer windows after development selection."""

from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import time

import numpy as np
import torch
from pandas import read_csv
from threadpoolctl import threadpool_limits

from fraudgnn.adaptive_graph import AdaptiveGraphIndex
from fraudgnn.adaptive_hybrids import AdaptiveHybrids, run_adaptive_hybrids
from fraudgnn.artifacts import PeakMemory, sample_manifest
from fraudgnn.config import merge
from fraudgnn.data import FILES
from fraudgnn.hybrids import HybridStudy, prepare_stages
from fraudgnn.message_study import run_models
from fraudgnn.metrics import calibrated_probabilities, evaluate, evaluate_operating_points, prediction_scores
from fraudgnn.synthetic import generate
from fraudgnn.training import (_write_predictions, checkpoint_validation_rows, run_environment,
                               time_bounds, validation_window_rows, write_run_metadata)
from run_adaptive_graph_study import assign_labels, baseline_models, graph_models, graph_views, read_json, write_json


def outer_windows(dataset):
    start = dataset.manifest['splits']['test'][0]
    stop = len(dataset.ids)
    cuts = [start]
    for fraction in (0.7, 0.75, 0.8):
        boundary = dataset.times[int(stop * fraction)]
        cuts.append(int(np.searchsorted(dataset.times, boundary, side='left')))
    cuts.append(stop)
    if cuts != sorted(set(cuts)):
        raise ValueError('The hybrid protocol must preserve all fixed outer time windows')
    return {name: np.arange(lo, hi, dtype=np.int64)
            for name, lo, hi in zip(('outer_early', 'outer_middle', 'outer_late', 'test'), cuts, cuts[1:])}


def per_window(study, work, name, model, inner, outer):
    ds, val = study.dataset, model['val']
    saved = prediction_scores(read_csv(work / f'{name}_val_predictions.csv.gz'))
    info = {}
    for label, rows in inner.items():
        positions = np.searchsorted(study.val, rows)
        if np.any(positions >= len(study.val)) or not np.array_equal(study.val[positions], rows):
            raise ValueError(f'{label} is not contained in the saved validation cohort')
        logits, targets = saved[positions], ds.labels[rows]
        scores = calibrated_probabilities(logits, val['calibration'])
        info[label] = {'quality': evaluate(targets, logits, val['threshold'],
                       study.config['evaluation']['top_k'], scores, ds.ids[rows]),
                       'recall_at_validation_precision': evaluate_operating_points(targets, logits,
                                                                                    val['operating_thresholds'])}
    for label, rows in outer.items():
        logits, result = study._evaluate(rows, study.predictors[name], val)
        probability = calibrated_probabilities(logits, val['calibration'])
        _write_predictions(work / f'{name}_{label}_predictions.csv.gz', ds, rows, logits, probability)
        if label == 'test':
            model['test'] = result
        else:
            info[label] = result
    return info


def fit_crossfit(study, trial, models, development):
    kind = trial['graph_winner']
    start = time.monotonic()
    graph = AdaptiveGraphIndex(study.dataset, study.graph, trial['graphs'][kind])
    study.graph_s += time.monotonic() - start
    selection = {'G3': 'matches', 'G4': 'specificity', 'G6': 'specificity'}.get(kind, 'recent')
    role = graph_models(models, selection)['neighbor']['model']
    run_adaptive_hybrids(study, {kind.lower(): (graph, role)}, development_rows=development,
                         settings={'crossfit': True})


def fit_ablation(study, trial, models, development, manifest):
    reference = trial['reference_trial']
    previous = study.output.parents[3] / reference
    original = read_json(previous / 'report.json')
    if original['experiment']['id'] != reference or original['cohorts'] != manifest:
        raise ValueError('The residual ablation must use the exact available and scored labels of its reference')
    if original['data_sha256'] != study.dataset.manifest['sha256']:
        raise ValueError('The reference CatBoost was trained on different source data')
    start = time.monotonic()
    rare = AdaptiveGraphIndex(study.dataset, study.graph, trial['graphs']['G4'])
    study.graph_s += time.monotonic() - start
    model = graph_models(models, 'specificity')['neighbor']['model']
    fit = AdaptiveHybrids(study, {'rare': (rare, model)}, None, development, None, None, {})
    training = original['inference_replays']['catboost_A']['model']['training']
    fit.run_stability_ablation(previous/'catboost_A.pkl', reference, training)


def fit_sequential(study, trial, models, development):
    old, dataset = study.graph, study.dataset
    # G4 aggregates match the hard rarity-selected edges precisely.
    extra = {'configuration': {'model': graph_models(models, 'specificity')['cat'],
                               'graph': trial['graphs']['G4'], 'selector': 'specificity'}}
    views, _, structure = graph_views(study, extra)
    history = views['same_edge'][0]
    rarity = study.graph
    study.graph = old
    compound = AdaptiveGraphIndex(dataset, old, trial['graphs']['G2'])
    adaptive = AdaptiveGraphIndex(dataset, old, trial['graphs'][trial['graph_winner']])
    variants = {'old': (old, models['neighbor_only']['model']),
                'compound': (compound, graph_models(models, 'recent')['neighbor']['model']),
                'rare': (rarity, graph_models(models, 'specificity')['neighbor']['model']),
                'learned': (adaptive, graph_models(models, 'soft')['neighbor']['model'])}
    settings = {'gate_variant': 'rare', 'ensemble_graph': 'learned', 'cascade': True, 'moderate_for': ['rare']}
    if trial['embedding_controls']:
        settings.update(embedding_variants={'rare': ['catboost', 'lightgbm'], 'old': ['catboost', 'lightgbm'],
                                            'mlp': ['catboost'], 'entity': ['catboost']},
                        embedding_features={'rare': ['raw', 'embedding_only', 'raw_logit', 'raw_history'],
                                            'old': ['raw'], 'mlp': ['raw'], 'entity': ['raw']})
    run_adaptive_hybrids(study, variants, history, development_rows=development,
                         gate_features=(history[:, :7], list(structure['feature_names'][:7])), settings=settings)
    # Strong controls see the exact same label union and the graph-derived historical aggregates.
    study.config['experiment']['models'].update({
        'catboost_rare_history': graph_models(models, 'specificity')['cat'],
        'lightgbm_rare_history': graph_models(models, 'specificity')['lgb'],
        'lightgbm_union': models['lightgbm_raw'],
    })
    run_models(study, ['catboost_rare_history', 'lightgbm_rare_history', 'lightgbm_union'],
               views | {'raw': (None, 0.)}, None)
    return structure


def run_hybrid_trial(work, base, spec):
    trial = spec['configuration']
    models = baseline_models(base)
    cb_spec = trial['model']
    cfg = merge(base, {'seed': spec['seed'], 'resolved_device': base['device'],
                       'data': {'split': {'boundaries': [0.48, 0.6, 1.0]}},
                       'train': {'epochs': 14, 'early_stopping_min_epochs': 6},
                       'experiment': {'phase': 'adaptive', 'selection_lock': None,
                                      'discard_screening_predictors': False,
                                      'models': {'catboost_raw': cb_spec}},
                       'evaluation': {'max_targets': None, 'test': False}})
    source = Path(cfg['data']['path'])
    if cfg['data']['name'] == 'synthetic' and not all((source / file).exists() for file in FILES):
        generate(source)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(cfg['threads'])
    torch.use_deterministic_algorithms(cfg['deterministic'], warn_only=True)
    environment = run_environment(cfg, cfg['device'])
    write_run_metadata(work, cfg, environment)
    start = time.monotonic()
    with PeakMemory(gpu=cfg['device'] == 'cuda') as memory, threadpool_limits(limits=cfg['threads']):
        upstream, dataset, preprocessing = prepare_stages(cfg)
        study = HybridStudy(dataset, cfg, work, upstream)
        assign_labels(study, spec['budget'])
        development = validation_window_rows(dataset, .25, .5)
        inner = {'development_early': development, 'development_late': validation_window_rows(dataset, .5, 1.)}
        outer = outer_windows(dataset)
        manifest = sample_manifest(work, dataset, train_A=study.a_rows, train_B=study.b_rows,
                                   train=study.union_rows, checkpoint=checkpoint_validation_rows(dataset, cfg),
                                   validation=study.val, **inner, **outer)
        structure = None
        if spec['phase'] == 'crossfit':
            fit_crossfit(study, trial, models, development)
        elif spec['phase'] == 'residual_ablation':
            fit_ablation(study, trial, models, development, manifest)
        else:
            structure = fit_sequential(study, trial, models, development)
        write_json(work / 'hybrid_lock.json', {'frozen_on': 'internal development only',
                   'outer_first_timestamp': float(dataset.times[int(outer['outer_early'][0])]),
                   'models': sorted(study.results), 'graph_winner': trial['graph_winner'],
                   'selection': read_json(work / 'adaptive_hybrid_selection.json')})
        windows = {name: per_window(study, work, name, model, inner, outer)
                   for name, model in study.results.items()}
    anchor = spec['model']
    replays = {name: {'model': record, 'windows': windows[name]} for name, record in study.results.items() if name != anchor}
    write_json(work / 'report.json', {'experiment': spec, 'model': study.results[anchor], 'windows': windows[anchor],
               'dataset': dataset.manifest['dataset'], 'data_sha256': dataset.manifest['sha256'],
               'time_bounds': time_bounds(dataset), 'cohorts': manifest, 'environment': environment,
               'preprocessing': preprocessing, 'graph_build_s': study.graph_s, 'graph_statistics': structure,
               'inference_replays': replays, 'peak_ram_bytes': memory.rss, 'peak_cuda_bytes': memory.gpu,
               'elapsed_s': time.monotonic() - start, 'test_status': 'exploratory_reused_ieee_cis',
               'configuration_sha256': hashlib.sha256((work / 'config.yaml').read_bytes()).hexdigest(),
               'ended_at': datetime.now(timezone.utc).isoformat(timespec='seconds')})
