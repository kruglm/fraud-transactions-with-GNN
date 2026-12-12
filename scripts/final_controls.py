"""Fixed follow-up comparisons. Only aggregate JSON goes into results/final/."""
import argparse
import hashlib
import os
from pathlib import Path
import time

from run_adaptive_graph_study import (assign_labels, baseline_models, graph_models, load_config,
                                      merge, read_json, write_json)
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
import torch

from fraudgnn.adaptive_graph import AdaptiveGraphIndex, same_edge_history
from fraudgnn.adaptive_hybrids import AdaptiveHybrids, _standardize_history
from fraudgnn.artifacts import sample_manifest
from fraudgnn.hybrids import HybridStudy, prepare_stages
from fraudgnn.metrics import ranked_indices
from fraudgnn.synthetic import generate
from fraudgnn.training import (_infer_boost, run_environment, validation_window_rows,
                               write_run_metadata)


def quality(ds, rows, score):
    y = ds.labels[rows]
    hits = np.cumsum(y[ranked_indices(score, ds.ids[rows])])
    return dict(ap=float(average_precision_score(y, score)),
                brier=float(np.mean((expit(score)-y)**2)),
                hits={str(k): int(hits[k-1]) for k in (10, 50, 100, 250, 500, 750, 1000, 1500,
                                                       2000, 3000, 4000, 5000, 7500, 10000)
                      if k <= len(y)})


def stack(left, right, y, seed):
    x = left if right is None else np.column_stack((left, right))
    x = x.reshape(len(y), -1)
    center, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-8)
    fit = LogisticRegression(max_iter=200, random_state=seed).fit((x-center)/scale, y)
    return dict(center=center.tolist(), scale=scale.tolist(), beta=fit.coef_[0].tolist(),
                intercept=float(fit.intercept_[0]))


def combine(params, left, right=None):
    x = left[:, None] if right is None else np.column_stack((left, right))
    return ((x-params['center'])/params['scale']) @ params['beta'] + params['intercept']


def experiment(dest, full, seed, smoke):
    # Exactly the 48–60% hybrid protocol, or a new 60–72% protocol.
    base = load_config('configs/adaptive_graph/profile.yaml')
    models = baseline_models(base)
    lo, hi = (.60, .72) if full else (.48, .60)
    cfg = merge(base, dict(seed=seed, resolved_device=base['device'],
                data=dict(split=dict(boundaries=[lo, hi, 1.])),
                train=dict(epochs=14, early_stopping_min_epochs=6),
                evaluation=dict(max_targets=None, test=False),
                experiment=dict(models=dict(catboost_raw=models['catboost_raw']))))
    if smoke:
        cfg = merge(cfg, dict(device='cpu', resolved_device='cpu', threads=1,
                    data=dict(name='synthetic', path=str(dest/'raw'), cache=str(dest/'cache')),
                    train=dict(epochs=1, early_stopping_min_epochs=1, cache_features_on_device=False),
                    experiment=dict(models=dict(catboost_raw=dict(model=dict(params=dict(iterations=6)))))))
        generate(Path(cfg['data']['path']))
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(cfg['threads'])
    torch.use_deterministic_algorithms(cfg['deterministic'], warn_only=True)
    env = run_environment(cfg, cfg['device'])
    name = ('full' if full else 'small') + f'_{seed}'
    work = dest/name
    work.mkdir(parents=True, exist_ok=True)
    write_run_metadata(work, cfg, env)
    upstream, ds, _ = prepare_stages(cfg)
    study = HybridStudy(ds, cfg, work, upstream)
    assign_labels(study, 'full' if full else (96 if smoke else 65536))
    dev = validation_window_rows(ds, .25, .50)
    context = AdaptiveHybrids(study, {}, None, dev, None, None, {})
    test = np.arange(int(.80*len(ds.ids)), len(ds.ids))
    test = np.arange(np.searchsorted(ds.times, ds.times[test[0]]), len(ds.ids))
    base_rows = study.union_rows
    augmented = np.r_[base_rows, dev]
    if not ds.times[base_rows[-1]] < ds.times[context.checkpoint[0]] <= ds.times[context.checkpoint[-1]] < ds.times[dev[0]] <= ds.times[dev[-1]] < ds.times[test[0]]:
        raise ValueError('Non-chronological data')
    groups = sample_manifest(work, ds, train=base_rows, checkpoint=context.checkpoint,
                             development_early=dev, augmented=augmented, test=test)
    outputs = {}
    report = dict(seed=seed, full=full, environment=env, data_sha256=ds.manifest['sha256'],
                  cohorts=groups, settings=cfg, results=outputs, graph_s=study.graph_s,
                  config_sha256=hashlib.sha256((work/'config.yaml').read_bytes()).hexdigest())

    def record(label, score, **details):
        np.save(work/(label+'.npy'), score)
        outputs[label] = dict(**quality(ds, test, score), **details)
        print(name, label, outputs[label]['ap'], flush=True)
        write_json(dest/f'{name}.json', report)

    def cat(label, rows):
        # Fixed rounds. Checkpoint rows are diagnostics only, never fitted.
        tree, spec, cost = context._fit_cat(label, ds, rows, context.checkpoint, register=False)
        return lambda r: _infer_boost(tree, ds, None, spec, r)[0], cost

    predict, cost = cat('cat', base_rows)
    train_logits = predict(dev)
    calibration = stack(train_logits, None, ds.labels[dev], seed)
    start = time.perf_counter()
    logits = predict(test)
    cat_s = time.perf_counter()-start
    record('cat', logits, score_s=cat_s, training=cost)
    record('calibrated', combine(calibration, logits), meta=calibration)
    if not full:
        expanded, train = cat('augmented', augmented)
        start = time.perf_counter()
        score = expanded(test)
        record('augmented', score, score_s=time.perf_counter()-start, training=train)

    model = graph_models(models, 'soft')['neighbor']['model']
    for label in (['G2', 'root'] if full else ['G2', 'root', 'G0', 'G4', 'history']):
        view, options = ds, model
        graph = study.graph
        start = time.perf_counter()
        if label == 'root':
            options = merge(model, dict(temporal_depth=0, adaptive_edges=None))
        else:
            kind = 'G2' if label == 'history' else label
            graph = AdaptiveGraphIndex(ds, graph, cfg['adaptive_study']['graph_variants'][kind])
        build_s = time.perf_counter()-start
        history_s = 0.
        if label == 'history':
            start = time.perf_counter()
            # Soft attention consumes the entire candidate pool, no hard truncation.
            values, _ = same_edge_history(ds, graph, select=None, fanout=None)
            view, _, _ = _standardize_history(ds, values, base_rows)
            history_s = time.perf_counter()-start
            options = models['best_mlp']['model']
        net, config, fit = study.fit_neural(label, view, model_overrides=options, graph=graph,
                                           train_rows=base_rows)
        neural = study.neural_predictor(net, config, lambda: view, graph=graph)
        meta = stack(train_logits, neural(dev)[0], ds.labels[dev], seed)
        start = time.perf_counter()
        out, timing = neural(test)
        score = combine(meta, logits, out)
        score_s = cat_s + time.perf_counter()-start
        curve = read_json(work/f'{label}_history.json')
        record(label, score, meta=meta, score_s=score_s, neural=quality(ds, test, out),
               graph_s=build_s, history_s=history_s, sampling_s=timing['sampling_s'],
               training=fit, model=config['model'], curve=curve)
    report['complete'] = True
    write_json(dest/f'{name}.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results/runs/final'))
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(limits=1 if args.smoke else 2):
        experiment(args.output, args.full, args.seed, args.smoke)
