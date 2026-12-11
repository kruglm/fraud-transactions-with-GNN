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


def job(phase, name, model, budget, seed, *, priority='P0', graph=None, depends=()):
    return {'id': f'{phase}/{budget}/{name}/seed_{seed}', 'phase': phase, 'model': name,
            'hypothesis': 'H1' if phase in ('baseline', 'scale') else 'H2–H4/H7',
            'priority': priority, 'budget': budget, 'seed': seed,
            'dependencies': list(depends), 'configuration': {'model': model, 'graph': graph}}


def jobs(base, phase):
    models = baseline_models(base)
    plan = base['adaptive_study']
    seed = plan['seeds'][0]
    if phase == 'baseline':
        return [job(phase, name, spec, 'full', seed) for name, spec in models.items()]
    if phase == 'scale':
        return [job(phase, name, models[name], budget, seed,
                    depends=(f'baseline/full/{name}/seed_{seed}',))
                for budget in plan['label_budgets'] for name in plan['scale_models']]
    raise ValueError(f'Unsupported phase: {phase}')


def queue_run(base, output, phase, limit, max_attempts):
    output.mkdir(parents=True, exist_ok=True)
    index = output / 'experiment_queue.json'
    records = read_json(index) if index.exists() else {}
    selected = jobs(base, phase)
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
        if work.exists():
            work.rename(work.with_name(f'{work.name}.interrupted-{time.time_ns()}'))
        work.mkdir(parents=True)
        state.update(status='running', started_at=utc_now(), attempts=state['attempts'] + 1)
        state.pop('reason', None)
        write_json(index, records)
        attempted += 1
        (work / 'trial.yaml').write_text(yaml.safe_dump({'base': base, 'trial': spec}, sort_keys=False), encoding='utf-8')
        print(f'{state["started_at"]} {identifier} attempt {state["attempts"]}', flush=True)
        with (work / 'run.log').open('w', encoding='utf-8') as log:
            completed = subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()), '--worker', str(work)],
                                       cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        state['ended_at'] = utc_now()
        if completed.returncode != 0 or not done.is_file():
            state.update(status='failed', reason=f'Worker exit {completed.returncode}. See per-trial run.log.')
            print(f'{identifier}: {state["reason"]}', flush=True)
        else:
            state.update(status='completed', result=done.relative_to(output).as_posix())
            metrics = read_json(done)['model']['val']['quality']
            print(f'{identifier}: exploratory validation AP {metrics["average_precision"]:.6f}', flush=True)
        write_json(index, records)


def assign_labels(study, budget):
    import numpy as np

    full = budget == 'full'
    if not full and (not isinstance(budget, int) or budget < 2 or budget % 2):
        raise ValueError('The sampled label budget must be a positive even integer')
    halves = (study.a.rows('train'), study.b.rows('train'))
    if not full and budget // 2 > min(map(len, halves)):
        raise ValueError('Requested label budget exceeds one of the chronological blocks')
    rng = np.random.default_rng(42)
    study.a_rows, study.b_rows = (rows if full else np.sort(rng.permutation(rows)[:budget // 2]) for rows in halves)
    study.union_rows = np.concatenate((study.a_rows, study.b_rows))


def worker(work):
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits

    from fraudgnn.artifacts import PeakMemory, sample_manifest
    from fraudgnn.data import FILES
    from fraudgnn.hybrids import HybridStudy, prepare_stages
    from fraudgnn.message_study import history_views, run_models
    from fraudgnn.metrics import calibrated_probabilities, evaluate, evaluate_operating_points
    from fraudgnn.synthetic import generate
    from fraudgnn.training import (run_environment, time_bounds, validation_window_rows, checkpoint_validation_rows,
                                   write_run_metadata)

    payload = yaml.safe_load((work / 'trial.yaml').read_text(encoding='utf-8'))
    base, spec = payload['base'], payload['trial']
    name = spec['model']
    model = spec['configuration']['model']
    exploratory = spec['phase'] in ('baseline', 'scale')
    cfg = merge(base, {'seed': spec['seed'], 'resolved_device': base['device'],
                       'evaluation': {'test': exploratory, 'fixed_finalists': [name]},
                       'experiment': {'phase': 'adaptive', 'selection_lock': None}})
    cfg['experiment']['models'] = {name: model}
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
        assign_labels(study, spec['budget'])
        windows = {label: validation_window_rows(dataset, lower, upper) for label, (lower, upper) in {
            'outer_early': (0.25, 0.5), 'outer_middle': (0.5, 0.75), 'outer_late': (0.75, 1.0)}.items()}
        cohorts = {'train_A': study.a_rows, 'train_B': study.b_rows, 'train': study.union_rows,
                   'checkpoint': checkpoint_validation_rows(dataset, cfg), 'validation': study.val, **windows}
        if exploratory:
            cohorts['test'] = dataset.rows('test')
        manifest = sample_manifest(work, dataset, **cohorts)
        feature_set = model.get('features', 'raw')
        views, gate = history_views(dataset, study.graph, {feature_set}, collect_slices=False)
        run_models(study, [name], views, gate)
        if exploratory:
            study.finalize()
        result = study.results[name]
        val = result['val']
        from fraudgnn.metrics import prediction_scores
        from pandas import read_csv

        scores = prediction_scores(read_csv(work / f'{name}_val_predictions.csv.gz'))
        metrics = {}
        calibration = val['calibration']
        for label, rows in windows.items():
            positions = np.searchsorted(study.val, rows)
            if np.any(positions >= len(study.val)) or not np.array_equal(study.val[positions], rows):
                raise ValueError(f'{label} is not contained in the saved validation cohort')
            values = scores[positions]
            y = dataset.labels[rows]
            quality = evaluate(y, values, val['threshold'], cfg['evaluation']['top_k'],
                               calibrated_probabilities(values, calibration), dataset.ids[rows])
            metrics[label] = {'quality': quality, 'recall_at_validation_precision': evaluate_operating_points(
                y, values, val['operating_thresholds'])}
    write_json(work / 'report.json', {'experiment': spec, 'model': result, 'windows': metrics,
               'dataset': dataset.manifest['dataset'], 'data_sha256': dataset.manifest['sha256'],
               'time_bounds': time_bounds(dataset), 'cohorts': manifest, 'environment': environment,
               'preprocessing': preprocessing, 'graph_build_s': study.graph_s, 'peak_ram_bytes': memory.rss,
               'peak_cuda_bytes': memory.gpu, 'elapsed_s': time.monotonic() - started,
               'test_status': 'exploratory_reused_ieee_cis' if exploratory else None,
               'configuration_sha256': hashlib.sha256((work / 'config.yaml').read_bytes()).hexdigest(),
               'ended_at': utc_now()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/adaptive_graph/profile.yaml')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--phase', choices=('baseline', 'scale'), default='baseline')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--max-attempts', type=int, default=2)
    parser.add_argument('--set', action='append', default=[])
    parser.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if not args.output or args.max_attempts < 1:
        parser.error('--output and positive --max-attempts are required')
    base = merge(load_config(args.config), assignments(args.set))
    from filelock import FileLock

    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output.resolve() / '.controller.lock'), timeout=0):
        queue_run(base, args.output.resolve(), args.phase, args.limit, args.max_attempts)


if __name__ == '__main__':
    main()
