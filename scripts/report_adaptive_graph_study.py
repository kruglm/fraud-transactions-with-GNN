"""Publish bounded summaries and figures for the adaptive graph study."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import statistics


WINDOWS = ('development_early', 'development_late', 'outer_early', 'outer_middle', 'outer_late', 'test')
AP = 'average_precision'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_csv(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def evaluation_fields(record):
    q = record['quality']
    row = {key: q.get(key) for key in (AP, 'roc_auc', 'pr_auc_trapezoid', 'brier', 'ece')}
    for k, values in q.get('top_k', {}).items():
        for metric in ('precision', 'recall'):
            row[f'{metric}@{k}'] = values.get(metric)
    for level, values in record.get('recall_at_validation_precision', {}).items():
        if isinstance(values, dict):
            row[f'recall_at_{level}_precision'] = values.get('recall')
            row[f'observed_precision_at_{level}'] = values.get('precision')
    inference = record.get('inference', {})
    row.update(inference_s=inference.get('pipeline_wall_s'), score_rows_per_s=inference.get('wall_throughput_per_s'),
               sampling_s=inference.get('sampling_s', inference.get('graph_sampling_s')),
               graph_fraction=inference.get('graph_fraction'), graph_rows=inference.get('graph_rows'))
    for key in ('candidate_edges', 'encoded_candidate_edges', 'message_edges', 'feature_upload_s'):
        row[key] = inference.get(key, inference.get('neighborhood', {}).get(key))
    return row


def trial_files(source, out):
    leaves = [path for path in source.rglob('report.json') if '.interrupted-' not in str(path)]
    shared = {}
    for path in sorted(leaves):
        doc = read_json(path)
        job = doc['experiment']
        relative = path.parent.relative_to(source).as_posix()
        if job['id'] != relative:
            raise ValueError(f'Job identity mismatch: {path}')
        if doc['dataset'] != 'ieee-cis' or doc['environment']['dirty']:
            raise ValueError(f'Published results require real data at a clean revision: {path}')
        cohort = doc['cohorts']['train']
        config = path.with_name('config.yaml')
        if config.is_file():
            digest = hashlib.sha256(config.read_bytes()).hexdigest()
            if digest != doc['configuration_sha256']:
                raise ValueError(f'Config checksum differs: {config}')
            public = out / 'configs' / relative / 'config.yaml'
            public.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(config, public)
        identity = job['phase'], job['budget'], job['seed']
        previous = shared.setdefault(identity, cohort['sha256_ordered_ids_int64_le'])
        if previous != cohort['sha256_ordered_ids_int64_le']:
            raise ValueError(f'Same experiment stage must use shared training IDs: {path}')
        yield doc, path


def extract_trial(doc):
    spec = doc['experiment']
    graph = spec['configuration'].get('graph')
    cohort = doc['cohorts']['train']
    common = {'trial': spec['id'], 'phase': spec['phase'], 'seed': spec['seed'], 'budget': spec['budget'],
              'available_labels': cohort['n_unique'], 'graph': graph['kind'] if graph else None,
              'selector': spec['configuration'].get('selector'), 'priority': spec['priority'],
              'commit': doc['environment']['commit'], 'code_sha256': doc['environment']['code_sha256'],
              'test_status': doc['test_status'], 'configuration_sha256': doc['configuration_sha256'],
              'train_ids_sha256': cohort['sha256_ordered_ids_int64_le'], 'elapsed_s': doc['elapsed_s'],
              'graph_build_s': doc['graph_build_s'], 'process_peak_ram_bytes': doc['peak_ram_bytes'],
              'process_peak_gpu_bytes': doc['peak_cuda_bytes']}
    graph_stats = doc.get('graph_statistics') or {}
    for field in ('mean_unique_candidates', 'mean_messages', 'fraction_without_messages', 'mean_single_field_matches',
                  'sample_candidate_s', 'history_cache_hit', 'feature_s'):
        common[field] = graph_stats.get(field)
    models = {spec['model']: {'model': doc['model'], 'windows': doc['windows']}, **doc.get('inference_replays', {})}
    for name, result in models.items():
        model, evaluation = result['model'], result['windows'].copy()
        evaluation.update(validation=model['val'])
        if 'test' in model:
            evaluation['test'] = model['test']
        train = model['training']
        for split, record in evaluation.items():
            target = doc['cohorts'].get(split, {})
            yield {**common, 'model': name, 'model_group': model['group'], 'training_cohort': model['training_cohort'],
                   'split': split, 'targets': target.get('n_unique'), 'positive': target.get('n_positive'),
                   'eval_ids_sha256': target.get('sha256_ordered_ids_int64_le'),
                   'fit_s': train.get('total_train_s'), 'history_s': train.get('history_feature_s'),
                   'epoch': train.get('best_epoch'), 'epochs': train.get('epochs_completed'),
                   'training_labels': train.get('training_labels'), 'parameters': train.get('trainable_parameters'),
                   'model_peak_gpu_bytes': train.get('peak_gpu_allocated_bytes'),
                   'model_peak_ram_bytes': train.get('peak_rss_bytes'), 'reference_checkpoint': train.get('checkpoint_source'),
                   'residual_coefficient': train.get('residual_coefficient'), 'inference_top_k': train.get('inference_top_k'),
                   **evaluation_fields(record)}


def primary_rows(rows):
    return [row for row in rows if row['split'] in ('test', 'development_late') and row[AP] is not None]


def markdown(rows, statuses, relations):
    lines = ['# Adaptive temporal graph study', '',
             'Selection uses internal chronological development windows. The previously used IEEE-CIS periods are exploratory.',
             '', '[Queue](experiment_queue.json)', '']
    if rows:
        lines.extend(['[All metrics](metrics.csv) · [Effective configurations](configs/)', ''])
    else:
        lines.append('No completed IEEE-CIS measurements were available at this checkpoint.')
    if relations:
        lines.extend(['', '[Training-period relation statistics](relation_statistics.csv)', ''])
    for phase in dict.fromkeys(row['phase'] for row in primary_rows(rows)):
        groups = {}
        for row in primary_rows(rows):
            if row['phase'] == phase:
                groups.setdefault((row['available_labels'], row['model'], row['split']), []).append(row)
        lines.extend([f'## {phase}', '', '| Model | Available labels | Period | Repeats | Mean AP | SD | Score (s) |',
                      '| --- | ---: | --- | ---: | ---: | ---: | ---: |'])
        for (budget, name, split), group in sorted(groups.items(), key=lambda item: (item[0][0], -statistics.mean(r[AP] for r in item[1]))):
            scores = [row[AP] for row in group]
            score_time = [row['inference_s'] for row in group if row['inference_s'] is not None]
            sd = f'{statistics.stdev(scores):.4f}' if len(scores) >= 2 else '—'
            seconds = f'{statistics.mean(score_time):.2f}' if score_time else '—'
            lines.append(f'| {name} | {budget:,} | {split} | {len(scores)} | {statistics.mean(scores):.4f} | {sd} | {seconds} |')
        lines.append('')
    lines.extend(['## Queue state', '', *[f'- {name}: {count}' for name, count in sorted(statuses.items())]])
    return '\n'.join(lines) + '\n'


def plots(rows, relations, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.spines.right': False,
                         'axes.spines.top': False, 'axes.axisbelow': True})
    colors = ('#166b72', '#425d86', '#b46b42', '#856084', '#5a7653', '#853d4e')

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(out / f'{name}.pdf', metadata={'CreationDate': None, 'ModDate': None})
        fig.savefig(out / f'{name}.png', dpi=185)
        plt.close(fig)

    if relations:
        names = [entry['relation'] for entry in relations]
        x = range(len(names))
        fig, ax = plt.subplots(figsize=(8.8, 3.9))
        ax.plot(x, [entry['degree_p50'] for entry in relations], marker='o', label='Медиана', c=colors[0])
        ax.plot(x, [entry['degree_p95'] for entry in relations], marker='s', label='95-й процентиль', c=colors[2])
        ax.set(yscale='symlog', ylabel='Строго предшествующие совпадения', xticks=list(x), xticklabels=names)
        ax.tick_params(axis='x', labelrotation=38)
        ax.legend(frameon=False)
        ax.grid(axis='y', alpha=.3)
        save(fig, 'relation_degrees')
        fig, ax = plt.subplots(figsize=(8.8, 3.9))
        ax.plot(x, [entry['fraud_root_weighted'] for entry in relations], marker='o', label='Мошенническая цель', c=colors[2])
        ax.plot(x, [entry['legitimate_root_weighted'] for entry in relations], marker='s', label='Легитимная цель', c=colors[0])
        ax.axhline(relations[0]['train_fraud_rate'], ls=':', c='#626262', label='Доля мошенничества в train')
        ax.set(ylabel='Доля мошеннических соседей\nс равным весом целевой транзакции', xticks=list(x), xticklabels=names)
        ax.tick_params(axis='x', labelrotation=38)
        ax.legend(frameon=False)
        ax.grid(axis='y', alpha=.3)
        save(fig, 'relation_label_association')

    test = [row for row in rows if row['split'] == 'test' and row[AP] is not None]
    full = sorted((row for row in test if row['phase'] == 'baseline'), key=lambda row: row[AP])
    if full:
        fig, ax = plt.subplots(figsize=(7.1, max(3, len(full)*.36)))
        ax.barh([row['model'] for row in full], [row[AP] for row in full], color=colors[0])
        ax.set(xlabel='Средняя точность AP', title='Полный train, разведочный тест IEEE-CIS')
        ax.grid(axis='x', alpha=.3)
        save(fig, 'full_training')
    if any(row['phase'] == 'scale' for row in test):
        fig, ax = plt.subplots(figsize=(7.1, 4.1))
        for i, name in enumerate(sorted({row['model'] for row in test if row['phase'] == 'scale'})):
            curve = sorted((row for row in test if row['model'] == name and row['phase'] in ('scale', 'baseline')),
                           key=lambda row: row['available_labels'])
            ax.plot([row['available_labels'] for row in curve], [row[AP] for row in curve], marker='o', color=colors[i], label=name)
        ax.set(xscale='log', xlabel='Размеченные обучающие транзакции', ylabel='AP на разведочном тесте')
        ax.legend(frameon=False)
        ax.grid(axis='y', alpha=.3)
        save(fig, 'label_scaling')
    for phase, name, title in (('screen', 'graph_screen', 'Структура графа на внутреннем окне'),
                               ('selectors', 'edge_selection', 'Выбор соседей на внутреннем окне'),
                               ('hybrids', 'hybrids', 'Гибриды на разведочном тесте')):
        subset = sorted((row for row in primary_rows(rows) if row['phase'] == phase), key=lambda row: row[AP])
        if not subset:
            continue
        groups = {}
        for row in subset:
            groups.setdefault(row['model'], []).append(row[AP])
        points = sorted(groups, key=lambda group: statistics.mean(groups[group]))
        fig, ax = plt.subplots(figsize=(7.8, max(3, len(points)*.31)))
        ax.scatter([statistics.mean(groups[group]) for group in points], points, color=colors[0], zorder=3)
        ax.set(xlabel='Средняя точность AP', title=title)
        ax.grid(alpha=.3)
        save(fig, name)
    if len(full) > 1:
        points = sorted((row for row in full if row['inference_s']), key=lambda row: row['inference_s'])
        if len(points) > 1:
            front = []
            for point in points:
                if not front or point[AP] > front[-1][AP]:
                    front.append(point)
            fig, ax = plt.subplots(figsize=(7.3, 4.3))
            ax.scatter([row['inference_s'] for row in points], [row[AP] for row in points], color=colors[1])
            ax.plot([row['inference_s'] for row in front], [row[AP] for row in front], c=colors[2])
            for row in front:
                ax.annotate(row['model'], (row['inference_s'], row[AP]), xytext=(5, 5), textcoords='offset points')
            ax.set(xscale='log', xlabel='Скоринг тестового окна, с', ylabel='AP', title='Качество и время при полном train')
            ax.grid(alpha=.27)
            save(fig, 'pareto')


def relation_rows(source):
    path = source / 'audit' / 'relations.json'
    if not path.is_file():
        return []
    data = read_json(path)
    return [{'relation': name, 'entities': record['distinct_entities_train'],
             'degree_p50': record['historical_neighbors_all_past']['p50'], 'degree_p95': record['historical_neighbors_all_past']['p95'],
             'without_history': record['targets_without_history_fraction'],
             'high_degree_exposure': record['historical_edges_through_high_past_degree_fraction'],
             'fraud_root_weighted': record['fraud_targets']['root_weighted_fraud_rate'],
             'legitimate_root_weighted': record['legitimate_targets']['root_weighted_fraud_rate'],
             'fraud_edge_weighted': record['fraud_targets']['edge_weighted_fraud_rate'],
             'legitimate_edge_weighted': record['legitimate_targets']['edge_weighted_fraud_rate'],
             'train_fraud_rate': data['base_fraud_rate']} for name, record in data['relations'].items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--no-plots', action='store_true')
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(args.runs.resolve()):
        parser.error('Public output must be outside the run store')
    args.out.mkdir(parents=True, exist_ok=True)
    rows, manifest = [], []
    for doc, path in trial_files(args.runs, args.out):
        rows.extend(extract_trial(doc))
        manifest.append({key: doc[key] for key in ('experiment', 'cohorts', 'environment', 'data_sha256',
                                                      'time_bounds', 'configuration_sha256', 'ended_at')})
    relations = relation_rows(args.runs)
    write_csv(args.out / 'metrics.csv', rows)
    write_csv(args.out / 'relation_statistics.csv', relations)
    (args.out / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    exported = ('experiment_queue.json', 'screen_lock.json', 'confirmation_lock.json', 'audit/relations.json',
                'paired/comparisons.json')
    for name in exported:
        if (source := args.runs / name).is_file():
            target = args.out / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
    statuses = {}
    if (args.out / 'experiment_queue.json').is_file():
        for entry in read_json(args.out / 'experiment_queue.json').values():
            state = entry['status']
            statuses[state] = statuses.get(state, 0) + 1
    (args.out / 'report.md').write_text(markdown(rows, statuses, relations), encoding='utf-8')
    if not args.no_plots:
        plots(rows, relations, args.out)
    print(f'Published {len(manifest)} experiment reports, {len(rows)} metric rows and {len(relations)} relations.')


if __name__ == '__main__':
    main()
