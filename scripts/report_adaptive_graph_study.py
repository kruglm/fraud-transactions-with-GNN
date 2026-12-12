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
        writer.writerows({key: json.dumps(value, ensure_ascii=False, allow_nan=False)
                          if isinstance(value, (dict, list, tuple)) else value
                          for key, value in row.items()} for row in rows)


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
    wall_s = inference.get('pipeline_wall_s')
    component_s = inference.get('standalone_estimate_s')
    score_s = component_s if component_s is not None else wall_s
    throughput = record['n']/score_s if score_s and 'n' in record else None
    row.update(inference_s=score_s, score_rows_per_s=throughput, scoring_wall_s=wall_s,
               standalone_scoring_estimate_s=component_s,
               sampling_s=inference.get('sampling_s', inference.get('graph_sampling_s')),
               graph_fraction=inference.get('graph_fraction'), graph_rows=inference.get('graph_rows'))
    neighborhood = inference.get('sampling') or inference.get('neighborhood') or {}
    for key in ('candidate_edges', 'encoded_candidate_edges', 'message_edges', 'feature_upload_s'):
        row[key] = inference.get(key, neighborhood.get(key))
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
        if not config.is_file() or hashlib.sha256(config.read_bytes()).hexdigest() != doc['configuration_sha256']:
            raise ValueError(f'Effective config is absent or its checksum differs: {config}')
        public = out / 'configs' / relative / 'config.yaml'
        public.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(config, public)
        for variant in sorted(path.parent.glob('*_variant.json')):
            contents = read_json(variant)
            if set(contents) != {'features', 'model', 'train'}:
                raise ValueError(f'The model variant should contain only resolved settings: {variant}')
            target = public.with_name(variant.name)
            shutil.copyfile(variant, target)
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
              'selector': spec['configuration'].get('selector'),
              'fixed_edge_weights': spec['configuration']['model'].get('model', {}).get('adaptive_edges', {}).get('fixed_weights'),
              'priority': spec['priority'],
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
                   'residual_clip': train.get('residual_clip'), 'residual_penalty': train.get('residual_penalty'),
                   'residual_zero_init': train.get('residual_zero_init'),
                   'cascade_target_fraction': train.get('cascade_budget'),
                   **evaluation_fields(record)}


def primary_rows(rows):
    return [row for row in rows if row['split'] in ('test', 'development_late') and row[AP] is not None]


def learning_curve(doc, path):
    plan = doc['experiment']
    name = plan['model']
    log = path.with_name(f'{name}_history.json')
    if not log.is_file():
        return []
    return [{'trial': plan['id'], 'phase': plan['phase'], 'budget': plan['budget'], 'seed': plan['seed'],
             'model': name, 'epoch': row['epoch'], 'train_loss': row['loss'],
             'checkpoint_ap': row['validation'][AP], 'checkpoint_roc_auc': row['validation']['roc_auc'],
             'fit_s': row['training_s'], 'lr': row['lr'],
             'selected': row['epoch'] == doc['model']['training'].get('best_epoch')}
            for row in read_json(log)]


def markdown(rows, statuses, relations):
    lines = ['# Адаптивные временные графы', '',
             'Для выбора моделей используются внутренние хронологические окна. Ранее использованные периоды IEEE-CIS имеют разведочный статус.',
             '', '[Очередь](experiment_queue.json)', '']
    if rows:
        lines.extend(['[Все метрики](metrics.csv) · [Конфигурации](configs/) · [Таблицы по этапам](tables/)', ''])
    else:
        lines.append('На момент сохранения сводки измерения IEEE-CIS ещё выполнялись.')
    if relations:
        lines.extend(['', '[Статистики отношений на обучающем периоде](relation_statistics.csv)', ''])
    titles = {'baseline': 'Обучение на всех метках', 'scale': 'Масштабирование по числу меток',
              'matched_messages': 'Вклад сообщений при согласованных настройках',
              'screen': 'Скрининг графов', 'similarity': 'Поиск по сходству транзакций',
              'ablation': 'Абляция правил построения графа',
              'controls': 'Сравнение на общих рёбрах', 'selectors': 'Отбор соседей',
              'confirm': 'Зафиксированные сравнения', 'hybrids': 'Гибриды CatBoost и графовых моделей',
              'feature_confirm': 'Исторические признаки для MLP', 'crossfit': 'Временное cross-fitting',
              'residual_ablation': 'Абляция стабилизации графовой поправки',
              'ensemble_control': 'Стекинг с согласованным корневым контролем'}
    for phase in dict.fromkeys(row['phase'] for row in primary_rows(rows)):
        groups = {}
        for row in primary_rows(rows):
            if row['phase'] == phase:
                groups.setdefault((row['available_labels'], row['model'], row['split']), []).append(row)
        lines.extend([f'## {titles[phase]}', '', '| Модель | Доступно меток | Период | Повторы | Средняя AP | SD | Скоринг, с |',
                      '| --- | ---: | --- | ---: | ---: | ---: | ---: |'])
        for (budget, name, split), group in sorted(groups.items(), key=lambda item: (item[0][0], -statistics.mean(r[AP] for r in item[1]))):
            scores = [row[AP] for row in group]
            score_time = [row['inference_s'] for row in group if row['inference_s'] is not None]
            sd = f'{statistics.stdev(scores):.4f}' if len(scores) >= 2 else '—'
            seconds = f'{statistics.mean(score_time):.2f}' if score_time else '—'
            labels = f'{budget:,}'.replace(',', '\u202f')
            lines.append(f'| {name} | {labels} | {split} | {len(scores)} | {statistics.mean(scores):.4f} | {sd} | {seconds} |')
        lines.append('')
    lines.extend(['## Состояние очереди', '', *[f'- `{name}` — {count}' for name, count in sorted(statuses.items())]])
    return '\n'.join(lines) + '\n'


def plots(rows, relations, variants, curves, paired, rank_diagnostics, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.spines.right': False,
                         'axes.spines.top': False, 'axes.axisbelow': True})
    colors = ('#166b72', '#425d86', '#b46b42', '#856084', '#5a7653', '#853d4e')

    def save(fig, name, rect=None):
        fig.tight_layout(rect=rect)
        fig.savefig(out / f'{name}.pdf', metadata={'CreationDate': None, 'ModDate': None})
        fig.savefig(out / f'{name}.png', dpi=185)
        plt.close(fig)

    def window_effects(name, comparisons, labels, title=None):
        periods = dict(zip(('outer_early', 'outer_middle', 'outer_late', 'test'), range(4)))
        groups = [[row for row in paired if (row['phase'], row['budget'], row['model'], row['reference']) == choice[:4]
                   and row['block_days'] == 1 and row['window'] in periods] for choice in comparisons]
        if not all(groups):
            return
        seeds = sorted({row['seed'] for group in groups for row in group})
        panel_rows = len(comparisons)//2
        fig, grid = plt.subplots(panel_rows, 2, sharex=True, sharey=True, squeeze=False,
                                 figsize=(9., 4.1 + (panel_rows-1)*3.0))
        for ax, effects, choice in zip(grid.flat, groups, comparisons):
            for i, seed in enumerate(seeds):
                subset = sorted((row for row in effects if row['seed'] == seed), key=lambda row: periods[row['window']])
                if not subset:
                    continue
                positions = [periods[row['window']] + (i-(len(seeds)-1)/2)*.22 for row in subset]
                color = colors[i % len(colors)]
                for position, row in zip(positions, subset):
                    if row['interval_95'] is not None:
                        ax.hlines(position, *row['interval_95'], color=color, lw=1.4)
                ax.scatter([row['ap_delta'] for row in subset], positions, c=color,
                           marker=('o', 's', 'D')[i % 3], label=f'Seed {seed}', zorder=3)
            ax.axvline(0, color='#696969', lw=1., ls='--')
            ax.set(yticks=range(4), yticklabels=labels, title=choice[4])
            ax.grid(axis='x', alpha=.25)
        grid[0, 0].invert_yaxis()
        grid[-1, 0].xaxis.set_major_locator(MaxNLocator(5))
        for ax in grid[-1]:
            ax.set_xlabel('Разность AP и дневной 95% интервал')
        handles, names = grid[-1, -1].get_legend_handles_labels()
        fig.legend(handles, names, ncols=len(names), loc='lower center', frameon=False, fontsize=9)
        if title:
            fig.suptitle(title)
        save(fig, name, rect=(0., .07, 1., 1.))

    def diagram(name, columns, subtitles):
        fig, ax = plt.subplots(figsize=(9.2, 3.25))
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.axis('off')
        for i, (head, detail) in enumerate(columns):
            x = .02 + i*.247
            box = FancyBboxPatch((x, .36), .218, .38, boxstyle='round,pad=.012',
                                 fc=('#e5f2f2', '#edf2f7', '#f7ede5', '#eaf2e8')[i], ec='none')
            ax.add_patch(box)
            ax.text(x + .109, .64, head, ha='center', va='center', weight='bold', color='#203744', fontsize=10)
            ax.text(x + .109, .49, detail, ha='center', va='center', color='#354b54', fontsize=9, linespacing=1.35)
            if i:
                ax.annotate('', xy=(x-.010, .54), xytext=(x-.032, .54),
                            arrowprops={'arrowstyle': '->', 'color': '#527275', 'lw': 1.35})
        ax.text(.5, .89, subtitles[0], ha='center', va='center', color='#203744', weight='bold', fontsize=13)
        ax.text(.5, .17, subtitles[1], ha='center', va='center', color='#354b54', fontsize=9)
        save(fig, name)

    diagram('graph_construction', [
        ('Текущая операция', 'Время $t_v$\nнаблюдаемые поля'),
        ('Кандидаты из прошлого', 'Одиночные и составные\nключи, давность, сходство'),
        ('Общая окрестность', 'Объединение повторов\nредкость по префиксу'),
        ('Два способа оценки', 'Сообщения ГНС\nили явные агрегаты'),
    ], ('Построение временной окрестности', 'Каждый кандидат удовлетворяет условию $t_u < t_v$ относительно получателя сообщения.'))
    diagram('hybrid_protocol', [
        ('Блок A', 'CatBoost обучается\nна ранних метках'),
        ('Блок B', 'Фиксированный логит\nи обучаемая поправка'),
        ('Внутреннее окно', 'Коэффициент поправки\nи выбор маршрута'),
        ('Поздние периоды', 'Оценка на тех же ID\nчто и у контролей'),
    ], ('Хронологическая графовая коррекция', 'Контроли включают CatBoost A, CatBoost A+B и табличную остаточную модель.'))
    if any(row['model'] == 'cat_stack_logistic' for row in rows):
        diagram('stacking_protocol', [
            ('Одинаковые метки A+B', 'CatBoost по полям\nи GNN по истории'),
            ('Два логита', 'Обе модели оценивают\nвнутреннее окно'),
            ('Стекинг', 'Стандартизация и\nлогистическая регрессия'),
            ('Поздние периоды', 'Два новых логита\nи фиксированный стек'),
        ], ('Независимые прогнозы CatBoost и GNN', 'Логистический стек обучается на отдельном временном окне после участка выбора эпохи.'))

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

    if variants:
        fig, (left, right) = plt.subplots(1, 2, sharey=True, figsize=(9.0, 3.65), width_ratios=(1.35, 1))
        names = [entry['graph'] for entry in variants]
        fraud = [100 * entry['fraud_root_weighted'] for entry in variants]
        legitimate = [100 * entry['legitimate_root_weighted'] for entry in variants]
        left.plot(fraud, names, 'o', color=colors[2], label='Мошенническая цель')
        left.plot(legitimate, names, 's', color=colors[0], label='Легитимная цель')
        left.set(xlabel='Мошеннические соседи, %')
        left.legend(frameon=False, loc='upper center', bbox_to_anchor=(.61, .99), fontsize=8)
        right.barh(names, [100 * (1-entry['isolated_fraction']) for entry in variants], color=colors[1])
        right.set(xlabel='Цели с историей, %', xlim=(0, 108))
        for ax in (left, right):
            ax.grid(axis='x', alpha=.25)
        left.invert_yaxis()
        fig.suptitle('Состав окрестностей и охват на обучающем периоде')
        save(fig, 'graph_structure')

    test = [row for row in rows if row['split'] == 'test' and row[AP] is not None]
    full = sorted((row for row in test if row['phase'] == 'baseline'), key=lambda row: row[AP])
    if full:
        fig, ax = plt.subplots(figsize=(7.1, max(3, len(full)*.36)))
        ax.barh([row['model'] for row in full], [row[AP] for row in full], color=colors[0])
        ax.set(xlabel='Средняя точность AP', title='Полное обучение, разведочный тест IEEE-CIS')
        ax.grid(axis='x', alpha=.3)
        save(fig, 'full_training')
    if baseline_curves := [row for row in curves if row['phase'] == 'baseline']:
        fig, ax = plt.subplots(figsize=(7.1, 4.1))
        for i, name in enumerate(sorted({row['model'] for row in baseline_curves})):
            curve = [row for row in baseline_curves if row['model'] == name]
            c = colors[i % len(colors)]
            ax.plot([row['epoch'] for row in curve], [row['checkpoint_ap'] for row in curve], c=c, label=name)
            picked = [row for row in curve if row['selected']]
            ax.scatter([row['epoch'] for row in picked], [row['checkpoint_ap'] for row in picked], c=c, s=22)
        ax.set(xlabel='Эпоха', ylabel='AP окна остановки', title='Сходимость при полном обучении')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(frameon=False, loc='lower right', fontsize=8)
        ax.grid(axis='y', alpha=.3)
        save(fig, 'convergence')
    historical = [row for row in paired if row['phase'] == 'baseline' and row['budget'] == 'full'
                  and row['block_days'] == 1 and row['seed'] == 42 and row['interval_95'] is not None
                  and (row['model'], row['reference']) in {('catboost_history', 'catboost_raw'),
                                                          ('lightgbm_history', 'lightgbm_raw')}]
    if historical:
        order = ('outer_early', 'outer_middle', 'outer_late', 'test')
        fig, ax = plt.subplots(figsize=(7.1, 3.8))
        for i, (model, label) in enumerate((('lightgbm_history', 'LightGBM'), ('catboost_history', 'CatBoost'))):
            effects = {row['window']: row for row in historical if row['model'] == model}
            used = [(j, effects[key]) for j, key in enumerate(order) if key in effects]
            if not used:
                continue
            shifts = [j + (i-.5)*.24 for j, row in used]
            point = [row['ap_delta'] for j, row in used]
            left, right = zip(*(row['interval_95'] for j, row in used))
            ax.hlines(shifts, left, right, color=colors[i], lw=1.6)
            ax.scatter(point, shifts, c=colors[i], marker=('o', 's')[i], label=label, zorder=3)
        ax.axvline(0, color='#696969', lw=1, ls='--')
        ax.set(yticks=range(4), yticklabels=('65–70%', '70–75%', '75–80%', '80–100% (тест)'),
               xlabel='Разность AP с историческими агрегатами', title='Эффект исходных агрегатов по временным окнам')
        ax.invert_yaxis()
        ax.legend(frameon=False, loc='lower left')
        ax.grid(axis='x', alpha=.25)
        save(fig, 'historical_features_by_window')
    if any(row['phase'] == 'scale' for row in test):
        names = {'catboost_raw': 'CatBoost', 'lightgbm_history': 'LightGBM с историей',
                 'neighbor_only': 'Neighbor-only', 'full_gnn': 'Full GNN'}
        curves = {name: {row['available_labels']: row for row in test
                         if row['model'] == name and row['phase'] in ('scale', 'baseline')}
                  for name in names}
        reference = curves['catboost_raw']
        comparisons = ('neighbor_only', 'full_gnn')
        fig, (upper, lower) = plt.subplots(2, 1, figsize=(7.1, 5.4), sharex=True, height_ratios=(1.35, 1))
        for i, (name, label) in enumerate(names.items()):
            curve = curves[name]
            sizes = sorted(curve)
            upper.plot(sizes, [curve[size][AP] for size in sizes], marker='o', color=colors[i], label=label)
            if name in comparisons:
                sizes = [size for size in sizes if size in reference and
                         curve[size]['eval_ids_sha256'] == reference[size]['eval_ids_sha256'] and
                         curve[size]['train_ids_sha256'] == reference[size]['train_ids_sha256']]
                lower.plot(sizes, [curve[size][AP]-reference[size][AP] for size in sizes], marker='o', color=colors[i])
        labels = sorted({size for curve in curves.values() for size in curve})
        lower.set(xscale='log', xticks=labels, xticklabels=[f'{size:,}'.replace(',', '\u202f') for size in labels],
                  xlabel='Размеченные обучающие транзакции', ylabel='AP GNN − AP CatBoost')
        lower.tick_params(axis='x', labelrotation=15)
        lower.xaxis.set_minor_formatter(NullFormatter())
        upper.set(ylabel='AP на разведочном тесте')
        upper.legend(frameon=False, loc='best', fontsize=9, ncol=2)
        for ax in (upper, lower):
            ax.grid(axis='y', alpha=.3)
        save(fig, 'label_scaling')
    for phase, filename, title in (('screen', 'graph_screen', 'Скрининг структуры графа'),
                                   ('controls', 'graph_controls', 'Сравнение моделей на общих рёбрах')):
        measured = [row for row in primary_rows(rows) if row['phase'] == phase and row['graph'] is not None]
        graphs = sorted({row['graph'] for row in measured})
        if len(graphs) < 2:
            continue
        fig, ax = plt.subplots(figsize=(7.1, 4.1))
        labels = {'lgb': 'LightGBM с агрегатами', 'cat': 'CatBoost с агрегатами', 'mlp': 'MLP с агрегатами',
                  'neighbor': 'Neighbor-only', 'full': 'Full GNN'}
        present = [role for role in labels if any(row['model'] == f'G0_{role}' for row in measured)]
        intervals = {row['model']: row['interval_95'] for row in paired if row['phase'] == phase
                     and row['window'] == 'development_late' and row['block_days'] == 1
                     and row['reference'].startswith('G0_')}
        for i, role in enumerate(present):
            quality = {row['graph']: row[AP] for row in measured if row['model'].endswith(f'_{role}')}
            positions = [j + (i-(len(present)-1)/2)*.13 for j, kind in enumerate(graphs) if kind in quality]
            effects = [quality[kind]-quality['G0'] for kind in graphs if kind in quality]
            for position, kind in zip(positions, (kind for kind in graphs if kind in quality)):
                interval = intervals.get(f'{kind}_{role}')
                if interval is not None:
                    ax.vlines(position, *interval, color=colors[i], alpha=.8)
            ax.scatter(positions, effects, label=labels[role], c=colors[i], marker=('o', 's', 'D', '^', 'P')[i], zorder=3)
        ax.axhline(0, color='#696969', lw=1., ls='--')
        ax.set(xlabel='Профиль графа', ylabel='Разность AP относительно G0', title=title,
               xticks=range(len(graphs)), xticklabels=graphs)
        ax.legend(frameon=False, loc='best', fontsize=9)
        ax.grid(axis='y', alpha=.3)
        save(fig, filename)
    for phase, name, title in (('selectors', 'edge_selection', 'Выбор соседей на внутреннем окне'),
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
    hybrid_names = {
        'catboost_rare_history': 'CatBoost с агрегатами G4',
        'cat_blend_logit': 'Смешивание логитов',
        'cat_stack_logistic': 'Логистический стекинг',
        'adaptembed_rare_raw_catboost': 'Эмбеддинги GNN для CatBoost',
        'cat_correction_mlp': 'Поправка MLP',
        'cat_correction_history': 'Поправка по агрегатам G4',
        'cat_correction_rare': 'Графовая поправка G4',
        'cat_correction_learned': 'Поправка с обучаемым отбором',
    }
    hybrid_effects = {row['model']: row for row in paired if row['phase'] == 'hybrids' and row['seed'] == 42
                      and row['window'] == 'test' and row['block_days'] == 1 and row['reference'] == 'catboost_union'}
    if hybrid_effects:
        fig, ax = plt.subplots(figsize=(7.1, 4.1))
        labels = [label for name, label in hybrid_names.items() if name in hybrid_effects]
        scores = [hybrid_effects[name] for name in hybrid_names if name in hybrid_effects]
        for i, effect in enumerate(scores):
            if effect['interval_95'] is not None:
                ax.hlines(i, *effect['interval_95'], color=colors[0], lw=1.6)
        ax.scatter([row['ap_delta'] for row in scores], range(len(scores)), c=colors[0], zorder=3)
        ax.axvline(0, color='#696969', lw=1., ls='--')
        ax.set(yticks=range(len(scores)), yticklabels=labels, xlabel='Разность AP относительно CatBoost A+B',
               title='Гибриды на разведочном тесте, seed 42')
        ax.invert_yaxis()
        ax.grid(axis='x', alpha=.25)
        save(fig, 'hybrid_effects')
    findings = (
        ('matched_messages', 'full', 'neighbor_only', 'neighbor_root_matched',
         'Neighbor-only против корневой сети\n354 324 метки'),
        ('matched_messages', 'full', 'full_gnn', 'full_entity_matched',
         'Full GNN против контроля на сущностях\n354 324 метки'),
        ('ensemble_control', 65536, 'cat_ensemble_gnn', 'cat_ensemble_root',
         'GNN на G2 против корневой сети\n65 536 меток'),
        ('ensemble_control', 65536, 'cat_stack_logistic', 'cat_stack_root_logistic',
         'Графовый стекинг против корневого\n65 536 меток'),
    )
    window_effects('main_findings', findings, ('Ранний', 'Средний', 'Поздний', 'Тест'),
                   'Вклад исторических сообщений при согласованных настройках')
    stack_controls = (
        ('hybrids', 65536, 'cat_stack_logistic', 'catboost_union', 'Графовый стекинг и CatBoost A+B'),
        ('ensemble_control', 65536, 'cat_stack_logistic', 'cat_stack_root_logistic',
         'Графовый и корневой стекинг'),
    )
    window_effects('stacking_controls', stack_controls, ('60–70%', '70–75%', '75–80%', '80–100% (тест)'),
                   'Сравнения стекинга на 65 536 метках')
    rank_pairs = (
        ('cat_stack_root_logistic', 'catboost_union', 'Корневой стекинг и CatBoost A+B'),
        ('cat_stack_logistic', 'cat_stack_root_logistic', 'Графовый и корневой стекинг'),
    )
    rank_groups = [sorted((row for row in rank_diagnostics if row['window'] == 'test' and row['budget'] == 65536
                           and (row['model'], row['reference']) == choice[:2]), key=lambda row: row['seed'])
                   for choice in rank_pairs]
    if all(rank_groups):
        fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(9., 4.1))
        for ax, group, choice in zip(axes, rank_groups, rank_pairs):
            ranges = group[0]['ap_by_rank_range']
            positions = range(len(ranges))
            means = [statistics.mean(row['ap_delta'] for row in band)
                     for band in zip(*(row['ap_by_rank_range'] for row in group))]
            ax.barh(positions, means, height=.42, color='#a8bdce', label='Среднее')
            for i, row in enumerate(group):
                offset = (i-(len(group)-1)/2)*.12
                ax.scatter([band['ap_delta'] for band in row['ap_by_rank_range']],
                           [position+offset for position in positions], s=22, color=colors[i],
                           label=f"Seed {row['seed']}", zorder=3)
            ax.axvline(0, color='#696969', lw=1., ls='--')
            ax.set(xlabel='Вклад в разность AP', title=choice[2])
            ax.grid(axis='x', alpha=.25)
        labels = [f"{band['rank_start']:,}–{band['rank_end']:,}".replace(',', '\u202f') for band in ranges]
        axes[0].set(yticks=positions, yticklabels=labels, ylabel='Диапазон рангов')
        axes[0].invert_yaxis()
        fig.suptitle('Вклад диапазонов рангов в тестовую AP на 65 536 метках')
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=len(labels), frameon=False, fontsize=9)
        save(fig, 'stacking_rank_contributions', rect=(0, .08, 1, 1))
    confirmations = (
        ('confirm', 65536, 'G4_neighbor', 'G0_neighbor', 'Neighbor-only, G4 против G0'),
        ('confirm', 65536, 'G4_full', 'G0_full', 'Full GNN, G4 против G0'),
        ('confirm', 65536, 'G2_lgb', 'G0_lgb', 'LightGBM, G2 против G0'),
        ('confirm', 65536, 'G2_cat', 'G0_cat', 'CatBoost, G2 против G0'),
    )
    window_effects('confirmed_graphs', confirmations, ('65–70%', '70–75%', '75–80%', '80–100% (тест)'),
                   'Сравнение выбранных графов на 65 536 метках')
    full_confirmations = tuple((phase, 'full', model, reference, title)
                               for phase, _, model, reference, title in confirmations)
    window_effects('confirmed_graphs_full', full_confirmations, ('65–70%', '70–75%', '75–80%', '80–100% (тест)'),
                   'Сравнение выбранных графов на 354 324 метках')
    history_controls = (
        ('feature_confirm', 65536, 'G0_mlp', 'mlp_raw', 'Агрегаты G0, 65 536 меток'),
        ('feature_confirm', 65536, 'G4_mlp', 'mlp_raw', 'Агрегаты G4, 65 536 меток'),
        ('feature_confirm', 'full', 'G0_mlp', 'mlp_raw', 'Агрегаты G0, 354 324 метки'),
        ('feature_confirm', 'full', 'G4_mlp', 'mlp_raw', 'Агрегаты G4, 354 324 метки'),
    )
    window_effects('explicit_history_controls', history_controls, ('65–70%', '70–75%', '75–80%', '80–100% (тест)'),
                   'MLP с историческими агрегатами относительно MLP на исходных полях')
    cascade = {}
    for row in test:
        if row['phase'] == 'hybrids' and row['graph_fraction'] is not None and row['model'].startswith('cat_cascade_'):
            cascade.setdefault(row['model'], []).append(row)
    if cascade:
        fig, (quality, timing) = plt.subplots(2, 1, sharex=True, figsize=(7.1, 5.6), height_ratios=(1.25, 1))
        full_gate = cascade.get('cat_cascade_gate_100')
        for i, (policy, label) in enumerate((('gate', 'По оценке маршрутизатора'), ('random', 'Случайный вызов'))):
            route = [rows for key, rows in sorted(cascade.items()) if key.startswith(f'cat_cascade_{policy}_')]
            if policy == 'random' and full_gate:
                route.append(full_gate)
            if route:
                fractions = [100*statistics.mean(row['graph_fraction'] for row in rows) for rows in route]
                quality.plot(fractions, [statistics.mean(row[AP] for row in rows) for rows in route],
                             marker='o', color=colors[i], label=label)
                timing.plot(fractions, [statistics.mean(row['inference_s'] for row in rows) for rows in route],
                            marker='o', color=colors[i])
        for i, (name, label) in enumerate((('catboost_A', 'CatBoost A'), ('catboost_union', 'CatBoost A+B')), 2):
            anchor = [row for row in test if row['phase'] == 'hybrids' and row['model'] == name]
            if anchor:
                quality.axhline(statistics.mean(row[AP] for row in anchor), color=colors[i], ls='--', lw=1., label=label)
                timing.axhline(statistics.mean(row['inference_s'] for row in anchor), color=colors[i], ls='--', lw=1.)
        seeds = len({row['seed'] for rows in cascade.values() for row in rows})
        quality.set(ylabel='Средняя AP на тесте', title=f'Каскад на 65 536 метках, среднее по {seeds} seed')
        timing.set(xlabel='Фактические вызовы графовой модели, %', ylabel='Оценка скоринга, с',
                   xlim=(0, 104), xticks=range(0, 101, 20))
        quality.legend(frameon=False, fontsize=8, loc='center right', bbox_to_anchor=(.995, .7))
        for ax in (quality, timing):
            ax.grid(alpha=.3)
        save(fig, 'cascade_budget')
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
            ratio = points[-1]['inference_s']/points[0]['inference_s']
            if ratio >= 5:
                ax.set_xscale('log')
                ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5), numticks=8))
                ax.xaxis.set_minor_formatter(NullFormatter())
            else:
                ax.xaxis.set_major_locator(MaxNLocator(6))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}'))
            ax.set(xlabel='Скоринг тестового окна, с', ylabel='AP', title='Качество и время при полном обучении')
            ax.margins(x=.12, y=.15)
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


def variant_rows(source):
    path = source / 'audit' / 'variants.json'
    if not path.is_file():
        return []
    data = read_json(path)
    if data['dataset'] != 'ieee-cis' or data['split'] != 'train':
        raise ValueError(f'Publication requires real IEEE-CIS training diagnostics: {path}')
    return [{'graph': name, 'sample_roots': data['sample_size'], 'selector': record['selector'],
             'max_messages': record['fanout'], 'pool_edges': record['pool_unique_edges'],
             'selected_edges': record['selected_edges'], 'pool_degree_p50': record['pool_degree']['p50'],
             'pool_degree_p90': record['pool_degree']['p90'], 'selected_degree_p50': record['selected_degree']['p50'],
             'selected_age_p50_hours': record['selected_age_hours']['p50'], 'isolated_fraction': record['empty_fraction'],
             'multi_source_edge_fraction': record['multi_source_edge_fraction'], 'index_s': record['index_s'],
             'candidate_selection_s': record['candidate_and_selection_s'],
             'fraud_root_weighted': record['fraud_targets']['root_weighted_fraud_rate'],
             'legitimate_root_weighted': record['legitimate_targets']['root_weighted_fraud_rate']}
            for name, record in data['graphs'].items()]


def paired_results(paths):
    rows, averages = {}, {}
    for path in paths:
        for row in read_json(path):
            key = tuple(row[field] for field in ('phase', 'budget', 'window', 'model', 'reference', 'block_days'))
            if 'training_seeds' in row:
                records = averages
                key += (tuple(row['training_seeds']),)
            else:
                records = rows
                key += (row['seed'],)
            if key not in records or row['replicates'] > records[key]['replicates']:
                records[key] = row
    return list(rows.values()), list(averages.values())


def seed_effects(rows):
    keys = ('phase', 'budget', 'window', 'status', 'model', 'reference', 'eval_ids_sha256', 'block_days')
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in keys), []).append(row)
    for key, group in sorted(groups.items(), key=lambda item: tuple(map(str, item[0]))):
        group.sort(key=lambda row: row['seed'])
        deltas = [row['ap_delta'] for row in group]
        intervals = [row['interval_95'] for row in group if row['interval_95'] is not None]
        yield {**dict(zip(keys, key)), 'targets': group[0]['targets'], 'seeds': ' '.join(str(row['seed']) for row in group),
               'n_seeds': len(group), 'mean_ap_delta': statistics.mean(deltas),
               'sd_ap_delta': statistics.stdev(deltas) if len(deltas) > 1 else None,
               'min_ap_delta': min(deltas), 'max_ap_delta': max(deltas),
               'positive_point_estimates': sum(delta > 0 for delta in deltas),
               'negative_point_estimates': sum(delta < 0 for delta in deltas),
               'available_intervals': len(intervals), 'intervals_above_zero': sum(lo > 0 for lo, _ in intervals),
               'intervals_below_zero': sum(hi < 0 for _, hi in intervals)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--no-plots', action='store_true')
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(args.runs.resolve()):
        parser.error('Public output must be outside the run store')
    args.out.mkdir(parents=True, exist_ok=True)
    rows, manifest, curves = [], [], []
    for doc, path in trial_files(args.runs, args.out):
        rows.extend(extract_trial(doc))
        curves.extend(learning_curve(doc, path))
        manifest.append({key: doc[key] for key in ('experiment', 'cohorts', 'environment', 'data_sha256',
                                                      'time_bounds', 'configuration_sha256', 'ended_at')})
    relations = relation_rows(args.runs)
    write_csv(args.out / 'metrics.csv', rows)
    tables = args.out / 'tables'
    tables.mkdir(exist_ok=True)
    if rows:
        for phase in sorted({row['phase'] for row in rows}):
            write_csv(tables / f'{phase}.csv', [row for row in primary_rows(rows) if row['phase'] == phase])
        write_csv(tables / 'temporal_windows.csv', [row for row in rows if row['split'] in WINDOWS])
        write_csv(tables / 'learning_curves.csv', curves)
    write_csv(args.out / 'relation_statistics.csv', relations)
    variants = variant_rows(args.runs)
    write_csv(args.out / 'graph_structure.csv', variants)
    (args.out / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    pair_paths = sorted((args.runs / 'paired').glob('*.json'))
    paired, averages = paired_results(pair_paths)
    write_csv(args.out / 'paired_effects.csv', paired)
    write_csv(tables / 'paired_seed_summary.csv', list(seed_effects(paired)))
    if averages:
        write_csv(tables / 'paired_seed_averages.csv', averages)
    exported = ('experiment_queue.json', 'screen_lock.json', 'confirmation_lock.json', 'audit/relations.json', 'audit/variants.json',
                'audit/cache_benchmark.json', 'diagnostics/scaling_weekly.json', 'diagnostics/feature_history_weekly.json',
                *(str(path.relative_to(args.runs)) for path in pair_paths),
                *(str(path.relative_to(args.runs)) for path in sorted((args.runs/'diagnostics').glob('hybrid_errors*.json'))))
    for name in exported:
        if (source := args.runs / name).is_file():
            target = args.out / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
    hybrid_locks = sorted(path for stage in ('hybrids', 'crossfit', 'residual_ablation', 'ensemble_control')
                          for path in (args.runs/stage).glob('*/*/seed_*/hybrid_lock.json'))
    for source in hybrid_locks:
        if source.with_name('report.json').is_file():
            target = args.out / 'locks' / source.relative_to(args.runs)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
    statuses = {}
    if (args.out / 'experiment_queue.json').is_file():
        for entry in read_json(args.out / 'experiment_queue.json').values():
            state = entry['status']
            statuses[state] = statuses.get(state, 0) + 1
    (args.out / 'report.md').write_text(markdown(rows, statuses, relations), encoding='utf-8')
    if not args.no_plots:
        rank_path = args.runs / 'diagnostics' / 'hybrid_errors_rank_contributions.json'
        rank_diagnostics = read_json(rank_path) if rank_path.is_file() else []
        plots(rows, relations, variants, curves, paired, rank_diagnostics, args.out)
    print(f'Published {len(manifest)} experiment reports, {len(rows)} metric rows and {len(relations)} relations.')


if __name__ == '__main__':
    main()
