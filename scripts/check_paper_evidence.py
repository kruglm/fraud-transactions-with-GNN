import csv
import hashlib
import sys
import json
from math import isclose, isfinite
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv)>1 else 'results/adaptive_graph')
manifest = json.loads((root/'manifest.json').read_bytes())
queue = json.loads((root/'experiment_queue.json').read_bytes())
cohorts = {}
for trial in manifest:
    spec = trial['experiment']
    name = spec['id']
    assert queue[name]['status'] == 'completed' and queue[name]['plan'] == spec, name
    assert queue[name]['result'] == f'{name}/report.json', name
    assert not trial['environment']['dirty'], name
    config = root/'configs'/name/'config.yaml'
    assert hashlib.sha256(config.read_bytes()).hexdigest() == trial['configuration_sha256'], name
    cohorts[name] = trial['cohorts']
assert set(cohorts) == {name for name, state in queue.items() if state['status']=='completed'}
assert len({tuple(sorted(x['data_sha256'].items())) for x in manifest}) == 1
assert not any(p.name.endswith(('.csv.gz','.npz','.pt','.pkl','.npy','.zip')) for p in root.rglob('*'))

with (root/'metrics.csv').open(newline='') as stream:
    rows = list(csv.DictReader(stream))
metrics = {}
for row in rows:
    if row['average_precision']:
        value = float(row['average_precision'])
        assert 0 <= value <= 1
        if row['split'] in cohorts[row['trial']]:
            target = cohorts[row['trial']][row['split']]
            assert row['eval_ids_sha256']==target['sha256_ordered_ids_int64_le']
            assert int(row['targets'])==target['n_unique'] and int(row['positive'])==target['n_positive']
        index = tuple(row[key] for key in ('phase','budget','seed','split','model'))
        assert index not in metrics, index
        metrics[index] = (value,row['eval_ids_sha256'])

reused = {'matched_messages': ('baseline','scale'), 'confirm': ('baseline',),
          'ensemble_control': ('hybrids',), 'ablation': ('screen','similarity'),
          'similarity': ('screen',), 'residual_ablation': ('hybrids',)}
checked = 0
unresolved = set()
with (root/'paired_effects.csv').open(newline='') as stream:
    for row in csv.DictReader(stream):
        phase,budget,seed,period = (row[key] for key in ('phase','budget','seed','window'))
        terms = json.loads(row['terms']) if row.get('terms') else ((row['model'],1),(row['reference'],-1))
        values = []
        for model, weight in terms:
            if phase == 'scale_growth':
                model, stage_budget = model.rsplit('@',1)
                lookup = [('baseline' if stage_budget=='full' else 'scale',stage_budget)]
            else:
                lookup = [(s,budget) for s in (phase,*reused.get(phase,()))]
            match = next((metrics[s,b,seed,period,model] for s,b in lookup if (s,b,seed,period,model) in metrics), None)
            if match is None:
                unresolved.add((phase,budget,seed,period,model))
                continue
            ap, digest = match
            assert row['eval_ids_sha256']==digest, (phase,budget,seed,period,model)
            values.append(ap*weight)
        point = float(row['ap_delta'])
        assert isfinite(point)
        if len(values)==len(terms):
            assert isclose(sum(values),point,abs_tol=1e-11), (row,sum(values))
            checked += 1
        if row['interval_95']:
            lo,hi = json.loads(row['interval_95'])
            assert isfinite(lo) and isfinite(hi) and lo<=hi
        assert int(row['replicates'])>0 and int(row['blocks'])>0
print(f'{len(manifest)} verified run manifests and configurations, {len(metrics)} unique metric rows, {checked} paired contrasts verified.')
print('Unresolved public crosswalks:',sorted(unresolved)[:12],f'({len(unresolved)} total)')
assert not unresolved

average_path = root / 'tables' / 'paired_seed_averages.csv'
if average_path.is_file():
    n_averages = 0
    with average_path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            phase, budget, window = (row[key] for key in ('phase', 'budget', 'window'))
            seeds = list(map(str, json.loads(row['training_seeds'])))
            effects = []
            for seed in seeds:
                scores = []
                for name in (row['model'], row['reference']):
                    value, digest = next(metrics[key] for stage in (phase, *reused.get(phase, ()))
                                         if (key := (stage, budget, seed, window, name)) in metrics)
                    assert row['eval_ids_sha256'] == digest
                    scores.append(value)
                effects.append(scores[0] - scores[1])
            assert isclose(sum(effects) / len(seeds), float(row['ap_delta']), abs_tol=1e-11), row
            if row['interval_95']:
                lo, hi = json.loads(row['interval_95'])
                assert isfinite(lo) and isfinite(hi) and lo <= hi
            n_averages += 1
    print(f'{n_averages} synchronized temporal-bootstrap average effects verified.')

rank_path = root / 'diagnostics' / 'hybrid_errors_rank_contributions.json'
if rank_path.is_file():
    rank_records = json.loads(rank_path.read_bytes())
    for row in rank_records:
        phase, budget, seed, window = (str(row[key]) for key in ('phase', 'budget', 'seed', 'window'))
        portions = row['ap_by_rank_range']
        assert portions[0]['rank_start'] == 1 and portions[-1]['rank_end'] == row['targets']
        for before, after in zip(portions, portions[1:]):
            assert before['rank_end'] + 1 == after['rank_start']
        scores = []
        for key in ('model', 'reference'):
            name = row[key]
            value, digest = next(metrics[index] for stage in (phase, *reused.get(phase, ()))
                                 if (index := (stage, budget, seed, window, name)) in metrics)
            assert digest == row['eval_ids_sha256']
            assert isclose(sum(part[f'{key}_ap_contribution'] for part in portions), value, abs_tol=1e-11), row
            scores.append(value)
        assert isclose(sum(part['ap_delta'] for part in portions), scores[0] - scores[1], abs_tol=1e-11)
    print(f'{len(rank_records)} exact AP rank decompositions verified.')

weekly_path = root / 'diagnostics' / 'feature_history_weekly.json'
if weekly_path.is_file():
    report_rows = {tuple(row[key] for key in ('phase', 'budget', 'seed', 'split', 'model')): row for row in rows}
    weeks_by_run = {}
    weekly_rows = json.loads(weekly_path.read_bytes())
    for item in weekly_rows:
        key = ('feature_confirm', str(item['budget']), str(item['seed']), 'test', item['model'])
        expected = report_rows[key]
        assert expected['eval_ids_sha256'] == item['eval_ids_sha256']
        assert item['positives'] <= item['targets']
        assert all(isfinite(item[field]) for field in ('average_precision', 'fraud_logit_p90', 'legitimate_logit_p99'))
        weeks_by_run.setdefault(key, []).append(item)
    for key, group in weeks_by_run.items():
        assert sorted(item['week'] for item in group) == list(range(1, 7))
        assert sum(item['targets'] for item in group) == int(report_rows[key]['targets'])
        assert sum(item['positives'] for item in group) == int(report_rows[key]['positive'])
    print(f'{len(weekly_rows)} weekly history score summaries matched to test cohorts.')
