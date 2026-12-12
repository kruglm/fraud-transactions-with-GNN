"""One reading of published aggregates for LaTeX, Beamer and vector plots."""
from pathlib import Path
import csv
import json
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/final'
A = ROOT / 'results/adaptive_graph'
C = ROOT / 'results/architecture_search'


def read(path):
    with path.open(encoding='utf8', newline='') as stream:
        return list(csv.DictReader(stream))


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def fmt(x, digits=4, signed=False):
    return format(float(x), ('+' if signed else '') + f'.{digits}f').replace('.', ',')


def pm(values, digits=4):
    return fmt(mean(values), digits) + r' $\pm$ ' + fmt(stdev(values), digits)


def samples(rows, key='average_precision'):
    return [float(r[key]) for r in rows]


def rows(name, phase, budget='65536', split='test'):
    stages = phase.split()
    data = [r for r in metrics if r['model'] == name and r['split'] == split
            and r['phase'] in stages and r['budget'] == budget]
    return sorted(data, key=lambda x: int(x['seed']))


def vector(model, phase, budget='65536', split='test', key='average_precision'):
    return samples(rows(model, phase, budget, split), key)


def contrast(model, reference, budget='65536', period='test', days=1):
    item, = [r for r in effects if r['model'] == model and r['reference'] == reference
             and r['window'] == period and r['budget'] == budget and float(r['block_days']) == days]
    assert int(item['replicates']) == 5000 and json.loads(item['training_seeds']) == [42, 43, 44]
    return [float(item['ap_delta']), *json.loads(item['interval_95'])]


def pair(model, ref, **kw):
    d, lo, hi = contrast(model, ref, **kw)
    return fmt(d, signed=True), '[' + fmt(lo, signed=True) + ', ' + fmt(hi, signed=True) + ']'


def final(model):
    return [r for r in finalists if r['model'] == model and r['split'] == 'test']


metrics = read(A/'metrics.csv')
effects = read(A/'tables/paired_seed_averages.csv')
graphs = read(A/'graph_structure.csv')
audit = load(A/'audit/variants.json')
manifest = load(A/'manifest.json')
hybrid = next(r for r in manifest if r['experiment']['phase'] == 'hybrids')
cohorts = hybrid['cohorts']
stats = load(ROOT/'results/analysis/data_statistics.json')
trials = read(C/'trials.csv')
finalists = read(C/'finalists.csv')
curves = read(C/'learning_curves.csv')
groups = read(C/'subgroups.csv')
stack = 'cat_stack_logistic'
root = 'cat_stack_root_logistic'
cat = 'catboost_union'
net = 'cat_ensemble_gnn'
local = 'cat_ensemble_root'
pipeline = [(cat, 'hybrids', 'CatBoost'), (root, 'ensemble_control', 'Корневой стекинг'),
            (stack, 'hybrids', 'Графовый стекинг')]
rank = [r for r in load(A/'diagnostics/hybrid_errors_rank_contributions.json')
        if r['window'] == 'test' and r['model'] == stack and r['reference'] == root]
segments = [mean(sum(p['ap_delta'] for p in r['ap_by_rank_range'][a:b]) for r in rank)
            for a,b in [(0,3),(3,4),(4,6)]]
assert len(rank) == 3 and abs(sum(segments)-contrast(stack, root)[0]) < 1e-10
original = {'catboost_raw': 'CatBoost', 'lightgbm_history': 'LightGBM + история',
            'lightgbm_raw': 'LightGBM', 'catboost_history': 'CatBoost + история',
            'full_gnn': 'Full GNN', 'legacy_temporal': 'Временная сеть',
            'best_classical': 'GraphConv', 'neighbor_only': 'Neighbor-only',
            'entity_only': 'Entity-only', 'root_only': 'Root-only', 'best_mlp': 'MLP'}
ARMS = {'cat': 'CatBoost', 'calibrated': 'CatBoost с калибровкой',
        'augmented': 'CatBoost с метками метамодели', 'root': 'Стекинг без сообщений',
        'G0': 'Стекинг G0', 'G2': 'Стекинг G2', 'G4': 'Стекинг G4',
        'history': 'Стекинг с агрегатами G2'}
checks = {key: [load(p) for p in sorted((OUT/'controls').glob(key+'_*.json'))]
          for key in ('small', 'full')}


def check_inputs():
    assert len(trials) == 215 and len([r for r in finalists if r['split']=='test']) == 65
    for g in graphs:
        item = audit['graphs'][g['graph']]
        assert abs(float(g['fraud_root_weighted']) - item['fraud_targets']['root_weighted_fraud_rate']) < 1e-12
        assert int(g['selected_edges']) == item['selected_edges']
    for k, data in checks.items():
        for r in data:
            assert r['complete'] and r['data_sha256'] == stats['source_sha256']
            assert r['environment']['commit'] and not r['environment']['dirty']
            assert r['cohorts']['test'] == cohorts['test']
            for record in r['results'].values():
                hits = record['hits']
                assert list(hits.values()) == sorted(hits.values())
                assert all(0 <= n <= min(int(k), cohorts['test']['n_positive']) for k, n in hits.items())
            if k == 'small':
                for field in ('train', 'checkpoint', 'development_early'):
                    assert r['cohorts'][field] == cohorts[field]
                assert r['cohorts']['augmented']['n_unique'] == 83252
            else:
                assert r['cohorts']['train'] == next(i for i in manifest if i['experiment']['phase']=='baseline')['cohorts']['train']
        assert len({r['seed'] for r in data}) == len(data)


def tables():
    check_inputs()
    lines = ['% Generated by scripts/paper_data.py from public aggregates.']
    def cmd(key, value):
        lines.append(r'\newcommand{\m' + key + '}{' + str(value) + '}')
    def tab(key, body):
        cmd(key, '\n'+'\n'.join(' & '.join(row)+r' \\' for row in body)+'\n')
    def size(key, n):
        cmd(key, format(int(n), ',').replace(',', r'\,'))
    for k, name in [('n','N'), ('positive','Fraud')]:
        size(name, stats['transaction'][k])
    for key, name in [('identity_rows','IdRows'), ('transformed_numeric_features','Num'),
                      ('categorical_fields','Cat'), ('source_features_excluding_ids_label_time','Fields')]:
        size(name,stats[key])
    for key, val in [('Pct', stats['transaction']['fraud_rate']), ('Missing', stats['missing_fraction'])]:
        cmd(key,fmt(val*100,2))
    for k, name in [('train','Train'),('val','Val'),('test','Test')]:
        for label, field in [('', 'n'),('Pos','positive')]:
            size(name+label, stats['splits'][k][field])
    for k, name in [('train','Base'), ('checkpoint','Check'), ('development_early','Meta'),
                    ('development_late','Late'), ('train_A','Half')]:
        size(name, cohorts[k]['n_unique'])
    size('Aug',cohorts['train']['n_unique']+cohorts['development_early']['n_unique'])
    size('ValFirst',cohorts['validation']['n_unique']-cohorts['development_early']['n_unique']-cohorts['development_late']['n_unique'])
    screen = next(i for i in manifest if i['experiment']['phase']=='screen')
    size('Screen', screen['cohorts']['development_late']['n_unique'])
    size('Audit',audit['sample_size'])
    size('AuditPos',audit['sample_positive'])
    for k in ('A','B','C'):
        size('Stage'+k, sum(r['stage']==k and r['split'] in ['val'] for r in trials+finalists))
    size('Fits',len(trials)+sum(r['split']=='test' for r in finalists))
    for key,i in [('Zero',0),('Two',2),('Four',4)]:
        cmd('Share'+key,fmt(100*float(graphs[i]['fraud_root_weighted']),2))
    cmd('Cover',fmt(100*(1-float(graphs[2]['isolated_fraction'])),1))
    tab('Structures',[[g['graph'],fmt(100*(1-float(g['isolated_fraction'])),2),
                       fmt(g['pool_degree_p50'],0),fmt(float(g['selected_edges'])/int(g['sample_roots']),2),
                       fmt(g['selected_age_p50_hours'],2),fmt(100*float(g['fraud_root_weighted']),2),
                       fmt(100*float(g['legitimate_root_weighted']),2)] for g in graphs])
    body=[]
    for model,desc in original.items():
        r,=rows(model,'baseline','full')
        body.append([desc,fmt(r['average_precision']),fmt(r['precision@1000'],3),fmt(r['fit_s'],1),
                     fmt(r['inference_s'],2),fmt(float(r['model_peak_ram_bytes'])/2**30,2)])
    tab('Baseline',body)
    cmd('CatAP',body[0][1])
    cmd('FullAP',body[4][1])
    cmd('HistS',fmt(rows('lightgbm_history','baseline','full')[0]['history_s'],2))
    body=[]
    for model,desc in [('matched_root','Root-only'),('matched_entity','Entity-only'),
                       ('neighbor_only','Neighbor-only'),('matched_full','Full GNN')]:
        test=final(model)
        body.append([desc]+[pm(samples([r for r in finalists if r['model']==model and r['split']==split]))
                            for split in ['val_holdout_early','val_holdout_late','test']])
    tab('Factorial',body)
    body=[]
    for label, left, right, budget in [
        ('Full GNN, G4 и G0','G4_full','G0_full','full'),
        ('Neighbor-only, G4 и G0','G4_neighbor','G0_neighbor','full'),
        ('CatBoost, G2 и G0','G2_cat','G0_cat','full'),
        ('LightGBM, G2 и G0','G2_lgb','G0_lgb','full'),
        ('MLP, G4 и строка','G4_mlp','mlp_raw','full'),
        ('Full GNN и Entity-only','full_gnn','full_entity_matched','full'),
        ('Neighbor-only и Root-only','neighbor_only','neighbor_root_matched','full')]:
        delta, ci = pair(left,right,budget=budget)
        late=contrast(left,right,budget,'outer_late')[0]
        body.append([label,fmt(late,signed=True),delta,ci])
    tab('Change',body)
    for k,m in [('Old','G0_full'),('Rare','G4_full')]:
        cmd(k,pm(vector(m,'confirm','full')))
    cmd('RareDelta',body[0][2])
    cmd('RareLate',body[0][1])
    cmd('SmallMsg',fmt(contrast('full_gnn','full_entity_matched')[0],signed=True))
    for key, name in [('Recent','recent'),('Soft','soft'),('Top','soft_k3')]:
        cmd(key,fmt(vector('G2_neighbor_'+name,'selectors','16384','development_late')[0]))
        r,=rows('G2_neighbor_'+name,'selectors','16384','validation')
        cmd(key+'Time',fmt(r['inference_s'],2))
    cmd('Pruned',fmt(100*(1-int(r['message_edges'])/int(r['encoded_candidate_edges'])),1))
    for key,kind in [('Trees',cat),('Root',root),('Stack',stack),('Solo',net),('Local',local),
                     ('Correction','cat_correction_rare_w05')]:
        stage='ensemble_control' if kind in (root,local) else 'hybrids'
        values=vector(kind,stage)
        cmd(key,fmt(mean(values)))
        cmd(key+'Spread',pm(values))
        cmd(key+'Prec',fmt(mean(vector(kind,stage,key='precision@1000')),3))
        if kind in (root, stack):
            cmd(key+'Hits',round(1000*mean(vector(kind,stage,key='precision@1000'))))
        cmd(key+'Seconds',fmt(mean(vector(kind,stage,key='inference_s')),2))
    body=[]
    for model,phase,desc in pipeline:
        def avg(field):
            return mean(vector(model,phase,key=field))
        body.append([desc,pm(vector(model,phase)),pm(vector(model,phase,key='precision@1000'),3),
                     fmt(avg('fit_s'),1),fmt(avg('inference_s'),2),fmt(stats['splits']['test']['n']/avg('inference_s')/1000,1)])
    tab('Comparison',body)
    for key, m, ref in [('Solo',net,local),('Extra',stack,root),('Total',stack,cat),('Neural',root,cat)]:
        v, ci=pair(m,ref)
        cmd(key+'Diff',v)
        cmd(key+'CI',ci)
        cmd(key+'Week',pair(m,ref,days=7)[1])
    cmd('SoloList',', '.join(fmt(v-w,signed=True) for v,w in zip(vector(net,'hybrids'),vector(local,'ensemble_control'))))
    for k,d in zip(['Front','Middle','Tail'],segments):
        cmd(k,fmt(d,signed=True))
    cmd('SampleS',fmt(mean(vector(stack,'hybrids',key='sampling_s')),2))
    cmd('Memory',fmt(max(vector(net,'hybrids',key='model_peak_gpu_bytes'))/2**30,2))
    cmd('Index',fmt(graphs[2]['index_s'],2))
    cmd('Candidate',fmt(graphs[2]['candidate_selection_s'],2))
    cmd('Residual',fmt(mean(vector('cat_correction_rare_w05','hybrids'))-mean(vector(cat,'hybrids')),signed=True))
    cmd('Better',sum(float(u['average_precision'])>float(v['average_precision'])
                     for w in ['outer_early','outer_middle','outer_late','test']
                     for u,v in zip(rows(stack,'hybrids',split=w),rows(cat,'hybrids',split=w))))
    for group in ('Low','Medium','High'):
        g=[r for r in groups if r['model']=='neighbor_only' and r['split']=='test' and r['factor']=='degree' and r['level']==group]
        cmd(group,fmt(mean(samples(g,'ap_delta')),signed=True))
    cmd('ExtraEN', format(contrast(stack, root)[0], '.4f'))
    ordered = []
    for key, data in checks.items():
        if not data:
            continue
        def display(vals, digits=4):
            return pm(vals,digits) if len(vals)>1 else fmt(vals[0],digits)
        def arr(arm,metric):
            return [r['results'][arm][metric] for r in data]
        tab(key.title()+'Checks',[[desc,display(arr(k,'ap')),
              display([r['results'][k]['hits']['1000']/1000 for r in data],3),
              fmt(mean(arr(k,'brier')),5)] for k,desc in ARMS.items() if k in data[0]['results']])
        cmd(key.title()+'Count',len(data))
        cmd(key.title()+'Delta',fmt(mean(arr('G2','ap'))-mean(arr('cat','ap')),signed=True))
        tag=key.title()
        common=data[0]['cohorts']
        size(tag+'Meta',common['development_early']['n_unique'])
        size(tag+'Check',common['checkpoint']['n_unique'])
        size(tag+'Used',sum(common[f]['n_unique'] for f in ('train','checkpoint','development_early')))
        for record in data:
            for arm,m in record['results'].items():
                for b,found in m['hits'].items():
                    pos=record['cohorts']['test']['n_positive']
                    ordered.append([key,record['seed'],arm,b,found,pos,found/int(b),found/pos,m['ap'],m['brier']])
        for stub, arm in [('Cat','cat'),('Graph','G2'),('Root','root')]:
            cmd(tag+stub,fmt(mean(arr(arm,'ap'))))
        paired=OUT/'controls'/f'paired_{key}.json'
        if paired.exists():
            diffs={(row['reference'], row['block_days']):row for row in load(paired)}
            body=[]
            for arm,desc in ARMS.items():
                if (arm,1) in diffs:
                    def interval(days):
                        lo,hi=diffs[arm,days]['interval_95']
                        return '['+fmt(lo,signed=True)+', '+fmt(hi,signed=True)+']'
                    body.append([desc,fmt(diffs[arm,1]['ap_delta'],signed=True),interval(1),interval(7)])
                    if arm=='augmented':
                        cmd('FairCI',interval(1))
                    if arm=='root':
                        cmd(tag+'Messages',body[-1][1])
            tab(tag+'Pairs',body)
        if key=='small':
            body=[]
            for arm in ARMS:
                if 'curve' not in data[0]['results'][arm]:
                    continue
                chosen=[]
                for m in (r['results'][arm] for r in data):
                    epoch, = [e for e in m['curve'] if e['epoch']==m['training']['best_epoch']]
                    chosen.append(epoch)
                body.append([{'history':'MLP с историей', 'root':'Корневая'}.get(arm,arm),
                             str(data[0]['results'][arm]['training']['parameters']),
                             ', '.join(str(e['epoch']) for e in chosen),
                             fmt(mean(e['loss'] for e in chosen),3),
                             fmt(mean(e['validation']['average_precision'] for e in chosen)),
                             fmt(mean(r['results'][arm]['neural']['ap'] for r in data))])
            tab('Losses',body)
            cmd('HistoryAP',fmt(mean(arr('history','ap'))))
            cmd('GZeroAP',fmt(mean(arr('G0','ap'))))
            cmd('GFourAP',fmt(mean(arr('G4','ap'))))
            cmd('Fair',fmt(mean(arr('G2','ap'))-mean(arr('augmented','ap')),signed=True))
            cmd('AugAP',fmt(mean(arr('augmented','ap'))))
    with (OUT/'operating_points.csv').open('w',newline='',encoding='utf8') as stream:
        writer=csv.writer(stream,lineterminator='\n')
        writer.writerow(['protocol','seed','arm','budget','hits','positives','precision','recall','ap','brier'])
        writer.writerows(ordered)
    (OUT/'numbers.tex').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__ == '__main__':
    tables()
