"""Offline publication checks. Does not read data/raw or results/runs."""
import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import re
import subprocess

from paper_data import ROOT, OUT, checks, check_inputs, load, vector, cat, root, stack, C, trials, finalists, stats

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--pdf', action='store_true')
args = parser.parse_args()
check_inputs()
# Each architecture job contains several fits. Bind all split rows to the
# exact config, labelled training cohort and evaluation cohort of that job.
runs = {r['run']: r for r in load(C/'manifest.json')}
fits = defaultdict(set)
for name, record in runs.items():
    config = C/'configs'/name/'config.yaml'
    assert hashlib.sha256(config.read_bytes()).hexdigest() == record['files_sha256']['config.yaml'], name
    assert record['data_sha256'] == stats['source_sha256'] and not record['environment']['dirty']
for metric in trials + finalists:
    source = runs[metric['run']]
    assert all(metric[k] == str(source[k]) for k in ('stage','seed','budget','commit','code_sha256'))
    cohort = source['cohorts'][metric['split']]
    assert metric['cohort_sha256'] == cohort['sha256_ordered_ids_int64_le']
    assert metric['training_cohort_sha256'] == source['cohorts']['union']['sha256_ordered_ids_int64_le']
    assert int(metric['targets']) == cohort['n_unique'] and int(metric['positive']) == cohort['n_positive']
    assert 0 <= float(metric['average_precision']) <= 1
    key = metric['run'], metric['model'], metric['configuration_sha256']
    assert metric['split'] not in fits[key]
    fits[key].add(metric['split'])
assert len(fits) == 280 and len(runs) == 54
for (name, _, _), periods in fits.items():
    assert periods == ({'val', 'checkpoint_val', 'val_holdout_early', 'val_holdout_late', 'test'}
                       if runs[name]['stage']=='C' else {'val'})
print(f'{len(fits)} architecture fits across {len(runs)} versioned configurations verified')
text = lambda f: (ROOT/f).read_text(encoding='utf8')
bib = text('paper/references.bib')
review = text('linkreview.md')
paper = text('paper/main.tex') + text('paper/controls.tex')
slides = text('slides/main.tex') + text('slides/o_slide.tex')
title = re.search(r'\\title\{([^}]+)',paper)[1]
assert title in text('README.md') and title in text('docs/group_links.md')
for name in ['README.md','AGENT_HANDOFF.md','linkreview.md','results/final/README.md',
             'slides/README.md','slides/questions.md', 'docs/experimental_report.md',
             'docs/reproducibility.md','docs/final_course_checklist.md','docs/course_materials.md',
             'reviews/review.md','reviews/response_to_review.md','reviews/submission.md']:
    for link in re.findall(r'\]\(([^ )]+)\)', text(name)):
        if '://' not in link:
            dest=((ROOT/name).parent/link.split('#')[0]).resolve()
            assert dest.is_relative_to(ROOT) and dest.exists(), (name,link)
checklist=text('docs/final_course_checklist.md')
assert re.findall(r'^\| ([A-Z])\. ',checklist,re.M)==list('ALIPXBRCVOTEDMWJSF')
for entry in [r'@\w+\{(\w+),',r'\s+doi\s*=\s*\{([^}]+)',r'\s+title\s*=\s*(.+)',r'url\s*=\s*\{([^}]+)']:
    for k,n in Counter(re.findall(entry,bib)).items():
        assert n==1, k
keys=set(re.findall(r'@\w+\{(\w+),',bib))
reviewed=re.findall(r'\(\x60([a-z0-9]+)\x60\)',review)
assert len(reviewed)==len(set(reviewed))>=40
cited={s.strip() for group in re.findall(r'\\cite\w*\{([^}]+)',paper) for s in group.split(',')}
assert not (cited|set(reviewed))-keys, (cited|set(reviewed))-keys
assert title in text('slides/final_style.tex')
assert hashlib.sha256((ROOT/'paper/neurips_2025.sty').read_bytes()).hexdigest() == \
    '67a960f35da6fecb5a0ce0202fa400459f4c8bb6c294f1a3fdd82fbbd39244c2'
art=set(re.findall(r'\\fig\{[^}]+\}\{([^}]+)',paper)+re.findall(r'\\Chart(?:\[[^]]+\])?\{([^}]+)',slides))
assert len(art)>=10
for name in art:
    assert (ROOT/'figures/final'/f'{name}.pdf').read_bytes().startswith(b'%PDF')
assert not re.search(r'\b0[,.]\d{3,5}\b', paper+slides), 'Use generated macros for metrics'
for p in OUT.rglob('*'):
    if p.is_file():
        assert p.suffix in {'.csv','.md','.json','.tex','.sha256'}, p
        assert not re.search(r'"(?:isFraud|TransactionID|TransactionDT|scores_by_id|logits)"\s*:',text(p))
for key, data in checks.items():
    for doc in data:
        results=doc['results']
        required={'cat','calibrated','root','G2'}
        if key=='small':
            required |= {'G0','G4','augmented','history'}
        assert set(results)==required
        assert doc['settings']['seed']==doc['seed'] and doc['full']==(key=='full')
        assert results['calibrated']['meta']['beta'][0]>0
        assert results['calibrated']['hits']==results['cat']['hits']
        assert results['calibrated']['ap']==results['cat']['ap']
        for arm, metrics in results.items():
            assert 0<=metrics['ap']<=1 and 0<=metrics['brier']<=1
            if 'curve' in metrics:
                history=metrics['curve']
                best=metrics['training']['best_epoch']
                assert history[best-1]['epoch']==best
                assert history[best-1]['validation']['average_precision'] == max(
                    epoch['validation']['average_precision'] for epoch in history)
                assert metrics['training']['objective']=='bce'
            if arm in ('cat','augmented'):
                config=metrics['training']
                assert config['training_labels']==doc['cohorts']['train' if arm=='cat' else arm]['n_unique']
                assert config['fitted_trees']==220
        if key=='small':
            for name, old, stage in [('G2',stack,'hybrids'), ('cat',cat,'hybrids'), ('root',root,'ensemble_control')]:
                ap=vector(old,stage)[doc['seed']-42]
                assert abs(doc['results'][name]['ap']-ap)<1e-10
    paired=OUT/'controls'/f'paired_{key}.json'
    assert [r['seed'] for r in data]==([42,43,44] if key=='small' else [42])
    assert paired.exists()
    if paired.exists():
        comparisons=load(paired)
        pairs={(ref,d) for ref in required-{'G2','calibrated'} for d in (1,7)}
        assert {(r['reference'],r['block_days']) for r in comparisons}==pairs
        assert len(comparisons)==len(pairs)
        for row in comparisons:
            assert row['model']=='G2' and row['block_seconds']==86400*row['block_days']
            assert row['seeds']==[d['seed'] for d in data]
            assert row['test_sha256']==data[0]['cohorts']['test']['sha256_ordered_ids_int64_le']
            assert row['replicates']==5000
            values=[d['results'][row['model']]['ap']-d['results'][row['reference']]['ap'] for d in data]
            assert abs(sum(values)/len(values)-row['ap_delta'])<1e-10
            assert row['interval_95'][0] <= row['interval_95'][1]
abstract=paper.split(r'\begin{abstract}')[1].split(r'\end{abstract}')[0].strip()
assert r'\cite' not in abstract and 5<=abstract.count('.')<=7
main_frames = 11
assert len(re.findall(r'\\begin{frame}',text('slides/main.tex').split(r'\appendix')[0]))==main_frames
print(f'{len(reviewed)} reviewed papers, {len(cited)} citations, {len(art)} vector graphics verified')
if args.pdf:
    for name in ['paper/main','slides/main','slides/five_minutes','slides/m_talk','slides/o_slide']:
        path=ROOT/(name+'.pdf')
        pages=subprocess.check_output(['pdftotext','-layout',path,'-']).decode().rstrip('\f').split('\f')
        assert all(len(p.strip())>30 for p in pages),name
        if name!='slides/m_talk':
            flat=' '.join(pages[0].split())
            assert title in flat and 'Синавчиан Никита Александрович' in flat,name
        if name=='slides/main':
            assert len(pages)==main_frames+6
            defense=pages[:main_frames]
        if name=='slides/five_minutes':
            assert pages==defense
            assert pages[1].lstrip().startswith('Цель работы')
            assert pages[-1].lstrip().startswith('Итоги работы')
            for label in ('CatBoost', 'Без сообщений', 'С графом G2', 'один повтор'):
                assert label in ' '.join(pages[-1].split()), label
        if name=='slides/o_slide':
            assert len(pages)==1
        assert '??' not in ''.join(pages)
        logs=ROOT/(name+'.log')
        if logs.exists():
            errors=re.findall(r'^.*(?:Overfull|Missing character|undefined references|Citation .+ undefined).*$',
                              text(logs),re.M|re.I)
            assert not errors,errors[:4]
        print(f'{name}.pdf: {len(pages)} pages')
