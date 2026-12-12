"""Offline publication checks. Does not read data/raw or results/runs."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import re
import subprocess

from paper_data import ROOT, OUT, checks, check_inputs, load, vector, cat, root, stack

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--pdf', action='store_true')
args = parser.parse_args()
check_inputs()
text = lambda f: (ROOT/f).read_text(encoding='utf8')
bib = text('paper/references.bib')
review = text('linkreview.md')
paper = text('paper/main.tex') + text('paper/controls.tex')
slides = text('slides/main.tex') + text('slides/o_slide.tex')
title = re.search(r'\\title\{([^}]+)',paper)[1]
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
        assert p.suffix in {'.csv','.md','.json','.tex'}, p
        assert not re.search(r'"(?:isFraud|TransactionID|TransactionDT|scores_by_id|logits)"\s*:',text(p))
for key, data in checks.items():
    for doc in data:
        if key=='small':
            for name, old, stage in [('G2',stack,'hybrids'), ('cat',cat,'hybrids'), ('root',root,'ensemble_control')]:
                ap=vector(old,stage)[doc['seed']-42]
                assert abs(doc['results'][name]['ap']-ap)<1e-10
    paired=OUT/'controls'/f'paired_{key}.json'
    if paired.exists():
        comparisons=load(paired)
        for row in comparisons:
            assert row['seeds']==[d['seed'] for d in data]
            assert row['test_sha256']==data[0]['cohorts']['test']['sha256_ordered_ids_int64_le']
            assert row['replicates']==5000
            values=[d['results'][row['model']]['ap']-d['results'][row['reference']]['ap'] for d in data]
            assert abs(sum(values)/len(values)-row['ap_delta'])<1e-10
            assert row['interval_95'][0] <= row['interval_95'][1]
print(f'{len(reviewed)} reviewed papers, {len(cited)} citations, {len(art)} vector graphics verified')
if args.pdf:
    for name in ['paper/main','slides/main','slides/m_talk','slides/o_slide']:
        path=ROOT/(name+'.pdf')
        pages=subprocess.check_output(['pdftotext','-layout',path,'-']).decode().rstrip('\f').split('\f')
        assert all(len(p.strip())>30 for p in pages),name
        if name!='slides/m_talk':
            flat=' '.join(pages[0].split())
            assert title in flat and 'Синавчиан Никита Александрович' in flat,name
        if name=='slides/o_slide':
            assert len(pages)==1
        assert '??' not in ''.join(pages)
        logs=ROOT/(name+'.log')
        if logs.exists():
            errors=re.findall(r'^.*(?:Overfull|Missing character|undefined references|Citation .+ undefined).*$',
                              text(logs),re.M|re.I)
            assert not errors,errors[:4]
        print(f'{name}.pdf: {len(pages)} pages')
