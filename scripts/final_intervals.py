"""Audit final saved scores, then pair G2 with each fixed alternative by common blocks."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'code'))
from fraudgnn.metrics import paired_ap_effects, ranked_indices


def digest(ids):
    return hashlib.sha256(np.asarray(ids, dtype='<i8').tobytes()).hexdigest()


def summarize(folder, size, seeds, repeats=5000):
    scores, first, train = {}, None, None
    references = ['cat', 'root']
    if size == 'small':
        references.extend(['augmented', 'G0', 'G4', 'history'])
    for seed in seeds:
        name = f'{size}_{seed}'
        doc = json.loads((folder/(name+'.json')).read_bytes())
        cohort = doc['cohorts']
        if not doc['complete'] or doc['seed'] != seed or doc['full'] != (size=='full'):
            raise ValueError(f'Incomplete or mismatched run {name}')
        work = folder/name
        config_hash = hashlib.sha256((work/'config.yaml').read_bytes()).hexdigest()
        if config_hash != doc['config_sha256']:
            raise ValueError(f'Configuration changed for {name}')
        if first is None:
            train = cohort
            raw = Path(doc['settings']['data']['path'])/'train_transaction.csv'
            if hashlib.file_digest(raw.open('rb'), 'sha256').hexdigest() != doc['data_sha256'][raw.name]:
                raise ValueError('Source file has changed')
            frame = pd.read_csv(raw, usecols=['TransactionID', 'TransactionDT', 'isFraud'])
            first = frame.set_index('TransactionID', verify_integrity=True)
        if train != cohort:
            raise ValueError('Unequal cohorts across seeds')
        with np.load(work/'transaction_ids.npz', allow_pickle=False) as archive:
            for k, item in cohort.items():
                if digest(archive[k]) != item['sha256_ordered_ids_int64_le']:
                    raise ValueError(f'ID mismatch for {name}/{k}')
            ids = archive['test']
            if not np.array_equal(archive['augmented'], np.r_[archive['train'], archive['development_early']]):
                raise ValueError('Training and development union mismatch')
        y = first.loc[ids, 'isFraud'].to_numpy()
        t = first.loc[ids, 'TransactionDT'].to_numpy()
        for arm, result in doc['results'].items():
            z = np.load(work/(arm+'.npy'), allow_pickle=False)
            hits = np.cumsum(y[ranked_indices(z, ids)])
            if abs(average_precision_score(y, z)-result['ap'])>1e-12 or any(
                    hits[int(k)-1]!=v for k,v in result['hits'].items()):
                raise ValueError(f'Ranking mismatch for {name}/{arm}')
            if arm!='calibrated':
                scores[f'{arm}_{seed}'] = z
    terms = {ref:[(f'{arm}_{seed}',sign/len(seeds)) for seed in seeds
                  for arm,sign in [('G2',1),(ref,-1)]] for ref in references}
    results = []
    for days in (1,7):
        estimates = paired_ap_effects(y, scores, terms, t, days*86400, repeats, 42)
        for ref, estimate in estimates.items():
            results.append(dict(model='G2',reference=ref,block_days=days,seeds=seeds,
                                test_sha256=digest(ids),**estimate))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results/runs/final'))
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42,43,44])
    parser.add_argument('--repeats', type=int, default=5000)
    args = parser.parse_args()
    size = 'full' if args.full else 'small'
    if len(set(args.seeds)) != len(args.seeds):
        parser.error('Training seeds must be distinct')
    with threadpool_limits(limits=1):
        estimates = summarize(args.output, size, args.seeds, args.repeats)
    (args.output/f'paired_{size}.json').write_text(json.dumps(estimates,indent=2,allow_nan=False)+'\n')
    print(f'{len(estimates)} synchronized contrasts verified for {size}, seeds {args.seeds}')
