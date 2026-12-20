"""Independent verification of frozen schedule selection and all published AP intervals."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[2] / "results" / "sensing"
ARMS = 'ASBR'
DIFFS = ('A_S','A_B','A_R','S_B','S_R','B_R')
STEPS = (6,12)


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def rows(key):
    with (HERE/(key.lower()+'.csv')).open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


def overlap(seq):
    summary = []
    for t in STEPS:
        for key in DIFFS:
            left,right = key.split('_')
            a,b = seq[left][:,:t],seq[right][:,:t]
            shared = (a[:,:,None] == b[:,None,:]).any(2).sum(1)
            summary.append(dict(step=t,code=key,shared_actions=float(shared.mean()),
                                same_slot_fraction=float((a == b).mean()),
                                identical_path_fraction=float((a == b).all(1).mean())))
    return summary


def verify():
    meta = read(HERE/('selection.json'))
    dev = meta['selection']
    train = meta['training']
    score = meta['evaluation']
    routes = dev['candidates']
    best = 'ap' if routes['ap']['mean_ap']-routes['ig']['mean_ap'] > 1e-12 else 'ig'
    locked = dev['static']
    assert best == dev['selected'] and locked == routes[best]['static'] == train[best]
    assert hashlib.sha256(json.dumps(locked,separators=(',',':')).encode()).hexdigest() == dev['static_sha256']
    panel = rows('PAIRS')
    n = len(panel)
    assert n == dev['n'] == score['all'] == 2*dev['pairs']
    assert all(int(r['pair']) == i//2 and int(r['member']) == i%2 for i,r in enumerate(panel))
    pos = np.array([int(r['positive']) for r in panel],bool)
    both = pos & pos[np.arange(n)^1]
    assert pos.sum() == score['positive'] and both.sum() == 2*score['double_positive_pairs']
    seq = {a:np.array([list(map(int,r[a+'_path'].split())) for r in panel]) for a in ARMS}
    for v in seq.values():
        assert v.shape == (n,12) and np.isin(v,np.flatnonzero(np.arange(150)%6 >= 3)).all()
        assert (np.diff(np.sort(v,axis=1),axis=1)>0).all()
    np.testing.assert_array_equal(seq['B'],seq['A'][np.arange(n)^1])
    assert (seq['S']==locked).all()
    actual = rows('OVERLAP')
    assert [{k:str(v) for k,v in r.items()} for r in overlap(seq)] == actual
    tables = {(int(r['step']),r['code']):r for file in ('TRAJECTORY','COMPARISONS') for r in rows(file)}
    assert len(tables)==120
    rng = np.random.default_rng(13310111)
    draws = rng.integers(n//2,size=(10000,n//2))
    count,err = 0,0.
    for t in STEPS:
        scores = {a:np.array([float(r[a+'_AP'+str(t)]) if hit else 0.
                              for r,hit in zip(panel,pos)]) for a in ARMS}
        assert all(((v[pos]>0)&(v[pos]<=1)).all() for v in scores.values())
        for key in DIFFS:
            scores[key] = scores[key[0]] - scores[key[2]]
        for key,v in scores.items():
            for metric,group in [('ap',pos),('ap_double_positive',both)]:
                if metric != 'ap' and (key not in ('A_B','A_S') or not both.any()):
                    continue
                observed = tables[t,key]
                num = np.where(group,v,0.).reshape(-1,2).sum(1)[draws].sum(1)
                den = group.reshape(-1,2).sum(1)[draws].sum(1)
                ci = np.percentile(num[den>0]/den[den>0],[2.5,97.5])
                got = np.r_[v[group].mean(),ci]
                ref = np.array([float(observed[metric+k]) for k in ('','_low','_high')])
                err = max(err,float(np.abs(got-ref).max()))
                count += 1
    assert err<1e-10
    passed = float(tables[12,'A_S']['ap_low'])>0
    assert score['success']==passed
    assert score['joint_success']==(passed and float(tables[12,'A_B']['ap_low'])>0)
    print('Reproduced',count,'AP intervals. Maximum discrepancy',err)
