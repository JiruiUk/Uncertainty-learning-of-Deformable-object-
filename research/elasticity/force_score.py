"""Score sealed out-of-fold force probes on the registered common path.

No simulation, model selection or fitting. Bootstrap rows 1..10000 are shared
across conditions and targets. Row zero always denotes the observed cohort.
"""
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np


SEED = [14630101, 2]
PRIMARY = tuple((12,c,t) for c in ('S','SZP') for t in ('position','size','contrast'))
WIDTH = dict(position=3, size=1, contrast=1, jump=1, mask=216, presence=1)
CONDITIONS = ('S','SP','SZP','ZP','Srich','SZPrich','Sother')


def weights(pairs, draws=10000):
    n = len(pairs)
    if (pairs.shape!=(n,2) or pairs.dtype.kind not in 'iu' or
            not np.array_equal(np.sort(pairs.ravel()),np.arange(2*n))):
        raise ValueError('Invalid object pair IDs')
    count = np.random.default_rng(SEED).multinomial(n, np.full(n,1/n), size=draws)
    w = np.ones((draws+1, n*2))
    w[1:,pairs[:,0]] = count
    w[1:,pairs[:,1]] = count
    return w


def average_precision(y, scores):
    """AP per positive object. A tied group contributes its final precision."""
    order = np.argsort(-scores, axis=1)
    z = np.take_along_axis(scores, order, axis=1)
    hits = np.take_along_axis(y, order, axis=1).cumsum(1)
    ends = np.column_stack((z[:,1:]!=z[:,:-1],np.ones(len(y),bool)))
    gain = np.diff(np.maximum.accumulate(hits*ends,axis=1),axis=1,prepend=0)
    return (gain*hits/np.arange(1,y.shape[1]+1)).sum(1)/y.sum(1)


def auc(scores, pos, w):
    """Tie-aware ROC area on each resampled population including all negatives."""
    order = np.argsort(scores)
    start = np.r_[0, np.flatnonzero(np.diff(scores[order]))+1]
    y = pos[order]
    val = np.empty(len(w))
    for first in range(0,len(w),256):
        block = w[first:first+256,order]
        p = np.add.reduceat(block*y, start, axis=1)
        n = np.add.reduceat(block*~y, start, axis=1)
        den = p.sum(1)*n.sum(1)
        if np.any(den<=0):
            raise ValueError('ROC area undefined in single-class draw')
        val[first:first+len(block)] = (p*(n.cumsum(1)-.5*n)).sum(1)/den
    return val


def estimates(target, truth, pred, pos, w):
    if target=='presence':
        values = {a:auc(y[:,0],pos,w) for a,y in pred.items()}
    else:
        # Predictors on positives are undefined elsewhere. Put zeros there only
        # in the numerators. The denominator varies in each intact-pair draw.
        values = {}
        v = np.zeros((len(pos),1+len(pred)))
        v[pos,0] = 1
        for j,y in enumerate(pred.values(),1):
            if target=='mask':
                v[pos,j] = average_precision(truth[pos],y[pos])
            else:
                v[pos,j] = np.square(y[pos]-truth[pos]).sum(1)
        sums = w@v
        if np.any(sums[:,0]<=0):
            raise ValueError('No positives in a bootstrap draw')
        means = sums[:,1:]/sums[:,:1]
        if target!='mask':
            means = np.sqrt(means)
        values.update(zip(pred,means.T))
    values['delta'] = values['force']-values['base']
    if target not in ('mask','presence'):
        if np.any(values['base']<=0):
            raise ValueError('Relative gain undefined for zero baseline error')
        values['gain_pct'] = 100*(1-(values['force']/values['base'])**2)
        if 'shuffle' in pred:
            values['shuffle_gain_pct'] = 100*(1-(values['shuffle']/values['base'])**2)
            values['net_gain_pct'] = values['gain_pct']-values['shuffle_gain_pct']
    return values


def read(root):
    raw = (root/'predictions.npz').read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest!=json.loads((root/'seal.json').read_text())['sha']:
        raise ValueError('Sealed predictions digest mismatch')
    with np.load(io.BytesIO(raw),allow_pickle=False) as f:
        if len(set(f.files))!=len(f.files):
            raise ValueError('Duplicate array name')
        pairs, pos = f['pairs'], f['positive']
        if pairs.shape!=(256,2) or pos.shape!=(512,) or pos.dtype!=bool or pos.sum()!=356:
            raise ValueError('Unexpected cohort')
        y, models = {}, {}
        for key in f.files:
            if '__' not in key or key.startswith('truth__'):
                continue
            step,c,t,arm = key.split('__')
            idx = (int(step),c,t)
            if (idx[0] not in (1,3,6,12) or c not in CONDITIONS or t not in WIDTH or
                    arm not in ('base','force','shuffle') or (idx[0]!=12 and c in CONDITIONS[4:])):
                raise ValueError(f'Unexpected prediction key {key}')
            m = np.ones_like(pos) if t=='presence' else pos
            if t not in y:
                y[t] = f['truth__'+t].astype(float)
                if y[t].shape!=(512,WIDTH[t]) or not np.isfinite(y[t][m]).all():
                    raise ValueError(f'Invalid {t} labels')
                if t=='presence' and not np.array_equal(y[t][:,0],pos):
                    raise ValueError('Presence labels disagree with mask population')
                if t=='mask' and (not np.isin(y[t][m],[0.,1.]).all() or
                                  np.any(y[t][m].sum(1)==0)):
                    raise ValueError('Missing or invalid positive voxel mask')
            a = f[key].astype(float)
            if a.shape!=y[t].shape or not np.isfinite(a[m]).all() or not np.isnan(a[~m]).all():
                raise ValueError(f'Incomplete or out-of-population predictions for {key}')
            if arm in models.setdefault(idx,{}):
                raise ValueError(f'Repeated model {key}')
            models[idx][arm] = a
        if any('shuffle' not in models.get(idx,{}) for idx in PRIMARY):
            raise ValueError('Missing registered primary comparison or placebo')
        for (t,c,target),arms in list(models.items()):
            if not {'base','force'}<=set(arms):
                raise ValueError(f'Incomplete comparison for {t} {c} {target}')
            if target=='position':
                for label,axis in [('lateral',slice(0,2)),('vertical',slice(2,3))]:
                    y[label] = y[target][:,axis]
                    models[t,c,label] = {name:u[:,axis] for name,u in arms.items()}
    return digest,pairs,pos,y,models


def interval(idx,metric,values):
    if not np.isfinite(values).all():
        raise ValueError(f'Nonfinite endpoint {idx} {metric}')
    low,high = np.quantile(values[1:],[.025,.975])
    lower,upper = '',''
    if idx in PRIMARY and metric=='gain_pct':
        tail = .025/len(PRIMARY)
        lower,upper = np.quantile(values[1:],[tail,1-tail])
    t,c,target = idx
    return dict(step=t,condition=c,target=target,metric=metric,mean=float(values[0]),
                low=low,high=high,adjusted_low=lower,adjusted_high=upper)


def score(root):
    root = Path(root)
    digest,pairs,pos,y,models = read(root)
    w = weights(pairs)
    table,primary = [],[]
    for idx in sorted(models):
        step,c,target = idx
        draws = estimates(target,y[target],models[idx],pos,w)
        rows = {k:interval(idx,k,v) for k,v in draws.items()}
        table.extend(rows.values())
        if idx in PRIMARY:
            g = rows['gain_pct']
            net = rows['net_gain_pct']
            tests = dict(adjusted_lower_positive=bool(g['adjusted_low']>0),
                         at_least_one_percent=g['mean']>=1,
                         exceeds_shuffle=bool(net['low']>0))
            primary.append(dict(step=step,condition=c,target=target,gain_pct=g['mean'],
                                adjusted_ci=[g['adjusted_low'],g['adjusted_high']],
                                shuffle_gain_pct=rows['shuffle_gain_pct']['mean'],
                                net_gain_pct=net['mean'],net_ci95=[net['low'],net['high']],
                                tests=tests,supported=all(tests.values())))
    report = dict(predictions_sha256=digest,objects=len(pos),positive=int(pos.sum()),
                  pairs=len(pairs),draws=len(w)-1,seed=SEED,
                  adjusted_confidence=1-.05/len(PRIMARY),primary=primary)
    with (root/'metrics.csv').open('x',encoding='utf-8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    with (root/'decision.json').open('x',encoding='utf-8') as f:
        json.dump(report,f,indent=2,allow_nan=False)
    return report
