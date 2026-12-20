"""Stratified bootstrap of matched backgrounds and repeats."""
import numpy as np
from .size_analysis import STEPS, METHODS
def resampling(depth,n=10000):
    rng = np.random.default_rng(20122602)
    w = np.zeros((n+1,len(depth)))
    w[0] = 1
    for d in np.unique(depth):
        ids = np.flatnonzero(depth==d)
        w[1:,ids] = rng.multinomial(len(ids),np.ones(len(ids))/len(ids),size=n)
    return w


def table(s, draws=10000):
    w = resampling(s.depth,draws)
    rows = []
    for depth in ['all', 0, 10, 20]:
        g = np.ones(len(s.depth),bool) if depth=='all' else s.depth==depth
        n = int(g.sum())
        W = w[:,g]/n
        def add(metric, x):
            if np.ndim(x)!=2 or x.shape!=(draws+1,4):
                raise ValueError((metric,x.shape))
            for k,t in enumerate(STEPS):
                valid = np.isfinite(x[1:,k])
                est = x[0,k]
                lo,hi = (np.quantile(x[1:,k][valid],[.025,.975])
                         if valid.all() else (np.nan,np.nan))
                rows.append(dict(top_mm=depth,n=n,presses=t,metric=metric,mean=est,lo=lo,hi=hi,
                                 valid_boot=int(valid.sum())))
        acc = {}
        for m in ['z','dense',*METHODS]:
            a = getattr(s,m+'_acc')[g]
            acc[m] = W@a.mean(1)
            add(m+'_accuracy',acc[m])
            add(m+'_A_recall',W@a[:,0])
            add(m+'_B_recall',W@a[:,1])
        for a,b in [('dense','z'),('center_H','frozen'),('secant','center_H'),
                    ('quadratic','secant'),('quadratic','frozen'),('z','frozen'),('z','quadratic')]:
            add(a+'_minus_'+b,acc[a]-acc[b])
        auc = {}
        for m in ['z','dense']:
            # Compare unlike arms from distinct backgrounds in the same fold.
            # Avoid cross-fold scale artifacts and matched-pair comparisons.
            ids = np.flatnonzero(g)
            same = (s.fold[ids,None] == s.fold[None,ids]) & ~np.eye(n,dtype=bool)
            denom = ((W@same)*W).sum(1)
            auc[m] = np.stack([((W@(a*same))*W).sum(1)/denom
                               for a in getattr(s,m+'_auc')[g][:,g].transpose(2,0,1)],axis=1)
            add(m+'_auc',auc[m])
        add('dense_minus_z_auc',auc['dense']-auc['z'])
        vals = {}
        for key in ['h_energy','along','retained','mismatch']+[
                name+'_'+p+k for name in ('dense','z') for p in ('c','d') for k in ('','_raw','_floor')]:
            vals[key] = W@getattr(s,key)[g]
            add(key,vals[key])
        def ratio(a,b):
            return np.divide(a,b,out=np.full_like(a,np.nan),where=(b>0))
        add('slope',ratio(vals['along'],vals['h_energy']))
        add('signed_alignment',ratio(vals['along'],np.sqrt(np.clip(vals['h_energy']*vals['z_d'],0,None))))
        add('H_fraction',ratio(vals['retained'],vals['z_d']))
        add('Z_fraction',ratio(vals['z_d'],vals['dense_d']))
        add('curvature_over_gap_z',ratio(vals['z_c'],vals['z_d']))
        add('curvature_over_gap_dense',ratio(vals['dense_c'],vals['dense_d']))
        add('mismatch_over_gap_z',ratio(vals['mismatch'],vals['z_d']))
    return rows
