"""Cross-fitted force/indentation likelihood and held-out fixed-schedule replay."""
import hashlib
import json

import numpy as np

from .. import blind_contact as bc
from . import DATA
from .joint import partition
from .scale_law import fit, transform

SEED=14620101
COLUMNS={'ZF':[0,1,2],'ZP':[3],'ZFP':[0,1,2,3]}
ARMS=['Z',*COLUMNS]


def ridge_probe(train_x,train_e,hold_x):
    # Diagnostic only. Features are centered patterns and targets are OOF residuals.
    X=train_x-train_x.mean(1,keepdims=True)
    T=hold_x-hold_x.mean(1,keepdims=True)
    m=X.mean(0)
    X=X-m
    lhs=X.T@X
    return (T-m)@np.linalg.solve(lhs+.1*np.trace(lhs)*np.eye(X.shape[1]),X.T@train_e)


def design():
    """Fit each fold with no access to its held-out labels."""
    root = DATA / 'joint'
    meta = json.loads((root / 'intake.json').read_text())
    if hashlib.sha256((root / 'data.npz').read_bytes()).hexdigest() != meta['data']:
        raise ValueError("Input archive hash mismatch")
    with np.load(root/'data.npz', allow_pickle=False) as f:
        x,Z,F,P,pairs,sigma=[f[k] for k in ['x','Z','F','P','pairs','sigma']]
    assert Z.shape==(512,12,16) and np.array_equal(np.sort(pairs.ravel()),np.arange(512))
    s=x.mean(1)
    Y=np.concatenate([F+np.random.default_rng([14610101,3]).standard_normal(F.shape)*sigma,
                      (P+.05*np.random.default_rng([SEED,1]).normal(size=P.shape))[:,:,None]],2)
    assert np.isfinite(Y).all()
    params=dict(Z=Z,voxel=np.random.default_rng([SEED,3]).integers(216,size=len(x)))
    rows={arm:np.zeros((len(x),12,2)) for arm in COLUMNS}
    oof=dict(fold=np.full(len(x),-1),deranged=np.zeros(len(x)),gls=np.zeros(len(x)),
             chi=np.zeros((len(x),12)),err=np.zeros((len(x),48)),probe=np.zeros((len(x),48)))
    report=[]
    for fold,(hold,parts) in enumerate(partition(pairs)):
        train=np.concatenate(parts)
        labels=np.repeat(np.arange(4),[len(g) for g in parts])
        assert not np.any(np.isin(hold,train)) and len(hold)==64
        assert np.all(oof['fold'][hold]<0)
        oof['fold'][hold]=fold
        model=fit(Z[train],Y[train],s[train],labels)
        np.savez(root/f'law_{fold}.npz',**model)
        for arm,col in COLUMNS.items():
            v,b=transform(model,Z[hold],Y[hold],col)
            rows[arm][hold,:,0]=(b*b).sum(1)
            rows[arm][hold,:,1]=(v*b).sum(2)
        white=v-b[None]*s[hold,None,None]
        oof['chi'][hold]=np.mean(white**2,2)
        scale=np.sqrt(np.diag(model['C']))
        real=white.reshape(len(hold),-1)@np.linalg.cholesky(model['C']).T
        oof['err'][hold]=real/scale
        oof['probe'][hold]=ridge_probe(x[train],model['cal_res']/scale,x[hold])
        wrong,_=transform(model,Z[hold],Y[np.roll(hold,1)],COLUMNS['ZFP'])
        for key,read in [('gls',v),('deranged',wrong)]:
            oof[key][hold]=(read*b).sum((1,2))/np.sum(b*b)
        audit=0.
        for t in (1,3,6,12):
            m=t*4
            z=Z[hold,:t].reshape(len(hold),-1)
            e=Y[hold,:t].reshape(len(hold),-1)-model['a'][:t].ravel()-z@model['B'][:m,:16*t].T
            slope=model['b'][:t].ravel()
            w=np.linalg.solve(model['C'][:m,:m],slope)
            expected=np.column_stack([np.repeat(slope@w,len(hold)),e@w])
            got=rows['ZFP'][hold,:t].sum(1)
            np.testing.assert_allclose(got,expected,rtol=1e-9,atol=1e-9)
            audit=max(audit,float(np.max(abs(got-expected))))
        report.append(dict(fold=fold,ridge=model['ridge'],shrink=float(model['shrinkage']),
                           loss=model['ridge_scores'].tolist(),max_prefix_error=audit,
                           nominal_sd={k:float(1/np.sqrt(a[hold[0],:,0].sum())) for k,a in rows.items()}))
    assert (oof['fold']>=0).all()
    return dict(**params, **rows), report, oof


def standard(A,Z,model,C):
    centered=Z-model.mu[A]
    G=[]
    r=[]
    for j in range(1,13):
        ids=A[:j]
        h,v,S=bc.innovation(C,ids,model.H[ids],centered[:j])
        u,q=bc.increment(h,v,S)
        G.append(u)
        r.append(q)
    return np.stack(G),np.stack(r)


def replay(data, i, arm="ZFP"):
    """Return probabilities, posterior means and within-chain intervals at 1, 3, 6, 12."""
    from .. import smc
    from ..runtime import load_components
    from ..blind_route import record
    import torch
    if arm not in ARMS or i not in range(512):
        raise ValueError("Choose a valid sensor arm and object index 0..511.")
    engine, model, covariance = load_components("delta_h")
    actions = np.asarray(json.loads((DATA / "joint/intake.json").read_text())["actions"])
    G, r = standard(actions, data['Z'][i], model, covariance)
    if arm != "Z":
        # The scalar sensitive direction is the field average. Its outer product
        # is a constant 216 by 216 matrix in the original log stiffness space.
        extra = data[arm][i]
        G += extra[:, 0, None, None] / 216**2
        r += extra[:, 1, None] / 216
    seed = 14530101 + 100000 + 20*i
    state = smc.Belief(engine, seed)
    rows = []
    for step, action in enumerate(actions, 1):
        state.advance(int(action), G[step-1], r[step-1])
        if step in (1, 3, 6, 12):
            saved = state.recorder
            if step < 6:
                state.recorder = torch.Generator(device=smc.DEVICE).manual_seed(seed+500000+step)
            rows.append(record(state, smc.sample_sparse, data["voxel"][i]))
            state.recorder = saved
    return {k:np.stack([row[k] for row in rows]) for k in rows[0]}


def _bootstrap(pairs, draws=10000):
    """Weight row zero represents the observed sample. Other rows resample pairs."""
    rng = np.random.default_rng([SEED,2])
    n = len(pairs)
    W = rng.multinomial(n,np.full(n,1/n),size=draws)
    w = np.ones((draws+1,2*n))
    w[1:,pairs.ravel()] = W.repeat(2,axis=1)
    return w


def estimates(row,w,s):
    """Paired resampling with fresh denominators, roots and regression slopes."""
    keys = list(row)
    data = np.column_stack([row[k] for k in keys])
    for name in ('scale','spatial'):
        data[:,keys.index(name)] **= 2
    valid = np.isfinite(data)
    den = w@valid.astype(float)
    if den.min() <= 0:
        raise ValueError('An entire resample lacks a required stratum')
    mat = (w @ np.where(valid,data,0.))/den
    res = dict(zip(keys,mat.T))
    for name in ('scale','spatial'):
        res[name] = np.sqrt(res[name])
    raw = w @ np.stack((s,s*s,s*row['scale_hat']),axis=1)/len(s)
    var = raw[:,1]-raw[:,0]**2
    if var.min() <= 0:
        raise ValueError('A scale calibration slope is undefined')
    res['slope'] = (raw[:,2]-raw[:,0]*res['scale_hat'])/var
    return res


def decide(summary,changes):
    r = {(v['arm'],v['metric']):v for v in summary+changes if v['step']==12}
    check = dict(scale_superior=r['ZFP-Z','scale']['high']<0,
                 spatial_noninferior=r['ZFP-Z','spatial']['high']<.0075,
                 spatial_beats_direct=r['ZFP-direct','spatial']['high']<0,
                 mask_ap_noninferior=r['ZFP-Z','ap']['low']>-.010)
    cal = {k:.85<=r['ZFP',k]['mean']<=.95 for k in ('s_cov','p_cov','coverage')}
    cal['spatial_preserved'] = r['ZFP-Z','p_cov']['mean'] >= -.020
    return dict(accuracy_checks=check,accuracy_pass=all(check.values()),
                calibration_checks=cal,calibration_pass=all(cal.values()))
