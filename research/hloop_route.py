"""Paired feedback with a newly trained sensitivity matrix. No truth inputs."""
from types import SimpleNamespace
from copy import copy
import numpy as np
import torch
from . import cigi as ci
from . import cigi_route as cr
from . import blind_contact as bc

N=768
SEED=13710101
ARMS=('OOA','OOB','NNA','NNB','NOA','NOB','ONA','ONB','OR','NR')


def projection(design,cov):
    # Exactly the original planning compression, including its separate metric.
    g=np.stack([H.T@np.linalg.solve(cov+np.eye(16),H) for H in design])
    eig,v=np.linalg.eigh(g)
    return (np.sqrt(np.maximum(0.,eig[:,-12:]))[:,:,None]*v[:,:,-12:].transpose(0,2,1)).astype('float32')


def models(engine,w,C,path):
    with np.load(path) as f:
        H,P=f['H'],f['planning']
        np.testing.assert_array_equal(f['control'],engine.planning['surface'].cpu().numpy())
    np.testing.assert_allclose(H.sum(2),w.H.sum(2),rtol=0,atol=1e-11)
    np.testing.assert_array_equal(np.flatnonzero((H!=w.H).any((1,2))),ci.D)
    np.testing.assert_array_equal(np.flatnonzero((P!=engine.planning['surface'].cpu().numpy()).any((1,2))),ci.D)
    new=copy(engine)
    new.planning={'surface':torch.as_tensor(P,device=engine.eye.device)}
    assert engine.planning is not new.planning
    worlds={k:SimpleNamespace(H=h,mu=w.mu) for k,h in zip('ON',[w.H,H])}
    planners={k:ci.Planner(e,worlds[k],C) for k,e in zip('ON',[engine,new])}
    return planners,worlds


def play(planners,worlds,C,ids,column,observe):
    out={}
    def pair(arm,path=None):
        model=arm[0]
        rows=[]
        for j,i in enumerate(ids):
            seq=path[j] if path is not None else None
            rows.append(cr.infer(planners[model],worlds[model],C,SEED+100000+20*int(i),
                    lambda a:observe(j,a),column,'S0' if seq is None else None,seq))
        out.update({arm+'_'+key:np.stack([r[key] for r in rows]) for key in rows[0]})
    for m in 'ON':
        pair(m+m+'A')
    random=np.stack([ci.ctrl(SEED,i) for i in ids])
    for m in 'ON':
        pair(m+m+'B',out[m+m+'A_actions'][::-1])
        pair(m+'R',random)
    for m,p in [('N','O'),('O','N')]:
        for arm in 'AB':
            pair(m+p+arm,out[p+p+arm+'_actions'])
    validate(out,ids)
    return out


def validate(z,ids):
    for a in ARMS:
        seq=z[a+'_actions']
        assert seq.shape==(2,12) and np.isin(seq,bc.DEEP).all()
        assert all(len(set(u))==12 for u in seq)
        if a.endswith('R'):
            np.testing.assert_array_equal(seq,np.stack([ci.ctrl(SEED,i) for i in ids]))
        else:
            src=z[a[1]*2+'A_actions']
            np.testing.assert_array_equal(seq,src if a[-1]=='A' else src[::-1])
            if a in ('NNA','OOA'):
                choice=z[a+'_choice']
                assert choice.shape==(2,12,4) and np.isfinite(choice).all()
                np.testing.assert_array_equal(choice[:,:,0],seq)
                np.testing.assert_array_equal(choice[:,:,1],seq)
