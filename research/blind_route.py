"""Streaming controller. No material, masks, reference residuals or lookahead inputs."""
import numpy as np
import torch
from . import blind_contact as b


def record(state,sample,column):
    draws=torch.stack([sample(z,state.law,state.engine,e,state.recorder,b.SMC)[0][0]
                        for z,e in zip(state.z,state.evidence)])
    assert tuple(draws.shape)==(2,b.SMC,216)
    bounds=draws.sort(dim=1).values[:,[int(.05*b.SMC),int(.95*b.SMC)]]
    return dict(prob=state.snapshot(None)['probability'],bounds=bounds.cpu().numpy(),
                mean=draws.mean(1).mean(0).cpu().numpy(),
                var=draws.flatten(0,1).var(0,unbiased=False).cpu().numpy(),
                rankdraws=draws[:,:,column].cpu().numpy())


def choose(state):
    # Restrict only at the argmax. The original SMC must see an empty history at step one.
    saved=state.used
    state.used=saved.clone()
    try:
        state.used.view(1,25,6)[:,:,:3]=True
        return int(state.select('target_ig'))
    finally:
        state.used=saved


def forecast(state,sample,h,v,S):
    # Predict before advancing. Only the independent alert RNG is used here.
    draws=torch.cat([sample(z,state.law,state.engine,e,state.alert,256)[0][0]
                    for z,e in zip(state.z,state.evidence)]).cpu().numpy()
    u=draws@h.T
    return b.scores(v-u.mean(0),S+np.cov(u,rowvar=False))


def path_run(engine,w,C,seed,observe,column,path=None):
    from .smc import FormalBelief, sample_sparse
    sample=sample_sparse
    state=FormalBelief(engine,int(seed))
    actions=[]
    centered=[]
    pred=[]
    result={}
    for k in range(1,13):
        a=choose(state) if path is None else int(path[k-1])
        assert a in b.DEEP and a not in actions
        actions.append(a)
        centered.append(observe(a)-w.mu[a])
        h,v,S=b.innovation(C,actions,w.H[actions],np.stack(centered))
        pred.append(forecast(state,sample,h,v,S))
        state.advance(a,*b.increment(h,v,S))
        if k in (6,12):
            result.update({key+'_'+str(k):q for key,q in record(state,sample,column).items()})
    result.update(actions=np.array(actions),forecast=np.stack(pred))
    assert all(np.isfinite(v).all() for v in result.values())
    return result


def paths(run,ids):
    """First index is inference. Second is the source policy. R is shared."""
    out={}
    def play(label,paths=None):
        data=[run(j,label[0],None if paths is None else paths[j]) for j in range(2)]
        out.update({label+'_'+k:np.stack([r[k] for r in data]) for k in data[0]})
    for m in 'ON':
        play(m+m+'A')
    np.testing.assert_array_equal(out['OOA_actions'][:,0],out['NNA_actions'][:,0])
    ctrl=np.stack([b.random_path(i) for i in ids])
    for m,n in [('O','N'),('N','O')]:
        play(m+m+'B',out[m+m+'A_actions'][::-1])
        play(m+'R',ctrl)
        play(m+n+'A',out[n+n+'A_actions'])
        play(m+n+'B',out[n+n+'A_actions'][::-1])
    for m in 'ON':
        for n in 'ON':
            np.testing.assert_array_equal(out[m+n+'A_actions'],out[n+n+'A_actions'])
            np.testing.assert_array_equal(out[m+n+'B_actions'],out[n+n+'A_actions'][::-1])
        np.testing.assert_array_equal(out[m+'R_actions'],ctrl)
    return out
