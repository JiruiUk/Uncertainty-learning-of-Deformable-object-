"""One immutable posterior update, three planners, paired swaps, one 5 mm uniform path."""
import numpy as np
import torch
from . import blind_contact as b
from . import blind_route as br
from . import cigi as ci


def infer(scorer,w,C,seed,observe,column,mode=None,path=None):
    from .smc import FormalBelief, sample_sparse
    assert (mode is None)!=(path is None)
    sample=sample_sparse
    state=FormalBelief(scorer.engine,int(seed))
    seq,yy,pred,choice=[],[],[],[]
    out={}
    for k in range(1,13):
        if path is None:
            a,info=scorer.select(state,mode,seq)
            choice.append(info)
        else:
            a=int(path[k-1])
        assert a in ci.D and a not in seq
        seq.append(a)
        yy.append(observe(a)-w.mu[a])
        h,v,S=b.innovation(C,seq,w.H[seq],np.stack(yy))
        pred.append(br.forecast(state,sample,h,v,S))
        state.advance(a,*b.increment(h,v,S))
        # Match the previous 6/12 recording RNG exactly. Other draws use a reporting stream.
        if k in (6,12):
            diag=br.record(state,sample,column)
        else:
            original=state.recorder
            state.recorder=torch.Generator(device=state.used.device).manual_seed(int(seed)+500000+k)
            try:
                diag=br.record(state,sample,column)
            finally:
                state.recorder=original
            diag.pop('rankdraws')
        out.update({key+'_'+str(k):u for key,u in diag.items()})
    out.update(actions=np.asarray(seq),forecast=np.array(pred))
    if mode is not None:
        out['choice']=np.stack(choice)
    assert all(np.isfinite(v).all() for v in out.values())
    return out


def paths(run,ids,seed):
    out={}
    def play(label,mode=None,fixed=None):
        rows=[run(j,mode,None if fixed is None else fixed[j]) for j in range(2)]
        out.update({label+'_'+key:np.stack([r[key] for r in rows]) for key in rows[0]})
    for mode in ci.MODES:
        play(mode+'A',mode)
    for mode in ci.MODES:
        play(mode+'B',fixed=out[mode+'A_actions'][::-1])
    play('R',fixed=np.stack([ci.ctrl(seed,i) for i in ids]))
    validate(out,ids,seed)
    return out


def validate(z,ids,seed):
    for arm in ci.ARMS:
        q=z[arm+'_actions']
        assert q.shape==(2,12) and all(len(set(a)&set(ci.D))==12 for a in q)
    np.testing.assert_array_equal(z['R_actions'],np.stack([ci.ctrl(seed,i) for i in ids]))
    for mode in ci.MODES:
        np.testing.assert_array_equal(z[mode+'A_actions'][::-1],z[mode+'B_actions'])
        choice=z[mode+'A_choice']
        assert choice.shape==(2,12,4)
        np.testing.assert_array_equal(choice[:,:,int(mode=='S2')],z[mode+'A_actions'])
        for j,seq in enumerate(z[mode+'A_actions']):
            for k,info in enumerate(choice[j]):
                assert all(int(a) in ci.D and a not in seq[:k] for a in info[:2])
    np.testing.assert_array_equal(z['S1A_choice'][:,0],z['S2A_choice'][:,0])
    for arm in 'AB':
        np.testing.assert_array_equal(z['S1'+arm+'_actions'][:,0],z['S2'+arm+'_actions'][:,0])
        np.testing.assert_array_equal(z['S1'+arm+'_prob_1'],z['S2'+arm+'_prob_1'])
        np.testing.assert_array_equal(z['S1'+arm+'_forecast'][:,0],z['S2'+arm+'_forecast'][:,0])
