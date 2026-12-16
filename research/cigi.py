"""Only the candidate information operator varies. No simulator, target arrays or observations here."""
from types import SimpleNamespace
import numpy as np
from scipy.linalg import cho_solve, cholesky
import torch
from . import blind_contact as b

N=1024
CHECK_N=16
SEED=13510101
CHECK_SEED=13500101
MODES=('S0','S1','S2')
ARMS=('S0A','S0B','S1A','S1B','S2A','S2B','R')
D=b.DEEP
K=b.K


def ranks(n):
    rng=np.random.default_rng(13310121)
    return rng.integers(216,size=n//2),rng.random(n//2)


def ctrl(seed,i):
    return np.random.default_rng([seed,2,int(i)]).choice(D,12,replace=False)


def camera(w,seed,i):
    rng=np.random.default_rng([seed,3,int(i)])
    return (w.C@rng.standard_normal((150,K,1)))[:,:,0]


def condition(H,C,cand,past,diag):
    """C includes all shared and independent noise. H is stacked by action, with K rows each."""
    h=H[cand]
    S=diag[cand[:,0]//K]
    if len(past):
        A=C[np.ix_(past,past)]
        B=C[np.ix_(past,cand.ravel())]
        T=cho_solve((cholesky(A,lower=True,check_finite=False),True),B,check_finite=False).T
        h=h-(T@H[past]).reshape(h.shape)
        block=B.T.reshape(len(cand),K,-1)
        S=S-T.reshape(block.shape)@block.transpose(0,2,1)
    return h,(S+S.transpose(0,2,1))/2


def whiten(H,C,cand,past,diag):
    h,S=condition(H,C,cand,past,diag)
    return np.linalg.solve(np.linalg.cholesky(S),h)


class Operators:
    def __init__(self,w,C):
        self.H=w.H[D].reshape(75*K,-1)
        self.C=C
        self.rows=np.arange(K*75).reshape(75,K)
        self.diag=C[self.rows[:,:,None],self.rows[:,None,:]]
        self.base=whiten(self.H,C,self.rows,[],self.diag)
        assert np.isfinite(self.base).all()

    def candidates(self,history):
        if not len(history):
            return self.base
        assert len(set(history))==len(history)
        past=b.indices(history)
        ok=~np.isin(D,history)
        result=self.base.copy()
        result[ok]=whiten(self.H,self.C,self.rows[ok],past,self.diag)
        if not np.isfinite(result).all():
            raise FloatingPointError('Undefined conditional operator')
        return result


class Planner:
    def __init__(self,engine,w,C):
        self.engine=engine
        self.ops=Operators(w,C)
        self.eye=torch.eye(K,dtype=engine.eye.dtype,device=engine.eye.device)
        self.deep=torch.as_tensor(D,device=engine.eye.device)
        self.base=self.as_device(self.ops.base)

    def as_device(self,value):
        return torch.as_tensor(value,dtype=self.engine.eye.dtype,device=self.engine.eye.device)

    def select(self,state,mode,history):
        from .smc import choose,sample_sparse
        assert mode in MODES and state.engine is self.engine
        samples=[sample_sparse(z,state.law,self.engine,e,state.planner,128)
                 for z,e in zip(state.z,state.evidence)]
        x,m=[torch.cat(items,dim=1) for items in zip(*samples)]
        if mode=='S0':
            used=state.used.clone()
            used.view(1,25,6)[:,:,:3]=True
            a,score=choose(self.engine,'surface',x,m,used,'target_ig')
            return int(a[0]),np.array([int(a[0]),int(a[0]),float(score[0]),float(score[0])])
        used=state.used.index_select(1,self.deep)
        # One scalar argmax and score for each counterfactual, from exactly the same samples.
        def evaluate(P):
            engine=SimpleNamespace(eye=self.eye,lut=self.engine.lut,planning={'surface':P})
            a,score=choose(engine,'surface',x,m,used,'target_ig')
            return int(D[int(a[0])]),float(score[0])
        a,v=evaluate(self.base)
        c,u=evaluate(self.as_device(self.ops.candidates(history)))
        if not history:
            assert a==c and u==v
        return (a if mode=='S1' else c),np.array([a,c,v,u])
