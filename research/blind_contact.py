"""Fixed-depth cross-contact likelihood. Only historical calibration takes known residuals."""
import numpy as np
from scipy.linalg import block_diag, solve_triangular

SEED=13410101
DEEP=np.flatnonzero(np.arange(150)%6>=3)
GRID=(.05,.10,.25,.50,.75,.90,.98)
N=512
K=16
SMC=2048


def indices(actions):
    a=np.asarray(actions,int)
    assert a.ndim==1 and np.all((a>=0)&(a<150)&(a%6>=3))
    return ((3*(a//6)+a%6-3)[:,None]*K+np.arange(K)).ravel()


def estimate_kernel(w,panels):
    """Estimate a Gram matrix of innovations after marginalizing the original shared term."""
    L=np.linalg.cholesky(w.D)
    inv=np.linalg.inv(L)
    F=inv@w.F
    size=len(DEEP)*K
    gram=np.zeros((size,size))
    counts=np.zeros(150,int)
    for act,y in panels:
        assert len(act)==len(set(act)) and np.isfinite(y).all()
        idx=indices(act)
        f=F[act].reshape(-1,F.shape[-1])
        z=(y@inv.T).ravel()
        V=np.linalg.inv(np.eye(f.shape[-1])+f.T@f)
        u=z-f@(V@(f.T@z))
        gram[np.ix_(idx,idx)]+=np.outer(u,u)+f@V@f.T
        counts[act]+=1
    n=counts[DEEP]
    assert n.min()>0
    q=gram.reshape(len(n),K,len(n),K).transpose(0,2,1,3)
    q=q/np.sqrt(n[:,None]*n)[...,None,None]
    r=np.arange(len(n))
    eig,U=np.linalg.eigh(q[r,r])
    assert eig.min()>0
    T=L@((U/np.sqrt(eig[:,None,:]))@U.transpose(0,2,1))
    kernel=T[:,None]@q@T.transpose(0,2,1)[None]
    np.testing.assert_allclose(kernel[r,r],np.repeat(w.D[None],len(n),axis=0),atol=1e-10)
    kernel[r,r]=w.D
    mat=kernel.transpose(0,2,1,3).reshape(size,size)
    return (mat+mat.T)/2,n


def joint(w,kernel=None,weight=0.,sensor=True):
    f=w.F[DEEP].reshape(len(DEEP)*K,-1)
    C=f@f.T+np.kron(np.eye(len(DEEP)),w.D)
    if weight:
        assert 0<weight<1
        C+=weight*(kernel-np.kron(np.eye(len(DEEP)),w.D))
    if sensor:
        C+=block_diag(*w.R[DEEP])
    return (C+C.T)/2


def innovation(C,actions,H,y):
    """Condition y_t - H_t x on the observed prefix and candidate x."""
    idx=indices(actions)
    S=C[np.ix_(idx,idx)]
    hy=np.column_stack((H.reshape(len(idx),-1),y.ravel()))
    if len(idx)>K:
        A=np.linalg.solve(S[:-K,:-K],S[:-K,-K:]).T
        h=hy[-K:]-A@hy[:-K]
        R=S[-K:,-K:]-A@S[:-K,-K:]
    else:
        h,R=hy,S
    return h[:,:-1],h[:,-1],(R+R.T)/2


def increment(h,y,R):
    T=np.linalg.solve(R,np.column_stack((h,y)))
    A=h.T@T
    return (A[:,:-1]+A[:,:-1].T)/2,A[:,-1]


def scores(e,C):
    L=np.linalg.cholesky(C)
    q=solve_triangular(L,e,lower=True)
    nll=(np.log(2*np.pi)+q*q)/2+np.log(np.diag(L))
    return np.array([nll.mean(),np.mean(abs(e)<=1.6448536269514722*np.sqrt(np.diag(C))),
                     np.mean(q*q)])


def forecast(w,paths,errors,kernel,weight):
    C=joint(w,kernel,weight,False)
    summary=[]
    for a,e in zip(paths,errors):
        h,v,S=innovation(C,a,w.H[a],e)
        summary.append(scores(v,S))
    return np.array(summary)


def validate(w,paths,errors,kernel,weight):
    """Joint log score for steps 7:12; marginal hit and whitened energy sequentially."""
    C=joint(w,kernel,weight,False)
    out=[]
    for a,y in zip(paths,errors):
        idx=indices(a)
        assert len(idx)==192
        L=np.linalg.cholesky(C[np.ix_(idx,idx)])
        z=solve_triangular(L,y.ravel(),lower=True)
        row=[]
        for j in range(96,192,K):
            B=L[j:j+K,j:j+K]
            row.append(scores(B@z[j:j+K],B@B.T))
        out.append(row)
    return np.array(out)


def random_path(i):
    return np.random.default_rng([SEED,2,int(i)]).choice(DEEP,12,replace=False)


def camera(w,i):
    z=np.random.default_rng([SEED,3,int(i)]).standard_normal((150,K))
    return (w.C@z[:,:,None])[:,:,0]


def rank_columns():
    rng=np.random.default_rng(13310121)
    return rng.integers(216,size=N//2),rng.random(N//2)


def seed(i):
    return SEED+100000+20*int(i)
