"""Offline covariance calibration on the designated H training pool."""
from types import SimpleNamespace

import numpy as np
from scipy.linalg import solve_triangular

from . import blind_contact as bc
from . import h_replay_fit as hist


def partition():
    rng=np.random.default_rng(14210101)
    batches=[]
    for groups,size in ((440,1),(512,2),(256,2)):
        labels=np.empty(groups,int)
        labels[rng.permutation(groups)]=np.arange(groups)%10
        batches.append(labels.repeat(size))
    return np.concatenate(batches)


def psd(M,minimum=0):
    val,Q=np.linalg.eigh((M+M.T)/2)
    A=(Q*np.maximum(val,minimum))@Q.T
    return (A+A.T)/2


def summary(F,D,R,C):
    tn=lambda a:float(np.sum(a[bc.DEEP]**2)/75)
    result=dict(F=tn(F[:,:,:10]),extra=tn(F[:,:,10:]),D=float(np.trace(D)),
                R=float(np.trace(R[bc.DEEP].mean(0))),total=float(np.trace(C)/75))
    np.testing.assert_allclose(sum(list(result.values())[:-1]),result['total'])
    L=np.linalg.cholesky(C)
    result['chol_min']=float(np.min(L.diagonal()))
    A=C.copy()
    for a,s in zip(bc.DEEP,np.split(bc.indices(bc.DEEP),75)):
        np.testing.assert_allclose(C[np.ix_(s,s)],D+F[a]@F[a].T+R[a],atol=1e-10,rtol=1e-11)
        A[np.ix_(s,s)]=0
    result['off_fraction']=float(np.linalg.norm(A)/np.linalg.norm(C))
    return result


def estimate(rows,align,extra,R):
    moment=[]
    coefs=[]
    for act,y in rows:
        assert len(act)>=2 and np.all(np.diff(act)>0) and y.shape==(len(act),16)
        moment.append(y.T@y/len(act))
        coefs.append([np.linalg.lstsq(align[act[j::2]].reshape(-1,10),y[j::2].ravel(),rcond=None)[0]
                      for j in (0,1)])
    a,b=np.array(coefs).transpose(1,0,2)
    B=psd((a.T@b+b.T@a)/(2*len(a)))
    val,Q=np.linalg.eigh(B)
    M=align@(Q*np.sqrt(np.maximum(val,0)))
    shared=np.mean([(M[s]@M[s].transpose(0,2,1)).mean(0) for s,_ in rows],axis=0)
    D=psd(np.mean(moment,axis=0)-shared,1e-8)
    D=.9*D+.1*np.diag(np.diag(D))
    F=np.concatenate((M,extra),axis=-1)
    w=SimpleNamespace(D=D,F=F,R=R)
    K,n=bc.estimate_kernel(w,rows)
    C=bc.joint(w,K,.5)
    report=summary(F,D,R,C)
    report.update(minimum=int(n.min()),maximum=int(n.max()),contacts=sum(map(int,n)))
    return C,report,dict(F=F,D=D,K=K,B=B)


def checks(C,rows):
    values=[]
    for a,y in rows:
        idx=bc.indices(a)
        L=np.linalg.cholesky(C[np.ix_(idx,idx)])
        z=solve_triangular(L,y.ravel(),lower=True)
        values.append([np.mean(z*z),np.mean(np.abs(z)<=1.6448536269514722),
                       np.mean(.5*(np.log(2*np.pi)+z*z)+np.log(np.diag(L)))])
    return dict(n=len(rows),**dict(zip(('chi','hit','nll'),map(float,np.mean(values,axis=0)))))


def refit(X, panels, base, U, delta, extra, w):
    """Cross-fit held-out residuals, then estimate O and N covariance matrices.

    Input panels contain paired action IDs and residuals from the pre-delta model.
    base excludes the global bias slope. U has ten material directions.
    """
    assert X.shape == (1976,216) and len(panels) == len(X)
    panels=[(a[np.argsort(a)],e[np.argsort(a)]) for a,e in panels]
    fold=partition()
    new=[None]*len(panels)
    for q in range(10):
        idx=np.flatnonzero(fold!=q)
        (h,),counts=hist.fit_grid(X[idx],[panels[i] for i in idx],[.03])
        for i in np.flatnonzero(fold==q):
            a,e=panels[i]
            new[i]=(a,e-h[a]@X[i])
    fitinfo, matrices, parts = {}, {}, dict(fold=fold)
    for letter,rows,design in [('O',panels,base),('N',new,base+delta)]:
        C,fitinfo[letter],params=estimate(rows,design@U,extra,w.R)
        assert fitinfo[letter]['contacts']==57423
        matrices[letter]=C
        parts.update({letter+'_'+k:v for k,v in params.items()})
    return matrices, parts, fitinfo
