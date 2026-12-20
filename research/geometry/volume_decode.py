"""Linear cross-fitted volume probes in the sensor metric. No simulator calls."""
import numpy as np
from scipy.special import ndtr
from scipy.linalg import eigh
from scipy.optimize import brentq


class Layout:
    def __init__(self,factors):
        self.factors=factors
        i,j,k,l=factors.T
        self.y=1.+4*i
        self.fold=(j+k+l)%4
        self.depth=k*10
        self.cells,index=np.unique(factors[:,1:],axis=0,return_inverse=True)
        self.groups=np.stack([np.flatnonzero(index==q) for q in range(len(self.cells))])
        self.top=self.cells[:,1]*10
        assert self.groups.shape==(48,8)
        assert np.all(np.bincount(self.fold)==96)
        for group in self.groups:
            assert np.unique(self.fold[group]).size==1
            assert sorted(np.unique(self.y[group],return_counts=True)[1])==[2,3,3]


def fit(G,tr,te,labels,target=None):
    """Column vectors are indexed by objects. Only training labels enter.

    The unscaled penalty for a sum of n squared residuals with independent
    unit test noise is n. A scalar regression thus has additive sensor
    variance ||beta||², with no extra sampling necessary.
    """
    n=len(tr)
    a=G[np.ix_(tr,tr)]
    b=G[np.ix_(te,tr)]
    pooled=a.mean(0)
    shift=pooled-pooled.mean()
    K=a-pooled[:,None]-shift[None,:]
    test=b-b.mean(1)[:,None]-shift[None,:]
    s,U=eigh((K+K.T)*.5,driver='evd')
    if s[0]<-max(1.,s[-1])*1e-9:
        raise ValueError('Non-PSD inner product')
    s=np.maximum(s,0.)
    df=lambda reg: float((s/(s+reg)).sum())
    reg=float(n) if target is None else brentq(lambda x: df(x)-target,1e-10,max(1.,s.sum()))
    y=labels[:,tr]
    coef=((y-y.mean(1)[:,None])@U)/(s+reg)[None,:]
    mean=coef@(test@U).T+y.mean(1)[:,None]
    var=(coef**2)@s
    return mean,var,df(reg)


def crossfit(G,d,labels,method):
    if method not in ['ridge','df12','within_depth']:
        raise ValueError('Unknown model capacity')
    means=np.full(labels.shape,np.nan,dtype=float)
    var=np.full_like(means,np.nan)
    dof=[]
    blocks=[d.depth==h for h in (0,10,20)] if method=='within_depth' else [np.ones(len(d.y),bool)]
    for block in blocks:
        for f in range(4):
            te=np.flatnonzero(block & (d.fold==f))
            tr=np.flatnonzero(block & (d.fold!=f))
            a,b,eff=fit(G,tr,te,labels,12 if method=='df12' else None)
            means[:,te]=a
            var[:,te]=b[:,None]
            dof.append(eff)
    assert np.isfinite(means).all() and np.isfinite(var).all() and (var>=0).all()
    return means,var,dof


def pairs(m,v,y):
    """Groups contain 2 or 3 objects per size. Only cross-size pairs enter."""
    for low,high in [(1,5),(5,9),(1,9)]:
        a,b=np.flatnonzero(y==low),np.flatnonzero(y==high)
        gap=m[:,b][:,:,None]-m[:,a][:,None,:]
        sd=np.sqrt(v[:,b][:,:,None]+v[:,a][:,None,:])
        clean=.5+.5*np.sign(gap)
        prob=np.where(sd>0,ndtr(gap/np.where(sd>0,sd,1.)),clean)
        yield f'order{low}{high}',prob,clean


def cell(m,v,y):
    """Report expected squared error prior to the final square root."""
    result={}
    clean=[]
    for key,p,q in pairs(m,v,y):
        result[key]=p.mean((1,2))
        clean.append(q.mean((1,2)))
    result['order']=np.mean(list(result.values()),axis=0)
    result['clean_order']=np.mean(clean,axis=0)
    losses=(m-y[None,:])**2+v
    result['rmse']=np.mean([losses[:,y==size].mean(1) for size in (1,5,9)],axis=0)
    return result


def energy(G,y):
    a,b=np.flatnonzero(y==1),np.flatnonzero(y==9)
    def within(idx):
        K=G[np.ix_(idx,idx)]
        return (K.sum()-np.trace(K))/(len(idx)*(len(idx)-1))
    return within(a)+within(b)-2*G[np.ix_(a,b)].mean()


def shuffle(groups,y,perms,seed):
    """All labels permute within nuisance groups. Restore sorted scores at evaluation."""
    rng=np.random.default_rng(seed)
    ids=np.broadcast_to(np.arange(len(y)),(perms+1,len(y))).copy()
    for g in groups:
        ids[1:,g]=g[np.argsort(rng.random((perms,len(g))),axis=1)]
    return np.argsort(ids,axis=1),y[ids]


def holm(p):
    p=np.array(p)
    idx=p.argsort()
    vals=np.minimum(1.,np.maximum.accumulate(p[idx]*np.arange(len(p),0,-1)))
    return vals[np.argsort(idx)]


def permuted(G,d,order,labels):
    """Retrain for each label assignment, including the original ordering."""
    m,v,_=crossfit(G,d,labels,'ridge')
    ms,vs=[np.take_along_axis(x,order,axis=1) for x in (m,v)]
    return np.mean([cell(ms[:,g],vs[:,g],d.y[g])['order']
                    for g in d.groups[d.top==20]],axis=0)


def within_boot(d,m,v,draws,seed):
    """Conditional background bootstrap, same object draws in all arms."""
    rng=np.random.default_rng(seed)
    total=np.zeros((len(m),draws))
    groups=d.groups[d.top==20]
    for g in groups:
        y=d.y[g]
        weights={}
        for size in (1,5,9):
            n=np.sum(y==size)
            weights[size]=rng.multinomial(n,np.full(n,1/n),size=draws)/n
        for key,p,_ in pairs(m[:,g],v[:,g],y):
            hi,lo=weights[int(key[-1])],weights[int(key[-2])]
            total+=np.einsum('aij,ti,tj->at',p,hi,lo)
    return total/(3*len(groups))
