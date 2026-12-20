"""Compute posterior volume and strength errors on the paired specimens."""
import numpy as np
from .bg_pair_score import DEPTH, STEPS, resampling


def metrics(r,s):
    """Each scalar has two rows (unknown, known) and four contact prefixes."""
    vol=r['volume']
    logc=r['strength']
    assert vol.shape==logc.shape==(2,2,2,4)
    np.testing.assert_allclose(vol,r['prob'].sum(-1),atol=1e-9)
    assert r['prob'].min()>=0 and r['prob'].max()<=1 and r['mass'].max()<=1
    np.testing.assert_allclose(vol,r['chain_volume'].mean(-1),atol=1e-9)
    np.testing.assert_allclose(logc,r['chain_strength'].mean(-1),atol=1e-9)
    delta=r['mean_increment']-s[:,None,None,None,:]
    v0=(s>0).sum(1)[:,None,None,None]
    a0=s.max(1)[:,None,None,None]
    mse=((delta**2)*(s[:,None,None,None,:]>0)).sum(-1)/v0
    ordered=vol[0]<vol[1]
    stronger=logc[0]>logc[1]
    def avg(x):
        return x.mean((0,1))
    result=dict(volume_order=ordered.mean(0),strength_order=stronger.mean(0),
                joint_order=(ordered&stronger).mean(0),mass=avg(r['mass']),
                volume_mae=avg(abs(vol-v0)),strength_mae=avg(abs(logc-a0)),
                volume_bias=avg(vol-v0),strength_bias=avg(logc-a0),
                patch_rmse=avg(mse),field_rmse=avg((delta**2).mean(-1)),
                chain_volume_gap=avg(abs(np.diff(r['chain_volume'],axis=-1)[...,0])),
                chain_strength_gap=avg(abs(np.diff(r['chain_strength'],axis=-1)[...,0])))
    for key in ('ancestors','acceptance'):
        result[key]=avg(r[key][...,np.asarray(STEPS)-1,:].mean(-1))
    for j,c in enumerate('AB'):
        for key,data in [('volume',vol),('strength',logc),('mass',r['mass']),('patch_rmse',mse),
                         ('volume_mae',abs(vol-v0)),('strength_mae',abs(logc-a0)),
                         ('volume_bias',vol-v0),('strength_bias',logc-a0)]:
            result[c+'_'+key]=data[j].mean(0)
    if not all(v.shape==(2,4) and np.isfinite(v).all() for v in result.values()):
        raise ValueError('Invalid SMC summaries')
    return result


def summarize(rows,dep,draws=10000):
    W,_=resampling(dep,draws)
    keys=list(rows[0])
    values=np.stack([[a[k] for k in keys] for a in rows])
    is_rmse=np.array([k.endswith('_rmse') for k in keys])
    table=[]
    for d in ('all',*DEPTH):
        ix=np.ones(len(dep),bool) if d=='all' else dep==d
        n=ix.sum()
        weights=np.vstack((np.ones(n),W[:,ix]))
        data=(weights@values[ix].reshape(n,-1)/n).reshape(draws+1,len(keys),2,4)
        data[:,is_rmse]=np.sqrt(data[:,is_rmse])
        for name,x in [('unknown',data[:,:,0]),('known',data[:,:,1]),
                       ('known-unknown',data[:,:,1]-data[:,:,0])]:
            lo,hi=np.percentile(x[1:],[2.5,97.5],axis=0)
            for j,k in enumerate(keys):
                for t,num in enumerate(STEPS):
                    table.append(dict(background=name,depth_mm=d,presses=num,metric=k,
                            mean=x[0,j,t],lo=lo[j,t],hi=hi[j,t],n_backgrounds=n))
    return table
