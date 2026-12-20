"""Exact background intervention using archived Newton displacements."""
import csv
import numpy as np
from scipy.linalg import block_diag
from .design import increments
from .fit import S, kernel
from .assets import assets, DATA, SIZE
from .. import blind_contact as bc
from .bg_pair_law import Law
from .bg_pair_score import LAWS, DEPTH, STEPS, BACKGROUND, WORLDS, SHAPE, score, resampling


def design(bundle,m):
    with np.load(bundle/'specimens.npz') as q, np.load(bundle/'signals.npz') as f:
        x,slots,b,dep=[q[k] for k in ('x','slot_order','bg','depth')]
        assert np.array_equal(f['actions'],q['actions']) and np.all(f['actions']==S)
        assert np.array_equal(f['x'],x) and np.all(f['R_nominal']==m.R[m.actions])
        assert np.all(np.sort(slots,axis=1)==np.arange(6))
        order=slots[:,[0,3,1,4]]
        z=f['Z'].transpose(0,2,1,3)[np.arange(72)[:,None],order].reshape(72,2,2,192)
        field=x[np.arange(72)[:,None],order].reshape(72,2,2,216)
    assert np.isfinite(z).all() and np.array_equal(np.sort(dep),np.repeat(DEPTH,24))
    assert np.unique(b,axis=0).shape==(72,216)
    s=np.stack([increments(t) for t in DEPTH])
    np.testing.assert_allclose(field[:,:,0],b[:,None]+s[dep//10],rtol=0,atol=1e-14)
    np.testing.assert_array_equal(field[:,:,0],field[:,:,1])
    np.testing.assert_allclose(field[:,0].mean(-1),field[:,1].mean(-1),rtol=0,atol=1e-13)
    with np.load(DATA/'train_fields.npz') as tr:
        train=tr['x']-tr['s']
        assert not np.any(np.max(abs(train[:,None]-b[None,:]),axis=2)<1e-10)
        assert not np.any(np.max(abs(tr['s'][:,None]-s.reshape(1,6,216)),axis=2)<1e-10)
    return b,dep,s,z


def predictors(m,s,fit):
    a=m.actions
    H=m.H[a].reshape(192,216)
    idx=bc.indices(a)
    C=bc.joint(m,m.K,.5)[np.ix_(idx,idx)]
    R=block_diag(*m.R[a])
    base=s@H.T
    g={'H':base}
    for name in LAWS[1:]:
        g[name]=base+kernel(s,fit['centers'],fit['G'],name)@fit[name+'_coef']
    return H,C,R,g


def noise(cov,seed,n):
    eps=np.random.default_rng(seed).standard_normal((n,2,2,128,len(cov)))@np.linalg.cholesky(cov).T
    return np.concatenate([eps,-eps],axis=3)


def donors(dep):
    ids=np.empty(len(dep),dtype=int)
    for d in np.unique(dep):
        group=np.flatnonzero(dep==d)
        if len(group)<2:
            raise ValueError('Need a different donor in each stratum')
        ids[group]=np.roll(group,-1)
    return ids


def project(known_clean,g,dep_idx,C):
    """Observed difference and template-center offset along a unit C-whitened A-B axis."""
    delta=g[:,0]-g[:,1]
    direction=np.linalg.solve(C,delta.T).T
    sep=np.sqrt((delta*direction).sum(-1))
    if np.any(sep<=0):
        raise ValueError('Degenerate pair')
    unit=direction/sep[:,None]
    recovered=known_clean.mean(2)-g.mean(1)[dep_idx,None,:]
    centers=np.einsum('ibm,im->ib',recovered,unit[dep_idx])
    return np.column_stack([sep[dep_idx],centers[:,0]-centers[:,1],centers.mean(1),
                            centers,(centers[:,0]<centers[:,1]).astype(float)])


def summarize(rows,group,values,metrics,dep,W):
    for d in ('all',*DEPTH):
        ix=np.ones(len(dep),bool) if d=='all' else dep==d
        v=values[ix]
        lo,hi=np.percentile(W[:,ix]@v/len(v),[2.5,97.5],axis=0)
        rows.extend(dict(**group,depth_mm=d,metric=key,mean=x,lo=l,hi=h)
                    for key,x,l,h in zip(metrics,v.mean(0),lo,hi))


def analyze(root,bundle=SIZE):
    if any((root/n).exists() for n in ('score_seal.json','odds.npz','geometry.csv')):
        raise FileExistsError('Protect previous outputs')
    root.mkdir(exist_ok=True,parents=True)
    m,prior,params=assets()
    b,dep,s,z=design(bundle,m)
    H,C,R,g=predictors(m,s,params)
    y0=z-m.mu[m.actions].ravel()
    base=b@H.T
    wrong=base[donors(dep)]
    cam=noise(R,20122603,len(dep))
    synth=cam+noise(C-R,20122701,len(dep))
    with np.load(bundle/'diagnostic.npz') as old:
        original=old['forward_log_odds'][0].swapaxes(-1,-2)
    odds=np.empty(SHAPE,dtype=np.float64)
    did=np.repeat(dep//10,2*2*256)
    truth=np.tile(np.repeat([0,1],2*256),len(dep))
    W,_=resampling(dep,10000)
    table=[]
    for k,t in enumerate(STEPS):
        end=16*t
        likelihood=Law(C[:end,:end],H[:end],prior.precision,prior.jp)
        for j,arm in enumerate(LAWS):
            pred=g[arm][:,:,:end]
            clean=y0[...,:end]-base[:,None,None,:end]
            values=project(clean,pred,dep//10,C[:end,:end])
            summarize(table,dict(world='Newton',law=arm,background='known',presses=t),values,
                      ('predicted_sep','observed_sep','midpoint_offset','projected_A','projected_B',
                       'reversal_fraction'),dep,W)
            for h,w in enumerate(WORLDS):
                if w=='Newton':
                    obs=y0[:,:,:,None,:end]+cam[...,:end]
                else:
                    obs=pred[dep//10,:,None,None,:]+base[:,None,None,None,:end]+synth[...,:end]
                for i,bg in enumerate(BACKGROUND):
                    y=obs if bg=='unknown' else obs-(base if bg=='known' else wrong)[:,None,None,None,:end]
                    a,q=likelihood.evaluate(y.reshape(-1,end),pred,did,bg!='unknown')
                    odds[h,j,i,...,k]=a.T.reshape(2,72,2,2,256)
                    v=q[np.arange(len(q)),truth].reshape(72,2,-1).mean(-1)
                    summarize(table,dict(world=w,law=arm,background=bg,presses=t),
                              np.column_stack([v,v.mean(1)]),('chi_A','chi_B','chi'),dep,W)
        print('Completed prefix',t,flush=True)
    err=np.max(abs(odds[0,0,0,0]-original))
    if not (err<=1e-6 and np.isfinite(odds).all()):
        raise ValueError(f'Failed likelihood reproduction {err}')
    print('Reference max log-odds discrepancy',err,flush=True)
    with (root/'odds.npz').open('xb') as f:
        np.savez(f,logodds=odds,depth=dep)
    with (root/'geometry.csv').open('x',newline='',encoding='utf8') as stream:
        wr=csv.DictWriter(stream,fieldnames=table[0].keys())
        wr.writeheader()
        wr.writerows(table)
    stats=score(root)
    return stats
