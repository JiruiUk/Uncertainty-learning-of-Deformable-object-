"""Archive-only nested prediction of local material attributes. IG is never invoked."""
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import time
import numpy as np

from . import DATA, joint as common

PRIMARY=('position','size','contrast')
WEIGHTS=(0.,.25,1.,4.)
STEPS=(1,3,6,12)
CENTERS=np.array(list(np.ndindex(6,6,6)),float)*10+np.array([-25,-25,5])
PLAN='146e264ad4f57eb448985b19e37cef433b6bc5cf67d3eff24f1a01018d486d8a'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def labels(x,mask):
    n=mask.sum(1,keepdims=True)
    positive=n[:,0]>0
    assert not np.any(n==216)
    pos=mask[positive]
    volume=n[positive]
    ctr=pos@CENTERS/volume
    val=x[positive]
    contrast=(pos*val).sum(1,keepdims=True)/volume-((~pos)*val).sum(1,keepdims=True)/(216-volume)
    allrows=dict(presence=positive.astype(float)[:,None])
    for key,array in [('position',ctr),('size',volume),('contrast',contrast),('mask',pos)]:
        rows=np.full((len(x),array.shape[1]),np.nan)
        rows[positive]=array
        allrows[key]=rows
    return allrows


def project(s,y,n,rich):
    u=(s-s[:n].mean())/s[:n].std()
    terms=[np.ones_like(u),u,u*u,u**3]
    if rich:
        knots=np.quantile(u[:n],[.1,.3,.5,.7,.9])
        terms.append(np.exp(-.5*((u-knots)/.6)**2))
    Q=np.column_stack(terms)
    return Q@np.linalg.lstsq(Q[:n],y[:n],rcond=None)[0]


def derange(s,n):
    """Shift once in scale order within small bins. Never transfer across splits."""
    idx=np.arange(len(s))
    for part in (idx[:n].copy(),idx[n:].copy()):
        order=part[np.argsort(s[part,0],kind='stable')]
        for group in np.array_split(order,max(1,round(len(order)/8))):
            assert len(group)>=2
            idx[group]=np.roll(group,1)
    return idx


def norm(X,n):
    a=X-X[:n].mean(0)
    g=a@a.T
    scale=g.diagonal()[:n].mean()
    assert scale>1.e-16
    return g/scale


def features(d,truth,ids,n,step,c,names):
    def prefix(k):
        return d[k][ids,:step].reshape(len(ids),-1)
    y=np.column_stack([truth[name][ids] for name in names])
    F=prefix('F')
    blocks=[]
    if c=='ZP':
        offset=np.zeros_like(y)
    else:
        s=d['s'][ids]
        blocks.append(s)
        trend=project(s,np.column_stack([y,F]),n,c.endswith('rich'))
        offset=trend[:,:y.shape[1]]
        F=F-trend[:,y.shape[1]:]
    if c.startswith('SZP') or c=='ZP':
        blocks.append(prefix('Z'))
    if c in ('SP','SZP','SZPrich','ZP'):
        blocks.append(prefix('P'))
    if c=='Sother':
        assert len(names)==1 and names[0] in PRIMARY
        blocks.extend(truth[k][ids] for k in PRIMARY if k!=names[0])
    K=sum(norm(block,n) for block in blocks)/len(blocks)
    return K,norm(F,n),y-offset,offset


def outer(d,truth,groups,hold,step,c,names,shuffle):
    """Compute an inner risk grid, choose per label and refit on the entire outer train."""
    labels={}
    cols=0
    for name in names:
        width=truth[name].shape[1]
        labels[name]=slice(cols,cols+width)
        cols+=width
    trials=[('base',0.)]+[(tag,w) for tag in (['force','shuffle'] if shuffle else ['force']) for w in WEIGHTS[1:]]
    params=[(tag,w,r) for tag,w in trials for r in (False,True)]
    losses=np.zeros((len(params),len(common.GRID),len(names)))
    def table(train,test,select=None):
        ids=np.r_[train,test]
        n=len(train)
        ix=np.arange(n)
        ev=np.arange(n,len(ids))
        base,force,Y,offset=features(d,truth,ids,n,step,c,names)
        if shuffle:
            new=derange(d['s'][ids],n)
            wrong=force[np.ix_(new,new)]
        for j,(tag,weight,radial) in enumerate(params):
            if select is not None and j not in select:
                continue
            g=(base+weight*(wrong if tag=='shuffle' else force))/(1.+weight)
            kernel=common.kernel(g,ix,radial)
            preds=common.grid_pred(kernel,ix,ev,Y)
            if select is None:
                err=np.square(preds-Y[ev]).sum(1)
                for i,key in enumerate(names):
                    losses[j,:,i]+=err[:,labels[key]].sum(1)
            else:
                for key,arm,index in select[j]:
                    col=labels[key]
                    result[key,arm]=preds[index,:,col]+offset[ev,col]
    for i,test in enumerate(groups):
        train=np.concatenate([a for j,a in enumerate(groups) if j!=i])
        table(train,test)
    assert np.isfinite(losses).all()
    result,select,log={},{},[]
    for i,k in enumerate(names):
        for arm in (['base','force','shuffle'] if shuffle else ['base','force']):
            avail=[j for j,(a,w,r) in enumerate(params) if a in ('base',arm)]
            a=losses[avail,:,i]
            u,b=np.unravel_index(a.argmin(),a.shape)
            idx=avail[u]
            tag,weight,radial=params[idx]
            select.setdefault(idx,[]).append((k,arm,b))
            log.append(dict(target=k,arm=arm,weight=weight,kernel='rbf' if radial else 'linear',
                            ridge=float(common.GRID[b]),loss=float(a[u,b])))
    table(np.concatenate(groups),hold,select)
    return result,log


def clean_inputs():
    root = DATA / 'joint'
    meta = json.loads((root / 'intake.json').read_text())
    if sha(root / 'data.npz') != meta['data']:
        raise ValueError("Common observations failed the data checksum.")
    with np.load(root / 'data.npz', allow_pickle=False) as obs:
        x,mask,F,Z,P,pairs,sd=[obs[k] for k in ('x','mask','F','Z','P','pairs','sigma')]
    truth = labels(x,mask)
    # Recreate the generator's inclusion contrast from its independent stream.
    weights = DATA.parents[1] / 'weights'
    prior = json.loads((weights/'prior.json').read_text(encoding='utf-8-sig'))
    with np.load(weights/'gravity.npz', allow_pickle=False) as a:
        jp,hp,root=[a[k] for k in ('jp','hp','root')]
    rng=np.random.default_rng([13310101,2,1453])
    rng.choice(3,512,p=jp)
    rng.standard_normal((512,216,1))
    field=rng.standard_normal((512,216),dtype=np.float32)@root
    jump=rng.uniform(*prior['log_contrast_bounds'],size=(512,1)).astype('f4')
    selected=rng.random(512)>=hp[0]
    np.testing.assert_array_equal((field>prior['cutoff']) & selected[:,None],mask)
    truth['jump']=np.where(mask.any(1,keepdims=True),jump,np.nan).astype(float)
    assert x.shape==mask.shape==(512,216) and mask.dtype==bool
    positive=mask.any(1)
    inside=~mask[:,(np.abs(CENTERS-[0.,0.,30.])==25).any(1)].any(1)
    assert positive.sum()==356 and (positive&inside).sum()==9
    assert F.shape==(512,12,3) and Z.shape==(512,12,16) and P.shape==(512,12)
    np.testing.assert_array_equal(sd,[.02]*3)
    np.testing.assert_array_equal(np.sort(pairs.ravel()),np.arange(512))
    F=F+np.random.default_rng([14610101,3]).standard_normal(F.shape)*sd
    P=P+.05*np.random.default_rng([14620101,1]).normal(size=P.shape)
    d=dict(Z=Z,F=F,P=P[:,:,None],s=x.mean(1,keepdims=True))
    assert all(np.isfinite(v).all() for v in d.values())
    return d,truth,pairs,positive,inside&positive


def run(folder,workers):
    start=time.time()
    d,y,pairs,pos,internal=clean_inputs()
    folder.mkdir(parents=True, exist_ok=False)
    predictions=dict(pairs=pairs,positive=pos,internal=internal)
    predictions.update({'truth__'+k:v for k,v in y.items()})
    picks=[]
    parts=list(common.partition(pairs))
    fold=np.full(len(pos),-1)
    for j,(hold,groups) in enumerate(parts):
        assert np.all(fold[hold]<0)
        fold[hold]=j
        np.testing.assert_array_equal(np.sort(np.concatenate([hold,*groups])),np.arange(512))
        for sub in [hold,*groups]:
            membership=np.isin(pairs,sub)
            assert np.all(membership[:,0]==membership[:,1])
    assert (fold>=0).all()
    predictions['fold']=fold
    def jobs():
        for step in STEPS:
            for c in ('S','SP','SZP','ZP'):
                names=PRIMARY+(('jump',) if 'jump' in y else ())
                if step==12 and c in ('S','SZP'):
                    names+=('mask',)
                yield step,c,names
                yield step,c,('presence',)
        for c in ('Srich','SZPrich'):
            yield 12,c,PRIMARY
        for key in PRIMARY:
            yield 12,'Sother',(key,)
    def runfold(arg):
        j,(hold,groups),step,c,names=arg
        if names!=('presence',):
            hold=hold[pos[hold]]
            groups=[g[pos[g]] for g in groups]
        shuffle=step==12 and c in ('S','SZP') and names!=('presence',)
        res,log=outer(d,y,groups,hold,step,c,names,shuffle)
        return j,hold,res,log
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for step,c,names in jobs():
            for j,ids,res,log in pool.map(runfold,[(i,g,step,c,names) for i,g in enumerate(parts)]):
                picks.extend(dict(step=step,condition=c,fold=j,**v) for v in log)
                for (k,arm),v in res.items():
                    key=f'{step}__{c}__{k}__{arm}'
                    if key not in predictions:
                        predictions[key]=np.full_like(y[k],np.nan)
                    assert np.isnan(predictions[key][ids]).all() and np.isfinite(v).all()
                    predictions[key][ids]=v
            print('FIT',step,c,names,round(time.time()-start,2),flush=True)
    for key,v in predictions.items():
        if key.count('__')==3:
            name=key.split('__')[2]
            assert np.array_equal(np.isfinite(v),np.isfinite(y[name]))
    with (folder/'choices.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(picks[0]))
        writer.writeheader()
        writer.writerows(picks)
    np.savez(folder/'predictions.npz',**predictions)
    seal=dict(sha=sha(folder/'predictions.npz'),choices=sha(folder/'choices.csv'),
              plan=PLAN,data=sha(DATA/'joint/data.npz'),folds=8,seconds=time.time()-start,
              workers=workers,created=time.time(),numpy=np.__version__)
    (folder/'seal.json').write_text(json.dumps(seal,indent=2))
    print('SEALED',seal,flush=True)
