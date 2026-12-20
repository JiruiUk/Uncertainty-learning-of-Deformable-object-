"""Recompute cell-held-out predictions, permutations and paired intervals."""
import numpy as np
from . import volume_decode as dec

ARMS = ('dense', 'frozen16', 'complement', 'random16')
STEPS = (1, 3, 6, 12)
SEED=20122902
DRAWS=10000
PERMS=1999
PAIRS=((0,1),(2,3),(1,3),(0,2),(2,1))


def weights(d):
    rng=np.random.default_rng(SEED)
    W=np.zeros((DRAWS,len(d.top)),dtype=float)
    for h in (0,10,20):
        W[:,d.top==h]=rng.multinomial(16,np.full(16,1/16),DRAWS)
    return np.vstack([np.ones(len(d.top)),W])


def intervals(array,key,value):
    """First column contains the estimate, remaining columns are bootstraps."""
    assert np.all(np.isfinite(array))
    for i,arm in enumerate(ARMS):
        lo,hi=np.percentile(array[i,1:],[2.5,97.5])
        value.append({**key,'arm':arm,'mean':array[i,0],'lo':lo,'hi':hi})


def contrasts(array,key,output):
    for i,j in PAIRS:
        a=array[i]-array[j]
        lo,hi=np.percentile(a[1:],[2.5,97.5])
        output.append({**key,'contrast':ARMS[i]+'-'+ARMS[j],'mean':a[0],'lo':lo,'hi':hi})


def calculate(factors,G):
    d=dec.Layout(factors)
    W=weights(d)
    base,paired,cellrows,objects,diagnostics=[],[],[],[],[]
    for t,steps in enumerate(STEPS):
        for method in (['ridge','df12'] if steps!=12 else ['ridge','df12','within_depth']):
            results=[]
            for a,arm in enumerate(ARMS):
                m,v,df=dec.crossfit(G[a,t],d,d.y[None,:],method)
                diagnostics.append(dict(method=method,presses=steps,arm=arm,
                                        df_mean=np.mean(df),df_min=min(df),df_max=max(df)))
                for i,(mean,var) in enumerate(zip(m[0],v[0])):
                    _,j,k,l=factors[i]
                    objects.append(dict(method=method,presses=steps,arm=arm,object_id=i,
                        fold=d.fold[i],position=j,top_mm=10*k,multiplier=2**(l+1),
                        volume=d.y[i],predicted=mean,camera_sd=np.sqrt(var)))
                results.append((m[0],v[0]))
            m,v=[np.stack(x) for x in zip(*results)]
            records=[]
            for (j,k,l),g in zip(d.cells,d.groups):
                val=dec.cell(m[:,g],v[:,g],d.y[g])
                if method=='ridge':
                    val['energy']=np.array([dec.energy(h[np.ix_(g,g)],d.y[g]) for h in G[:,t]])
                    np.testing.assert_allclose(val['energy'][0]-val['energy'][1],
                                               val['energy'][2],rtol=1e-7,atol=1e-6)
                records.append(val)
                for a,arm in enumerate(ARMS):
                    row=dict(method=method,presses=steps,arm=arm,position=j,top_mm=10*k,
                             multiplier=2**(l+1),fold=d.fold[g[0]])
                    for key in ('order','order15','order59','order19','clean_order','rmse'):
                        row['mse' if key=='rmse' else key]=val[key][a]
                    row['energy']=val['energy'][a] if 'energy' in val else ''
                    cellrows.append(row)
            for top in (0,10,20,'all'):
                ix=d.top==top if top!='all' else np.ones(len(d.top),bool)
                for metric in records[0]:
                    data=np.stack([r[metric] for r in records])[ix]
                    V=(W[:,ix]@data/len(data)).T
                    if metric=='rmse':
                        V=np.sqrt(V)
                    key=dict(method=method,presses=steps,top_mm=top,metric=metric,
                             cells=int(ix.sum()),objects=8*int(ix.sum()))
                    intervals(V,key,base)
                    contrasts(V,key,paired)
                    if method=='ridge' and steps==12 and top==20 and metric=='order':
                        main=V[:,0].copy()
                        conditional=dec.within_boot(d,m,v,DRAWS,20122904)
    extra=[]
    inside=np.column_stack((main,conditional))
    contrasts(inside,dict(method='ridge',presses=12,top_mm=20,metric='order'),extra)
    order,labels=dec.shuffle(d.groups,d.y,PERMS,20122903)
    null=np.stack([dec.permuted(g,d,order,labels) for g in G[:,-1]])
    np.testing.assert_allclose(main,null[:,0],atol=1e-10,rtol=0)
    p=(1+(null[:,1:]>=null[:,:1]).sum(1))/(PERMS+1)
    adjusted=dec.holm(p)
    tests=[dict(arm=arm,order=main[i],null_mean=null[i,1:].mean(),
                p=p[i],p_holm=adjusted[i],permutations=PERMS) for i,arm in enumerate(ARMS)]
    return {'summary':base,'paired':paired,'cells':cellrows,'scores':objects,
            'degrees':diagnostics,'within_background_boot':extra,'permutation':tests},null
