"""Score all matched contrasts at once, from sealed sensor readouts only."""
import numpy as np
from scipy.linalg import block_diag, cholesky
from research import blind_contact as bc
from . import metrics as nm, spatial


def panel(i,t,x,act,info,m):
    mu,design,P,B,pi=m
    def flat(k):
        return info[k][:t].transpose(1,0,2).reshape(17,-1)
    acts=act[:t]
    y,own=flat('coeff'),flat('own')
    gram=info['gram'][:t].sum(0)
    H=design['N'][acts].reshape(-1,216)
    origin=mu[acts].ravel()
    increments=x-x[0]
    idx=bc.indices(acts)
    C=P[np.ix_(idx,idx)]
    R=block_diag(*info['R'][:t])
    e=np.random.default_rng([14410102,i,t]).standard_normal((16*t,256))
    noise=cholesky(R,lower=True)@np.column_stack((e,-e))
    q=nm.effects(y,own,gram,C,H,x)
    comp={}
    for tag,(a,b) in nm.pairs().items():
        sq=gram[a,a]+gram[b,b]-2*gram[a,b]
        nm.den(sq)
        res=spatial.one(y[a],y[b],increments[a],increments[b],x[0],H,origin,C,R,B,pi,sq,noise)
        assert res['ols_ret']<=1+1e-8 and res['q_zero']==0
        np.testing.assert_allclose(sum(res[f'loss_{k}'] for k in ('ols','hr','hc','mid','bg')),
                                   res['loss_total'],atol=1e-10)
        res['loss_known']=res['full_acc']-res['known_acc']
        res['compression_to_known']=res['ols_acc']-res['known_acc']
        res['abs_mid_shift']=abs(res['mid_shift'])
        comp[tag]=res
    dep={}
    for u,v in [('10','0'),('20','0'),('20','10')]:
        dep[u+'-'+v]={k:q[u][k]-q[v][k] for k in q[u] if k not in nm.GEOM}
    face={}
    if t==12:
        for title,which in [('top',acts//30==0),('side',acts//30!=0)]:
            mask=np.repeat(which,16)
            c=C[np.ix_(mask,mask)]
            n=int(which.sum())
            assert n>0
            for j,h in zip((2,7,12),nm.DEPTHS):
                u=y[j,mask]-y[0,mask]
                v=H[mask]@increments[j]
                a,b=np.linalg.solve(c,np.column_stack((u,v))).T
                face[title+str(h)]=dict(strength=np.sqrt((a@u)/n),model=np.sqrt((b@v)/n),
                                         cos=(b@u)/nm.den(np.sqrt((b@v)*(a@u))),
                                         alpha=(b@u)/nm.den(b@v),contacts=n)
    return dict(contrast=q,spatial=comp,depth=dep,face=face)


def aggregate(panels,t):
    stats={}
    vectors={}
    records=[]
    for section in panels[0]:
        stats[section]={}
        for key,row in panels[0][section].items():
            dest=stats[section][key]={}
            for metric in row:
                k=f'{t}_{section}_{key}_{metric}'
                v=np.array([p[section][key][metric] for p in panels])
                assert k not in vectors
                vectors[k]=v
                q=dest[metric]=nm.summary(v,metric in nm.GEOM)
                records.append(dict(step=t,section=section,condition=key,metric=metric,
                                     mean=q['mean'],low=q['ci'][0],high=q['ci'][1],median=q['median'],
                                     loo_min=q['loo'][0],loo_max=q['loo'][1],geometric=q['geometric']))
    return stats,vectors,records


def verdict(r):
    ref=r['contrast']['10']
    sp=r['spatial']['AB10']
    full=sp['full_acc']['ci']
    space='unresolved'
    if full[1]<.8:
        space='weak_signal'
    elif full[0]>=.8 and sp['loss_total']['ci'][0]>.10:
        space='unused_signal'
    return dict(sublinear=ref['unit_ratio']['ci'][1]<1,
                substantial=ref['unit_ratio']['ci'][1]<.8,
                depth_lower=r['depth']['10-0']['alpha6']['ci'][1]<0,
                interaction=ref['interaction']['ci'][0]>.10 and ref['over_repeat']['ci'][0]>0,
                spatial=space)
