"""Locked comparison of active policy gains with one frozen posterior and one random anchor."""
import numpy as np
from scipy.stats import kstest
from .archive_ranking import ap,wins
from .matched_feedback_score import estimate,weights,holm
from . import cigi as ci
from . import blind_contact as b

ARMS=ci.ARMS
BUDGETS=(6,12)
CONTRASTS={
    'delta_G':dict(S2A=1,S2B=-1,S1A=-1,S1B=1),
    'delta_A':dict(S2A=1,S1A=-1),
    'delta_B':dict(S2B=1,S1B=-1),
    'delta_G_20':dict(S2A=1,S2B=-1,S0A=-1,S0B=1),
    'delta_A_20':dict(S2A=1,S0A=-1),
    'delta_B_20':dict(S2B=1,S0B=-1),
    'delta_G_10':dict(S1A=1,S1B=-1,S0A=-1,S0B=1),
    'delta_A_10':dict(S1A=1,S0A=-1),
    'delta_B_10':dict(S1B=1,S0B=-1)
}
for j in range(3):
    CONTRASTS['gain_'+str(j)]={f'S{j}A':1,f'S{j}B':-1}
    CONTRASTS['random_'+str(j)]={f'S{j}A':1,'R':-1}
    CONTRASTS['partner_random_'+str(j)]={f'S{j}B':1,'R':-1}

POS=('ap','fg_rmse','fg_cov','bg_rmse','bg_cov','contrast_mae','recall','iou','fg_width','bg_width','fg_U','bg_U')


def describe(x,mask,arm,k,data,cuts,U0):
    pos=mask.any(1)
    target=mask[pos]
    p,mean,var,interval=[data[f'{arm}_{key}_{k}'] for key in ('prob','mean','var','bounds')]
    n=len(x)
    assert interval.shape==(n,2,2,216) and var.min()>=0 and p.min()>=0 and p.max()<=1
    truth=x.astype(np.float32)
    lo,hi=interval[:,:,0],interval[:,:,1]
    hit=((lo<=truth[:,None])&(truth[:,None]<=hi)).mean(1)
    width=(hi-lo).mean(1)
    err=mean-x
    fg=lambda q:(q[pos]*target).sum(1)/target.sum(1)
    bg=lambda q:(q[pos]*(~target)).sum(1)/(~target).sum(1)
    f=data[arm+'_forecast'][:,k-1]
    vals=dict(ap=ap(target,p[pos]),fg_rmse=np.sqrt(fg(err**2)),fg_cov=fg(hit),
              bg_rmse=np.sqrt(bg(err**2)),bg_cov=bg(hit),contrast_mae=abs(fg(err)-bg(err)),
              all_rmse=np.sqrt((err**2).mean(1)),coverage=hit.mean(1),width=width.mean(1),
              fg_width=fg(width),bg_width=bg(width),fg_U=fg(var),bg_U=bg(var),
              U=var.astype(float).mean(1),nll=f[:,0],obs_hit=f[:,1],chi=f[:,2])
    extra=dict(variance_pct=float(vals['U'].mean()/U0*100))
    aux={}
    if k in BUDGETS:
        threshold=cuts['random' if arm=='R' else 'target_ig'][str(k)]['threshold']
        maximum=p.max(1)
        dec=maximum>threshold
        pred=p[pos]>threshold
        samples=data[f'{arm}_rankdraws_{k}']
        columns,jit=ci.ranks(n)
        vox=truth[::2][np.arange(n//2),columns][:,None,None]
        less=(samples[::2]<vox).sum((1,2))
        equal=(samples[::2]==vox).sum((1,2))
        ranks=(less+jit*(equal+1))/(2*b.SMC+1)
        ks=kstest(ranks,'uniform')
        vals.update(fpr=dec[~pos].astype(float),recall=dec[pos].astype(float),
                    iou=(pred&target).sum(1)/(pred|target).sum(1))
        extra.update(ks=float(ks.statistic),p=float(ks.pvalue),threshold=threshold,
            fp=int(dec[~pos].sum()),detected=int(dec[pos].sum()),auc=float(wins(maximum[pos],maximum[~pos]).mean()))
        aux.update(ranks=ranks,maximum=maximum)
    return vals,extra,aux


def analyze(x,mask,order,data,cuts,U0):
    n=len(order)
    assert n%2==0 and sorted(order)==list(range(n))
    pos=mask.any(1)
    assert pos.any() and not pos.all()
    W=weights(n//2)
    def result(v,key):
        keep=(~pos if key=='fpr' else pos if key in POS else np.ones(n,bool))
        return estimate(v,keep,W)
    res=dict(positive=int(pos.sum()),negative=int((~pos).sum()),all=n,
             types=np.bincount(pos.reshape(-1,2).sum(1),minlength=3).tolist(),U0=U0,steps={})
    vectors=dict(order=order,positive=pos)
    holm_rows=[]
    for step in range(1,13):
        stats={}
        vec={}
        for arm in ARMS:
            row,extra,aux=describe(x,mask,arm,step,data,cuts,U0)
            stats[arm]={**extra,**{k:result(v,k) for k,v in row.items()}}
            vec[arm]=row
            if step in BUDGETS:
                holm_rows.append(stats[arm])
            vectors.update({f'{arm}_{step}_{k}':q for k,q in {**row,**aux}.items()})
        changes={}
        for name,terms in CONTRASTS.items():
            changes[name]={}
            for key in vec['R']:
                v=sum(w*vec[a][key] for a,w in terms.items())
                changes[name][key]=result(v,key)
                if step in BUDGETS or key=='ap':
                    vectors[f'{name}_{step}_{key}']=v
        np.testing.assert_allclose(vectors[f'delta_G_{step}_ap'],vectors[f'delta_A_{step}_ap']-
                                   vectors[f'delta_B_{step}_ap'],atol=1e-12)
        path={}
        for left,right in [('S0A','S1A'),('S1A','S2A'),('S0A','S2A')]+[
                    (m+'A',arm) for m in ci.MODES for arm in [m+'B','R']]:
            u,v=(data[k+'_actions'][:,:step] for k in (left,right))
            path[left+'_'+right]=dict(same_step=float((u[:,-1]==v[:,-1]).mean()),
                    same_prefix_fraction=float((u==v).mean()),identical=int((u==v).all(1).sum()),
                    common=float(np.mean([len(set(q)&set(r)) for q,r in zip(u,v)])))
        for m in ('S1A','S2A'):
            hist=data[m+'_choice'][:,:step]
            match=hist[:,:,0]==hist[:,:,1]
            path[m+'_rescore']=dict(agreement=float(match[:,-1].mean()),agreement_prefix=float(match.mean()),
                       agreement_after_first=float(match[:,1:].mean()) if step>1 else None)
        res['steps'][str(step)]=dict(arms=stats,contrasts=changes,paths=path)
    for r,q in zip(holm_rows,holm([r['p'] for r in holm_rows])):
        r['holm']=float(q)
    main=res['steps']['12']['contrasts']
    res.update(success=all(main[k]['ap']['ci95'][0]>0 for k in ('delta_G','delta_A')),
               beats_random=bool(main['random_2']['ap']['ci95'][0]>0),
               beats_static=bool(main['delta_A_20']['ap']['ci95'][0]>0))
    return res,vectors
