"""Preregistered paired estimands. Invoke after all pair receipts and raw observations are sealed."""
import numpy as np
from scipy.stats import kstest
from .archive_ranking import ap,wins
from .matched_feedback_score import estimate,weights,holm
from . import blind_contact as b

ARMS=('OOA','OOB','OR','NNA','NNB','NR','NOA','NOB','ONA','ONB')
METRICS=('ap','iou','fg_rmse','contrast_mae','coverage','fpr','recall','U','nll','width','all_rmse')
CONTRASTS={
 'old_gain':{'OOA':1,'OOB':-1},
 'new_gain':{'NNA':1,'NNB':-1},
 'delta':{'NNA':1,'NNB':-1,'OOA':-1,'OOB':1},
 'new_random':{'NNA':1,'NR':-1},
 'old_random':{'OOA':1,'OR':-1},
 'delta_random':{'NNA':1,'NR':-1,'OOA':-1,'OR':1},
 'own_change':{'NNA':1,'OOA':-1},
 'partner_change':{'NNB':1,'OOB':-1},
 'random_change':{'NR':1,'OR':-1},
 'inference_old_paths':{'NOA':1,'NOB':-1,'OOA':-1,'OOB':1},
 'path_new_inference':{'NNA':1,'NNB':-1,'NOA':-1,'NOB':1},
 'inference_new_paths':{'NNA':1,'NNB':-1,'ONA':-1,'ONB':1},
 'path_old_inference':{'ONA':1,'ONB':-1,'OOA':-1,'OOB':1},
 'own_inference_old_path':{'NOA':1,'OOA':-1},
 'own_path_new_inference':{'NNA':1,'NOA':-1},
 'own_inference_new_path':{'NNA':1,'ONA':-1},
 'own_path_old_inference':{'ONA':1,'OOA':-1}
}


def summarize(x,mask,a,k,values,cuts,U0):
    positive=mask.any(1)
    target=mask[positive]
    p,mean,var,interval,samples=[values[a+'_'+key+'_'+str(k)]
                                 for key in ['prob','mean','var','bounds','rankdraws']]
    assert interval.shape==(b.N,2,2,216)
    assert 0<=p.min()<=p.max()<=1 and var.min()>=0
    threshold=cuts['random' if a.endswith('R') else 'target_ig'][str(k)]['threshold']
    maximum=p.max(1)
    dec=maximum>threshold
    pred=p[positive]>threshold
    lo,hi=interval[:,:,0],interval[:,:,1]
    truth=x.astype(np.float32)
    hit=((lo<=truth[:,None])&(truth[:,None]<=hi)).mean(1)
    columns,jit=b.rank_columns()
    vox=truth[::2][np.arange(b.N//2),columns][:,None,None]
    less=(samples[::2]<vox).sum((1,2))
    equal=(samples[::2]==vox).sum((1,2))
    ranks=(less+jit*(equal+1))/(2*b.SMC+1)
    ks=kstest(ranks,'uniform')
    err=mean-x
    fg=lambda q:(q[positive]*target).sum(1)/target.sum(1)
    bg=lambda q:(q[positive]*(~target)).sum(1)/(~target).sum(1)
    forecast=values[a+'_forecast'][:,:k]
    vals=dict(ap=ap(target,p[positive]),iou=(pred&target).sum(1)/(pred|target).sum(1),
        contrast_mae=abs(fg(err)-bg(err)),fg_rmse=np.sqrt(fg(err**2)),
        all_rmse=np.sqrt((err**2).mean(1)),coverage=hit.mean(1),fg_cov=fg(hit),
        width=(hi-lo).mean((1,2)),U=var.astype(float).mean(1),fpr=dec[~positive].astype(float),
        recall=dec[positive].astype(float),nll=forecast[:,:,0].mean(1),
        obs_hit=forecast[:,:,1].mean(1),chi=forecast[:,:,2].mean(1))
    extra=dict(ks=float(ks.statistic),p=float(ks.pvalue),threshold=threshold,
        variance_pct=float(vals['U'].mean()/U0*100),fp=int(dec[~positive].sum()),
        detected=int(dec[positive].sum()),auc=float(wins(maximum[positive],maximum[~positive]).mean()),
        forecast_last6=forecast[:,-6:].mean((0,1)).tolist())
    aux=dict(ranks=ranks,maximum=maximum)
    return vals,extra,aux


def analyze(x,mask,order,values,cuts,U0):
    assert len(order)==b.N and sorted(order)==list(range(b.N))
    pos=mask.any(1)
    assert pos.any() and not pos.all()
    W=weights(b.N//2)
    def result(v,key):
        keep=(~pos if key=='fpr' else pos if key in ('ap','iou','fg_rmse','contrast_mae','fg_cov','recall')
              else np.ones(b.N,bool))
        return estimate(v,keep,W)
    res=dict(positive=int(pos.sum()),negative=int((~pos).sum()),all=b.N,
             types=np.bincount(pos.reshape(-1,2).sum(1),minlength=3).tolist(),U0=U0,steps={})
    vectors=dict(order=order,positive=pos)
    holm_rows=[]
    for step in (6,12):
        stats={}
        vec={}
        for a in ARMS:
            row,extra,aux=summarize(x,mask,a,step,values,cuts,U0)
            stats[a]={**extra,**{k:result(v,k) for k,v in row.items()}}
            vec[a]=row
            if a in ARMS[:6]:
                holm_rows.append(stats[a])
            vectors.update({f'{a}_{step}_{k}':q for k,q in {**row,**aux}.items()})
        changes={}
        for name,terms in CONTRASTS.items():
            changes[name]={}
            for key in METRICS:
                v=sum(w*vec[a][key] for a,w in terms.items())
                changes[name][key]=result(v,key)
                vectors[f'{name}_{step}_{key}']=v
        for name in ['delta','delta_random']:
            assert np.isfinite(changes[name]['ap']['mean'])
        for first,second in [('inference_old_paths','path_new_inference'),
                             ('path_old_inference','inference_new_paths')]:
            np.testing.assert_allclose(vectors[f'delta_{step}_ap'],vectors[f'{first}_{step}_ap']+
                                       vectors[f'{second}_{step}_ap'],atol=1e-12)
        path={}
        for left,right in [('OOA','NNA'),('OOA','OOB'),('NNA','NNB'),('NNA','NR'),('OOA','OR')]:
            u,v=(values[k+'_actions'][:,:step] for k in (left,right))
            path[left+'_'+right]=dict(same_step=float((u==v).mean()),identical=int((u==v).all(1).sum()),
                               common=float(np.mean([len(set(q)&set(r)) for q,r in zip(u,v)])))
        res['steps'][str(step)]=dict(arms=stats,contrasts=changes,paths=path)
    for r,q in zip(holm_rows,holm([r['p'] for r in holm_rows])):
        r['holm']=float(q)
    main=res['steps']['12']['contrasts']
    res.update(success=all(main[k]['ap']['ci95'][0]>0 for k in ['new_gain','delta']),
               beats_random=bool(main['new_random']['ap']['ci95'][0]>0))
    return res,vectors
