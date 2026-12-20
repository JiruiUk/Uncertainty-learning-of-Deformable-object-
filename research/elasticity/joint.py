"""Read-only paired archive diagnostic. CPU-only. No controller or simulator imports."""
import csv
import hashlib
import json
from pathlib import Path
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.linalg import eigh
from scipy.spatial.distance import cdist

SEED = 14610101
STEPS = (1, 3, 6, 12)
GRID = np.array([.0001, .001, .01, .1, 1., 10.])
BLOCKS = dict(Z='Z', D='D', F='F', DF='DF', ZF='ZF', split='ZU', random16='Q',
              doubleF='G', doubleDF='DG', pose='P', Zpose='ZP', Dpose='DP',
              Fpose='FP', DFpose='DFP', pattern_only='T', scale_only='M',
              shuffled='DF')
CONTRASTS = [('D','Z'),('DF','D'),('DF','F'),('ZF','Z'),('DF','ZF'),('SMC','Z'),
             ('split','Z'),('split','D'),('Z','random16'),('doubleDF','D'),
             ('DFpose','Dpose'),('DFpose','Fpose'),('DF','prior'),('Z','prior'),
             ('D','prior'),('F','prior'),('DF','SMC'),('DF','scale_only'),
             ('SMC','prior'),('Z','pattern_only'),('D','pattern_only'),
             ('D_linear','Z_linear'),('DF_linear','D_linear'),('DF_linear','F_linear')]


def data_blocks(data, t):
    """Conditional Gaussian completion. The marginal archived 16-vector is unchanged."""
    n = len(data['x'])
    ix = data[f'ix{t}']
    B = data[f'b{t}'].astype(float)
    uv = data[f'd{t}'].astype(float)
    vis = data[f'v{t}']
    z, clean = data['Z'][:,t], data['clean'][:,t]
    pts = data['points'][ix%720].astype(float)
    view = ix//720
    rng = np.random.default_rng([SEED,1,t])
    cov = .35**2*(.8*np.eye(len(ix))+.2*np.exp(-cdist(pts,pts,'sqeuclidean')/.0002)
                  *(view[:,None]==view))
    root = np.linalg.cholesky(cov)
    base = (root@rng.standard_normal((len(ix),n*2))).reshape(len(ix),n,2).transpose(1,0,2)
    # At nominally visible sites hidden on this object, set the residual to zero.
    full = z@B.T
    patterns, idx = np.unique(vis,axis=0,return_inverse=True)
    amax = cmax = dd = 0.
    for j, keep in enumerate(patterns):
        ids = np.where(idx.ravel()==j)[0]
        rows = keep.repeat(2)
        b = B[rows]
        W = np.linalg.solve(b.T@b,b.T)
        cw = (cov[np.ix_(keep,keep)]@W.T.reshape(-1,32)).reshape(-1,16)
        r = W@cw
        gain = np.linalg.solve(r,cw.T).T
        read = uv[ids][:,keep].reshape(len(ids),-1)
        cmax = max(cmax,np.max(abs(read@W.T-clean[ids])))
        pix = read + base[ids][:,keep].reshape(len(ids),-1)
        pix += (z[ids]-pix@W.T)@gain.T
        amax = max(amax,np.max(abs(pix@W.T-z[ids])))
        full[np.ix_(ids,rows)] = pix
        dd = max(dd,np.linalg.norm(data['R'][t]-r)/np.linalg.norm(data['R'][t]))
    if cmax>1e-8 or amax>1e-8 or not np.isfinite(full).all():
        raise ValueError((t,cmax,amax))
    Q = np.linalg.qr(np.random.default_rng([SEED,2,t]).standard_normal(B.shape))[0]
    return (dict(D=full,U=full-z@B.T,Q=full@Q,Z=z),
            dict(contact=t+1,patterns=len(patterns),min_visibility=vis.mean(1).min(),
                 pixels=len(ix),reprojection=float(cmax),noisy=float(amax),R_change=float(dd)))


def raw_grams(data):
    force = data['F']
    noise = np.random.default_rng([SEED,3]).standard_normal(force.shape)*data['sigma']
    x = data['x']
    grams = {}
    info = []
    total = {}
    for t in range(12):
        obs,row = data_blocks(data,t)
        info.append(row)
        obs.update(F=force[:,t]+noise[:,t],G=force[:,t]+2*noise[:,t],P=data['P'][:,t,None])
        for k,v in obs.items():
            # Any common translation cancels in the fold-specific centering.
            a = v-v[:1]
            total[k] = total.get(k,0)+a@a.T
        if t+1 in STEPS:
            grams[t+1] = total.copy()
        print('observation',row,flush=True)
    mu = x.mean(1,keepdims=True)
    grams[12].update(T=(x-mu)@(x-mu).T,M=mu@mu.T)
    return grams, info


def normalized(g, train):
    m = g[:,train].mean(1)
    a = g-m[:,None]-m[None,:]+m[train].mean()
    scale = a.diagonal()[train].mean()
    if not scale>1e-14:
        raise ValueError('Degenerate block')
    return a/scale


def kernel(g, train, radial):
    if radial:
        d = g.diagonal()
        g = np.exp(np.minimum(g-(d[:,None]+d[None,:])/2,0))
    m = g[:,train].mean(1)
    return g-m[:,None]-m[None,:]+m[train].mean()


def partition(pairs):
    """Eight outer blocks, each with four inner splits constructed from retained pairs."""
    order = np.random.default_rng([SEED,4]).permutation(len(pairs))
    groups = np.array_split(order,8)
    for q, sel in enumerate(groups):
        remain = np.concatenate([g for j,g in enumerate(groups) if j != q])
        yield pairs[sel].ravel(), [pairs[s].ravel() for s in np.array_split(remain,4)]


def grid_pred(g, train, test, y, alphas=GRID):
    vals,u = eigh(g[np.ix_(train,train)],driver='evd',check_finite=False)
    mean = y[train].mean(0)
    V = u.T@(y[train]-mean)
    L = g[np.ix_(test,train)]@u
    return (L[None,:,:]/(np.maximum(vals,0)[None,None,:]+alphas[:,None,None])) @ V + mean


def fit_one(args):
    t,name,grams,pairs,y = args
    target = y.copy()
    if name == 'shuffled':
        target[:,1:] = np.random.default_rng([SEED,5]).permuted(y[:,1:],axis=1)
    pred = np.zeros_like(y)
    lin = np.zeros_like(y)
    picks = []
    for outer,(hold,parts) in enumerate(partition(pairs)):
        train = np.concatenate(parts)
        losses = np.zeros((2,len(GRID),2))
        for k,v in enumerate(parts):
            j = np.concatenate([f for l,f in enumerate(parts) if l!=k])
            gram = np.mean([normalized(grams[c],j) for c in BLOCKS[name]],0)
            for r in (0,1):
                pred_v = grid_pred(kernel(gram,j,r),j,v,target)
                err = np.square(pred_v-target[v]).sum(axis=1)
                losses[r,:,0] += err[:,0]
                losses[r,:,1] += err[:,1:].sum(axis=1)
        pick = losses.reshape(-1,2).argmin(0)
        simple = losses[0].argmin(0)
        gram = np.mean([normalized(grams[c],train) for c in BLOCKS[name]],0)
        table = np.concatenate([grid_pred(kernel(gram,train,r),train,hold,target) for r in (0,1)])
        for dest,best in [(pred,pick),(lin,simple)]:
            dest[hold,0] = table[best[0],:,0]
            dest[hold,1:] = table[best[1],:,1:]
        picks.append(dict(step=t,arm=name,fold=outer,scale=int(pick[0]),spatial=int(pick[1])))
    return t,name,pred,lin,picks


def ap(score,mask):
    """Tie groups are assessed at their upper rank. No arbitrary voxel ordering."""
    order = np.argsort(-score)
    ids = np.r_[np.flatnonzero(np.diff(score[order])!=0),len(order)-1]
    hits = mask[order].cumsum()[ids]
    return np.dot(np.diff(np.r_[0,hits]),hits/(ids+1))/mask.sum()


def metrics(x,m,estimate):
    s = x.mean(1,keepdims=True)
    sq = (estimate[:,:1]-s)**2
    ep = estimate[:,1:]-(x-s)
    e = ep+estimate[:,:1]-s
    assert np.max(abs(estimate[:,1:].mean(1)))<1e-6
    np.testing.assert_allclose(np.square(e).mean(1),sq.ravel()+np.square(ep).mean(1),atol=1e-7)
    pos = m.any(1)
    fg = lambda a:(a[pos]*m[pos]).sum(1)/m[pos].sum(1)
    bg = lambda a:(a[pos]*(~m[pos])).sum(1)/(~m[pos]).sum(1)
    return dict(scale=sq.ravel(),spatial=np.square(ep).mean(1),
                global_rmse=np.sqrt(np.square(e).mean(1)),
                inclusion=np.sqrt(fg(e**2)),contrast=np.abs(fg(e)-bg(e)),
                bias=fg(e),scale_bias=(estimate[:,:1]-s).ravel(),
                ap=np.array([ap(p,v) for p,v in zip(estimate[pos,1:],m[pos])]))


def score(pred, x, mask, pairs):
    count = len(pairs)
    rng = np.random.default_rng([SEED,6])
    W = rng.multinomial(count,np.ones(count)/count,size=10000).astype(float)
    pos = mask.any(1)
    w = np.zeros((len(W),len(x)))
    w[:,pairs.ravel()] = W.repeat(2,axis=1)
    weights = {len(x):w/len(x),pos.sum():w[:,pos]/w[:,pos].sum(1,keepdims=True)}
    stats,delta = [],[]
    for t in STEPS:
        rows = {}
        for (step,a),v in pred.items():
            if step != t:
                continue
            r = metrics(x,mask,v)
            if a=='pattern_only':
                r = {k:r[k] for k in ('scale','scale_bias')}
            if a in ('scale_only','shuffled'):
                r = {k:r[k] for k in ('spatial','ap')}
            for metric,vec in r.items():
                all_values = np.r_[vec.mean(),weights[len(vec)]@vec]
                if metric in ('scale','spatial'):
                    all_values = np.sqrt(all_values)
                rows[a,metric] = all_values
                stats.append(describe(t,a,metric,all_values))
        for a,b in CONTRASTS:
            for k,metric in rows:
                if k==a and (b,metric) in rows:
                    delta.append(describe(t,a+'-'+b,metric,rows[a,metric]-rows[b,metric]))
    return stats,delta


def describe(t,a,metric,v):
    lo,hi = np.percentile(v[1:],[2.5,97.5])
    return dict(step=t,arm=a,metric=metric,mean=v[0],low=lo,high=hi)


def write(path,rows):
    with path.open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def targets(x):
    scale=x.mean(1,keepdims=True)
    return np.column_stack([scale,x-scale])


def run(root,out,workers):
    start=time.monotonic()
    assert __debug__
    manifest=json.loads((root/'intake.json').read_text())
    check=hashlib.sha256((root/'data.npz').read_bytes()).hexdigest()
    assert manifest['data']==check
    with np.load(root/'data.npz',allow_pickle=False) as file:
        data={k:file[k] for k in file}
    x,mask,pairs=data['x'],data['mask'],data['pairs']
    assert x.shape==(512,216) and mask.any(1).sum()==356
    grams,info=raw_grams(data)
    y=targets(x)
    arms=['Z','D','F','DF','ZF','split','random16']
    queue=[(t,k,grams[t],pairs,y) for t in STEPS for k in (list(BLOCKS) if t==12 else arms)]
    pred={}
    picks=[]
    for j,t in enumerate(STEPS):
        pred[t,'SMC']=targets(data['SMC'][:,j].astype(float))
        pred[t,'prior']=np.zeros_like(y)
        for fold,parts in partition(pairs):
            pred[t,'prior'][fold]=y[np.concatenate(parts)].mean(0)
        pred[t,'flat']=pred[t,'prior'].copy()
        pred[t,'flat'][:,1:]=0.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for t,k,v,l,options in pool.map(fit_one,queue):
            pred[t,k]=v
            if t==12 and k in ('Z','D','F','DF'):
                pred[t,k+'_linear']=l
            picks.extend(options)
            print('completed',t,k,round(time.monotonic()-start,2),flush=True)
    res,diff=score(pred,x,mask,pairs)
    out.mkdir(exist_ok=False,parents=True)
    for f,r in [('summary',res),('changes',diff),('folds',picks),('camera',info)]:
        write(out/(f+'.csv'),r)
    np.savez_compressed(out/'predictions.npz',**{k+'_'+str(t):v for (t,k),v in pred.items()})
    meta=dict(dataset=check,program=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              cpus=workers,seconds=time.monotonic()-start,
              plan=manifest['plan'],cohort=len(x),folds=8,numpy=np.__version__,seed=SEED,
              grid=GRID.tolist(),primary='12 contacts',positive=int(mask.any(1).sum()))
    (out/'run.json').write_text(json.dumps(meta,indent=2))
    print(meta,flush=True)
