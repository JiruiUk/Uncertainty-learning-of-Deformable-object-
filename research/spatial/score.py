"""Score sealed predictions from the factorial nonlinear response study.

The estimator is pooled over voxels for RMSE, and over objects for error in
volume, centroid, region contrast and mask AP. External ranks use just one
preselected voxel per independent background. This is not prior-sampled SBC.
"""
import csv
import hashlib
import io
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.stats import kstest


PLAN = '900b3f2c543e13b909ac03de465485d39a5cd39f4376eb0cbf10d417153f5668'
STEPS = (0,1,3,6,12)
ARMS = ('H','linear','nonlinear')
COMPARISONS = (('nonlinear','linear'),('nonlinear','H'),('linear','H'))
FACTORS = ('size','position','depth','contrast')
COUNTS = (3,4,3,4)
TAILS = [int(q*4096) for q in (.05,.25,.75,.95)]
SHAPES = dict(mean=(5,216), var=(5,216),prob=(5,216),mean_increment=(5,216),
              bounds=(5,4,216),p_bounds=(5,4,216),fixed=(5,4096),scale=(5,4096),
              chain_mean=(5,2,216),ancestors=(12,2),acceptance=(12,2))
# Coordinates relative to the cube center. Each voxel has volume 1 cm^3.
XYZ = np.indices((6,6,6)).reshape(3,-1).T*10.-25.
SEED = 20122614
REPS = 10000


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def truth(bundle):
    cfg = json.loads((bundle/'spatial_nl.json').read_bytes())
    payload = (bundle/'fields.npz').read_bytes()
    if cfg['reg'] != PLAN or digest(payload) != cfg['files']['fields.npz']:
        raise ValueError('Wrong plan or material digest')
    with np.load(io.BytesIO(payload),allow_pickle=False) as z:
        x,s,f,u = [z[k] for k in ('x','s','factors','unit')]
    if (x.shape != (416,216) or s.shape != x.shape or f.shape != (416,4)
            or f.dtype.kind not in 'iu' or u.shape != (416,) or u.dtype.kind not in 'iu'
            or not np.isfinite(x).all() or not np.isfinite(s).all()
            or np.unique(x,axis=0).shape != x.shape
            or not np.array_equal(u,np.random.default_rng(20122613).integers(216,size=416))
            or np.any(f[384:] != -1) or np.any(s[384:] != 0)):
        raise ValueError('Wrong field design or fixed voxel assignments')
    grid = np.array(list(product(*(range(n) for n in COUNTS))))
    test = grid.sum(1)%3 == 0
    for subset,expected,count in ((f[:288],grid[~test],3),(f[288:384],grid[test],2)):
        levels,n = np.unique(subset,axis=0,return_counts=True)
        if not np.array_equal(levels,expected) or not np.all(n == count):
            raise ValueError('Broken unseen-tuple partition')
    for oid,(i,j,k,l) in enumerate(f[:384]):
        a,b = divmod(int(j),2)
        support = ((XYZ[:,0]-(10*a-5))**2 + (XYZ[:,1]-(10*b-5))**2 <= 100*i)
        support &= XYZ[:,2] == 25-10*k
        if not np.allclose(s[oid], np.log(2**(int(l)+1))*support, rtol=0, atol=1e-12):
            raise ValueError(f'Incorrect factorial increment at {oid}')
    return x[288:],s[288:]>0,f[288:],u[288:]


def check_posterior(p, unit):
    for name, shape in SHAPES.items():
        if p[name].shape != shape or not np.isfinite(p[name]).all():
            raise ValueError(f'Invalid posterior {name}')
    if (p['var'].min()<0 or p['prob'].min()<0 or p['prob'].max()>1
            or p['mean_increment'].min()<0 or p['ancestors'].min()<1
            or p['ancestors'].max()>2048 or p['ancestors'].dtype.kind not in 'iu'
            or p['acceptance'].min()<0 or p['acceptance'].max()>1
            or any(np.any(np.diff(p[k],axis=1)<0) for k in ('bounds','p_bounds'))):
        raise ValueError('Invalid posterior range or interval order')
    for got,expected in ((p['fixed'].mean(1),p['mean'][:,unit]),
                         (p['fixed'].var(1),p['var'][:,unit]),
                         (p['scale'].mean(1),p['mean'].mean(1)),
                         (p['chain_mean'].mean(1),p['mean']),
                         (np.sort(p['fixed'],axis=1)[:,TAILS],p['bounds'][:,:,unit])):
        if not np.allclose(got,expected,rtol=1e-6,atol=1e-7):
            raise ValueError('Inconsistent pooled posterior moments or fixed-site quantiles')


def ap(score, mask):
    """Add precision times the recall increment for each distinct score."""
    order = np.argsort(-score)
    last = np.r_[np.flatnonzero(np.diff(score[order]) != 0),len(order)-1]
    hits = mask[order].cumsum()[last]
    return np.dot(np.diff(np.r_[0,hits]),hits/(last+1))/mask.sum()


def rank(draws,target):
    """Midpoint of the admissible unit interval for the rank among draws plus truth."""
    return ((draws < target).sum(-1) + .5*((draws == target).sum(-1)+1))/(draws.shape[-1]+1)


def measure(x,m,unit,p):
    """One object and arm, with a vector of length five per scalar metric."""
    e = p['mean']-x
    ds = e.mean(1)
    sq = e*e
    var = p['var'].mean(1)
    scale_var = p['scale'].var(1)
    chain = p['chain_mean'][:,0]-p['chain_mean'][:,1]
    rows = dict(full_rmse=np.sqrt(sq.mean(1)),scale_rmse=np.abs(ds),
                centered_rmse=np.sqrt(np.mean((e-ds[:,None])**2,axis=1)),
                scale_bias=ds,variance=var,scale_variance=scale_var,
                centered_variance=var-scale_var,
                background_rmse=np.sqrt(sq[:,~m].mean(1)),
                chain_rmse=np.sqrt(np.mean(chain**2,axis=1)),
                fixed_rank=rank(p['fixed'],x[unit]))
    if rows['centered_variance'].min() < -1e-7:
        raise ValueError('Inconsistent total and mean-scale posterior variances')
    np.testing.assert_allclose(rows['full_rmse']**2,ds**2+rows['centered_rmse']**2,atol=1e-11)
    # Ancestors and acceptance describe the update at the specified contact only.
    idx = np.array(STEPS[1:])-1
    rows['ancestors'] = np.r_[np.nan,p['ancestors'][idx].mean(1)]
    rows['ancestors_min'] = np.r_[np.nan,p['ancestors'][idx].min(1)]
    rows['acceptance'] = np.r_[np.nan,p['acceptance'][idx].mean(1)]
    scale_bounds = np.sort(p['scale'],axis=1)[:,TAILS,None]
    for prefix,bounds,target in [('',p['bounds'],x),('centered_',p['p_bounds'],x-x.mean()),
                                 ('scale_',scale_bounds,x.mean())]:
        for mass,i in ((90,0),(50,1)):
            lo,hi = bounds[:,i],bounds[:,3-i]
            inside = (target >= lo) & (target <= hi)
            rows[prefix+f'coverage{mass}'] = inside.mean(1)
            rows[prefix+f'width{mass}'] = (hi-lo).mean(1)
            if mass == 90:
                distance = np.maximum(lo-target,0.)+np.maximum(target-hi,0.)
                rows[prefix+'interval_score90'] = (hi-lo+20*distance).mean(1)
                if prefix == '':
                    rows['background_coverage90'] = inside[:,~m].mean(1)
                    if m.any():
                        rows['inclusion_coverage90'] = inside[:,m].mean(1)
    prob = p['prob']
    volume = prob.sum(1)
    rows['volume_mae_cm3'] = np.abs(volume-m.sum())
    rows['volume_bias_cm3'] = volume-m.sum()
    if m.any():
        rows['inclusion_rmse'] = np.sqrt(sq[:,m].mean(1))
        # Difference of observed regional log-contrast and truth, with no shape selection.
        rows['contrast_bias'] = e[:,m].mean(1)-e[:,~m].mean(1)
        rows['contrast_mae'] = np.abs(rows['contrast_bias'])
        centroid = np.divide(prob@XYZ,volume[:,None],out=np.zeros((len(e),3)),where=volume[:,None]>0)
        rows['centroid_mm'] = np.linalg.norm(centroid-XYZ[m].mean(0),axis=1)
        rows['mask_ap'] = np.array([ap(v,m) for v in prob])
    else:
        rows['false_positive'] = (prob.max(1)>=.5).astype(float)
    return rows


def resample(factors,rng,draws=REPS):
    """Unnormalized weights. Row 0 is the observed sample. No tuple splits."""
    n = len(factors)
    W = np.ones((draws+1,n))
    if np.all(factors == -1):
        W[1:] = rng.multinomial(n,np.full(n,1/n),size=draws)
        return W
    tuples, idx, counts = np.unique(factors,axis=0,return_inverse=True,return_counts=True)
    idx = idx.ravel()
    if not np.all(counts == 2) or np.any(factors<0):
        raise ValueError('Positive cohort must contain complete pairs within each held-out tuple')
    for depth in np.unique(tuples[:,2]):
        ids = np.flatnonzero(tuples[:,2] == depth)
        wt = rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=draws)
        for k,i in enumerate(ids):
            W[1:,idx==i] = wt[:,k,None]
    return W


def aggregate(rows,W,volume):
    """Recompute RMSE after pooling, weighting regional errors by voxel counts."""
    names = [key for key,v in rows.items() if not np.isnan(v).all()]
    values = np.column_stack([rows[k] for k in names])
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite per-object metric')
    den = np.ones_like(values)
    roots = []
    for j,name in enumerate(names):
        if name.endswith('_rmse'):
            roots.append(j)
            values[:,j] **= 2
        if name == 'inclusion_rmse':
            den[:,j] = volume
        if name == 'background_rmse':
            den[:,j] = 216-volume
    avg = (W@(values*den))/(W@den)
    avg[:,roots] = np.sqrt(avg[:,roots])
    return dict(zip(names,avg.T))


def ks_stats(ranks):
    test = kstest(ranks,'uniform')
    return dict(ks=float(test.statistic),p=float(test.pvalue),
                histogram=np.histogram(ranks,bins=np.linspace(0,1,11))[0].tolist())


def cohorts(f):
    yield 'positive',np.flatnonzero(f[:,0]>=0)
    yield 'null',np.flatnonzero(f[:,0]<0)
    for j,(name,count) in enumerate(zip(FACTORS,COUNTS)):
        for value in range(count):
            yield f'{name}_{value}',np.flatnonzero(f[:,j]==value)


def intervals(key,values):
    names = list(values)
    mat = np.stack([values[name] for name in names])
    lo,hi = np.percentile(mat[:,1:],[2.5,97.5],axis=1)
    return [dict(**key,metric=name,mean=mat[i,0],lo=lo[i],hi=hi[i]) for i,name in enumerate(names)]


def summary_tables(records,f,volume,draws=REPS):
    rng = np.random.default_rng(SEED)
    summary,paired,ranks = [],[],[]
    for cohort,ids in cohorts(f):
        W = resample(f[ids],rng,draws)
        base = dict(cohort=cohort,n_objects=len(ids),n_units=len(ids) if cohort=='null' else len(ids)//2)
        for j,t in enumerate(STEPS):
            estimates = {}
            for arm in ARMS:
                rows = {key:np.array([records[i][arm][key][j] for i in ids])
                        for key in records[ids[0]][arm]}
                estimates[arm] = aggregate(rows,W,volume[ids])
                head = dict(**base,presses=t,arm=arm)
                summary.extend(intervals(head,estimates[arm]))
                ranks.append(dict(**head,**ks_stats(rows['fixed_rank'])))
            for a,b in COMPARISONS:
                values = {k:v-estimates[b][k] for k,v in estimates[a].items()}
                paired.extend(intervals(dict(**base,presses=t,arm=a,reference=b),values))
    return summary,paired,ranks


def decision(summary,paired,p):
    m = {(row['arm'],row['metric']):row['mean'] for row in summary
         if row['cohort']=='positive' and row['presses']==12}
    h = {(row['reference'],row['metric']):row['hi'] for row in paired
         if row['cohort']=='positive' and row['presses']==12 and row['arm']=='nonlinear'}
    accuracy = {f'{metric}_vs_{ref}':bool(h[ref,metric]<0) for ref in ('linear','H')
                for metric in ('full_rmse','centered_rmse')}
    cov = {a:m[a,'coverage90'] for a in ARMS}
    calibration = dict(nominal_band=bool(.85<=cov['nonlinear']<=.95),
                       fixed_rank_ks_not_rejected=bool(p>=.05))
    for ref in ('linear','H'):
        calibration['coverage_distance_vs_'+ref] = bool(abs(cov['nonlinear']-.90)<=abs(cov[ref]-.90))
        calibration['interval_score90_vs_'+ref] = bool(h[ref,'interval_score90']<0)
    return dict(reconstruction_checks=accuracy,calibration_checks=calibration,
                reconstruction_pass=all(accuracy.values()),calibration_pass=all(calibration.values()),
                simultaneous_pass=all(accuracy.values()) and all(calibration.values()))


def write_csv(path,rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('x',newline='',encoding='utf8') as f:
        writer = csv.DictWriter(f,fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def score(root,bundle):
    files = json.loads((root/'prediction_seal.json').read_bytes())['files']
    seal_hash = digest((root/'prediction_seal.json').read_bytes())
    if set(files) != {f'{i:04d}.npz' for i in range(288,416)}:
        raise ValueError("Expected the full 128-object prediction set.")
    x,mask,f,units = truth(bundle)
    records,objects = [],[]
    for i,oid in enumerate(range(288,416)):
        name = f'{oid:04d}.npz'
        content = (root/'predictions'/name).read_bytes()
        if digest(content) != files[name]:
            raise ValueError(f'Prediction digest changed for {name}')
        single = {}
        with np.load(io.BytesIO(content),allow_pickle=False) as z:
            if z['oid'].item()!=oid or z['unit'].item()!=units[i]:
                raise ValueError(f'Mismatched object or preselected rank voxel for {name}')
            for a in ARMS:
                p = {k:z[f'{a}_{k}'] for k in SHAPES}
                check_posterior(p,units[i])
                single[a] = measure(x[i],mask[i],units[i],p)
                for j,t in enumerate(STEPS):
                    entry = dict(oid=oid,unit=units[i],presses=t,arm=a,**dict(zip(FACTORS,f[i])))
                    entry.update({k:v[j] for k,v in single[a].items() if np.isfinite(v[j])})
                    objects.append(entry)
        records.append(single)
    summary,paired,ranks = summary_tables(records,f,mask.sum(1))
    p, = [r['p'] for r in ranks
          if r['arm']=='nonlinear' and r['presses']==12 and r['cohort']=='positive']
    verdict = decision(summary,paired,p)
    report = dict(decision=verdict,prediction_seal_sha256=seal_hash,seed=SEED,draws=REPS,
                  convention='External fixed-site midranks on the designed population. '
                             'Histograms use ten equal bins. KS tests use an unadjusted uniform null. '
                             'CIs condition on training and sample held-out tuples by top clearance. '
                             'Nulls use separate object resampling. Regional RMSE pools voxels. '
                             'Regional coverage first averages within objects. '
                             'Centroid error is mean Euclidean distance in mm.',
                  ranks=ranks)
    if digest((root/'prediction_seal.json').read_bytes()) != seal_hash:
        raise ValueError('Prediction seal changed while scoring')
    outputs = ('summary.csv','paired.csv','objects.csv','ranks.json')
    if any((root/name).exists() for name in outputs):
        raise FileExistsError('Existing inverse scores')
    for name,rows in zip(outputs,(summary,paired,objects)):
        write_csv(root/name,rows)
    with (root/'ranks.json').open('x',encoding='utf8') as stream:
        json.dump(report,stream,allow_nan=False,indent=2)
    print('SCORED',len(objects),'object-arm-prefix rows',json.dumps(verdict),flush=True)
