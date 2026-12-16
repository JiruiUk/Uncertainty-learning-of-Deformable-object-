"""Reduced-order displacement calibration, material-aligned error and bias fits.

All calibration data are caller inputs. The same routines are used for
zero-gravity calibration and for the later bonded gravity refit.
"""
import numpy as np
from scipy.linalg import block_diag

from . import blind_contact as b

K = 16
RANK = 10
SEED = 12923041


def dense(ops, train, calibration=None):
    """Each training row is (object, action, x, clean, noise, valid, pixels, weight)."""
    D=np.stack([r['design'] for r in ops.out])
    X=np.array([D[a]@x for _,a,x,*_ in train])
    Y=np.array([r[3] for r in train])
    weights=np.array([r[-1] for r in train])
    a=np.array([r[1] for r in train])
    actions=np.eye(150)[a]
    features=np.c_[np.ones(len(a)),actions,X]
    reg=np.diag(np.r_[.01,np.full(150,2.),np.full(K,4.)])
    beta=np.linalg.solve(features.T@(features*weights[:,None])+reg,features.T@(Y*weights[:,None]))
    mean=beta[0]+beta[1:151]
    design=np.einsum('ij,ajk->aik',beta[151:].T,D)
    fit_pix=np.zeros((150,2880))
    fit_n=np.zeros_like(fit_pix)
    pool=np.zeros((2,2880))
    pool_n=np.zeros_like(pool)
    for (_,act,x,_,L,mask,y,w) in train:
        r=ops.out[act]
        index=(2*r['index'][:,None]+np.arange(2)).ravel()[mask]
        values=y[mask]-r['basis'][mask]@(mean[act]+design[act]@x)
        depth=act%6//3
        fit_pix[act,index]+=w*values
        fit_n[act,index]+=w
        pool[depth,index]+=w*values
        pool_n[depth,index]+=w
    backing=pool/(pool_n+1.)
    pixel_bias=(fit_pix+3*backing[(np.arange(150)%6)//3])/(fit_n+3.)
    calibration=train if calibration is None else calibration
    err=[]
    rss=np.zeros((2,2880))
    ns=np.zeros_like(rss)
    sensor_cov=np.zeros((K,K))
    total=0
    for _,a,x,y,L,mask,px,w in calibration:
        r=ops.out[a]
        expected=mean[a]+design[a]@x
        err.append(np.sqrt(w)*(y-expected))
        sensor_cov+=w*L@L.T
        total+=w
        index=(2*r['index'][:,None]+np.arange(2)).ravel()[mask]
        error=px[mask]-r['basis'][mask]@expected-pixel_bias[a,index]
        d=a%6//3
        rss[d,index]+=w*error**2
        ns[d,index]+=w
    e=np.asarray(err)
    cov=e.T@e/total
    cov=.9*cov+.1*np.diag(np.diag(cov))+np.eye(K)*1e-8
    backing=rss.sum(1)/ns.sum(1)
    variance=(rss+10*backing[:,None])/(ns+10)
    return dict(mean=mean, design=design, cov=cov, pixel_bias=pixel_bias,
                pixel_variance=variance, sensor_cov=sensor_cov/total)


def psd(matrix, floor=0.):
    v,q=np.linalg.eigh((matrix+matrix.T)/2)
    return (q*np.maximum(v,floor))@q.T


class Joint:
    def __init__(self, shared, independent):
        self.shared=shared
        self.independent=independent
        self.G=np.zeros((216,216))
        self.b=np.zeros(216)
        self.A=np.eye(RANK)
        self.B=np.zeros((RANK,216))
        self.h=np.zeros(RANK)

    def add(self,a,H,residual,sensor):
        F=self.shared[a]
        D=self.independent+sensor
        T=np.linalg.solve(D,np.c_[H,F,residual])
        P,Q,z=T[:,:216],T[:,216:-1],T[:,-1]
        self.G+=H.T@P
        self.b+=H.T@z
        self.A+=F.T@Q
        self.B+=F.T@P
        self.h+=F.T@z
        G=self.G-self.B.T@np.linalg.solve(self.A,self.B)
        b=self.b-self.B.T@np.linalg.solve(self.A,self.h)
        return (G+G.T)/2,b


def fit_shared(prior_cov, jp, design, residual_batches):
    """Input batches are [objects,150,16] clean residuals, NaN for missing actions."""
    C=(prior_cov*jp[:,None,None]).sum(0)
    eig,U=np.linalg.eigh(C)
    alignment=design@U[:,-RANK:]
    coefficients=[]
    marginal=[]
    used=[]
    for batch in residual_batches:
        for samples in batch:
            ids=np.flatnonzero(np.isfinite(samples).all(1))
            estimate=[]
            for s in (ids[::2],ids[1::2]):
                estimate.append(np.linalg.lstsq(alignment[s].reshape(-1,RANK),samples[s].ravel(),rcond=None)[0])
            coefficients.append(estimate)
            marginal.append(samples[ids].T@samples[ids]/len(ids))
            used.append(ids)
    a,b=np.array(coefficients).transpose(1,0,2)
    covariance=psd((a.T@b+b.T@a)/(2*len(a)))
    eig,Q=np.linalg.eigh(covariance)
    F=alignment@(Q*np.sqrt(eig.clip(0)))
    shared=np.mean([(F[s]@F[s].transpose(0,2,1)).mean(0) for s in used],axis=0)
    raw=np.mean(marginal,axis=0)
    independent=psd(raw-shared,1e-8)
    independent=.9*independent+.1*np.diag(np.diag(independent))
    return dict(shared=F, independent=independent, material_modes=U[:,-RANK:],
                latent_cov=covariance)


def geometry(actions, centers):
    points = np.array([a['pose']['point'] for a in actions])*1000
    normals = np.array([a['pose']['normal'] for a in actions])
    depth = np.array([a['pose']['depth_m'] for a in actions])*1000
    distance = ((points-10*normals)[:, None]-centers)**2
    weights = np.exp(-distance.sum(2)/(2*15**2))
    local = weights/weights.sum(1, keepdims=True) - 1/len(centers)
    face = np.array([a['face'] for a in actions])
    position = np.array([a['position'] for a in actions])
    return local, depth, face, position


def sufficient(direction, shared, independent, sensor, residual, features):
    """Object-level GLS sufficient statistics for the shared directional mean."""
    design = direction[:, :, None]*features[:, None, :]
    rhs = np.concatenate((shared, design, residual[:, :, None]), axis=2)
    white = np.linalg.solve(np.linalg.cholesky(independent+sensor), rhs).reshape(-1, rhs.shape[-1])
    rank = shared.shape[-1]
    z, w = white[:, :rank], white[:, rank:]
    cross = z.T@w
    return w.T@w-cross.T@np.linalg.solve(np.eye(rank)+z.T@z,cross)


def training_statistics(batches, frozen, joint, actions):
    direction = frozen['design'].sum(axis=2)
    stats, fits, auxiliary = [], [], []
    for data in batches:
        local, depth, face, position = geometry(actions, data['centers'])
        for truth, resid, sensor in zip(data['truth'], data['clean'], data['sensor']):
            ids = np.flatnonzero(np.isfinite(resid).all(1))
            global_stiffness = np.full(len(ids),truth.mean())
            local_contrast = local[ids]@truth
            deep = depth[ids]-4
            face_levels = np.eye(5)[face[ids]][:, 1:]
            position_levels = np.eye(5)[position[ids]][:, 1:]
            x = np.column_stack((np.ones(len(ids)), global_stiffness, local_contrast, deep,
                                 face_levels, position_levels, global_stiffness*deep))
            values = sufficient(direction[ids], joint['shared'][ids], joint['independent'],
                                sensor[ids], resid[ids], x)
            stats.append(values)
            fits.append(values[0, -1]/values[0, 0])
            auxiliary.append((float(truth.mean()),len(ids)))
    return np.stack(stats), np.array(fits), np.array(auxiliary)


def crossfit(stats, columns):
    columns = np.asarray(columns)
    gram = stats[:, columns][:, :, columns]
    rhs = stats[:, columns, -1]
    g, b = gram.sum(0), rhs.sum(0)
    leave_one = np.stack([np.linalg.solve(g-G,b-h) for G,h in zip(gram,rhs)])
    improvement = 2*np.einsum('ij,ij->i',leave_one,rhs)-np.einsum('ij,ijk,ik->i',leave_one,gram,leave_one)
    beta = np.linalg.solve(g,b)
    centered = leave_one-leave_one.mean(0)
    return beta, (len(stats)-1)/len(stats)*(centered.T@centered), improvement/stats[:, 0, 0]


class JointBias(Joint):
    def __init__(self, shared, independent):
        super().__init__(shared,independent)
        rank = shared.shape[-1]
        self.A = np.eye(rank)
        self.B = np.zeros((rank,216))
        self.h = np.zeros(rank)


def check_joint(extra_rank):
    rng = np.random.default_rng(42)
    factor = rng.normal(size=(3,16,10+extra_rank))
    design = rng.normal(size=(3,16,216))
    residual = rng.normal(size=(3,16))
    independent = np.eye(16)*.8
    sensor = np.eye(16)*.2
    state = JointBias(factor,independent)
    for a in range(3):
        G,b = state.add(a,design[a],residual[a],sensor)
        H = design[:a+1].reshape(-1,216)
        y = residual[:a+1].ravel()
        F = factor[:a+1].reshape(len(y),-1)
        C = block_diag(*[independent+sensor]*(a+1))+F@F.T
        np.testing.assert_allclose(G,H.T@np.linalg.solve(C,H),atol=5e-12)
        np.testing.assert_allclose(b,H.T@np.linalg.solve(C,y),atol=5e-12)


def fit_bias(batches, frozen, joint, actions):
    """Cross-fit candidate global, local and depth trends on known objects."""
    stats, signed, aux = training_statistics(batches, frozen, joint, actions)
    models = {
        'offset': (0,), 'global_linear': (0,1), 'global_and_local': (0,1,2),
        'depth': (0,3), 'global_plus_depth': (0,1,3), 'global_and_depth': (0,1,3,12),
        'global_depth_face': (0,1,3,12,4,5,6,7), 'global_and_face': (0,1,4,5,6,7),
        'global_and_position': (0,1,8,9,10,11), 'full_diagnostic': tuple(range(13)),
    }
    fits = {name:crossfit(stats,cols) for name,cols in models.items()}
    results = {}
    rng = np.random.default_rng(SEED+9)
    draws = rng.integers(len(stats),size=(10000,len(stats)))
    for name,(beta,cov,v) in fits.items():
        other = {key:v-fits[key][2] for key in ('global_linear','depth','global_and_depth')}
        results[name] = dict(coefficients=beta.tolist(), jackknife_se=np.sqrt(np.diag(cov)).tolist(),
                             loo_gain=float(v.mean()),
                             paired={key:[float(delta.mean()),*np.quantile(delta[draws].mean(1),[.025,.975]).tolist()]
                                     for key,delta in other.items()})
    data = dict(fit_objects=len(stats), unique_contacts=int(aux[:,1].sum()),
                global_loge_range=[float(aux[:,0].min()),float(aux[:,0].max())],
                global_signed_r=float(np.corrcoef(aux[:,0],signed)[0,1]),
                signed_subject_coefficients=signed.tolist(), subject_global_loge=aux[:,0].tolist(),
                feature_order=['offset','global log E','local minus global log E','depth minus 4 mm',
                               'face 1','face 2','face 3','face 4','position 1','position 2','position 3','position 4',
                               'global log E x depth'], models=results)
    return data, fits


def freeze_bias(fits, prior, frozen, actions):
    """Return the global-by-depth fit used for inference, with its uncertainty."""
    beta, cov, _ = fits['global_and_depth']
    background = float((prior.prior_cov*prior.jp[:,None,None]).sum(0).mean())
    slab = prior.shifts[prior.library_count:].mean(1).cpu().numpy().astype(float)
    p = float(1-prior.hp[0])
    mean = p*slab.mean()
    spread = np.sqrt(background+p*np.square(slab).mean()-mean**2)
    direction = frozen['design'].sum(2)
    depth = np.array([a['pose']['depth_m']*1000-4 for a in actions])
    c = np.column_stack([np.ones(len(depth)), np.zeros(len(depth)),depth,np.zeros(len(depth))])
    t = np.column_stack([np.zeros(len(depth)), np.ones(len(depth)),np.zeros(len(depth)),depth])
    root = np.linalg.cholesky(cov)
    factor = np.column_stack(((c+mean*t)@root, (spread*t)@root))
    extra = direction[:,:,None]*factor[:,None,:]
    shift = direction*(c@beta)[:,None]
    slope = direction*(t@beta)[:,None]
    return dict(beta=beta, cov_beta=cov, extra=extra, shift=shift, slope=slope,
                prior_mean=mean, prior_sd=spread)


def fit_kernel(w, data, a, y):
    """Use object rows 0 to 1239 for fitting and 224 held-out paths to choose mixing."""
    if len(data) != 1464 or len(a) != 224 or len(y) != 224:
        raise ValueError("Expected 1464 training panels and 224 validation paths.")
    K,counts=b.estimate_kernel(w,data[:1240])
    scores=np.stack([b.validate(w,a,y,K,q) for q in (0.,*b.GRID)])
    values=scores.mean((1,2))
    best=b.GRID[np.argmin(values[1:,0])]
    K,n=b.estimate_kernel(w,data)
    cov=b.joint(w,K,best)
    std=b.joint(w)
    np.linalg.cholesky(cov)
    for ix in np.split(b.indices(b.DEEP),75):
        np.testing.assert_array_equal(std[np.ix_(ix,ix)],cov[np.ix_(ix,ix)])
    return dict(K=K, weight=best, counts=n, scores=values)
