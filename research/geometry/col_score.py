"""Prespecified factorial comparison. Input must include every matched repeat."""
import numpy as np
from . import col_metrics as metrics

ARMS=('dense','frozen16','complement')
STEPS=(1,3,6,12)
CORNERS=('average','5x2','9x2','5x4','9x4')

def resample(pos,rng,draws):
    W=np.ones((draws+1,len(pos)))
    for k in range(4):
        n=np.sum(pos==k)
        assert n==len(pos)//4
        W[1:,pos==k]=rng.multinomial(n,np.full(n,1./n),size=draws)
    return W/len(pos)


def decide(rows):
    primary={(r['space'],r['metric']):r for r in rows if
            r['top_mm']==20 and r['presses']==12 and r['corner']=='average'}
    def supported(arm,name,positive=False):
        r=primary[arm,name]
        if r['mean'] is None or r['valid']<.95*r['draws']:
            return False
        return not positive or r['lo']>0
    def usable(arm):
        return supported(arm,'v',True) and supported(arm,'c',True)
    def classify(arm):
        if usable(arm) and supported(arm,'cos'):
            r=primary[arm,'cos']
            if r['lo']>.90 or r['hi']<-.90:
                return 'strong'
            if r['lo']>=-.90 and r['hi']<=.90:
                return 'below threshold'
        return 'unresolved'
    ratio=primary['comparison','ratio']
    outcome='unresolved'
    if (usable('dense') and usable('frozen16') and supported('dense','q_v',True)
            and supported('comparison','ratio')):
        if ratio['lo']>.50:
            outcome='majority retained'
        elif ratio['hi']<.50 and usable('complement') and supported('complement','q_v',True):
            outcome='trial'
    return dict(basis=outcome,dense_cosine=classify('dense'),frozen16_cosine=classify('frozen16'),
                ratio=ratio,dense_q=primary['dense','q_v'],complement_q=primary['complement','q_v'])


def tables(G,top,pos,draws=10000):
    assert G.shape==(32,12,2,8,8) and np.isfinite(G).all()
    assert sorted(top.tolist())==[0]*8+[20]*24
    np.testing.assert_allclose(G,G.swapaxes(-1,-2),atol=1.e-8,rtol=1.e-10)
    # Both coordinates of the observation use the same dense whitened metric.
    H=np.concatenate((G,G[:,:,:1]-G[:,:,1:]),axis=2)
    latent=metrics.project(H).cumsum(axis=1)
    rng=np.random.default_rng(20123002)
    flips=np.random.default_rng(20123003)
    rows,individual,tests=[],[],[]
    for depth in (0,20):
        ids=np.flatnonzero(top==depth)
        W=resample(pos[ids],rng,draws)
        signs=flips.choice([-1.,1.],(draws,len(ids)))
        for t in STEPS:
            R=latent[ids,t-1]
            avg=(W@R.reshape(len(ids),-1)).reshape(-1,3,3,3,3)
            key=dict(top_mm=depth,presses=t)
            for j,arm in enumerate(ARMS):
                z=metrics.signals(R[:,j])
                for k,idx in enumerate(ids):
                    individual.append(dict(**key,block=idx,center=pos[idx],space=arm,
                                           **{m:metrics.finite(v[k]) for m,v in z.items()}))
                v=z['interaction']
                # Use the same summation order for all signs and the observed vector.
                null=(signs*v).sum(1)
                tests.append(dict(**key,space=arm,mean=v.mean(),draws=draws,
                        p=(1+np.count_nonzero(null>=v.sum()))/(draws+1)))
            for h,name in enumerate(CORNERS):
                a=avg if h==0 else metrics.corner(avg,h-1)
                q={arm:metrics.signals(a[:,j]) for j,arm in enumerate(ARMS)}
                q['comparison']=metrics.compare(*(q[arm] for arm in ARMS))
                for arm,stats in q.items():
                    for m,x in stats.items():
                        # Only C minus V averaged across levels is the fixed
                        # mixed diagonal. Corner-specific slopes differ.
                        if h and m.endswith('diagonal'):
                            continue
                        rows.append(dict(**key,corner=name,space=arm,metric=m,n=len(ids),
                                         **metrics.interval(x)))
    return rows,individual,tests,decide(rows)
