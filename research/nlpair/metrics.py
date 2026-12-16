"""Diagnostics on deterministic condition means. No acquisition or model fitting."""
from functools import lru_cache
from itertools import combinations
import numpy as np
from scipy.linalg import cholesky, solve_triangular

LEVELS = (2,6,18)
DEPTHS = (0,10,20)
GEOM = ('unit_ratio','slope_ratio','pixel_unit_ratio','own_unit_ratio')


def pairs():
    out={}
    for k,h in enumerate(DEPTHS):
        j=1+5*k
        out.update({f'A{h}_x{r}':(j+m,0) for m,r in enumerate(LEVELS)})
        out[f'AB{h}']=(j+1,j+3)
        out[f'withB{h}']=(j+4,j+3)
    for k,l in combinations(range(3),2):
        for m,r in enumerate(LEVELS):
            out[f'Z{10*k}_{10*l}_x{r}']=(1+5*k+m,1+5*l+m)
    return out


@lru_cache(maxsize=1)
def draws():
    return np.random.default_rng(14410111).integers(24,size=(10000,24))


def summary(x,geo=False):
    x=np.asarray(x,dtype=float)
    assert x.shape==(24,) and np.isfinite(x).all()
    if geo:
        assert x.min()>1e-12
    y=np.log(x) if geo else x
    def back(a):
        return np.exp(a) if geo else np.asarray(a)
    return dict(mean=float(back(y.mean())),ci=back(np.percentile(y[draws()].mean(1),[2.5,97.5])).tolist(),
                median=float(np.median(x)),loo=back([(y.sum()-y.max())/23,(y.sum()-y.min())/23]).tolist(),
                geometric=bool(geo))


def norm(x):
    return float(np.linalg.norm(x))


def den(q):
    if q<=1.e-12:
        raise ValueError('Undefined diagnostic ratio')
    return q


def effects(coeff,own,gram,C,H,x):
    L=cholesky(C,lower=True)
    def whiten(a):
        return solve_triangular(L,(a-a[0]).T,lower=True).T
    y,z,q=map(whiten,(coeff,own,x@H.T))
    logs=np.log(LEVELS)
    rep=norm(y[16]-y[7])
    res={}
    I=np.eye(17)
    def pn(w):
        return np.sqrt(max(0.,float(w@gram@w)))
    for k,h in enumerate(DEPTHS):
        j=1+5*k
        low,mid,high,b,ab=y[j:j+5]
        a1,a2=low/logs[0],high/logs[2]
        s1,s2=(mid-low)/np.log(3),(high-mid)/np.log(3)
        err=ab-mid-b
        scale=den(np.hypot(norm(mid),norm(b)))
        comb=mid+b
        err0=z[j+4]-z[j+1]-z[j+3]
        w=I[j+4]-I[j+1]-I[j+3]
        out=dict(unit_ratio=norm(a2)/den(norm(a1)),
                 own_unit_ratio=norm(z[j+2])*logs[0]/den(norm(z[j])*logs[2]),
                 pixel_unit_ratio=pn(I[j+2])*logs[0]/den(pn(I[j])*logs[2]),
                 unit_cos=a2@a1/den(norm(a1)*norm(a2)),
                 unit_change=norm(a2-a1)/den(norm(a1)),
                 slope_first=norm(s1),slope_last=norm(s2),slope_ratio=norm(s2)/den(norm(s1)),
                 slope_cos=s1@s2/den(norm(s1)*norm(s2)),
                 curve_norm=norm(high-2*mid+low),
                 repeat_norm=rep,repeat_ratio=rep/scale,
                 interaction=norm(err)/scale,interaction_norm=norm(err),
                 over_repeat=(norm(err)-rep)/scale,
                 pixel_interaction=pn(w)/den(np.hypot(pn(I[j+1]),pn(I[j+3]))),
                 own_interaction=norm(err0)/den(np.hypot(norm(z[j+1]),norm(z[j+3]))),
                 interaction_projection=err@comb/den(comb@comb),
                 conditional_alpha=(ab-b)@mid/den(mid@mid),
                 conditional_change=err@mid/den(mid@mid),
                 conditional_h=(ab-b)@q[j+1]/den(q[j+1]@q[j+1]),
                 conditional_h_change=err@q[j+1]/den(q[j+1]@q[j+1]))
        for m,r in enumerate(LEVELS):
            d=y[j+m]
            pred=q[j+m]
            real=z[j+m]
            out.update({f'{key}{r}':v for key,v in dict(
                strength=norm(d),model=norm(pred),unit=norm(d)/logs[m],
                magnitude=norm(d)/den(norm(pred)),alpha=pred@d/den(pred@pred),
                cos=pred@d/den(norm(pred)*norm(d)),error=norm(d-pred),
                own_alpha=pred@real/den(pred@pred),camera_d=pn(I[j+m])).items()})
        assert np.isfinite(list(out.values())).all()
        res[str(h)]={key:float(v) for key,v in out.items()}
    return res
