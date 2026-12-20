"""Compute the two-factor secant geometry in matched sensor coordinates."""
import numpy as np

EFFECTS=np.array([[-.5,.5,-.5,.5],[-.5,-.5,.5,.5],[1.,-1.,-1.,1.]])


def project(G):
    """Return within 1, within 2, and symmetric cross-repeat derivative products."""
    if G.shape[-2:]!=(8,8) or not np.isfinite(G).all():
        raise ValueError('Expected a finite repeated 2 by 2 block')
    D=np.kron(np.eye(2),EFFECTS)
    H=D@G@D.T
    x=H[...,:3,3:]
    return np.stack([H[...,:3,:3],H[...,3:,3:],.5*(x+x.swapaxes(-2,-1))],axis=-3)


def corner(R,h):
    """Secants at one of four corners in canonical order."""
    if h not in range(4):
        raise ValueError('Unknown corner')
    D=np.eye(3)
    D[0,2]=(h//2)-.5
    D[1,2]=(h%2)-.5
    return D@R@D.T


def ratio(num,den):
    a,b=np.broadcast_arrays(np.asarray(num,dtype=float),np.asarray(den,dtype=float))
    return np.divide(a,b,out=np.full_like(a,np.nan),where=b>0)


def residual(a,b,c,beta):
    return a-2*beta*c+beta**2*b


def signals(R):
    """a,b,c are signal energies and inner product prior to any conditioning."""
    x,y,z=[R[...,j,:,:] for j in range(3)]
    a,b,c=z[...,0,0],z[...,1,1],z[...,0,1]
    val=(a>0)&(b>0)&(a*b>=c*c)
    raw=.5*(x+y)
    result={}
    for name,u in [('v',[1.,0.,0.]),('c',[0.,1.,0.]),('interaction',[0.,0.,1.]),
                   ('diagonal',[-1.,1.,0.])]:
        v=np.array(u)
        result[name]=v@z@v
        result['raw_'+name]=v@raw@v
        result['floor_'+name]=result['raw_'+name]-result[name]
    def valid(data):
        return np.where(val,data,np.nan)
    beta=ratio(c,b)
    cosine=valid(ratio(c,np.sqrt(np.where((a>0)&(b>0),a*b,np.nan))))
    # Invalid cross moments are not projected onto the PSD cone.
    valid_cos=np.where(np.abs(cosine)<=1.,cosine,np.nan)
    low=.5*(a+b-np.hypot(a-b,2*c))
    q=valid(a-c*beta)
    raw_b=ratio(raw[...,0,1],raw[...,1,1])
    hold=[]
    for learn,test in ((x,y),(y,x)):
        v=ratio(learn[...,0,1],learn[...,1,1])
        hold.append(residual(test[...,0,0],test[...,1,1],test[...,0,1],v))
    result.update(vc=c,cos=valid_cos,angle=np.rad2deg(np.arccos(valid_cos)),
        lambda_min=valid(low),beta=valid(beta),q_v=q,q_c=valid(b-ratio(c*c,a)),
        q_fraction=ratio(q,a),raw_beta=raw_b,raw_q=raw[...,0,0]-raw[...,0,1]*raw_b,
        raw_cos=ratio(raw[...,0,1],np.sqrt(np.where((raw[...,0,0]>0)&(raw[...,1,1]>0),
                        raw[...,0,0]*raw[...,1,1],np.nan))),
        holdout_raw=(hold[0]+hold[1])*.5)
    return result


def compare(full,small,other):
    """A separate nuisance minimum for each readout. Only fixed-beta energies add."""
    def fixed(s):
        return residual(s['v'],s['c'],s['vc'],full['beta'])
    p,q=fixed(small),fixed(other)
    np.testing.assert_allclose(p+q,full['q_v'],rtol=1e-8,atol=1e-6,equal_nan=True)
    return dict(ratio=ratio(small['q_v'],full['q_v']),
                q_lost=full['q_v']-small['q_v'],fixed16=p,fixed_out=q,
                fixed_fraction=ratio(p,full['q_v']),
                raw_ratio=ratio(small['raw_q'],full['raw_q']),
                holdout_ratio=ratio(small['holdout_raw'],full['holdout_raw']),
                contrast_ratio=ratio(small['q_c'],full['q_c']),
                weak_ratio=ratio(small['lambda_min'],full['lambda_min']),
                v_ratio=ratio(small['v'],full['v']),c_ratio=ratio(small['c'],full['c']),
                delta_cos=small['cos']-full['cos'],delta_angle=small['angle']-full['angle'])


def finite(x):
    return float(x) if np.isfinite(x) else None


def interval(x):
    x=np.asarray(x)
    keep=x[1:][np.isfinite(x[1:])]
    lo,hi=np.percentile(keep,[2.5,97.5]) if len(keep) else (None,None)
    return dict(mean=finite(x[0]),lo=lo,hi=hi,valid=len(keep),draws=len(x)-1)
