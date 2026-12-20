"""Prospective 32-background factorial design. Each of four settings is repeated."""
import numpy as np
S=(135,47,22,10,117,16,89,111,59,137,28,81)
SEED=20123001
NUM=32

def validate(x,b,top,center,slots,actions,mix):
    assert x.shape==(NUM,8,216) and x.dtype==np.float64 and np.all(np.isfinite(x))
    assert b.shape==(NUM,216) and len(np.unique(b,axis=0))==NUM
    assert len(np.unique(x.reshape(-1,216),axis=0))==4*NUM
    np.testing.assert_array_equal(actions,S)
    np.testing.assert_array_equal(np.sort(slots,axis=1),np.tile(np.arange(8),(NUM,1)))
    for depth,count in [(0,2),(20,6)]:
        assert np.all(np.bincount(center[top==depth],minlength=4)==count)
    i,j,k=np.indices((6,6,6)).reshape(3,-1)
    for n in range(NUM):
        u,v=divmod(int(center[n]),2)
        levels=x[n,slots[n]]
        np.testing.assert_array_equal(levels[:4],levels[4:])
        for h,row in enumerate(levels[:4]):
            region=((i-2-u)**2+(j-2-v)**2<=1+h%2)&(k==5-top[n]//10)
            assert region.sum()==(5 if h%2==0 else 9)
            np.testing.assert_allclose(row,b[n]+np.log(2. if h<2 else 4.)*region,rtol=0,atol=1e-13)


def design(precision,jp):
    rng=np.random.default_rng(SEED)
    mix=rng.choice(3,NUM,p=jp)
    root=np.linalg.cholesky(np.linalg.inv(precision))
    b=(root[mix]@rng.standard_normal((NUM,216,1)))[...,0]
    center=np.tile(np.arange(4),8)
    top=np.repeat([0,20],[8,24])
    order=rng.permutation(NUM)
    center,top=center[order],top[order]
    slots=np.stack([rng.permutation(8) for _ in b])
    x=np.empty((NUM,8,216))
    for n in range(NUM):
        u,v=divmod(int(center[n]),2)
        for h in range(8):
            layer=np.zeros((6,6,6))
            layer[1+u:4+u,1+v:4+v,5-top[n]//10]=1.
            if h%2==0:
                for dx in (-1,1):
                    for dy in (-1,1):
                        layer[2+u+dx,2+v+dy,5-top[n]//10]=0.
            x[n,slots[n,h]]=b[n]+layer.ravel()*np.log(2 if h%4<2 else 4)
    z=dict(x=x,b=b,top=top,center=center,slots=slots,actions=np.array(S),mix=mix)
    validate(**z)
    return z
