"""Generate the factorial combinations and paired square targets."""
from itertools import product
import numpy as np
from .fit import S


def factorial():
    grid = np.array(list(product(range(3), range(4), range(3), range(4))))
    test = grid.sum(1)%3==0
    return grid[~test],grid[test]


def design(precision, jp):
    tr,te = factorial()
    rng = np.random.default_rng(20122611)
    rows = np.concatenate([rng.permutation(np.repeat(tr,3,axis=0)),
                           rng.permutation(np.repeat(te,2,axis=0)),np.full((32,4),-1)])
    mix = rng.choice(3,416,p=jp)
    root = np.linalg.cholesky(np.linalg.inv(precision))
    b = (root[mix]@rng.standard_normal((416,216,1)))[:,:,0]
    s = np.zeros_like(b)
    u,v,w = np.indices((6,6,6)).reshape(3,-1)
    for n,(i,j,k,l) in enumerate(rows[:384]):
        a,c = divmod(j,2)
        mask = ((u-2-a)**2+(v-2-c)**2 <= i) & (w==5-k)
        assert mask.sum()==[1,5,9][i]
        s[n,mask] = np.log(2**(l+1))
    x = np.ascontiguousarray(b+s)
    assert np.unique(b,axis=0).shape==np.unique(x,axis=0).shape==(416,216)
    assert not set(map(tuple,rows[:288])).intersection(map(tuple,rows[288:384]))
    assert np.unique(s[:384],axis=0).shape==(144,216)
    unit = np.random.default_rng(20122613).integers(216,size=416)
    return dict(x=x, s=s, mix=mix, factors=rows, unit=unit, actions=np.tile(S,(416,1)))


def increments(depth):
    a = np.zeros((2, 6, 6, 6))
    layer = 5-depth//10
    a[0, 2:4, 2:4, layer] = np.log(16)
    a[1, 1:5, 1:5, layer] = np.log(2)
    return a.reshape(2, 216)
