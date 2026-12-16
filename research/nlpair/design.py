"""Matched gravity controls. All coordinates are material voxels."""
from itertools import product
import numpy as np

SEED = 14410101
LABELS = ['zero'] + [tag+str(10*k) for k in range(3) for tag in ('A2z','A6z','A18z','B6z','AB6z')] + ['repeatA6z10']


def paths():
    rng = np.random.default_rng([SEED, 2])
    t = np.arange(288).reshape(24, 12)
    f, p = t % 5, (3*(t % 5) + t//5) % 5
    a = 30*rng.permutation(5)[f] + 6*rng.permutation(5)[p] + 3 + rng.permutation(3)[t % 3]
    return rng.permuted(rng.permutation(a), axis=1)


def masks(n, direction, depth):
    a = np.zeros((6,6,6),bool)
    axis, side = divmod(direction,2)
    site = [slice(2,4),slice(2,4),slice(6-depth-n,6-depth)]
    site[axis] = 2+side
    a[tuple(site)] = True
    b = np.roll(a, 2*(1-2*side), axis=axis)
    return a.ravel(),b.ravel()


def make(bg):
    x = np.broadcast_to(bg[:,None],(24,17,216)).copy()
    rng = np.random.default_rng([SEED,1])
    for i,(n,dr,_) in enumerate(rng.permutation(list(product((1,2), range(4),range(3))))):
        for k in range(3):
            a,b=masks(n,dr,k)
            j=1+5*k
            x[i,j:j+5] += np.stack([a,a,a,b,a|b])*np.log([2,6,18,6,6])[:,None]
        x[i,-1]=x[i,7]
    act=paths()
    return x,act,validate(x,act)


def validate(x,act):
    assert x.shape==(24,17,216) and np.isfinite(x).all()
    assert act.shape==(24,12) and np.array_equal(act,paths())
    u,c=np.unique(act,return_counts=True)
    assert np.array_equal(u,np.flatnonzero(np.arange(150)%6>=3)) and set(c)=={3,4}
    out=[]
    for i,row in enumerate(x):
        assert np.array_equal(row[-1],row[7])
        a=act[i]
        assert len(set(a//6))==12 and np.all(np.bincount(a%3)==4)
        assert all(set(np.bincount(z))=={2,3} for z in (a//30,a//6%5))
        diff=row-row[0]
        n=int((diff[1]>0).sum()//2)
        dr=[j for j in range(4) if np.array_equal(masks(n,j,0)[0],diff[1]>0)]
        assert n in (1,2) and len(dr)==1
        for k in range(3):
            j=1+5*k
            A,B=masks(n,dr[0],k)
            assert not (A&B).any()
            for v,m in [(A,k),(B,min(k,1))]:
                pt=np.argwhere(v.reshape((6,)*3))
                assert min(pt.min(),5-pt.max())==m and pt[:,2].max()==5-k
                assert pt[:,2].min()==6-k-n
            for d,y in enumerate([A,A,A,B,A|B]):
                np.testing.assert_allclose(diff[j+d],y*np.log([2,6,18,6,6][d]),atol=1e-13,rtol=1e-13)
        out.append(dict(group=i,direction=dr[0],width_z=n,volume_voxels=2*n))
    assert all(sum((r['width_z'],r['direction'])==(n,j) for r in out)==3
               for n,j in product((1,2),range(4)))
    return out
