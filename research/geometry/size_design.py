"""Generate both sizes and their mean in log modulus for 72 backgrounds."""
import numpy as np
S = [135,47,22,10,117,16,89,111,59,137,28,81]

def increments(depth):
    a = np.zeros((2, 6, 6, 6))
    layer = 5-depth//10
    a[0, 2:4, 2:4, layer] = np.log(16)
    a[1, 1:5, 1:5, layer] = np.log(2)
    return a.reshape(2, 216)


def generate(precision, jp):
    rng = np.random.default_rng(20122601)
    n = 72
    j = rng.choice(3, n, p=jp)
    L = np.linalg.cholesky(np.linalg.inv(precision))
    b = (L[j] @ rng.normal(size=(n,216,1)))[:,:,0]
    g = rng.permutation(n)
    depth, fold = (g//4%3)*10, g//12
    slot = np.stack([rng.permutation(6) for _ in g])
    ends = b[:,None,:] + np.stack([increments(k) for k in depth])
    mid = ends.mean(axis=1, keepdims=True)
    fields = np.concatenate([ends, mid]*2, axis=1)
    x = np.empty_like(fields)
    x[np.arange(n)[:,None], slot] = fields
    np.testing.assert_allclose(x.mean(axis=-1), np.tile(b.mean(1)[:,None]+4*np.log(16)/216, (1,6)), atol=1e-14)
    assert np.unique(x.reshape(-1,216), axis=0).shape == (216,216)
    return dict(x=x, actions=np.tile(S,(n,1)), depth=depth, fold=fold, slot_order=slot, bg=b, mix=j)
