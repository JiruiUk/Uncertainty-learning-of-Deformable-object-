"""Small, deterministic covariance tests. No simulator, evaluation records or labels."""
import numpy as np
from .. import blind_contact as bc
from ..hcov_fit import partition, estimate, checks


def test_groups():
    f=partition()
    assert np.array_equal(f,partition()) and len(f)==1976
    assert np.all(f[440::2]==f[441::2])
    for a,b in ((0,440),(440,1464),(1464,1976)):
        assert np.ptp(np.bincount(f[a:b]))<=2


def test_model():
    rng=np.random.default_rng(867)
    R=np.tile(np.eye(16)*.07,(150,1,1))
    align=rng.normal(size=(150,16,10))*.15
    extra=rng.normal(size=(150,16,8))*.02
    panels=[(bc.DEEP,align[bc.DEEP]@rng.normal(size=10)+rng.normal(size=(75,16))*.3) for _ in range(26)]
    C,meta,params=estimate(panels,align,extra,R)
    F,D,K=params['F'],params['D'],params['K']
    np.testing.assert_array_equal(F[:,:,10:],extra)
    idx=bc.indices([3,9])
    np.testing.assert_allclose(C[np.ix_(idx,idx)][:16,:16],D+R[3]+F[3]@F[3].T,atol=1e-10)
    np.testing.assert_allclose(C[np.ix_(idx,idx)][:16,16:],F[3]@F[9].T+.5*K[:16,48:64],atol=1e-10)
    assert 0<meta['D']<meta['total']
    Q=checks(C,panels[:2])
    assert Q['n']==2 and 0<=Q['hit']<=1 and Q['chi']>0


# Make the two original function tests discoverable by the standard library.
import unittest


class Calibration(unittest.TestCase):
    def test_group_partition(self):
        test_groups()

    def test_covariance_model(self):
        test_model()
