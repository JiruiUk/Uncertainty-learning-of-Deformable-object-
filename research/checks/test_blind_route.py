"""Smoke tests using matched synthetic readings only. No new or historical test materials."""
import inspect
import unittest
import numpy as np
from types import SimpleNamespace
import torch
from .. import blind_contact as b
from .. import blind_route as route


class BlindPath(unittest.TestCase):
    def test_separation(self):
        self.assertEqual(list(inspect.signature(route.path_run).parameters),
                         ['engine','w','C','seed','observe','column','path'])
        def play(j,model,seq):
            if seq is None:
                seq=np.roll(b.DEEP[:12],j)
                if model=='O':
                    seq=seq.copy()
                    seq[-1]=b.DEEP[45]
            return dict(actions=seq,prob=np.zeros(216))
        out=route.paths(play,[42,10])
        self.assertEqual(len(out),20)
        np.testing.assert_array_equal(out['OOB_actions'],out['NOA_actions'][::-1])
        np.testing.assert_array_equal(out['OR_actions'],out['NR_actions'])

    def test_uses_only_previous(self):
        class Toy:
            used=torch.zeros((1,150),dtype=torch.bool)
            def select(self,policy):
                return int((~self.used).float().argmax())
        t=Toy()
        self.assertEqual(route.choose(t),3)
        self.assertFalse(t.used.any())
        t.used[0,3]=True
        self.assertEqual(route.choose(t),4)
        self.assertEqual(t.used.sum(),1)

if __name__=='__main__':
    unittest.main()
