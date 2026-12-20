"""Regression checks for the factorial and background studies."""
import csv
import json
import unittest

import numpy as np
import torch

from research.spatial import background, bg_pair_score, fit, score
from research.spatial.assets import DATA, SIZE, assets
from research.spatial.bg_pair_law import Law
from research.spatial.response import Response


class SpatialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.prior, cls.params = assets()

    def test_grouping_and_heldout(self):
        x,mask,f,_ = score.truth(DATA)
        self.assertEqual(x.shape,(128,216))
        self.assertEqual(int(mask.any(1).sum()),96)
        with np.load(DATA/"train_fields.npz",allow_pickle=False) as z:
            centers,group,fold = fit.partition(z["s"],z["factors"])
            np.testing.assert_array_equal(centers,self.params["centers"])
            self.assertFalse(set(map(tuple,z["factors"])).intersection(map(tuple,f)))
            for i in range(96):
                self.assertEqual(len(set(fold[group==i])),1)

    def test_equivalent_tensor_response_and_zero(self):
        H = self.model.H[self.model.actions].reshape(192,216)
        s = np.vstack((self.params["centers"][:3],np.zeros(216)))
        for arm in score.ARMS:
            fn = Response(H,self.params,arm,"cpu")
            expected = s @ H.T
            if arm != "H":
                block = fit.kernel(s,self.params["centers"],self.params["G"],arm)
                expected += block @ self.params[arm+"_coef"]
            for prefix in (1,6,12):
                pred = fn(torch.as_tensor(s),prefix).numpy()
                np.testing.assert_allclose(pred,expected[:,:prefix*16],atol=1e-10)
                np.testing.assert_array_equal(pred[-1],0.)

    def test_legacy_hidden_log_odds(self):
        m = self.model
        b,dep,s,z = background.design(SIZE,m)
        H,C,R,g = background.predictors(m,s,self.params)
        law = Law(C,H,self.prior.precision,self.prior.jp)
        cam = background.noise(R,20122603,1)
        obs = z[:1,:,:,None,:] - m.mu[m.actions].ravel() + cam
        odds,_ = law.evaluate(obs.reshape(-1,192),g["H"],np.repeat(dep[0]//10,1024),False)
        with np.load(SIZE/"diagnostic.npz",allow_pickle=False) as d:
            ref = d["forward_log_odds"][0,0,:,:,-1,:].ravel()
        np.testing.assert_allclose(odds[:,0],ref,rtol=0,atol=1e-6)

    def test_background_contrast(self):
        path = DATA/"background"
        with (path/"backgrounds.csv").open(encoding="utf8") as file:
            rows = [r for r in csv.DictReader(file) if r["world"]=="Newton" and
                    r["law"]=="nonlinear" and r["depth_info"]=="hidden" and r["presses"]=="12"]
        def measure(arm):
            q = sorted((r for r in rows if r["background"]==arm),key=lambda r:int(r["bg_id"]))
            return np.array([int(r["depth_mm"]) for r in q]), np.array([float(r["ba"]) for r in q])
        depth, a = measure("known")
        ref, b = measure("unknown")
        np.testing.assert_array_equal(depth,ref)
        W,_ = bg_pair_score.resampling(depth,10000)
        deep = depth==20
        diff = (a-b)[deep]
        result = np.r_[diff.mean(),np.percentile(W[:,deep]@diff/len(diff),[2.5,97.5])]
        check = json.loads((path/"verification.json").read_bytes())
        np.testing.assert_allclose(result,check["deep_known_minus_unknown"],atol=1e-12)
