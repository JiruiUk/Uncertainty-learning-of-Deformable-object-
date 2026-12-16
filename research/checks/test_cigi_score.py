"""Exercise primary estimands on synthetic rankings."""
import unittest
import numpy as np
from .. import cigi_score as s
from ..matched_feedback_score import individual_ap
from .. import cigi as ci


class Scores(unittest.TestCase):
    def test_contrasts(self):
        rng=np.random.default_rng(1379)
        n=96
        pos=rng.random(n)<.65
        mask=np.zeros((n,216),bool)
        mask[pos,:3]=True
        scores=np.zeros((n,216))
        scores[:,:3]=.8
        probs=rng.random((n,216)).round(1)
        obs=np.zeros_like(scores)
        data={}
        cuts={k:{str(b):dict(threshold=.5) for b in (6,12)} for k in ('random','target_ig')}
        for a in s.ARMS:
            data[a+'_actions']=np.stack([ci.ctrl(ci.SEED,i) for i in range(n)])
            data[a+'_forecast']=rng.random((n,12,3))
            data[a+'_choice']=np.zeros((n,12,4))
            for k in range(1,13):
                for field,v in [('prob',scores if a in ['S1A','S1B','S2A'] else probs),('mean',obs),('var',obs),
                                 ('bounds',np.broadcast_to(np.array([-1.,1.])[None,None,:,None],(n,2,2,216))),
                                 ('rankdraws',np.zeros((n,2,2048)))]:
                    data[f'{a}_{field}_{k}']=v
        res,v=s.analyze(obs,mask,np.arange(n),data,cuts,1.)
        self.assertFalse(res['success'])
        self.assertTrue(res['beats_random'])
        np.testing.assert_allclose(v['delta_G_12_ap'],1-individual_ap(mask[pos],probs[pos]))
        np.testing.assert_array_equal(v['delta_A_12_ap'],0)
        self.assertGreater(res['steps']['12']['contrasts']['delta_G']['ap']['ci95'][0],0)
