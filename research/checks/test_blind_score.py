"""Check the paired scoring pipeline without any observed outcomes."""
import unittest
import numpy as np
from .. import blind_score as s
from .. import blind_contact as b
from .. import matched_feedback_score as ms


class Scores(unittest.TestCase):
    def test_blind(self):
        rng=np.random.default_rng(821)
        x=rng.normal(size=(b.N,216))
        pos=rng.random(b.N)<.63
        mask=np.zeros_like(x,dtype=bool)
        mask[pos,0:3]=True
        values={}
        rank=rng.standard_normal((b.N,2,b.SMC)).astype(np.float32)
        cuts={q:{str(k):dict(threshold=.6) for k in (6,12)} for q in ['random','target_ig']}
        for a in s.ARMS:
            values[a+'_forecast']=rng.random((b.N,12,3))
            values[a+'_actions']=np.stack([b.random_path(i) for i in range(b.N)])
            for k in (6,12):
                p=rng.random((b.N,216)).round(1)*.7
                if a=='NNA':
                    p[mask]=1
                data=dict(prob=p,mean=x,var=np.ones_like(x),
                          bounds=np.broadcast_to(np.array([-1.,1.]).reshape(1,1,2,1),(b.N,2,2,216)),
                          rankdraws=rank)
                values.update({a+'_'+key+'_'+str(k):val for key,val in data.items()})
        res,v=s.analyze(x,mask,np.arange(b.N),values,cuts,1.)
        self.assertTrue(res['success'] and res['beats_random'])
        self.assertEqual(res['steps']['12']['arms']['NNA']['ap']['mean'],1.)
        self.assertEqual(res['steps']['12']['arms']['NNA']['contrast_mae']['mean'],0.)
        np.testing.assert_allclose(v['OOA_12_ap'],ms.individual_ap(mask[pos],values['OOA_prob_12'][pos]))
        np.testing.assert_allclose(v['delta_12_ap'],1-v['NNB_12_ap']-v['OOA_12_ap']+v['OOB_12_ap'])
        ids=np.random.default_rng(13310111).integers(256,size=(10000,256))
        diffs=np.zeros(b.N)
        diffs[pos]=v['delta_12_ap']
        ci=np.percentile(diffs.reshape(-1,2)[ids].sum((1,2))/pos.reshape(-1,2)[ids].sum((1,2)),[2.5,97.5])
        np.testing.assert_allclose(ci,res['steps']['12']['contrasts']['delta']['ap']['ci95'])


if __name__=='__main__':
    unittest.main()
