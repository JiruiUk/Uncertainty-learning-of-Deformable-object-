"""Fixed-path crossed covariance evaluation with explicit readouts."""
import numpy as np

from . import hloop_route as hr
from . import cigi_route as cr

CELLS=('OO','ON','NO','NN')
PATHS=('R','OA','NA','OB','NB')


def run(planners,models,matrices,cell,i,column,obs,path):
    m,c=cell
    seed=hr.SEED+100000+20*int(i)
    row=cr.infer(planners[m],models[m],matrices[c],seed,lambda a:obs[int(a)],column,path=path)
    np.testing.assert_array_equal(row['actions'],path)
    return {key:np.stack([row[f'{key}_{k}'] for k in (range(1,13) if key=='prob' else (6,12))])
            for key in ('prob','mean','bounds')}
