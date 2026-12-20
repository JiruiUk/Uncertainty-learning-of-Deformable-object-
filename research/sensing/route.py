"""Control paths at fixed depth. No material or scoring inputs."""
import numpy as np
from .. import cigi as ci
from .. import cigi_route as cr


def common(z,static,arms):
    assert {k for k in z if k.endswith('_actions')}=={a+'_actions' for a in arms}
    for key in arms:
        p=z[key+'_actions']
        assert p.shape==(2,12) and np.issubdtype(p.dtype,np.integer)
        assert np.isin(p,ci.D).all() and all(len(set(x))==12 for x in p)
    choice=z['A_choice']
    assert choice.shape==(2,12,4) and np.isfinite(choice).all()
    np.testing.assert_array_equal(choice[:,:,0],z['A_actions'])
    np.testing.assert_array_equal(choice[:,:,1],z['A_actions'])
    np.testing.assert_array_equal(choice[:,:,2],choice[:,:,3])
    np.testing.assert_array_equal(z['S_actions'],np.tile(static,(2,1)))


def validate(z,ids,static,seed):
    common(z,static,'ABRS')
    np.testing.assert_array_equal(z['B_actions'],z['A_actions'][::-1])
    np.testing.assert_array_equal(z['R_actions'],np.stack([ci.ctrl(seed,i) for i in ids]))


def validate_dev(z,ids,ig,ap,seed):
    common(z,ig,'ASP')
    np.testing.assert_array_equal(z['P_actions'],np.tile(ap,(2,1)))


def play(planner,w,C,ids,column,observe,seed,static,ap=None):
    results={}
    def apply(arm,path=None):
        rows=[]
        for j,i in enumerate(ids):
            seq=None if path is None else np.asarray(path[j],int)
            rows.append(cr.infer(planner,w,C,seed+100000+20*int(i),
                                 lambda a:observe(j,a),column,'S0' if seq is None else None,seq))
        results.update({arm+'_'+key:np.stack([row[key] for row in rows]) for key in rows[0]})
    apply('A')
    if ap is None:
        apply('B',results['A_actions'][::-1])
        apply('R',[ci.ctrl(seed,i) for i in ids])
        apply('S',[static]*2)
        validate(results,ids,static,seed)
    else:
        apply('S',[static]*2)
        apply('P',[ap]*2)
        validate_dev(results,ids,static,ap,seed)
    return results
