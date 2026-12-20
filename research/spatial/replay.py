"""Offline posterior replay. Only the evaluator receives withheld labels."""
import json
import numpy as np
from scipy.linalg import block_diag
import torch

from . import background, bg_pair_free, bg_pair_smc, sampler, score
from .assets import DATA, SIZE, assets, config
from .response import Response


def replay(root, ids, device):
    model,prior,fit = assets()
    with np.load(DATA/"observations.npz",allow_pickle=False) as obs:
        y = obs["Z"]
        np.testing.assert_array_equal(obs["oid"],np.arange(288,416))
        if y.shape != (128,12,16) or not np.all(obs["actions"]==model.actions):
            raise ValueError("Invalid observation archive")
    units = np.random.default_rng(20122613).integers(216,size=416)
    H = model.H[model.actions].reshape(192,216)
    laws = {a:Response(H,fit,a,device) for a in score.ARMS}
    folder = root/"predictions"
    folder.mkdir(parents=True,exist_ok=False)
    files = {}
    for oid in ids:
        unit = int(units[oid])
        payload = dict(oid=oid,unit=unit)
        for a,law in laws.items():
            p = sampler.run(model,prior,config(),y[oid-288],20130000+100*oid,law,unit,device)
            score.check_posterior(p,unit)
            payload.update({a+"_"+k:v for k,v in p.items()})
        path = folder/f"{oid:04d}.npz"
        np.savez_compressed(path,**payload)
        files[path.name] = score.digest(path.read_bytes())
        print("Saved",path,flush=True)
    (root/"prediction_seal.json").write_text(json.dumps(dict(files=files),indent=2),encoding="utf8")
    if len(files) == 128:
        score.score(root,DATA)


def free(root, ids, device):
    m,prior,fit = assets()
    b,dep,s,z = background.design(SIZE,m)
    eps = background.noise(block_diag(*m.R[m.actions]),20122603,len(b))[:,:,:,0]
    obs = (z+eps).reshape(72,4,12,16)
    law = Response(m.H[m.actions].reshape(192,216),fit,"nonlinear",device)
    root.mkdir(parents=True,exist_ok=False)
    rows = []
    for i in ids:
        outputs = [bg_pair_smc.run(m,prior,config(),obs[i,j],20140000+100*(4*i+j),law,bg,device)
                   for j in range(4) for bg in (None,b[i])]
        data = {k:np.stack([r[k] for r in outputs]).reshape(2,2,2,*outputs[0][k].shape)
                for k in outputs[0]}
        path = root/f"{i:02d}.npz"
        np.savez_compressed(path,idx=i,**data)
        rows.append(bg_pair_free.metrics(data,s[dep[i]//10]))
        print("Saved",path,flush=True)
    if len(rows) == 72:
        score.write_csv(root/"free.csv",bg_pair_free.summarize(rows,dep))
