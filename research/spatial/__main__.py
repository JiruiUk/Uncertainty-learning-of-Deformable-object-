"""Refit the spatial response, check held-out diagnostics or run posterior inference."""
import argparse
import json
import os
from pathlib import Path

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
        os.environ[name] = "1"

import numpy as np

from .. import blind_contact as bc
from . import background, design, fit, forward, score
from .assets import DATA, assets


def verify():
    for name, digests in json.loads((DATA/"checksums.json").read_bytes()).items():
        if score.digest((DATA/name).read_bytes()) != digests["sha256"]:
            raise ValueError(f"Changed file {name}")
    m,prior,frozen = assets()
    x,mask,factors,_ = score.truth(DATA)
    generated = design.design(prior.precision,prior.jp)
    with np.load(DATA/"fields.npz",allow_pickle=False) as z:
        for k,v in generated.items():
            np.testing.assert_allclose(v,z[k],rtol=1e-6,atol=1e-6)
        s = z["s"][288:]
    params,cv = fit.refit(m,DATA)
    for k,v in params.items():
        np.testing.assert_allclose(v,frozen[k],atol=1e-8,rtol=1e-8)
    with np.load(DATA/"signals.npz",allow_pickle=False) as z:
        clean,y = (z[k][288:].reshape(128,192) for k in ("clean","Z"))
    idx = bc.indices(m.actions)
    C = bc.joint(m,m.K,.5)[np.ix_(idx,idx)]
    means = forward.forward(x,s,m,params)
    null = ~mask.any(1)
    for arm in fit.ARMS:
        np.testing.assert_array_equal(means[arm][null],means["H"][null])
        print(arm,"ridge",cv["arms"][arm]["selected"])
    values = {a:forward.errors(clean,y,means[a],C) for a in score.ARMS}
    archive = json.loads((DATA/"forward.json").read_bytes())
    for name,rows in zip(("summary","paired"),forward.tables(values,factors)):
        for field in ("mean","lo","hi"):
            np.testing.assert_allclose([r[field] for r in rows],[r[field] for r in archive[name]],
                                       atol=1e-8,rtol=1e-8)
        print("Verified",len(rows),name,"forward estimates and intervals")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group()
    group.add_argument("--object",type=int,help="Held-out ID 288 to 415")
    group.add_argument("--all-objects",action="store_true",help="Replay and score all 128 test objects")
    group.add_argument("--binary",action="store_true",help="Compute all binary background decisions on CPU")
    group.add_argument("--free",type=int,help="Shape-free background comparison for ID 0 to 71")
    group.add_argument("--all-free",action="store_true",help="Replay and score all 72 shape-free pairs")
    p.add_argument("--out",type=Path,help="New output directory")
    args=p.parse_args()
    if not __debug__:
        p.error("Keep assertions enabled for validation.")
    if args.object is not None and args.object not in range(288,416):
        p.error("Choose a held-out object from 288 to 415.")
    if args.free is not None and args.free not in range(72):
        p.error("Choose a background from 0 to 71.")
    if args.object is None and args.free is None and not (args.binary or args.all_objects or args.all_free):
        return verify()
    if args.out is None or args.out.exists():
        p.error("Use --out with a new directory.")
    if args.binary:
        print(background.analyze(args.out)["rows"])
        return
    from . import replay
    from ..smc import DEVICE
    replay.torch.set_num_threads(1)
    replay.torch.backends.cuda.matmul.allow_tf32=False
    if args.free is not None or args.all_free:
        replay.free(args.out,range(72) if args.all_free else [args.free],DEVICE)
    else:
        replay.replay(args.out,range(288,416) if args.all_objects else [args.object],DEVICE)


if __name__ == "__main__":
    main()
