"""Verify the matched experiment on CPU. No simulation, inference or tuning."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky, solve_triangular

from deformation.model import WEIGHTS, load_model
from research.blind_contact import indices
from . import audit, design, metrics, pixels, repeat, score

DATA = Path(__file__).resolve().parents[2] / 'results' / 'nlpair'


def read(name):
    return json.loads((DATA / name).read_text(encoding='utf8'))


def model():
    # load_model returns the deep submatrix in increasing action-ID order.
    active = load_model('delta_h')
    with np.load(WEIGHTS / 'gravity.npz', allow_pickle=False) as f:
        B = np.linalg.inv(f['precision'])
        np.testing.assert_allclose(np.linalg.slogdet(B)[1], f['logdet'], atol=1e-6)
        H = np.zeros_like(f['H'])
        H[active.actions] = active.H
        return f['mu'], {'N': H}, active.covariance, (B+B.transpose(0,2,1))/2, f['jp']


def require_equal(actual, expected, key):
    if actual != expected:
        raise ValueError(f'Archive mismatch in {key}')


def compare(actual, expected, key):
    if isinstance(expected, dict):
        require_equal(set(actual), set(expected), key)
        for name, value in expected.items():
            compare(actual[name], value, f'{key}.{name}')
    elif isinstance(expected, (str, bool)):
        require_equal(actual, expected, key)
    else:
        np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=1e-8, err_msg=key)


def repeat_row(group, x, actions, arrays, m):
    idx = indices(actions)
    L = cholesky(m[2][np.ix_(idx, idx)], lower=True)

    def white(a):
        return solve_triangular(L, (a-a[0]).T, lower=True).T

    y = white(arrays['coeff'][group].transpose(1,0,2).reshape(17,-1))
    q = white(x @ m[1]['N'][actions].reshape(-1,216).T)
    row = repeat.check(y, q, arrays['gram'][group].sum(0))
    with np.load(DATA / 'raw' / f'group_{group:02d}.npz', allow_pickle=False) as z:
        raw = {k: z[k] for k in ('contact_point_m','probe_m','settle_last')}
    dt = abs(raw['settle_last'][7,:,0]-raw['settle_last'][16,:,0])
    cp, probe = raw['contact_point_m'], raw['probe_m']
    traj = [1000*np.sqrt(np.square(a-b).sum(-1).mean()) for a,b in zip(probe[7],probe[16])]
    row.update(delta_s=dt.mean(), different_settle=(dt>1e-8).mean(),
               contact_mm=1000*np.linalg.norm(cp[7]-cp[16], axis=1).mean(),
               probe_mm=np.mean(traj, dtype=np.float64))
    return row


def rebuild(arrays):
    from newton_lab.camera import Readout
    readout = Readout()
    counts = {}
    for i, acts in enumerate(arrays['actions']):
        with np.load(DATA / 'raw' / f'group_{i:02d}.npz', allow_pickle=False) as z:
            raw = {k: z[k] for k in z.files}
        np.testing.assert_array_equal(raw['action_id'], np.tile(acts,(17,1)))
        np.testing.assert_array_equal(raw['object_id'], np.repeat(17*i+np.arange(17),12).reshape(17,12))
        for j, x in enumerate(arrays['x'][i]):
            sig = hashlib.sha256(x.astype('<f8').tobytes()).hexdigest()
            if not (raw['material_sha'][j] == sig).all():
                raise ValueError('Material checksum mismatch')
        for k, v in raw.items():
            counts[k] = counts.get(k,0) + sum(np.array_equal(a,b) for a,b in zip(v[7],v[16]))
        for t,a in enumerate(acts):
            op = readout.rows[a]
            obs = pixels.measure(raw['displacement'][:,t], raw['visible'][:,t],
                                 op['basis'], readout.points, op['index'])
            for k,v in obs.items():
                compare(v, arrays[k][i,t], f'group {i}, contact {t+1}, {k}')
        print(f'Rebuilt background {i+1}/24', flush=True)
    require_equal(dict(total=288, equal=counts), read('identical_fields.json'), 'replicate counts')


def run(check_pixels=False):
    if not __debug__:
        raise RuntimeError('Run without -O so the original numerical checks remain enabled.')
    for name, value in read('provenance.json')['published_sha256'].items():
        require_equal(hashlib.sha256((DATA/name).read_bytes()).hexdigest(), value, name)
    with np.load(DATA/'signals.npz', allow_pickle=False) as z:
        data = {k:z[k] for k in z.files}
    x, seq = data['x'],data['actions']
    require_equal(design.validate(x,seq), read('design.json')['groups'], 'panel')
    signatures = [hashlib.sha256(v.astype('<f8').tobytes()).hexdigest()
                  for v in x[:,:16].reshape(-1,216)]
    require_equal(signatures, read('design.json')['signatures'], 'material fingerprints')
    if check_pixels:
        rebuild(data)
    m = model()
    target = read('result.json')
    with np.load(DATA/'vectors.npz', allow_pickle=False) as vectors:
        seen = set()
        for n in (6,12):
            items = [score.panel(i,n,x[i],seq[i],{k:v[i] for k,v in data.items()},m)
                     for i in range(24)]
            groups, vec, _ = score.aggregate(items,n)
            compare(groups, target['steps'][str(n)], f'{n} presses')
            for k,v in vec.items():
                compare(v,vectors[k],k)
            seen.update(vec)
            print(f'{n} presses: {len(vec)} effects with paired intervals verified.', flush=True)
        require_equal(seen,set(vectors.files),'per-background statistics')
        require_equal(score.verdict(groups),target['decision'],'primary decisions')
        independent = audit.run(DATA,m)
        for k,code in [('attenuation','contrast_10_unit_ratio'), ('depth','depth_10-0_alpha6'),
                       ('interaction','contrast_10_interaction'), ('loss','spatial_AB10_loss_total')]:
            raw = vectors['12_'+code]
            item = metrics.summary(raw,k=='attenuation')
            compare(independent[k],dict(mean=item['mean'],ci=item['ci'],values=raw),k)
    rows = [repeat_row(i,x[i],seq[i],data,m) for i in range(24)]
    stats = read('repeat_check.json')
    require_equal(len(rows), len(stats['per_background']), 'repeat count')
    for i,row in enumerate(rows):
        compare(row,stats['per_background'][i],f'repeat {i}')
    compare({k:metrics.summary([q[k] for q in rows]) for k in rows[0]},stats['summary'],'repeat')
    print('All four primary contrasts and the exploratory repeat analysis verified.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pixels',action='store_true',help='Also rebuild the readouts from all 4,896 holds.')
    run(parser.parse_args().pixels)
