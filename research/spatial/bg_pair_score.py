"""Score binary matched-background predictions at four fixed contact budgets.

Only the 72 smooth backgrounds are statistical units. Camera draws and repeat
simulations are integrated within backgrounds. Positive log odds favor A.
Use the package entry point to score a fresh replay.
"""
import csv
import hashlib
from itertools import product
import json
import os
from pathlib import Path

if __name__ == '__main__':
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[key] = '1'

import numpy as np


WORLDS = ('Newton', 'self')
LAWS = ('H', 'linear', 'nonlinear')
BACKGROUND = ('unknown', 'known', 'wrong')
DEPTH_INFO = ('hidden', 'given')
ARMS = tuple(product(WORLDS, LAWS, BACKGROUND, DEPTH_INFO))
DEPTH = (0, 10, 20)
STEPS = (1, 3, 6, 12)
SHAPE = (2, 3, 3, 2, 72, 2, 2, 256, 4)
METRICS = ('ba', 'recall_A', 'recall_B', 'brier', 'logloss', 'signed_logbf', 'agreement')
BOOT_SEED = 20122705
FLIP_SEED = 20122706
DRAWS = 10000
TABLES = ('summary.csv', 'paired.csv', 'reliability.csv', 'backgrounds.csv')


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        z, depth = archive['logodds'], archive['depth']
    if (z.shape != SHAPE or z.dtype.kind != 'f' or z.dtype.itemsize not in (4, 8)
            or not np.isfinite(z).all()):
        raise ValueError('Invalid log odds, expected complete finite float32/64 predictions')
    if (depth.shape != (72,) or depth.dtype.kind not in 'iuf'
            or any(np.count_nonzero(depth == d) != 24 for d in DEPTH)):
        raise ValueError('Expected 24 backgrounds at each of 0, 10, 20 mm')
    return z.reshape(len(ARMS), *SHAPE[4:]), depth.astype(int)


def expit(z):
    return np.exp(-np.logaddexp(0., -z))


def measure(z):
    """[background, A/B, repeat, camera, prefix] -> [background, prefix, metric]."""
    if z.ndim != 5 or z.shape[1:3] != (2, 2):
        raise ValueError('Expected two classes and two repeats')
    signed = z * np.array([1., -1.])[None, :, None, None, None]
    # A zero score is a fair independent tie break, also for repeat agreement.
    decisions = np.sign(signed)
    recall = .5 + .5 * decisions.mean(axis=(2, 3))
    # Pair equal draw indices. The two repeats have independent camera noise,
    # with the original repeat-specific draws reused across model comparisons.
    agree = .5 + .5 * (decisions[:, :, 0] * decisions[:, :, 1]).mean(axis=(1, 2))
    axes = (1, 2, 3)
    brier = np.square(expit(-signed)).mean(axis=axes)
    loss = np.logaddexp(0., -signed).mean(axis=axes)
    return np.stack((recall.mean(1), recall[:, 0], recall[:, 1], brier, loss,
                     signed.mean(axis=axes), agree), axis=-1)


def diagnostics(z):
    """Exact empirical AUC, plus reliability frequencies without inferential CIs.

    Input holds one stratum, one arm and one prefix. Compare every A readout
    to every B readout on log odds to avoid ties from probability saturation.
    """
    a, b = np.asarray(z, dtype=np.float64).swapaxes(0, 1).reshape(2, -1)
    ordered = np.sort(b)
    lo = np.searchsorted(ordered, a, side='left')
    hi = np.searchsorted(ordered, a, side='right')
    auc = (lo + hi).mean() / (2 * len(b))
    p = expit(np.concatenate([a, b]))
    bins = np.minimum((10 * p).astype(int), 9)
    n = np.bincount(bins, minlength=10)
    hits = np.bincount(bins[:len(a)], minlength=10)
    mass = np.bincount(bins, weights=p, minlength=10)
    reliability = [dict(bin=j, lower=j / 10, upper=(j + 1) / 10, n_draws=n[j],
                        mean_p_A=mass[j] / n[j] if n[j] else '',
                        fraction_A=hits[j] / n[j] if n[j] else '') for j in range(10)]
    return auc, reliability


def resampling(depth, draws):
    """Share the same draws across arms, contact budgets and paired effects."""
    rng = np.random.default_rng(BOOT_SEED)
    weight = np.zeros((draws, len(depth)))
    for d in DEPTH:
        ids = np.flatnonzero(depth == d)
        n = len(ids)
        weight[:, ids] = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    signs = np.random.default_rng(FLIP_SEED).choice([-1., 1.], size=weight.shape)
    return weight, signs


def intervals(values, weights):
    """For a complete arm or paired difference, return one row per prefix."""
    mean = values.mean(axis=0)
    boot = (weights @ values.reshape(len(values), -1)) / len(values)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0).reshape(2, *mean.shape)
    for j in range(len(mean)):
        row = {}
        for k, metric in enumerate(METRICS):
            row[metric] = mean[j, k]
            row[metric + '_lo'] = lo[j, k]
            row[metric + '_hi'] = hi[j, k]
        yield row


def flip_p(ba, signs):
    """One-sided sign flips of each background's accuracy minus chance."""
    x = ba - .5
    extreme = np.count_nonzero(signs @ x >= x.sum(axis=0), axis=0)
    return (1 + extreme) / (1 + len(signs))


def differences(scores):
    """Contrast names specify the subtraction order, keys give the first arm."""
    for arm, value in scores.items():
        world, law, bg, info = arm
        if bg == 'known':
            gain = value - scores[world, law, 'unknown', info]
            yield 'known-unknown', arm, gain
            yield 'known-wrong', arm, value - scores[world, law, 'wrong', info]
            if world == 'Newton':
                ref = scores['self', law, 'known', info] - scores['self', law, 'unknown', info]
                yield 'interaction', arm, gain - ref
        if info == 'given':
            yield 'given-hidden', arm, value - scores[world, law, bg, 'hidden']
        if world == 'self':
            yield 'self-Newton', arm, value - scores['Newton', law, bg, info]


def labels(arm):
    return dict(zip(('world', 'law', 'background', 'depth_info'), arm))


def tables(z, depth, draws):
    measures = {arm: measure(raw) for arm, raw in zip(ARMS, z)}
    paired_effects = list(differences(measures))
    weights, flips = resampling(depth, draws)
    summary, paired, reliability, backgrounds = [], [], [], []
    for arm, scores in measures.items():
        for i, d in enumerate(depth):
            for j, t in enumerate(STEPS):
                backgrounds.append(dict(**labels(arm), bg_id=i, depth_mm=d, presses=t,
                                        **dict(zip(METRICS, scores[i, j]))))
    for d in ('all', *DEPTH):
        mask = np.ones(len(depth), dtype=bool) if d == 'all' else depth == d
        n = int(mask.sum())
        W = np.ascontiguousarray(weights[:, mask])
        S = np.ascontiguousarray(flips[:, mask])
        base = dict(depth_mm=d, n_backgrounds=n)
        for arm, raw in zip(ARMS, z):
            values = measures[arm][mask]
            p = flip_p(values[:, :, 0], S)
            for j, row in enumerate(intervals(values, W)):
                key = dict(**labels(arm), **base, presses=STEPS[j])
                auc, bins = diagnostics(raw[mask, :, :, :, j])
                summary.append(dict(**key, **row, auc=auc, p_flip=p[j]))
                reliability.extend(dict(**key, **b) for b in bins)
        for name, arm, delta in paired_effects:
            for j, row in enumerate(intervals(delta[mask], W)):
                paired.append(dict(contrast=name, **labels(arm), **base, presses=STEPS[j], **row))
    return summary, paired, reliability, backgrounds


def score(root: Path):
    out = root / 'score_seal.json'
    if any((root / name).exists() for name in (*TABLES, out.name)):
        raise FileExistsError('Existing score products')
    path = root / 'odds.npz'
    before = sha256(path)
    z, depth = load(path)
    results = tables(z, depth, DRAWS)
    if before != sha256(path):
        raise ValueError('Predictions changed while scoring')
    for name, rows in zip(TABLES, results):
        with (root / name).open('x', newline='', encoding='utf8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    manifest = dict(
        odds_sha256=before, score_sha256=sha256(Path(__file__)), numpy=np.__version__,
        files={name: sha256(root / name) for name in TABLES},
        rows={name: len(rows) for name, rows in zip(TABLES, results)},
        draws=DRAWS, bootstrap_seed=BOOT_SEED, flip_seed=FLIP_SEED,
        convention=[
            'A has positive log odds. Accuracy and repeat agreement assign half to ties.',
            'Agreement pairs equal indices, independent camera noise across repeats and shared draws across arms.',
            'Signed log BF and log loss use nats.',
            'Brier is the squared error in P(A). Reliability bins are left-closed, including 1 in the last bin.',
            'AUC pools all A versus B readouts including tied scores at half weight. No AUC or bin inference.',
            '95% percentile intervals resample backgrounds stratified by top clearance, paired across all rows.',
            'One-sided add-one sign flips use background balanced accuracy minus 0.5, ties included.',
            'interaction = (known - unknown) on Newton minus (known - unknown) on self.'
        ])
    with out.open('x', encoding='utf8') as f:
        json.dump(manifest, f, allow_nan=False, indent=2)
    return manifest
