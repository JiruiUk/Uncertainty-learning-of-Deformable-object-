"""Offline, pair-preserving scores for the fixed-path H by covariance experiment.

All six cells and five paths share each bootstrap draw. The last two cells
are historical anchors. No model or simulation code runs here.
"""
import numpy as np
from .archive_ranking import ap


CELLS = ('OO', 'ON', 'NO', 'NN', 'OP', 'NP')
PATHS = ('R', 'OA', 'NA', 'OB', 'NB')
CELL_DIFF = ('NN-NP', 'NN-OP', 'NN-NO', 'NO-NP', 'ON-OO',
             'NN-ON', 'NO-OO', 'NP-OP', 'OO-OP')
PATH_DIFF = ('NA-NB', 'OA-OB', 'NA-R', 'OA-R', 'NA-OA', 'NB-R', 'OB-R')
INNER = np.zeros((6, 6, 6), bool)
INNER[1:-1, 1:-1, 1:-1] = True
INNER = INNER.ravel()
BINS = (0., .01, .025, .05, .1, .2, .4, .6, .8, 1.)
BUDGETS = (6, 12)
SEED = 13310111
NBOOT = 10000


def _weights(n):
    # Same original pair-order counts as matched_feedback_score.weights,
    # prepending the empirical (one copy of each pair) row.
    draws = np.random.default_rng(SEED).integers(n, size=(NBOOT, n))
    w = np.empty((NBOOT+1, n), float)
    w[0] = 1.
    for j, r in enumerate(draws, 1):
        w[j] = np.bincount(r, minlength=n)
    return w


def _reliability(rows, step, region, t, scores):
    """Pool object-voxel events, left-closed bins, including 1 in the last."""
    target = t.ravel()
    for c, cell in enumerate(CELLS):
        for j, path in enumerate(PATHS):
            s = scores[:, c, j].ravel()
            index = np.searchsorted(BINS[1:-1], s, side='right')
            def total(v=None):
                return np.bincount(index, weights=v, minlength=len(BINS)-1)
            summaries = zip(total(), total(target), total(s), total((s-target)**2))
            for k, (n, hard, pred, brier) in enumerate(summaries):
                rows.append(dict(step=step, region=region, cell=cell, path=path,
                                 lo=BINS[k], hi=BINS[k+1], count=int(n), hard=int(hard),
                                 p=float(pred/n) if n else None,
                                 observed=float(hard/n) if n else None,
                                 bias=float((pred-hard)/n) if n else None,
                                 brier=float(brier/n) if n else None))


def _endpoint(x, mask, pos, scores, t, arrays, cuts):
    idx = BUDGETS.index(t)
    mu = arrays['mean'][:, :, :, idx].astype(float)
    bounds = arrays['bounds'][:, :, :, idx]
    assert np.isfinite(mu).all() and np.isfinite(bounds).all()
    lo, hi = bounds[..., 0, :], bounds[..., 1, :]
    assert (lo <= hi).all()
    # Match cigi_score.describe's float32 test and equal average over chains.
    truth = x.astype(np.float32)[:, None, None, None, :]
    coverage = ((lo <= truth) & (truth <= hi)).mean((-1, -2))
    threshold = np.array([cuts['random' if p == 'R' else 'target_ig'][str(t)]['threshold']
                          for p in PATHS])[None, None, :, None]
    found = scores > threshold
    hit = found.any(-1)
    iou = np.zeros(coverage.shape)
    rmse = np.zeros_like(iou)
    m = mask[pos, None, None, :]
    iou[pos] = (found[pos] & m).sum(-1) / (found[pos] | m).sum(-1)
    err = mu[pos] - x[pos, None, None, :]
    rmse[pos] = np.sqrt(((err**2)*m).sum(-1)/m.sum(-1))
    return dict(coverage=coverage, fg_rmse=rmse, iou=iou,
                recall=hit & pos[:, None, None], fpr=hit & ~pos[:, None, None])


def _metrics(x, mask, arrays, cuts, t, rows):
    pos = mask.any(1)
    scores = arrays['prob'][:, :, :, t-1].astype(float)
    assert scores.min() >= 0. and scores.max() <= 1.
    r = {}
    for prefix, key, sel in [('', 'inner', INNER), ('outer_', 'outer', ~INNER)]:
        s, truth = scores[..., sel], mask[:, sel]
        _reliability(rows, t, key, truth, s)
        m = truth[:, None, None, :]
        r[prefix+'p'] = s.mean(-1)
        r[prefix+'bias'] = (s-m).mean(-1)
        r[prefix+'brier'] = ((s-m)**2).mean(-1)
        for name, labels in [('fg_p', m), ('bg_p', ~m)]:
            # For the final means, weight these values by the number of
            # corresponding voxels. Empty rows receive zero weight.
            r[prefix+name] = (s*labels).sum(-1)/np.maximum(labels.sum(-1), 1)
    r['all_brier'] = ((scores-mask[:, None, None, :])**2).mean(-1)
    r['null_p'] = scores.mean(-1) * (~pos)[:, None, None]
    r['null_brier'] = r['all_brier'] * (~pos)[:, None, None]
    r['ap'] = np.zeros_like(r['p'])
    for c in range(len(CELLS)):
        for j in range(len(PATHS)):
            r['ap'][pos, c, j] = ap(mask[pos], scores[pos, c, j])
    if t in BUDGETS:
        r.update(_endpoint(x, mask, pos, scores, t, arrays, cuts))
    return r


def _resample(w, metrics, group):
    """Shape [point and resamples, cell, path, metric]."""
    keys = list(metrics)
    raw = np.stack(list(metrics.values()), axis=-1)
    count = np.stack([group.get(k, group['all']) for k in keys], axis=-1).astype(float)
    den = w @ count.reshape(len(count)//2, 2, -1).sum(1)
    num = raw * count[:, None, None, :]
    num = w @ num.reshape(len(count)//2, 2, -1).sum(1)
    num = num.reshape(len(w), *raw.shape[1:])
    np.divide(num, den[:, None, None, :], out=num, where=den[:, None, None, :] > 0)
    if (den == 0).any():
        num.transpose(0, 3, 1, 2)[den == 0] = np.nan
    # Absolute bias belongs to the *mean* of the draw, never to one object.
    return keys+['abs_bias'], np.concatenate([num, np.abs(num[..., [keys.index('bias')]])], axis=-1)


def _intervals(values, keys, effects=False):
    """Summarize vectors on the final axis, with bootstrap draws on axis zero."""
    point = values[0]
    if np.isfinite(values).all():
        ci = np.percentile(values[1:], [2.5, 97.5], axis=0)
    else:
        # Small synthetic tests can have draws without any members of a stratum.
        flat = values[1:].reshape(len(values)-1, -1)
        ci = np.full((2, flat.shape[1]), np.nan)
        valid = np.isfinite(flat).any(0)
        ci[:, valid] = np.nanpercentile(flat[:, valid], [2.5, 97.5], axis=0)
        ci = ci.reshape(2, *point.shape)
    out = []
    for j, v in enumerate(point):
        row = {}
        for k, name in enumerate(keys):
            if not np.isfinite(v[k]):
                row[name] = None
            else:
                row[name] = dict(mean=float(v[k]), ci95=ci[:, j, k].tolist())
        if effects:
            value = row['abs_bias']
            row['gain'] = dict(mean=-value['mean'], ci95=[-a for a in value['ci95'][::-1]])
        out.append(row)
    return out


def _contrasts(v, names, differences):
    for key in differences:
        a, b = key.split('-')
        yield v[:, names.index(a)] - v[:, names.index(b)]


def _step(keys, boot):
    out = dict(paths={}, path_effects={})
    for j, path in enumerate(PATHS):
        v = boot[:, :, j]
        diffs = dict(zip(CELL_DIFF, _contrasts(v, CELLS, CELL_DIFF)))
        diffs['interaction'] = diffs['NN-NO'] - diffs['ON-OO']
        rows = _intervals(np.stack(list(diffs.values()), axis=1), keys, True)
        out['paths'][path] = dict(cells=dict(zip(CELLS, _intervals(v, keys))),
                                  effects=dict(zip(diffs, rows)))
    for c, cell in enumerate(CELLS):
        v = np.stack(list(_contrasts(boot[:, c], PATHS, PATH_DIFF)), axis=1)
        out['path_effects'][cell] = dict(zip(PATH_DIFF, _intervals(v, keys, True)))
    return out


def _decision(row):
    def lower(tag, metric):
        return row['effects'][tag][metric]['ci95'][0]
    relief = row['cells']['NP']['bias']['mean'] < 0 and lower('NN-NP', 'gain') > 0
    ap_noninferior = lower('NN-NP', 'ap') > -.01
    ap_advantage = lower('NN-OP', 'ap') > 0
    matched = lower('NN-NO', 'gain') > 0
    interaction = lower('interaction', 'gain') > 0
    return dict(relief=relief, ap_noninferior=ap_noninferior, ap_advantage=ap_advantage,
                success=relief and ap_noninferior and ap_advantage,
                matched=matched, interaction=interaction, specificity=matched and interaction)


def analyze(x, mask, arrays, cuts):
    """Score in original partner-pair order, with no access to model internals.

    The vector archive uses object, cell, path, step axes in that order.
    The final axis spans 1..12 for probability metrics and 6,12 for endpoints.
    Use positive for AP, IoU, recall, fg_rmse, and its complement for FPR and
    null metrics. Use center_fg or outer_fg counts (or their complements) to
    pool foreground/background probabilities. Inapplicable rows are zero.
    """
    n = len(x)
    assert n % 2 == 0 and x.shape == mask.shape == (n, 216) and mask.dtype == np.bool_
    assert np.isfinite(x).all()
    assert arrays['prob'].shape == (n, 6, 5, 12, 216)
    assert arrays['mean'].shape == (n, 6, 5, 2, 216)
    assert arrays['bounds'].shape == (n, 6, 5, 2, 2, 2, 216)
    pos = mask.any(1)
    assert pos.any() and (~pos).any()
    inside = mask[:, INNER].sum(1)
    outside = mask[:, ~INNER].sum(1)
    group = dict(all=np.ones(n), fg_p=inside, bg_p=64-inside,
                 outer_fg_p=outside, outer_bg_p=152-outside, ap=pos, fg_rmse=pos,
                 iou=pos, recall=pos, fpr=~pos, null_p=~pos, null_brier=~pos)
    truth = dict(n=n, npositive=int(pos.sum()), nnegative=int((~pos).sum()),
                 p=float(inside.mean()/64), outer_p=float(outside.mean()/152),
                 n_center_positive=int((inside > 0).sum()),
                 n_fully_internal=int((pos & (outside == 0)).sum()))
    vectors = dict(positive=pos, center_fg=inside, outer_fg=outside, cells=np.array(CELLS),
                   paths=np.array(PATHS), budgets=np.array(BUDGETS))
    result = dict(truth=truth, seed=SEED, draws=NBOOT, pairs=n//2, steps={})
    rows = []
    w = _weights(n//2)
    for t in range(1, 13):
        metrics = _metrics(x, mask, arrays, cuts, t, rows)
        for name, values in metrics.items():
            if name not in vectors:
                vectors[name] = np.empty((*values.shape, 12 if t == 1 else 2), dtype=values.dtype)
            slot = t-1 if vectors[name].shape[-1] == 12 else BUDGETS.index(t)
            vectors[name][..., slot] = values
        result['steps'][str(t)] = _step(*_resample(w, metrics, group))
    result['by_path'] = {p: _decision(row) for p, row in result['steps']['12']['paths'].items()}
    result['decision'] = result['by_path']['R']
    return result, vectors, rows
