"""Offline, explicitly invoked scoring for the fixed-depth ICML schedule study.

The caller verifies the sealed paths and supplies rows in partner-pair order.
Only save_rows writes files. No sensor, policy or posterior update runs here.
"""
import csv
from pathlib import Path

import numpy as np

from ..cigi import D
from ..cigi_score import BUDGETS, POS, describe
from ..matched_feedback_score import estimate, holm, weights


ARMS = ('A', 'B', 'R', 'S')
CONTRASTS = ('A_S', 'A_B', 'A_R', 'S_B', 'S_R', 'B_R')
PRIMARY = 'A_S'


def _validate_actions(data, n):
    paths = {arm: data[arm + '_actions'] for arm in ARMS}
    for arm, seq in paths.items():
        assert seq.shape == (n, 12) and np.issubdtype(seq.dtype, np.integer), arm
        assert np.isin(seq, D).all() and np.all(np.diff(np.sort(seq, axis=1), axis=1) > 0), arm
    np.testing.assert_array_equal(paths['B'], paths['A'][np.arange(n) ^ 1])
    assert (paths['S'] == paths['S'][:1]).all()
    return paths


def _auc_draws(scores, pos, W):
    """Tie-aware AUC in each pair resample, recomputing class sizes each time."""
    idx = np.argsort(scores)
    values = scores[idx]
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(values))]
    y = pos[idx]
    samples = []
    for first in range(0, len(W), 256):
        w = W[first:first + 256, idx // 2]
        # Aggregate counts at each score before comparing positives to negatives.
        p = np.add.reduceat(w*y, starts, axis=1)
        q = np.add.reduceat(w*~y, starts, axis=1)
        num = (p*(q.cumsum(1) - .5*q)).sum(1)
        denom = p.sum(1)*q.sum(1)
        assert (denom > 0).all()
        samples.append(num / denom)
    return np.concatenate(samples)


def _auc_result(point, draws):
    return dict(mean=float(point), ci95=np.percentile(draws, [2.5, 97.5]).tolist())


def _calibration(steps):
    cov, ps = {}, {}
    for t, row in steps.items():
        for arm, item in row['arms'].items():
            key = f'{arm}_{t}'
            cov[key] = item['coverage']['mean']
            if int(t) in BUDGETS:
                ps[key] = item['holm']
    assert len(cov) == 48 and len(ps) == 8
    bad = [k for k, v in cov.items() if not .85 <= v <= .95]
    rejected = [k for k, v in ps.items() if v < .05]
    return dict(coverage_min=min(cov.values()), coverage_max=max(cov.values()),
                holm_min=min(ps.values()), coverage_failures=bad,
                rank_rejections=rejected, calibration_pass=not bad and not rejected)


def analyze(x, mask, order, data, cuts, U0):
    """Return summary and vectors using the frozen partner-pair resampling stream.

    x, mask and all rows are already reordered by the supplied flattened pair IDs.
    AP and regional errors include every positive object. Brier averages over all
    216 voxels per object, including negative objects. The original random cutoff
    applies only to R. A, B and S inherit the same target-IG cutoff.
    """
    n = len(order)
    assert n % 2 == 0 and sorted(order) == list(range(n))
    assert x.shape == mask.shape == (n, 216) and mask.dtype == np.bool_
    assert np.isfinite(x).all() and np.isfinite(U0) and U0 > 0
    pos = mask.any(1)
    assert pos.any() and not pos.all() and not mask.all(1).any()
    paths = _validate_actions(data, n)
    all_objects = np.ones(n, bool)
    both = pos & pos[np.arange(n) ^ 1]
    W = weights(n // 2)
    # For small diagnostic cohorts a draw can lack one of the eligible strata.
    # Use the original draw IDs, dropping only undefined draws for that stratum.
    strata = dict(all=all_objects, positive=pos, negative=~pos, double_positive=both)
    valid = {}
    for name, selected in strata.items():
        counts = W @ selected.reshape(-1, 2).sum(1)
        valid[name] = counts > 0
    by_group = {name: W if keep.all() else W[keep] for name, keep in valid.items()}
    auc_valid = valid['positive'] & valid['negative']
    auc_W = W if auc_valid.all() else W[auc_valid]
    assert len(auc_W)

    def result(values, metric):
        assert np.isfinite(values).all(), metric
        if metric == 'ap_double_positive':
            group = 'double_positive'
        elif metric == 'fpr':
            group = 'negative'
        else:
            group = 'positive' if metric in POS else 'all'
        return estimate(values, strata[group], by_group[group])

    res = dict(positive=int(pos.sum()), negative=int((~pos).sum()), all=n,
               types=np.bincount(pos.reshape(-1, 2).sum(1), minlength=3).tolist(),
               double_positive_pairs=int(both.sum()//2), U0=float(U0), steps={},
               bootstrap_seed=13310111, bootstrap_draws=len(W),
               undefined_draws={**{k: int((~v).sum()) for k, v in valid.items()},
                                'auc': int((~auc_valid).sum())})
    vectors = dict(order=order, positive=pos, double_positive=both)
    vectors.update({a + '_actions': seq for a, seq in paths.items()})
    last = {a: np.full(n, 100.) for a in ARMS}
    holm_rows = []
    for step in range(1, 13):
        stats, vec, auc = {}, {}, {}
        for arm in ARMS:
            if step in BUDGETS:
                rank = data[f'{arm}_rankdraws_{step}']
                assert rank.shape == (n, 2, 2048) and np.isfinite(rank).all()
            p = data[f'{arm}_prob_{step}']
            assert p.shape == (n, 216)
            row, extra, aux = describe(x, mask, arm, step, data, cuts, U0)
            row['brier'] = np.square(p.astype(float) - mask).mean(1)
            row['remaining_pct'] = 100 * row['U'] / U0
            row['drop_pp'] = last[arm] - row['remaining_pct']
            extra['variance_drop_pp'] = float(row['drop_pp'].mean())
            last[arm] = row['remaining_pct']
            stats[arm] = {**extra, **{k: result(v, k) for k, v in row.items()}}
            vec[arm] = row
            vectors.update({f'{arm}_{step}_{k}': v for k, v in {**row, **aux}.items()})
            if step in BUDGETS:
                holm_rows.append(stats[arm])
                auc[arm] = _auc_draws(aux['maximum'], pos, auc_W)
                stats[arm]['auc_paired'] = _auc_result(extra['auc'], auc[arm])

        changes = {}
        for name in CONTRASTS:
            left, right = name.split('_')
            delta = {k: v.astype(float, copy=False) - vec[right][k]
                     for k, v in vec[left].items()}
            if name in ('A_B', 'A_S') and both.any():
                delta['ap_double_positive'] = delta['ap'][both[pos]]
            changes[name] = {k: result(v, k) for k, v in delta.items()}
            vectors.update({f'{name}_{step}_{k}': v for k, v in delta.items()})
            if step in BUDGETS:
                changes[name]['auc'] = _auc_result(stats[left]['auc']-stats[right]['auc'],
                                                   auc[left]-auc[right])
        np.testing.assert_allclose(vectors[f'A_S_{step}_ap'],
                                   vectors[f'A_B_{step}_ap']-vectors[f'S_B_{step}_ap'],
                                   atol=1e-12, rtol=0.)
        res['steps'][str(step)] = dict(arms=stats, contrasts=changes)

    assert len(holm_rows) == 8
    for row, adjusted in zip(holm_rows, holm([r['p'] for r in holm_rows])):
        row['holm'] = float(adjusted)
    res['calibration'] = _calibration(res['steps'])
    main = res['steps']['12']['contrasts']
    beats_static = main[PRIMARY]['ap']['ci95'][0] > 0
    beats_partner = main['A_B']['ap']['ci95'][0] > 0
    res.update(primary=dict(**main[PRIMARY]['ap'], passed=beats_static),
               success=beats_static, joint_success=beats_static and beats_partner,
               beats_static=beats_static, positive_gain=beats_partner,
               beats_random=main['A_R']['ap']['ci95'][0] > 0)
    return res, vectors


def save_rows(dest, res):
    """Exclusively create point estimates and paired 95% intervals in long tables."""
    for file, kind in [('trajectory.csv', 'arms'), ('comparisons.csv', 'contrasts')]:
        rows = []
        for step, block in res['steps'].items():
            for code, stats in block[kind].items():
                row = dict(step=int(step), code=code)
                for key, value in stats.items():
                    if isinstance(value, dict):
                        key = 'auc' if key == 'auc_paired' else key
                        row[key] = value['mean']
                        row[key + '_low'], row[key + '_high'] = value['ci95']
                    else:
                        row[key] = value
                rows.append(row)
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with (Path(dest) / file).open('x', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
