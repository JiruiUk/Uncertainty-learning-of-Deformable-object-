"""Opt-in paired H study. Pure scoring after acquisition, with no model or file writes."""
import numpy as np
from .cigi_score import BUDGETS, POS, describe
from .cigi import D
from .matched_feedback_score import estimate, holm, weights


# Letters specify inference, path generator, then own (A) or partner (B) path.
# OR and NR use identical random paths with different inference.
ARMS = ('OOA', 'OOB', 'NNA', 'NNB', 'NOA', 'NOB', 'ONA', 'ONB', 'OR', 'NR')
PRIMARY = ('delta_G', 'delta_A', 'G_new', 'A_new_random')


def _effect(metric, cell):
    if metric == 'G':
        return {cell + 'A': 1, cell + 'B': -1}
    return {cell + metric: 1}


def _difference(metric, left, right):
    a = _effect(metric, left)
    b = _effect(metric, right)
    return {**a, **{k: -w for k, w in b.items()}}


CONTRASTS = dict(
    G_old=_effect('G', 'OO'), G_new=_effect('G', 'NN'),
    G_NO=_effect('G', 'NO'), G_ON=_effect('G', 'ON'),
    A_old_random=dict(OOA=1, OR=-1), A_new_random=dict(NNA=1, NR=-1),
    B_old_random=dict(OOB=1, OR=-1), B_new_random=dict(NNB=1, NR=-1),
    R_change=dict(NR=1, OR=-1),
    delta_random=dict(NNA=1, NR=-1, OOA=-1, OR=1),
)
for metric in ('A', 'B', 'G'):
    CONTRASTS['delta_' + metric] = _difference(metric, 'NN', 'OO')
    for label, left, right in (
        ('inference_old_paths', 'NO', 'OO'),
        ('path_new_inference', 'NN', 'NO'),
        ('path_old_inference', 'ON', 'OO'),
        ('inference_new_paths', 'NN', 'ON'),
    ):
        CONTRASTS[metric + '_' + label] = _difference(metric, left, right)


def _validate_actions(data, n):
    actions = {a: data[a + '_actions'] for a in ARMS}
    for arm, seq in actions.items():
        assert seq.shape == (n, 12) and np.issubdtype(seq.dtype, np.integer)
        assert np.isin(seq, D).all() and (np.diff(np.sort(seq, axis=1), axis=1) > 0).all(), arm
    np.testing.assert_array_equal(actions['OR'], actions['NR'])
    for generator in ('O', 'N'):
        own = actions[generator * 2 + 'A']
        partner = own.reshape(n // 2, 2, 12)[:, ::-1].reshape(n, 12)
        for inference in ('O', 'N'):
            np.testing.assert_array_equal(actions[inference + generator + 'A'], own)
            np.testing.assert_array_equal(actions[inference + generator + 'B'], partner)
    return actions


def _path_stats(actions, step):
    """Empirical choice frequencies across objects. Index 0..149 denotes the action ID."""
    freq = {}
    for arm, seq in actions.items():
        ids = seq[:, step-1]
        freq[arm] = (np.bincount(ids, minlength=150) / len(ids)).tolist()
    paths = {}
    for a, b in (('OOA', 'NNA'), ('OOB', 'NNB'), ('OOA', 'OOB'), ('NNA', 'NNB'),
                 ('OOA', 'OR'), ('NNA', 'NR'), ('OOB', 'OR'), ('NNB', 'NR')):
        u, v = actions[a][:, :step], actions[b][:, :step]
        # Actions are unique per row, so this counts the prefix set intersection.
        common = int(np.sum(u[:, :, None] == v[:, None, :]))
        equal = u == v
        paths[a + '_' + b] = dict(
            same_step=float(equal[:, -1].mean()), same_prefix_fraction=float(equal.mean()),
            identical=int(equal.all(1).sum()), common=common / len(u),
            overlap=common / u.size, identical_fraction=float(equal.all(1).mean()))
    return paths, freq


def _check_decomposition(v):
    def check(a, b):
        np.testing.assert_allclose(a, b, rtol=0., atol=1e-12)
    check(v['delta_G'], v['delta_A'] - v['delta_B'])
    check(v['delta_G'], v['G_new'] - v['G_old'])
    check(v['delta_random'], v['A_new_random'] - v['A_old_random'])
    check(v['delta_random'], v['delta_A'] - v['R_change'])
    for m in ('A', 'B', 'G'):
        check(v['delta_' + m], v[m + '_inference_old_paths'] + v[m + '_path_new_inference'])
        check(v['delta_' + m], v[m + '_path_old_inference'] + v[m + '_inference_new_paths'])


def analyze(x, mask, order, data, cuts, U0):
    """Evaluate all arms in paired order, using the archived 10,000 paired draws.

    The caller passes material and truth masks already indexed by order.
    The same pair weights apply across all steps, arms and differences.
    """
    n = len(order)
    assert n % 2 == 0 and sorted(order) == list(range(n))
    assert x.shape == mask.shape == (n, 216) and mask.dtype == np.bool_
    assert np.isfinite(x).all() and np.isfinite(U0) and U0 > 0
    pos = mask.any(1)
    assert pos.any() and not pos.all() and not mask.all(1).any()
    actions = _validate_actions(data, n)
    W = weights(n // 2)
    all_objects = np.ones(n, bool)

    def result(v, key):
        keep = ~pos if key == 'fpr' else pos if key in POS else all_objects
        assert np.isfinite(v).all(), key
        return estimate(v, keep, W)

    res = dict(positive=int(pos.sum()), negative=int((~pos).sum()), all=n,
               types=np.bincount(pos.reshape(-1, 2).sum(1), minlength=3).tolist(),
               U0=float(U0), steps={})
    vectors = dict(order=order, positive=pos)
    vectors.update({a + '_actions': q for a, q in actions.items()})
    holm_rows = []
    # cigi_score.describe originally recognizes just the bare name R as random.
    random_cuts = {**cuts, 'target_ig': cuts['random']}
    last_pct = {arm: 100. for arm in ARMS}
    for step in range(1, 13):
        stats, vec = {}, {}
        for arm in ARMS:
            if step in BUDGETS:
                assert data[f'{arm}_rankdraws_{step}'].shape == (n, 2, 2048)
            thresholds = random_cuts if arm.endswith('R') else cuts
            row, extra, aux = describe(x, mask, arm, step, data, thresholds, U0)
            extra['variance_drop_pp'] = last_pct[arm] - extra['variance_pct']
            last_pct[arm] = extra['variance_pct']
            stats[arm] = {**extra, **{k: result(v, k) for k, v in row.items()}}
            vec[arm] = row
            if step in BUDGETS:
                holm_rows.append(stats[arm])
            vectors.update({f'{arm}_{step}_{k}': q for k, q in {**row, **aux}.items()})
        changes = {}
        for name, terms in CONTRASTS.items():
            changes[name] = {}
            for key in (vec['OR'].keys() if step in BUDGETS else ('ap',)):
                v = sum(w * vec[a][key].astype(float, copy=False) for a, w in terms.items())
                changes[name][key] = result(v, key)
                vectors[f'{name}_{step}_{key}'] = v
        _check_decomposition({k: vectors[f'{k}_{step}_ap'] for k in CONTRASTS})
        paths, freq = _path_stats(actions, step)
        res['steps'][str(step)] = dict(arms=stats, contrasts=changes, paths=paths,
                                       action_probabilities=freq)
    assert len(holm_rows) == 20
    for r, q in zip(holm_rows, holm([r['p'] for r in holm_rows])):
        r['holm'] = float(q)
    main = res['steps']['12']['contrasts']

    def positive(name):
        return bool(main[name]['ap']['ci95'][0] > 0)

    res.update(success=all(positive(k) for k in PRIMARY),
               positive_gain=positive('G_new'), beats_random=positive('A_new_random'),
               better_paths=positive('A_path_new_inference'))
    return res, vectors
