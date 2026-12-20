"""Compare paired AP forecasts and measured gains across three decision times."""
import csv
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

DATA = Path(__file__).resolve().parents[2] / "results" / "sensing"
TIMES = (1, 6, 12)
PANEL = ('Newton', 'Matched')
LABELS = ('below -0.02', '[-0.02,0)', 'exact zero', '(0,0.02]', 'above 0.02')


def ap(prob, mask):
    """Precision at each true voxel's threshold, counting all tied voxels."""
    out = np.full(len(prob), np.nan)
    for i, (p, m) in enumerate(zip(prob, mask)):
        if m.any():
            hit = p[None, :] >= p[m, None]
            out[i] = ((hit & m).sum(1)/hit.sum(1)).mean()
    return out


def bins(x):
    return np.select([x < -.02, x < 0, x == 0, x <= .02], [0, 1, 2, 3], default=4)


def samples():
    rng = np.random.default_rng(13310111)
    return np.stack([np.bincount(z, minlength=384) for z in rng.integers(384, size=(10000,384))]).astype(float)


def interval(s):
    s = np.asarray(s)
    valid = s[1:][np.isfinite(s[1:])]
    lower, upper = np.percentile(valid, [2.5, 97.5]) if len(valid) else (None, None)
    return dict(estimate=float(s[0]) if np.isfinite(s[0]) else None, lower=lower, upper=upper, defined=len(valid))


def moments(z, groups, w):
    sums = np.stack([np.bincount(groups, weights=v, minlength=w.shape[1]) for v in z], axis=1)
    values = np.vstack([sums.sum(0), w @ sums])
    n = values[:, :1]
    return np.divide(values, n, out=np.full_like(values, np.nan), where=n > 0).T


def summarize(x, y, pairs, w):
    """Point estimates and cluster percentiles. A row is one decision."""
    assert np.isfinite(x).all() and np.isfinite(y).all()
    cols = [np.ones(len(x)), x, y, x*x, y*y, x*y, np.sign(x)*y,
            .5 + .5*np.sign(x)*np.sign(y), (x-y)**2/4]
    _, xm, ym, xx, yy, xy, ordering, agree, hs = moments(cols, pairs, w)
    vx, vy, cov = xx - xm*xm, yy - ym*ym, xy - xm*ym
    slope = np.divide(cov, vx, out=np.full_like(vx, np.nan), where=vx > 1e-16)
    sd = np.sqrt(np.maximum(vx, 0)*np.maximum(vy, 0))
    corr = np.divide(cov, sd, out=np.full_like(sd, np.nan), where=(vx > 1e-16) & (vy > 1e-16))
    return {k: interval(v) for k, v in dict(x=xm, y=ym, bias=ym-xm, slope=slope,
                                          intercept=ym-slope*xm, corr=corr, ordering=ordering,
                                          agreement=agree, halfdiff_rms=np.sqrt(hs)).items()}


def analyse(d, scores, prior, brier, w):
    mask = d['positive']
    allowed = np.repeat(mask[:,None], 3, axis=1)
    pairs = np.broadcast_to((np.arange(len(mask))//2)[:,None], allowed.shape)
    steps = np.broadcast_to(TIMES, allowed.shape)
    matched = d['actions'][...,0] == d['actions'][...,1]
    u = d['panels']
    x = u[...,1,:] - u[...,0,:]
    y = scores[...,1]-scores[...,0]
    ig = d['ig'][...,1]-d['ig'][...,0]
    diff = x.mean(-1)
    rows = []

    def emit(case, subset, name, pick, v):
        rows.append(dict(case=case, subset=subset, metric=name, histories=int(pick.sum()),
                         objects=int(pick.any(1).sum()), pairs=len(np.unique(pairs[pick])),
                         same=int(matched[pick].sum()), **v))

    def use(case, subset, pick, a, b, metrics):
        stats = summarize(a[pick], b[pick], pairs[pick], w)
        for key in metrics:
            emit(case, subset, key, pick, stats[key])

    main = ['x','y','bias','slope','intercept','corr','ordering','agreement']
    for r, case in enumerate(PANEL):
        for group, take in [('pool',np.ones_like(allowed)),
                            *[(str(t),steps==t) for t in TIMES]]:
            pick = take & allowed
            use(case,group,pick,diff,y[:,:,r],main)
            gain = brier[:,:,r,0]-brier[:,:,r,1]
            emit(case, group, 'brier_drop', take,
                 interval(moments([np.ones(take.sum()), gain[take]], pairs[take], w)[1]))
        use(case,'distinct',allowed & ~matched,diff,y[:,:,r],main)
        for i, label in enumerate(LABELS):
            use(case,label,allowed & (bins(diff)==i),diff,y[:,:,r],main[:3])
        for i, label in enumerate(('O', 'N')):
            use(case,label,allowed,u[...,i,:].mean(-1),scores[:,:,r,i]-prior,main[:6])
        rho = summarize(rankdata(ig[allowed]), rankdata(y[:,:,r][allowed]), pairs[allowed], w)
        emit(case,'pool','ig_midranks',allowed,rho['corr'])
    use('Forecast panels','pool',allowed,x[...,0],x[...,1],['corr','halfdiff_rms','agreement'])
    return rows

def from_csv():
    """Rebuild the original per-decision arrays from the portable decision ledger."""
    with (DATA / "decisions.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 2304:
        raise ValueError("Expected three decisions for each of 768 objects.")

    def col(key, dtype=float):
        return np.array([r[key] or "nan" for r in rows], dtype=dtype).reshape(768, 3)

    def arms(pattern):
        return np.stack([col(pattern.format(a)) for a in "ON"], axis=-1)

    np.testing.assert_array_equal(col("pair", int), np.arange(2304).reshape(768, 3) // 6)
    np.testing.assert_array_equal(col("contact", int), np.tile(TIMES, (768, 1)))
    ids = col("object", int)
    assert np.all(ids == ids[:, :1]) and np.array_equal(np.sort(ids[:, 0]), np.arange(768))
    status = col("positive", int)
    assert np.all(status == status[:, :1]) and status.sum() == 1590
    d = dict(positive=status[:, 0].astype(bool), actions=arms("{}_action"),
             ig=arms("{}_score_N"), panels=np.stack(
                 [arms("{}_forecast_" + str(j)) for j in (1, 2)], axis=-1))
    scores, brier = [np.stack([arms(case + "_{}_" + metric) for case in PANEL], axis=2)
                     for metric in ("post_ap", "brier")]
    return d, scores, col("pre_ap"), brier


def verify():
    rows = analyse(*from_csv(), samples())
    with (DATA / "forecast_results.csv").open(encoding="utf8", newline="") as f:
        expected = list(csv.DictReader(f))
    assert len(rows) == len(expected)
    for row, ref in zip(rows, expected):
        for key, value in row.items():
            if value is None:
                assert not ref[key]
            elif isinstance(value, str):
                assert value == ref[key]
            else:
                np.testing.assert_allclose(value, float(ref[key]), rtol=0, atol=1e-10,
                                           err_msg=f"{row['case']} {row['subset']} {row['metric']} {key}")
    print(f"Reproduced all {len(rows)} forecast rows from 2,304 decisions.")
