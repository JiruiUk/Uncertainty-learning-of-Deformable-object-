"""Per-object precision and rank comparisons."""
import numpy as np


def ap(truth, scores):
    """One AP per positive object, precision evaluated at the end of each tie."""
    order = np.argsort(-scores, axis=1)
    ranked = np.take_along_axis(scores, order, axis=1)
    y = np.take_along_axis(truth, order, axis=1)
    tp = y.cumsum(1)
    end = np.column_stack((ranked[:, 1:] != ranked[:, :-1], np.ones(len(y), bool)))
    prev = np.maximum.accumulate(tp * end, axis=1)
    gain = np.diff(prev, axis=1, prepend=0)
    return (gain * tp / np.arange(1, y.shape[1]+1)).sum(1) / y.sum(1)


def wins(pos, neg):
    return (pos[:, None] > neg) + .5 * (pos[:, None] == neg)
