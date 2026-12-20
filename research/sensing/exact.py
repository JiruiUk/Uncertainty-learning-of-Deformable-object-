"""Opt-in exact finite study. No import of Newton, physics or deployed IG code."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
from typing import NamedTuple

import numpy as np

PLAN = Path(__file__).resolve().parents[2] / "results" / "sensing" / "exact-design.md"
SEAL = "454d3fe0703acbe1dc7f5bce2173e220f42f63624b9fcb6d3c6c156322ef4f66"
D, K = (0.0, 0.5, 1.0, 1.5, 2.0), (0.5, 1.0, 1.5, 2.0)
ACTIONS = tuple(range(8))
TRIPLES = tuple(combinations(ACTIONS, 3))
BITS = tuple(product((0, 1), repeat=3))
TOL, TIES = 1e-10, 1e-12
RING = np.array([(-2, -2), (0, -2), (2, -2), (2, 0),
                 (2, 2), (0, 2), (-2, 2), (-2, 0)], dtype=float)
ARMS = ("A", "B", "I", "J", "S", "R", "T", "F")
COMPARISONS = ("AS", "AB", "AR", "AF", "TF", "IS", "IJ", "IR", "IF", "TA", "SB")


def sensor(d=0, k=1, null=False):
    x = np.zeros_like(RING) if null else RING + [d, 0.]
    grid = np.array(list(product(range(-2, 3), repeat=2)))
    dist = np.linalg.norm(grid[None] - x[:, None], axis=2)
    return 1 / (1 + np.exp(2.5 * k * (dist - 1.65)))


def best(values):
    values = np.asarray(values)
    return int(np.flatnonzero(values <= np.min(values) + TIES)[0])


def posterior(p, actions, bits):
    """Return marginal probability and posterior under an exogenous schedule."""
    probs = p[list(actions)]
    likelihood = np.where(np.asarray(bits)[:, None], probs, 1 - probs).prod(0)
    return likelihood.mean(), likelihood / likelihood.sum()


def tree(p, criterion="brier"):
    """Map each three-bit outcome to a schedule using causal branch policies."""
    if criterion not in ("brier", "ig"):
        raise ValueError(criterion)

    def recurse(belief, remaining, prefix):
        if len(prefix) == 3:
            return 1.0 - belief @ belief, {(): prefix}
        if criterion == "ig":
            def entropy(x):
                return -x * np.log(x) - (1 - x) * np.log1p(-x)
            rows = p[list(remaining)]
            ig = entropy(rows @ belief) - entropy(rows) @ belief
            options = [remaining[best(-ig)]]
        else:
            options = remaining

        values, branches = [], []
        for a in options:
            rest = tuple(i for i in remaining if i != a)
            scores, subtrees = [], {}
            for bit in (0, 1):
                joint = belief * (p[a] if bit else 1 - p[a])
                mass = joint.sum()
                score, children = recurse(joint / mass, rest, prefix + (a,))
                scores.append(mass * score)
                subtrees.update({(bit,) + b: j for b, j in children.items()})
            values.append(sum(scores))
            branches.append(subtrees)
        i = best(values)
        return values[i], branches[i]

    return recurse(np.full(p.shape[1], 1 / p.shape[1]), ACTIONS, ())[1]


def static(p):
    scores = []
    for actions in TRIPLES:
        outcomes = [posterior(p, actions, bits) for bits in BITS]
        scores.append(sum(mass * (1 - q @ q) for mass, q in outcomes))
    return TRIPLES[best(scores)]


def leaves(p, policy):
    """The probability of an adaptive leaf equals its outcome likelihood."""
    return [(policy[y], y, posterior(p, policy[y], y)[0]) for y in BITS]


def fixed(p, mixture):
    return [(a, y, w * posterior(p, a, y)[0]) for a, w in mixture.items() for y in BITS]


def partner(p, donor):
    weights = {}
    for a, _, mass in donor:
        weights[a] = weights.get(a, 0.0) + mass
    return fixed(p, weights)


class Risk(NamedTuple):
    m: float
    q: float
    excess: float


def risk(p, model, paths):
    """Expected one-hot Brier scores and mean decoder distance on the same paths."""
    m_risk = q_risk = excess = 0.
    eye = np.eye(p.shape[1])
    for a, y, w in paths:
        _, m = posterior(p, a, y)
        _, q = posterior(model, a, y)
        m_risk += w * (m @ np.sum((eye - m)**2, axis=1))
        q_risk += w * (m @ np.sum((eye - q)**2, axis=1))
        excess += w * np.sum((m - q)**2)
    return Risk(m_risk, q_risk, excess)


def sign(x):
    return 0 if abs(x) <= TOL else 1 if x > 0 else -1


def grid():
    for shift, scale in product(D, K):
        yield ("ring", shift, scale)
    yield ("null", 0.0, 1.0)


def exhaustive(p):
    """Independent check of the exact oracle over all 508,032 deterministic trees.

    For each first-bit outcome, form 7 x 6 x 6 complete subtrees. The two
    outcomes can have different second and third queries. Materialize all
    pairs of these subtrees. No dynamic programming is used in this check.
    """
    n = p.shape[1]
    answers = np.stack([1 - p, p])
    scores = []
    for first in ACTIONS:
        branches = []
        for y in (0, 1):
            subtrees = []
            for second in ACTIONS:
                if second == first:
                    continue
                third = [j for j in ACTIONS if j not in (first, second)]
                choices = []
                for b in (0, 1):
                    joint = (answers[y, first] * answers[b, second] *
                             answers[:, third, :]) / n
                    mass = joint.sum(2)
                    # For each of six final detectors, integrate both last bits.
                    choices.append((mass - (joint**2).sum(2) / mass).sum(0))
                subtrees.extend(np.add.outer(*choices).ravel())
            branches.append(subtrees)
        losses = np.add.outer(*branches)
        if losses.size != 63504:
            raise ArithmeticError("Incomplete tree enumeration")
        scores.append(np.min(losses))
    return min(scores)


def direct(p, model, policy):
    """Forward multiplication of all outcome likelihoods, in state-first order."""
    bits = np.asarray(BITS)
    schedules = np.stack([policy[b] for b in BITS])
    joint = np.ones((len(BITS), p.shape[1])) / p.shape[1]
    assumed = joint.copy()
    for t in range(3):
        for table, law in ((joint, p), (assumed, model)):
            idx = schedules[:, t]
            table *= np.stack((1 - law, law))[bits[:, t], idx]
    m = joint / joint.sum(1, keepdims=True)
    q = assumed / assumed.sum(1, keepdims=True)
    scores = []
    for posterior_vector in (m, q):
        scores.append((joint * (1 + (posterior_vector**2).sum(1, keepdims=True)
                                - 2 * posterior_vector)).sum())
    return joint.sum(1), np.asarray(scores)


def partner_check(p, model, policy, paths):
    """Integrate donor history and recipient score independently, before pooling."""
    donor_prob, _ = direct(p, model, policy)
    expected = np.zeros(2)
    for prob, bits in zip(donor_prob, BITS):
        schedule = policy[bits]
        _, scores = direct(p, model, dict.fromkeys(BITS, schedule))
        expected += prob * scores
    return float(np.max(np.abs(expected - risk(p, model, paths)[:2])))


def evaluate(geometry, shift, scale):
    """Score one cell and verify exact controls without tuning on outputs."""
    p = sensor(null=geometry == "null")
    model = sensor(shift, scale, geometry == "null")
    pol = {"A": tree(model), "I": tree(model, "ig"), "T": tree(p)}
    paths = {name: leaves(p, policy) for name, policy in pol.items()}
    paths.update(B=partner(p, paths["A"]), J=partner(p, paths["I"]))
    assumed_static, oracle_static = static(model), static(p)
    paths.update(S=fixed(p, {assumed_static: 1.}), F=fixed(p, {oracle_static: 1.}),
                 R=fixed(p, dict.fromkeys(TRIPLES, 1 / len(TRIPLES))))
    scores = {name: risk(p, model, paths[name]) for name in ARMS}
    checks = {
        "normalization": max(abs(sum(row[2] for row in paths[name]) - 1) for name in ARMS),
        "projection_identity": max(abs(s.q - s.m - s.excess) for s in scores.values()),
        "adaptive_bound": max(scores["T"].m - s.m for s in scores.values()),
        "static_bound": max(scores["F"].m - scores[j].m for j in "BJRSF"),
        "tree_enumeration": abs(exhaustive(p) - scores["T"].m),
        "partner_mixture": max(partner_check(p, model, pol[a], paths[b]) for a, b in ("AB", "IJ")),
    }
    independent = {j: direct(p, model, pol[j])[1] for j in pol}
    static_scores = {a: direct(p, model, dict.fromkeys(BITS, a))[1] for a in TRIPLES}
    independent.update(S=static_scores[assumed_static], F=static_scores[oracle_static],
                       R=np.mean(list(static_scores.values()), axis=0))
    checks["direct_sums"] = max(np.abs(sc - scores[arm][:2]).max()
                                for arm, sc in independent.items())
    checks["static_enumeration"] = abs(scores["F"].m - min(v[0] for v in static_scores.values()))
    checks["matched_excess"] = max(s.excess for s in scores.values()) if shift == 0 and scale == 1 else 0.
    checks["null_gap"] = (max(abs(s.m - scores["T"].m) for s in scores.values())
                          if geometry == "null" else 0.)
    result = dict(geometry=geometry, shift=shift, scale=scale,
                  S_path="-".join(map(str, assumed_static)), F_path="-".join(map(str, oracle_static)))
    for arm, vals in scores.items():
        result.update({f"{arm}_{key}": v for key, v in vals._asdict().items()})
    for focal, ref in COMPARISONS:
        pair = focal + ref
        gm, gq, ge = np.subtract(scores[ref], scores[focal])
        result.update({f"{pair}_oracle_gain": gm, f"{pair}_deployed_gain": gq,
                       f"{pair}_decoder_component": ge,
                       f"{pair}_sign_reversal": int(sign(gm) * sign(gq) == -1)})
        checks["gain_identity"] = max(checks.get("gain_identity", 0.), abs(gq - gm - ge))
    # A change of decoder (q to m) always has nonnegative gain on a fixed path.
    result.update(TA_total=scores["A"].q - scores["T"].m,
                  TA_decode_first=scores["A"].excess, TA_decode_last=scores["T"].excess)
    for decoder, path in (("TA_decode_first", "TA_oracle_gain"),
                          ("TA_decode_last", "TA_deployed_gain")):
        checks["crossed_identity"] = max(checks.get("crossed_identity", 0.),
                                         abs(result["TA_total"] - result[decoder] - result[path]))
    result.update({"audit_" + k: v for k, v in checks.items()})
    if not all(np.isfinite(x) and abs(x) < TOL for x in checks.values()):
        raise ArithmeticError(f"Audit failure in {(geometry, shift, scale)} with {checks}")
    return result


def run(out):
    if sha256(PLAN.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != SEAL:
        raise ValueError("Registration changed")
    rows = [evaluate(*cell) for cell in grid()]
    if len(rows) != 21 or len(TRIPLES) != 56:
        raise ArithmeticError("Incomplete benchmark")
    if rows[1]["TF_oracle_gain"] <= TOL:
        print("Positive control failed. Retaining every cell for disclosure.")
    with out.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("Cells", len(rows))
    print("Highest numerical residual",
          max(v for r in rows for k, v in r.items() if k.startswith("audit_")))
    print("CSV SHA-256", sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enabled", action="store_true", required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
