"""Check parameter files and reproduce headline paired confidence intervals."""

import hashlib
import json

import numpy as np

from .model import ROOT, WEIGHTS

RESULTS = ROOT / "results"


def verify_files():
    manifest = json.loads((WEIGHTS / "manifest.json").read_text(encoding="utf-8-sig"))
    for name, meta in manifest["files"].items():
        content = (WEIGHTS / name).read_bytes()
        if hashlib.sha256(content).hexdigest() != meta["sha256"]:
            raise ValueError(f"Parameter file failed SHA-256 validation: {name}")
    print(f"Verified {len(manifest['files'])} parameter and configuration files.")


def bootstrap(values, positive, draws):
    """Resample intact pairs. Excluded partners stay in the sampling frame."""
    v = np.zeros((len(positive), values.shape[1]))
    v[positive] = values
    num = v.reshape(-1, 2, values.shape[1]).sum(axis=1)
    den = positive.reshape(-1, 2).sum(axis=1)
    replicates = []
    for batch in np.array_split(draws, 50):
        replicates.append(num[batch].sum(1) / den[batch].sum(1)[:, None])
    return np.vstack([values.mean(0), *replicates])


def check(name, samples, reference):
    values = [samples[0], *np.percentile(samples[1:], (2.5, 97.5))]
    np.testing.assert_allclose(values, [reference["mean"], *reference["ci95"]],
                               rtol=0, atol=1e-10, err_msg=name)
    print(f"{name:28} {values[0]:+.4f} [{values[1]:+.4f}, {values[2]:+.4f}]")


def verify_scores():
    draws = np.random.default_rng(13310111).integers(384, size=(10000, 384))
    results = json.loads((RESULTS / "blind_test.json").read_text(encoding="utf-8"))
    ref = results["steps"]["12"]["contrasts"]
    with np.load(RESULTS / "paired_scores.npz", allow_pickle=False) as f:
        scores = np.column_stack([f[k + "_12_ap"] for k in
                                  ("OOA", "NOA", "NNA", "NNB", "NR", "OOB")])
        old, fixed, new, partner, random, old_partner = bootstrap(scores, f["positive"], draws).T
    check("Overall AP change", new - old, ref["delta_A"]["ap"])
    check("Inference only", fixed - old, ref["A_inference_old_paths"]["ap"])
    check("Replanning only", new - fixed, ref["A_path_new_inference"]["ap"])
    check("Own vs partner", new - partner, ref["G_new"]["ap"])
    check("Own vs random", new - random, ref["A_new_random"]["ap"])
    check("Change in feedback gain", (new - partner) - (old - old_partner), ref["delta_G"]["ap"])

    results = json.loads((RESULTS / "covariance_test.json").read_text(encoding="utf-8"))
    ref = results["steps"]["12"]["paths"]["R"]["effects"]["NN-NP"]
    with np.load(RESULTS / "covariance_random.npz", allow_pickle=False) as f:
        cols = [list(f["cells"]).index(c) for c in ("NN", "NP")]
        ap = bootstrap(f["ap"][:, cols], f["positive"], draws)
        bias = bootstrap(f["bias"][:, cols], np.ones(768, dtype=bool), draws)
    check("Covariance AP change", ap[:, 0] - ap[:, 1], ref["ap"])
    check("Absolute bias reduction", np.abs(bias[:, 1]) - np.abs(bias[:, 0]), ref["gain"])


if __name__ == "__main__":
    verify_files()
    verify_scores()
