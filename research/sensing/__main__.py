"""Verify the fixed schedule, forecast and exact finite controls on CPU."""
from csv import DictReader
from pathlib import Path

import numpy as np

from . import exact, forecast, schedule

DATA = Path(__file__).resolve().parents[2] / "results" / "sensing"


def verify_exact():
    with (DATA / "exact.csv").open(encoding="utf8", newline="") as f:
        rows = list(DictReader(f))
    assert len(rows) == len(list(exact.grid())) == 21
    for cell, ref in zip(exact.grid(), rows):
        result = exact.evaluate(*cell)
        assert result.keys() == ref.keys()
        for key, value in result.items():
            if isinstance(value, str):
                assert value == ref[key]
            else:
                np.testing.assert_allclose(value, float(ref[key]), rtol=0, atol=1e-10,
                                           err_msg=f"{cell} {key}")
    print("Reproduced all 21 exact localization settings.")


def verify_vectors():
    panel = schedule.rows("PAIRS")
    with np.load(DATA / "vectors.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["positive"], [int(r["positive"]) for r in panel])
        for arm in "ASBR":
            seq = [[int(a) for a in r[arm+"_path"].split()] for r in panel]
            np.testing.assert_array_equal(seq, z[arm+"_actions"])
            for t in (6, 12):
                key = f"{arm}_AP{t}"
                values = [float(r[key]) for r in panel if r[key]]
                np.testing.assert_allclose(values, z[f"{arm}_{t}_ap"], rtol=0, atol=1e-12)
        checked = 0
        for table in ("TRAJECTORY", "COMPARISONS"):
            for row in schedule.rows(table):
                prefix = f"{row['code']}_{row['step']}_"
                for key, value in row.items():
                    if value and prefix + key in z:
                        np.testing.assert_allclose(z[prefix + key].mean(),
                                                   float(value), rtol=0, atol=1e-10,
                                                   err_msg=prefix + key)
                        checked += 1
    print(f"Verified all four paths and {checked} archived means.")


def main():
    if not __debug__:
        raise RuntimeError("Keep Python assertions enabled to run the checks.")
    schedule.verify()
    verify_vectors()
    forecast.verify()
    verify_exact()


if __name__ == "__main__":
    main()
