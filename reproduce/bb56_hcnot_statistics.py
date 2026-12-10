"""Recompute the eight-state BB56 hCNOT benchmark from 12 receiver cohorts."""
import json
import numpy as np
from scipy.stats import t

from curve_data import ROOT

DATA = ROOT / "data/bb56_hcnot"
MODEL = ROOT / "circuits/bb56_hcnot"
CHECKS = json.loads((ROOT / "data/bb/checkpoints.json").read_text())
P25, P32 = [(CHECKS[k] / CHECKS["shots"]) ** 8 for k in ("prefix7", "prefix8")]


def estimate(rows, herald, live, touch):
    common = np.mean(herald)
    data = np.mean(rows * herald[:, None, None], axis=0)
    noisy, clean = data
    # First coupling is simultaneous with the final source read (tick 39).
    # Receiver source wires on that tick are already charged among the 120 source wires.
    attempt = 120 * (25 + 7 * P25 + 7 * P32)
    for j, wires in enumerate(live):
        clock = 39 - touch + j
        if clock == 39:
            wires -= 56
        reach = 1 if clock <= 25 else P25 if clock <= 32 else P32 if clock <= 39 else common
        attempt += reach * wires
    return np.array(
        [
            noisy[0],
            noisy[0] / common,
            1e6 * np.mean(noisy[3:]) / noisy[0],
            1e6 * np.mean(clean[3:]) / clean[0],
            1e6 * noisy[1] / noisy[0],
            attempt / (8 * noisy[0]),
            1e6 * noisy[2] / noisy[0],
        ]
    )


def benchmark():
    plan = json.loads((DATA / "plan.json").read_text())
    meta = json.loads((MODEL / "audit.json").read_text())
    n = plan["cohorts"]
    rows = np.array([np.loadtxt(DATA / f"cohorts/{j}.txt") for j in range(n)]) / plan["shots"]
    herald = np.array([np.loadtxt(ROOT / f"data/bb/sources/1_{j}.txt", max_rows=1)[0] ** 8
                       for j in range(n)])
    def evaluate(indices):
        return estimate(rows[indices], herald[indices], meta["live"], meta["first_source_contact"])
    indices = np.arange(n)
    values = evaluate(indices)
    loo = np.array([evaluate(np.delete(indices, j)) for j in indices])
    widths = t.ppf(.975, n - 1) * np.sqrt(n - 1) * loo.std(axis=0)
    names = ["fresh_acceptance", "receiver_given_herald", "mean_ppm", "clean_ppm",
             "joint_ppm", "volume_per_T", "uncalibrated_mean_ppm"]
    reference = json.loads((DATA / "reference.json").read_text())
    record = {}
    for name, value, half in zip(names, values, widths, strict=True):
        result = [value, value - half, value + half]
        np.testing.assert_allclose(result, reference[name], rtol=1e-12)
        record.update(zip((name, name + "_lo95", name + "_hi95"), result, strict=True))
    return record
