"""Calibrate the two release rules without error labels, then compare held-out losses."""
import json
import numpy as np
from scipy.stats import binom, t

from pathlib import Path
HERE = Path(__file__).resolve().parents[1] / "data/half_gross/boundary_comparison"


def cohort_data(i):
    path = HERE / f"cohort_{i:02}.txt"
    n, herald, ref, _, pref, _ = np.loadtxt(path, max_rows=1)
    records = np.loadtxt(path, skiprows=1)
    accepted = records[:, 0]
    # Each row contains fresh delivered mass, joint loss mass, and four marginal loss masses.
    records[:, 2:] += ref * accepted[:, None]
    return herald**4, records * (herald**4 * pref / n)


def calibrate(conditional_mass, tiers, target):
    weights = np.zeros(4)
    remaining = target
    for tier in tiers:
        mass = conditional_mass[tier].sum()
        prob = min(1., remaining / mass) if mass else 0.
        weights[tier] = prob
        remaining = max(0., remaining - prob * mass)
    assert remaining < 1e-10 and abs(weights @ conditional_mass - target) < 1e-10
    return weights


def analyze():
    plan = json.loads((HERE / "plan.json").read_text())
    train = [cohort_data(i) for i in plan["calibration"]]
    mass = sum(data[:, 0] for _, data in train) / sum(herald for herald, _ in train)
    rules = {
        "open_soft": np.ones(4),
        "closed_soft_and_terminal_zero": np.array([1., 1., 0., 0.]),
        "open_at_target": calibrate(mass, [[0, 2], [1, 3]], plan["matched_target"]),
        "closed_at_target": calibrate(mass, [[0], [1], [2], [3]], plan["matched_target"]),
    }
    data = [cohort_data(i) for i in plan["evaluation"]]

    def measures(batch):
        herald = sum(h for h, _ in batch) / len(batch)
        total = sum(row for _, row in batch) / len(batch)
        values = []
        for weights in rules.values():
            fresh, joint, *lanes = weights @ total
            values.append(np.r_[fresh, fresh / herald, np.mean(lanes) / fresh * 1e6,
                                joint / fresh * 1e6, np.array(lanes) / fresh * 1e6])
        arr = np.array(values)
        return np.vstack([arr, arr[2] - arr[3]])

    m = len(data)
    point = measures(data)
    loo = np.array([measures(data[:i] + data[i+1:]) for i in range(m)])
    se = np.sqrt((m - 1) / m * ((loo - loo.mean(axis=0))**2).sum(axis=0))
    half = t.ppf(.975, m - 1) * se
    tail = 4 * binom.sf(10, 518, .001)
    truncation = tail / (point[:-1, 0] - half[:-1, 0]) * 1e6
    half[:, 2:] += np.r_[truncation, truncation[2:].sum()][:, None]
    names = ["fresh_acceptance", "ready_acceptance", "mean_ppm", "joint_ppm",
             "address0_ppm", "address1_ppm", "address2_ppm", "address3_ppm"]
    table = {}
    for i, key in enumerate([*rules, "matched_open_minus_closed"]):
        table[key] = {name: dict(estimate=point[i, j], lo95=point[i, j] - half[i, j],
                                  hi95=point[i, j] + half[i, j]) for j, name in enumerate(names)}
    out = dict(rules={k: v.tolist() for k, v in rules.items()}, calibration_bin_mass=mass.tolist(),
               training=plan["calibration"], evaluation=plan["evaluation"], results=table,
               inference="Paired whole-cohort jackknife, pointwise Student t intervals conditional on frozen rules. Truncated source tail added to loss intervals.")
    return out
