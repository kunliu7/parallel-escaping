"""Recompute the full-record hard precheck comparisons at physical error rate 0.001."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import binom, t

from curve_data import ROOT, save_table
from gross_prechecks import summarize as gross_summary

DATA = ROOT / "data/prechecks"
ARMS = ("both", "pre_x_only", "pre_z_only", "neither")
COHORTS = [*range(16), *range(17, 25)]


def masses(arm):
    if arm == "both":
        folder = ROOT / "data/half_gross/first_z_zero"
        count = 2**24
    else:
        base = DATA / "half_gross" / arm
        folder = base / "cohorts"
        count = json.loads((base / "plan.json").read_text())["proposals_per_cohort"]
    rows = []
    for cohort in COHORTS:
        stream = np.loadtxt(folder / f"{cohort:02}.out")
        assert stream.shape == ((3 if arm == "both" else 2), 6)
        shots, herald, reference, _, prefactor, fallback = stream[0]
        assert shots == count and fallback == 0
        accepted, _, *excess = stream[-1]
        factor = herald**4 * prefactor / shots
        rows.append(np.r_[herald**4, factor*accepted, factor*(accepted*reference + np.array(excess))])
    return np.stack(rows)


def estimates(sample):
    h, a, *loss = sample.mean(axis=0)
    lanes = np.array(loss) / a * 1e6
    return np.r_[a / h, a, lanes.mean(), lanes]


def jackknife(stat, data):
    value = stat(data)
    n = len(data)
    loo = np.array([stat(np.delete(data, i, axis=0)) for i in range(n)])
    se = np.sqrt((n - 1) / n * np.square(loo - loo.mean(axis=0)).sum(axis=0))
    return value, t.ppf(0.975, n - 1) * se


def endpoint_stats(rows):
    value, width = jackknife(estimates, rows)
    tail = 4 * binom.sf(10, 518, 0.001) / (value[1] - width[1]) * 1e6
    width[2:] += tail
    return dict(
        conditional_A=value[0],
        fresh_A=value[1],
        mean_ppm=value[2],
        conditional_ci95=[value[0] - width[0], value[0] + width[0]],
        fresh_ci95=[value[1] - width[1], value[1] + width[1]],
        mean_ci95=[value[2] - width[2], value[2] + width[2]],
        lanes_ppm=value[3:].tolist(),
        source_tail_allowance_ppm=tail,
    )


def results():
    rows = []
    half = {arm: masses(arm) for arm in ARMS}
    pairs = json.loads((DATA / "half_gross/paired.json").read_text())
    for arm in ARMS:
        stats = endpoint_stats(half[arm])
        ref = json.loads((DATA / "half_gross" / arm / "reference.json").read_text())
        for key, value in stats.items():
            np.testing.assert_allclose(value, ref[key], rtol=1e-12)
        rows.append(dict(host="half_gross", prechecks=arm, cohorts=len(COHORTS),
                         metric="mean_marginal_ppm", value=stats["mean_ppm"],
                         lo95=stats["mean_ci95"][0], hi95=stats["mean_ci95"][1],
                         conditional_accept=stats["conditional_A"], batch_accept=stats["fresh_A"]))
        if arm != "both":
            paired = np.stack([half["both"], half[arm]], axis=1)
            def difference(block):
                return estimates(block[:, 1])[2] - estimates(block[:, 0])[2]
            value, width = jackknife(difference, paired)
            width += stats["source_tail_allowance_ppm"] + endpoint_stats(half["both"])["source_tail_allowance_ppm"]
            np.testing.assert_allclose([value, value-width, value+width],
                                       [pairs[arm]["extra_ppm"], *pairs[arm]["extra_ci95"]], rtol=1e-12)
    for arm in ARMS:
        folder = DATA / "gross12" / arm
        files = sorted((folder / "cohorts").glob("*.json"), key=lambda p: int(p.stem))
        ref = json.loads((folder / "reference.json").read_text())
        stats = gross_summary(files)
        for key, value in stats.items():
            np.testing.assert_allclose(value, ref[key], rtol=1e-11, atol=1e-14)
        rows.append(dict(host="gross12", prechecks=arm, cohorts=stats["cohorts"],
                         metric="excess_over_clean_ppm", value=stats["mean_delta_ppm"],
                         lo95=stats["mean_delta_95"][0], hi95=stats["mean_delta_95"][1],
                         conditional_accept=stats["given_herald"], batch_accept=stats["batch_acceptance"]))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    path = parser.parse_args().output
    path.parent.mkdir(exist_ok=True, parents=True)
    save_table(path, results())
