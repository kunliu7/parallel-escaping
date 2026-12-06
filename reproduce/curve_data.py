"""Build paper data tables in dimensionless units from the archived cohorts."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binom, t

ROOT = Path(__file__).resolve().parents[1]
BB = ROOT / "data/bb"
HALF = ROOT / "data/half_gross"
OPS = HALF
GROSS = ROOT / "data/gross12"
INPUTS = set()


def table(path):
    INPUTS.add(path)
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def metadata(path):
    INPUTS.add(path)
    return json.loads(path.read_text())


def save_table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def point(host, schedule, policy, threshold, records, ready, accept, conditional, mean, lo, hi, cost):
    np.testing.assert_allclose(ready*conditional, accept, rtol=1e-9)
    assert 0 < lo <= mean <= hi < 1 and cost > 0
    return dict(host=host, schedule=schedule, policy=policy, threshold=threshold,
                accepted_public_words=records, source_ready=ready, batch_accept=accept,
                conditional_discard=1-conditional, mean_infidelity=mean, lo95=lo, hi95=hi,
                active_qubit_ticks_per_T=cost)


def bb_curves():
    primary = table(BB / "final_results.csv")
    q11 = table(BB / "q11final_results.csv")
    hosts = [("[[42,6,6]]", "poly3312"), ("[[56,8,6]]", "poly4302"),
             ("[[70,10,6]]", "poly5302"), ("[[98,14,6]]", "poly7312"),
             ("[[66,6,8]]", "q11tuned")]
    rows = []
    for host, model in hosts:
        staged = model == "q11tuned"
        order = "5016423727603541" if staged else "5602341720576143"
        schedule = f"{model}_1_{order}"
        results = {r["policy"]: r for r in (q11 if staged else primary)
                   if r["model"] == schedule and r["early"] == "1"}
        rule_table = metadata(BB / "policies" / f"{schedule}-1.json")
        for idx, policy in enumerate(["hard", *(f"soft{i}" for i in range(6))]):
            r = results[policy]
            # The archived soft-bin count excludes the always accepted all-zero word.
            words = 1 if idx == 0 else 1+rule_table[idx-1]["words"]
            rows.append(point(host, schedule, policy, idx, words, float(r["herald_all"]),
                              float(r["accept"]), float(r["conditional"]),
                              *(1e-6*float(r[k]) for k in ("mean_ppm","mean_ppm_lo95","mean_ppm_hi95")),
                              float(r["active_qubit_ticks_per_T"])))
        assert np.all(np.diff([a["conditional_discard"] for a in rows[-7:]]) < 0)
    return rows


def hg_masses(folder, cohorts, per_word):
    """Return each cohort's fresh herald, accepted mass and average marginal loss mass."""
    result = []
    for i in cohorts:
        path = folder / f"{i:02}.out"
        INPUTS.add(path)
        shots, herald, source_ref, _, pref, fallback = np.loadtxt(path, max_rows=1)
        raw = np.loadtxt(path, skiprows=1)
        if per_word:
            assert raw.shape == (59, 6) and shots == 2**22
            np.testing.assert_allclose(raw[0], raw[1:].sum(axis=0), rtol=1e-8, atol=1e-11)
            raw = raw[1:]
        else:
            assert raw.shape == (2, 6) and shots == 2**24
            raw = raw[1:]  # all-checks-zero arm
        assert fallback == 0
        accepted = raw[:, 0]
        loss = accepted*source_ref + raw[:, 2:].mean(axis=1)
        factor = herald**4 * pref / shots
        result.append(np.column_stack([np.full(len(raw), herald**4), accepted*factor, loss*factor]))
    return np.array(result)


def hg_estimate(masses):
    """Ratio of sums with a delete-one whole-cohort interval and source tail allowance."""
    def ratios(total):
        herald, accept, loss = total.T
        return np.array([herald, accept, accept/herald, loss/accept]).T

    n = len(masses)
    total = masses.sum(axis=0)
    values = ratios(total/n)
    loo = np.array([ratios((total-block)/(n-1)) for block in masses])
    se = np.sqrt((n-1)/n * np.sum((loo-loo.mean(axis=0))**2, axis=0))
    half = t.ppf(.975, n-1)*se
    # Four actual 518-site sources; occupations above order ten were truncated.
    allowance = 4*binom.sf(10, 518, .001)/(values[:, 1]-half[:, 1])
    h, a, c, mean = values.T
    return np.column_stack([h, a, c, mean, mean-half[:, 3]-allowance, mean+half[:, 3]+allowance])


def half_attempt_cost(budget):
    live = np.asarray(budget["receiver_wires_by_tick"])
    assert (len(live), live.sum()) == (28, 5075)
    checkpoints = metadata(BB / "checkpoints.json")
    p25, p32 = [(checkpoints[key] / checkpoints["shots"]) ** 4 for key in ("prefix7", "prefix8")]
    # The stage-cost estimate used the all-cohort source-ready mass.
    p39 = budget["all_source_prefix_survival"][2]
    np.testing.assert_allclose([p25, p32], budget["all_source_prefix_survival"][:2])
    qubit_ticks = np.array([60]*39 + [0]*20)
    qubit_ticks[budget["receiver_starts_at_tick"]-1:] += live
    survival = [1.]*25 + [p25]*7 + [p32]*7 + [p39]*20
    attempt = np.dot(qubit_ticks, survival)
    np.testing.assert_allclose(attempt, budget["expected_qubit_ticks_per_attempt"], rtol=1e-12)
    return attempt


def hg_curves():
    split = metadata(HALF / "boundary_comparison/plan.json")
    train, test = split["calibration"], split["evaluation"]
    cohorts = train + test
    assert len(train) == 8 and len(test) == 16 and len(set(cohorts)) == 24
    assert cohorts == metadata(OPS / "p1000/plan.json")["cohorts"]
    assert cohorts == metadata(OPS / "first_z_zero/plan.json")["cohorts"]
    budget = metadata(OPS / "volume.json")
    attempt = half_attempt_cost(budget)
    soft = hg_masses(OPS / "p1000", cohorts, per_word=True)
    hard = hg_masses(OPS / "first_z_zero", cohorts, per_word=False)
    words = metadata(HALF / "model.json")["words"]
    assert len(words) == len(set(words)) == 58 and words[0] == 0

    # At release the controller only looks up the physical word. Freeze the ordering on
    # separate training cohorts; equality accepts the whole tied group.
    cal = soft[:len(train)].sum(axis=0)
    risk = cal[:, 2]/cal[:, 1]
    order = np.argsort(risk, kind="stable")
    assert np.all(np.diff(risk[order]) > 0)
    ranks = [dict(accepted_public_words=j+1, word_index=int(w), physical_word=int(words[w]),
                  calibration_mean_infidelity=risk[w]) for j, w in enumerate(order)]
    ordered = soft[:, order].copy()
    ordered[:, :, 1:] = np.cumsum(ordered[:, :, 1:], axis=1)
    full = hg_estimate(ordered)
    checks = metadata(OPS / "p1000/summary.json")
    zero_only = hg_estimate(soft[:, :1])[0]
    for endpoint, key in [(zero_only, "zero_public_word"), (full[-1], "frozen_soft")]:
        ref = checks[key]
        np.testing.assert_allclose(endpoint[1:], [ref["fresh_A"], ref["conditional_A"],
              1e-6*ref["mean_ppm"], *(1e-6*v for v in ref["mean_ci95"])], rtol=1e-11)
    hard_ref = budget["policies"]["full_hard"]
    np.testing.assert_allclose(hg_estimate(hard)[0, [1,3]], [hard_ref["fresh_A"],
                               1e-6*hard_ref["mean_ppm"]], rtol=1e-12)
    estimate = hg_estimate(ordered[len(train):])
    rows = []
    schedule = "Serial Half-Gross, seed 7613"
    # The displayed soft curve starts at the threshold admitting two patterns.
    for j, values in enumerate(estimate[1:], start=1):
        cost = attempt/(4*values[1])
        rows.append(point("[[72,12,6]]", schedule, "soft", risk[order[j]],
                          j+1, *values, cost))
    h = hg_estimate(hard[len(train):])[0]
    rows.append(point("[[72,12,6]]", schedule, "full-hard", "", "", *h,
                      attempt/(4*h[1])))
    assert np.all(np.diff(estimate[:,2]) > 0) and h[2] < zero_only[2]
    return rows, ranks


def boundary_rows():
    summary = metadata(HALF / "boundary_comparison/summary.json")["results"]
    rows = []
    for key, rule in [("open_at_target", "Open"), ("closed_at_target", "Closed"),
                      ("matched_open_minus_closed", "Open − closed")]:
        raw = summary[key]
        mean = raw["mean_ppm"]
        rows.append(dict(rule=rule, conditional_accept=raw["ready_acceptance"]["estimate"],
                         mean_infidelity=mean["estimate"]*1e-6, lo95=mean["lo95"]*1e-6,
                         hi95=mean["hi95"]*1e-6))
    return rows


def gross_rows():
    rows = []
    for r in table(GROSS / "points.csv"):
        rows.append(dict(p=float(r["p"]), fresh_accept=float(r["fresh_accept"]),
                         fresh_discard=float(r["fresh_discard"]),
                         discard_lo95=float(r["fresh_discard_lo95"]), discard_hi95=float(r["fresh_discard_hi95"]),
                         mean_infidelity=float(r["mean_T_ppm"])*1e-6,
                         lo95=float(r["mean_T_ppm_lo95"])*1e-6, hi95=float(r["mean_T_ppm_hi95"])*1e-6))
    return rows
