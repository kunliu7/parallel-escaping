"""Pointwise cohort intervals for the fixed open release at all four rates."""
import csv
import json
import numpy as np
from scipy.stats import t, binom
from pathlib import Path
OUT = Path(__file__).resolve().parents[1] / "data/gross12"
COHORTS = range(15)
RATES = (100, 200, 500)


def measures(data):
    herald, delivered, marginal_mass, joint_mass = data.mean(axis=0)
    return np.array([herald, delivered/herald, delivered, 1-delivered,
                     1e6*marginal_mass/delivered, 1e6*joint_mass/delivered])


def summarize():
    result = []
    for rate in (*RATES, 1000):
        rows = []
        for i in COHORTS:
            file = OUT/f"cohorts/p{rate}_{i:02}.txt"
            n, h, ref, _, pref, fallback = np.loadtxt(file, max_rows=1)
            assert fallback == 0
            metric = np.loadtxt(file, skiprows=1, ndmin=2)[int(rate == 1000)]
            assert len(metric) == 14
            mass, joint = metric[:2]
            factor = h**12 * pref/n
            rows.append([h**12, factor*mass, factor*(mass*ref+metric[2:].mean()), factor*joint])
        data = np.array(rows)
        value = measures(data)
        n = len(data)
        jack = np.array([measures(np.delete(data,j,axis=0)) for j in range(n)])
        radius = t.ppf(.975,n-1)*np.sqrt((n-1)/n*((jack-jack.mean(axis=0))**2).sum(axis=0))
        # Bound omitted (>10 source faults) conditional loss without extrapolating it.
        tail = 12*binom.sf(10,511,rate/1e6)
        # For the old endpoint use its physical hard-record pass bound to keep the
        # omitted input allowance tight. Its reported allowance covers excess and clean.
        if rate == 1000:
            frozen = json.loads((OUT/"reference.json").read_text())
            np.testing.assert_allclose(value[[0,1,2,4,5]],[frozen[k] for k in
                ("all_herald","conditional_acceptance","A","out_ppm","joint_ppm")], rtol=1e-12)
            allowance = frozen["omitted_source_allowance_ppm"]
        else:
            allowance = 1e6*tail/(value[2]-radius[2])
        radius[4:] += allowance
        row = dict(p=rate/1e6)
        for key, v, r in zip(("all_herald","conditional_accept","fresh_accept","fresh_discard",
                              "mean_T_ppm","joint_ppm"), value, radius):
            row.update({key:v, key+"_lo95":v-r, key+"_hi95":v+r})
        for label, subset in (("first8",data[:8]),("last7",data[8:])):
            row[label+"_mean_ppm"] = measures(subset)[4]
        result.append(row)
    return result
