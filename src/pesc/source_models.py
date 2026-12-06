import numpy as np
from scipy.stats import binom
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
REFERENCE = 8.982790954e-7
STEANE_CHECKS = np.array([[1,0,0,1,1,1,0],[0,1,0,0,1,1,1],[0,0,1,1,1,0,1]])
def source_state(minus,plus):
    mx=np.array(minus["hist"]);my=np.array(plus["hist"])
    s=(mx.sum(axis=1)+my.sum(axis=1))/(mx.sum()+my.sum())
    risks=np.column_stack((mx[:,1]/mx.sum(axis=1),my[:,1]/my.sum(axis=1)))
    assert np.isfinite(risks).all()
    return s,risks
def steane_distribution(sites):
    """Joint mass [six physical syndrome bits, two logical parity bits]."""
    sites = np.asarray(sites)
    if sites.shape != (7, 4) or np.min(sites) < 0 or not np.allclose(sites.sum(axis=1), 1):
        raise ValueError("Expected seven normalized X/Z pair distributions")
    mass = np.zeros(256)
    mass[0] = 1
    idx = np.arange(256)
    for q, site in enumerate(sites):
        column = sum(int(v) << i for i, v in enumerate(STEANE_CHECKS[:, q]))
        x, z = (column << 2) | 1, (column << 5) | 2
        mass = site[0]*mass + site[1]*mass[idx ^ x] + site[2]*mass[idx ^ z] + site[3]*mass[idx ^ x ^ z]
    return mass.reshape(64, 4)
def late_channel(p=.001):
    # steane_distribution labels low syndrome bits by X errors; physical seed
    # records list X faces (triggered by Z) first.
    K=steane_distribution([[1-p,p/3,p/3,p/3]]*7)
    return K[[((i&7)<<3)|(i>>3) for i in range(64)]]

def recalibrate(prob,risks):
    # Insert the removed late idle layer analytically. Its output s=0 sector
    # is the independently known published preparation, fixing one scalar of
    # the pre-idle state. The other measured sectors enter without extrapolation.
    K=late_channel()
    p0=prob@K.sum(axis=1)
    mass=0.
    for s in range(64):
        for l in range(4):
            if s==0 and l==0:continue
            x,z=l&1,l>>1
            v=risks[s,x] if not z else 1-risks[s,x]
            if s==0 and l==2:v=1.
            mass+=prob[s]*K[s,l]*v
    eps=(REFERENCE*p0-mass)/(prob[0]*(K[0,0]-K[0,2]))
    if not 0<=eps<=1:raise ValueError("Inconsistent clear-sector calibration")
    return eps


def stratified_source(host, cohort, rate):
    """Integrate the two Clifft axes over fault counts at the requested physical noise."""
    sites = {"gross12": 511, "half_gross": 518}[host]
    variant = "early" if sites == 511 else "single"
    records = json.loads((ROOT / "data" / host / "sources" / f"{cohort:02}.json").read_text())
    histogram = np.zeros((11, 2, 64, 2))
    histogram[0, 0, 0, 0] = 1
    histogram[0, 1, 0] = .5
    for j, axis in enumerate(("minus", "plus")):
        single = json.loads((ROOT / "data/source" / f"exact_{variant}_{axis}.json").read_text())
        histogram[1, j] = np.maximum(0, single["sum_over_sites_and_paulis"]) / sites
        for k in range(2, 11):
            row = records[f"{axis}_{k}"]
            assert row["noise_sites"] == sites and row["faults"] == k
            histogram[k, j] = np.array(row["hist"]) / row["shots"]
    joint = np.einsum("k,kasu->asu", binom.pmf(np.arange(11), sites, rate), histogram)
    sectors = joint.sum(axis=2)
    herald = sectors.sum()/2
    table = np.column_stack((sectors.mean(axis=0)/herald, (joint[:, :, 1]/sectors).T))
    return (herald, table[0, 1]), table


def bb_source(cohort):
    folder = ROOT / "data/bb/sources"
    data = [json.loads((folder/f"seed_{cohort}_{ax}.json").read_text()) for ax in ("minus","plus")]
    probability, risk = source_state(*data)
    raw = risk[0, 0]
    risk[0, 0] = recalibrate(probability, risk)
    herald = sum(row["passed"] for row in data) / sum(row["shots"] for row in data)
    return (herald, raw), np.column_stack((probability, risk))
