"""Regenerate an archived Clifft source cohort, or exercise its sampling path on a small batch."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from pesc.source import sample_seed


def run(host,cohort,output,limit):
    data=ROOT/"data"/host/"sources"
    if host=="bb":
        entries={a:json.loads((data/f"seed_{cohort}_{a}.json").read_text()) for a in ("minus","plus")}
    elif host=="gross8":
        entries={a:json.loads((data/f"{cohort:02}_{a}.json").read_text()) for a in ("minus","plus")}
    else:
        entries=json.loads((data/f"{cohort:02}.json").read_text())
    generated={}
    for label,ref in entries.items():
        count=ref["shots"] if limit is None else min(limit,ref["shots"])
        r=sample_seed(ref["axis"],count,ref["seed"],faults=ref["faults"],early_contact=ref.get("early_contact",False))
        assert r["noise_sites"]==ref["noise_sites"]
        if count==ref["shots"]:
            np.testing.assert_array_equal(r["hist"],ref["hist"])
        generated[label]=r
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(generated)+"\n")
    print(host,cohort,len(generated),"Clifft histograms")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("host",choices=["bb","half_gross","gross12","gross8"])
    p.add_argument("--cohort",type=int,default=0)
    p.add_argument("--max-shots",type=int,help="Optional cap per stratum for a small sample.")
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    if a.max_shots is not None and a.max_shots<1:p.error("Shot count must be positive.")
    run(a.host,a.cohort,a.output,a.max_shots)
