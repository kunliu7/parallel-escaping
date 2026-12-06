"""Reconstruct the six nested BB risk thresholds from independent discovery statistics."""
import csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]/"data/bb/policies"


def check(file):
    with file.open() as f:
        rows=list(csv.DictReader(f))
    def score(r):
        a,b=float(r["prior_mass"]),float(r["prior_loss"])
        return ((float(r["discovery_loss"])+15000*max(0,b/a)+.002)/(float(r["discovery_mass"])+15000),
                int(r["word_hex"],16))
    ordered=sorted(rows,key=score)
    total=sum(float(r["discovery_mass"]) for r in ordered)
    fractions=[.05,.12,.25,.45,.7,1.]
    bins=[];group=0;mass=0
    for row in ordered:
        bins.append((int(row["word_hex"],16),group))
        mass+=float(row["discovery_mass"])
        if group<5 and mass>=fractions[group]*total:group+=1
    file=file.with_name(file.name.replace("-calibration.csv","-1.txt"))
    expected=[(int(hi,16)<<64|int(lo,16),int(g)) for hi,lo,g in
              (l.split() for l in file.read_text().splitlines())]
    assert bins==expected,file


if __name__=="__main__":
    for f in ROOT.glob("*-calibration.csv"):check(f)
    print("Verified frozen risk ordering and six thresholds on all five BB schedules.")
