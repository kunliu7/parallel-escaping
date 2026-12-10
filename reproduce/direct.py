"""Simulate a complete physical cultivation-and-transfer circuit in Clifft and count its releases."""
import argparse
import gzip
import json
from pathlib import Path
import sys
import clifft
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from pesc.gross12_controller import ReleaseRule
from pesc.half_controller import HalfGrossPolicy


def run(case,shots,seed,rate,hard,full_hard=False):
    if case.startswith("bb") and case != "bb56-hcnot":
        folder=next(d for d in (ROOT/"circuits/bb").iterdir()
                    if json.loads((d/"audit.json").read_text())["n"]==int(case[2:]))
    else:
        folder=ROOT/"circuits"/case
    if case == "bb56-hcnot":
        from bb56_hcnot_factory import yield_assay
        body = yield_assay()
    elif case=="half_gross":
        body=(folder/"factory.stim").read_text()
    else:
        with gzip.open(folder/"clifft_assay.stim.gz","rt") as f:body=f.read()
    if rate!=1000:body=body.replace("(0.001)",f"({rate/1e6})")
    count=sum(line.startswith("DETECTOR") for line in body.splitlines())
    observables=sum(line.startswith("OBSERVABLE_INCLUDE") for line in body.splitlines())
    if case == "bb56-hcnot":
        mask = [1] * count
    elif case.startswith("bb"):
        audit=json.loads((folder/"audit.json").read_text())
        visible=14*audit["k"]+len(audit["physical_relations"])
        mask=[1]*visible+[0]*(count-visible)
    elif case=="gross8":
        visible=count-144
        mask=[1]*visible+[0]*144
    else:
        source_bits=(4 if case=="half_gross" else 12)*14
        mask=[1]*source_bits+[0]*(count-source_bits)
        if case == "half_gross":
            words = 1 if hard else 58
            policy = HalfGrossPolicy(None if full_hard else words)
        else:
            policy = ReleaseRule(folder/"release_rule.json.gz")
    pg=clifft.compile(body,postselection_mask=mask,expected_detectors=[0]*count,expected_observables=[0]*observables)
    accepted=0
    chunk = 32768 if case == "bb56-hcnot" else 8192
    for i,offset in enumerate(range(0,shots,chunk)):
        r=clifft.sample_survivors(pg,shots=min(chunk,shots-offset),seed=seed+100000*i,threads=1,thread_layout=(1,1),keep_records=True)
        if case=="gross8" or case.startswith("bb"):accepted+=r.passed_shots
        elif r.passed_shots:
            visible=np.packbits(np.asarray(r.detectors)[:,source_bits:],axis=1,bitorder="little")
            accepted+=sum(policy.release(0,int.from_bytes(row.tobytes(),"little")) for row in visible)
    print(json.dumps(dict(host=case,physical_noise=rate/1e6,starts=shots,accepted=accepted,P_A=accepted/shots)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host",choices=["half_gross","gross12","gross8","bb56-hcnot","bb42","bb56","bb70","bb98","bb66"])
    parser.add_argument("--shots",type=int,default=8192)
    parser.add_argument("--seed",type=int,default=1506)
    parser.add_argument("--rate-ppm",type=int,choices=(100,200,500,1000),default=1000)
    policies = parser.add_mutually_exclusive_group()
    policies.add_argument("--hard",action="store_true",help="Require word 0 on Half-Gross.")
    policies.add_argument("--full-hard",action="store_true",help="Require the legacy all-zero physical record on Half-Gross.")
    a=parser.parse_args()
    if a.shots<1:parser.error("Shot count must be positive.")
    if (a.hard or a.full_hard) and a.host!="half_gross":parser.error("--hard selects the Half-Gross policy.")
    if a.rate_ppm!=1000 and a.host!="gross12":parser.error("Only Gross12 has a published noise sweep.")
    run(a.host,a.shots,a.seed,a.rate_ppm,a.hard,a.full_hard)
