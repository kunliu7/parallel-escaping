"""Sum all single physical faults of actual cultivation by exact Clifft record probabilities."""
from collections import Counter
import hashlib
from itertools import product
import json
from pathlib import Path
import re
import time

import clifft
import numpy as np

from .source import text


def dilate(axis,early=False):
    # A reset is exactly a discard followed by a fresh |0⟩. Retaining the old
    # unmeasured wire and introducing a new one gives the identical marginal record law.
    ops=[];events=Counter()
    mapping={i:i for i in range(15)};next_q=15;measurement=0;sites=0
    for raw in text(axis,early_contact=early).splitlines():
        if not raw or raw.startswith(("#","TICK","QUBIT","SHIFT","DETECTOR","OBSERVABLE")):continue
        gate,*args=raw.split()
        base=gate.split("(")[0]
        if base in ("DEPOLARIZE1","DEPOLARIZE2","X_ERROR","Z_ERROR"):
            width=2 if base=="DEPOLARIZE2" else 1
            for start in range(0,len(args),width):
                q=[mapping[int(v)] for v in args[start:start+width]]
                paulis=([base[0]] if "ERROR" in base else
                        ["".join(s) for s in product("IXYZ",repeat=width) if set(s)!={"I"}])
                for label in paulis:
                    insertion="\n".join(f"{a} {wire}" for a,wire in zip(label,q) if a!="I")
                    events[len(ops),insertion,-1]+=15//len(paulis)
                sites+=1
            continue
        if base in ("R","RX"):
            remap=[]
            for q in args:
                mapping[int(q)]=next_q;remap.append(next_q);next_q+=1
            if base=="RX":ops.append("H "+" ".join(map(str,remap)))
            continue
        if base in ("M","MX","MPP"):
            if "(" in gate:
                for j in range(len(args)):
                    events[-1,"",measurement+j]+=15
                sites+=len(args)
            measurement+=len(args)
        body=re.sub(r"\d+",lambda m:str(mapping[int(m[0])])," ".join(args))
        ops.append(base+" "+body)
    assert sites==(511 if early else 518) and measurement==21
    assert sum(events.values())==sites*15
    return ops,events,sites


def calculate(axis,early=False):
    ops,events,sites=dilate(axis,early)
    base=clifft.compile("\n".join(ops))
    assert base.num_hidden_measurements==0 and base.num_measurements==21
    record=np.zeros((128,21),dtype=np.uint8)
    for s in range(64):
        for bit in (0,1):
            record[2*s+bit,14:20]=[(s>>j)&1 for j in range(6)]
            record[2*s+bit,20]=bit
    empty=clifft.record_probabilities(base,record).reshape(64,2)
    assert np.allclose(empty[0],[1,0] if axis=="minus" else [.5,.5],atol=1e-12)
    assert np.max(abs(empty[1:]))<1e-13
    mass=np.zeros((64,2));counts=Counter()
    for (where,pauli,flip),unit in events.items():
        rec=record
        if flip>=0:
            pg=base;rec=record.copy();rec[:,flip]^=1
        else:
            pg=clifft.compile("\n".join([*ops[:where],pauli,*ops[where:]]))
        dist=clifft.record_probabilities(pg,rec).reshape(64,2)
        assert dist.min()>-1e-12 and dist.sum()<=1+1e-11
        mass+=unit*dist/15
        counts[round(float(dist.sum()),9)]+=unit
    return dict(axis=axis,early_contact=early,physical_sites=sites,channel_alternatives_after_identical_merge=len(events),
                accepted_mass=float(mass.sum()),one_fault_sample_acceptance=float(mass.sum()/sites),
                exact_to_floating_point=True,
                sum_over_sites_and_paulis=mass.tolist(),branch_masses_rounded_for_display=dict(counts),
                dilation_sha256=hashlib.sha256("\n".join(ops).encode()).hexdigest())


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("axis",choices=("minus","plus"))
    p.add_argument("output",type=Path);p.add_argument("--early-contact",action="store_true")
    a=p.parse_args();r=calculate(a.axis,a.early_contact)
    a.output.write_text(json.dumps(r,indent=2)+"\n")
    print(a.axis,r["one_fault_sample_acceptance"],r["accepted_mass"])
