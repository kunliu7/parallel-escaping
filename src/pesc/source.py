"""Physical d=3 cultivation with the six output checks retained as data in Clifft."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import clifft
import numpy as np

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parents[1]/"circuits/source/circuit_d3_t_gate_p0.001.stim"
DATA=(0,3,7,9,10,12,13)
FACES=((0,3,7,10),(3,7,9,12),(7,10,12,13))


def text(axis,clean=False,early_contact=False):
    src=SOURCE.read_text()
    assert hashlib.sha1(b"blob "+str(len(src.encode())).encode()+b"\0"+src.encode()).hexdigest()=="4d00d8758e67410b3230efe9a9d7fa4ff2ab9501"
    if axis=="published":result=src
    else:
        body,tail=src.rsplit("TICK\n",1)
        assert tail.startswith("T 0 3 7 9 10 12 13\nMPP Y")
        # On passing the physical records, all 14 raw measurement bits are zero.
        # Keep the six commuting Steane face outcomes before rotating the single
        # full-support logical qubit into its T or orthogonal equatorial basis.
        body=body.replace("OBSERVABLE_INCLUDE(0) rec[-6] rec[-5] rec[-2] rec[-1]\n","")
        lines=[body,"TICK"]
        for a in ("X","Z"):
            for f in FACES:
                lines+=["MPP "+"*".join(a+str(q) for q in f),"DETECTOR rec[-1]"]
        parity=" ".join(f"{q} {DATA[-1]}" for q in DATA[:-1])
        lines+=["CX "+parity,("T" if axis=="minus" else "T_DAG")+f" {DATA[-1]}","CX "+parity,
                "MPP "+"*".join(f"X{q}" for q in DATA),"OBSERVABLE_INCLUDE(0) rec[-1]"]
        result="\n".join(lines)+"\n"
    if early_contact:
        location="DEPOLARIZE1(0.001) 14 11 6 2 8 1 0 3 4 5 7 9 10 12 13"
        assert result.count(location)==1
        result=result.replace(location,"DEPOLARIZE1(0.001) 14 11 6 2 8 1 4 5")
    if clean:
        result=re.sub(r"\(0\.001\)","(0)",result)
    return result


def sample_seed(axis,shots,seed,clean=False,unit=65536,faults=None,early_contact=False):
    pg=clifft.compile(text(axis,clean,early_contact),postselection_mask=[1]*14+[0]*6,
                      expected_detectors=[0]*20,expected_observables=[0])
    hist=np.zeros((64,2),dtype=np.int64)
    for n,start in enumerate(range(0,shots,unit)):
        kwargs=dict(shots=min(shots-start,unit),seed=seed+100000*n,
                    keep_records=True,threads=1,thread_layout=(1,1))
        r=(clifft.sample_survivors(pg,**kwargs) if faults is None else
           clifft.sample_k_survivors(pg,k=faults,**kwargs))
        if not r.passed_shots:continue
        m=np.asarray(r.measurements)
        assert not np.any(m[:,:14])
        d=np.asarray(r.detectors)
        assert not np.any(d[:,:14])
        h=np.packbits(d[:,14:],axis=1,bitorder="little")[:,0].astype(int)
        if axis=="published":
            # Published face outputs are interleaved X/Z. The logical test in
            # the distributed circuit is only compared within the s=0 sector.
            h=sum(((h>>a)&1)<<b for a,b in enumerate((0,3,1,4,2,5)))
        lo=np.asarray(r.observables)[:,0].astype(int)
        hist+=np.bincount(2*h+lo,minlength=128).reshape(64,2)
    return dict(axis=axis,shots=shots,seed=seed,clean=clean,faults=faults,early_contact=early_contact,
                noise_sites=len(pg.noise_site_probabilities),passed=int(hist.sum()),hist=hist.tolist())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("axis",choices=("published","minus","plus"))
    p.add_argument("--shots",type=int,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--clean",action="store_true")
    p.add_argument("--faults",type=int)
    p.add_argument("--early-contact",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    result=sample_seed(a.axis,a.shots,a.seed,a.clean,faults=a.faults,early_contact=a.early_contact)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2)+"\n")
    print(a.axis,a.shots,result["passed"],result["hist"][0])
