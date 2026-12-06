"""Assemble synchronized physical cultivation and the selected self-dual BB receiver."""
from pathlib import Path
import argparse
import json
import re
import sys
import stim
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from pesc.source import SOURCE,DATA,FACES
from pesc.source_models import STEANE_CHECKS


def build(folder):
    audit=json.loads((folder/"audit.json").read_text())
    cores=json.loads((folder/"rows.json").read_text())["cores"]
    body=stim.Circuit.from_file(folder/"noisy_receiver.stim")
    source=SOURCE.read_text().rsplit("TICK\n",1)[0]
    last="DEPOLARIZE1(0.001) 14 11 6 2 8 1 0 3 4 5 7 9 10 12 13"
    assert source.count(last)==1
    source=source.replace(last,"DEPOLARIZE1(0.001) 14 11 6 2 8 1 4 5")
    lines=[l for l in source.splitlines() if l and not l.startswith(("#","QUBIT_COORDS","SHIFT_COORDS","OBSERVABLE"))]
    columns=(STEANE_CHECKS.T @ [1,2,4]).tolist()
    blocks=[]
    for j,core in enumerate(cores):
        mapping={q:core[columns.index(sum((q in f)<<i for i,f in enumerate(FACES)))] for q in DATA}
        mapping.update({q:body.num_qubits+8*j+i for i,q in enumerate(sorted(set(range(15))-set(DATA)))})
        times=[[]]
        for line in lines:
            gate,*wires=line.split()
            if gate=="TICK":times.append([])
            elif gate.startswith("DETECTOR"):times[-1].append("DETECTOR "+" ".join(re.findall(r"rec\[-?\d+\]",line)))
            else:times[-1].append(" ".join([gate,*[str(mapping[int(q)]) for q in wires]]))
        assert len(times)==39
        blocks.append(times)
    recv=str(body).split("TICK")
    recv=[block.strip().splitlines() for block in recv]
    if not recv[-1]:recv.pop()
    first=38-audit["initial_setup_ticks"]
    streams=[*blocks,([[] for _ in range(first)]+recv)]
    records=[[] for _ in streams]
    source_detectors=[[] for _ in cores]
    receiver_detectors=[]
    total=0;out=[];det_count=0
    for tick in range(max(map(len,streams))):
        touched=set()
        for j,program in enumerate(streams):
            if tick>=len(program):continue
            used=set()
            for line in program[tick]:
                gate,*targets=line.split()
                if gate=="DETECTOR":
                    offsets=[int(re.fullmatch(r"rec\[(-?\d+)\]",t)[1]) for t in targets]
                    out.append("DETECTOR "+" ".join(f"rec[{records[j][v]-total}]" for v in offsets))
                    source_detectors[j].append(det_count);det_count+=1
                else:
                    used.update(map(int,targets))
                    out.append(line)
                    if gate.partition("(")[0] in {"M","MX","MY","MR","MRX","MRY"}:
                        records[j].extend(range(total,total+len(targets)))
                        total+=len(targets)
            assert not (touched & used), "Simultaneous gate streams overlap on a qubit"
            touched.update(used)
        out.append("TICK")
    for row in audit["physical_relations"]:
        out.append("DETECTOR "+" ".join(f"rec[{records[-1][v]-total}]" for v in row))
        receiver_detectors.append(det_count);det_count+=1
    assert all(len(d)==14 for d in source_detectors) and len(records[-1])==audit["readout"]
    return "\n".join(out)+"\n",dict(source_detector_indices=source_detectors,
        receiver_measurement_indices=records[-1],receiver_detector_indices=receiver_detectors,
        first_receiver_tick_zero_based=first)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",choices=sorted(d.name for d in (ROOT/"circuits/bb").iterdir()))
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    text,timing=build(ROOT/"circuits/bb"/a.model)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(text)
    a.output.with_suffix(".json").write_text(json.dumps(timing,indent=2)+"\n")
