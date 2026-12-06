"""Assemble the synchronized four- or twelve-source hCNOT factory and its record map."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import gzip
import json
import re
import sys
import numpy as np
import stim
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from pesc.source import SOURCE, DATA, FACES
from pesc.source_models import STEANE_CHECKS


def source_rows(core,scratch,early):
    src=SOURCE.read_text().rsplit('TICK\n',1)[0]
    cols=STEANE_CHECKS.T@np.array([1,2,4])
    mapping={q:int(core[np.flatnonzero(cols==sum((q in f)<<i for i,f in enumerate(FACES)))[0]]) for q in DATA}
    mapping.update(zip(sorted(set(range(15))-set(DATA)),scratch))
    last='DEPOLARIZE1(0.001) 14 11 6 2 8 1 0 3 4 5 7 9 10 12 13'
    assert src.count(last)==1
    if early:src=src.replace(last,'DEPOLARIZE1(0.001) 14 11 6 2 8 1 4 5')
    result=[]
    for line in src.splitlines():
        if not line or line.startswith(('#','QUBIT_COORDS','SHIFT_COORDS','OBSERVABLE')):continue
        if line.startswith(('TICK','DETECTOR')):result.append(line)
        else:
            g,*q=line.split()
            result.append(' '.join([g,*[str(mapping[int(v)]) for v in q]]))
    return result


def ticks(lines):
    result=[[]]
    for line in lines:
        if line=='TICK':result.append([])
        else:result[-1].append(line)
    if not result[-1]:result.pop()
    return result


def assemble(folder):
    early = folder.name == "gross12"
    meta=json.loads((folder/'meta.json').read_text())
    gate_file = 'receiver.stim.gz'
    if early:
        meta.update(json.loads((folder/'physical_parities.json').read_text()))
        gate_file = 'physical_record.stim.gz'
    c=stim.Circuit(gzip.decompress((folder/gate_file).read_bytes()).decode())
    k=meta['m']
    cores=288+np.arange(7*k).reshape(k,7)
    prep=stim.Circuit.from_file(folder/'choi_prefix.stim')
    first_detector=next(i for i,op in enumerate(c) if op.name=='DETECTOR')
    assert c[:len(prep)]==prep
    receiver=ticks(str(c[len(prep):first_detector]).splitlines())
    assert len(receiver)==meta['ticks']
    first=[];merged=defaultdict(list)
    merged.update({i:[('R',row) for row in block] for i,block in enumerate(receiver)})
    for j,core in enumerate(cores):
        start=[]
        for q in core:
            start.append(next(t for t,block in enumerate(receiver) if any(row.startswith('CX ') and int(q) in list(map(int,row.split()[1:])) for row in block)))
        assert max(start)==min(start), 'all seven data idle channels can be removed only at the same physical tick'
        first.append(start[0])
        regs=range(c.num_qubits+8*j,c.num_qubits+8*j+8)
        src=ticks(source_rows(core,regs,early))
        assert len(src)==39
        for i,rows in enumerate(src):
            tick=first[-1]-(38 if early else 39)+i
            merged[tick].extend((j,row) for row in rows)
    # Convert all record-index parities from local order to the actual parallel clock.
    dynamic=defaultdict(list); total=0; output=[]; record_ticks=[]
    gate_counts=Counter(); idle_checks=[]
    for ti,ops in sorted(merged.items()):
        data_uses=defaultdict(list)
        for part,row in ops:
            gate,*fields=row.split()
            g=gate.split('(')[0]
            if g=='DETECTOR':
                ids=[dynamic[part][int(re.fullmatch(r'rec\[(-?\d+)\]',v)[1])] for v in fields if v.startswith('rec[')]
                output.append('DETECTOR '+' '.join(f'rec[{i-total}]' for i in ids))
                continue
            qs=list(map(int,fields))
            if g in ('M','MX'):
                dynamic[part].extend(range(total,total+len(qs)));total+=len(qs);record_ticks.extend([ti]*len(qs))
            if g in ('R','RX','M','MX','H','S','S_DAG','T','T_DAG','CX','CZ'):
                for q in qs:data_uses[q].append((part,g))
                gate_counts[g]+=len(qs)//(2 if g in ('CX','CZ') else 1)
            output.append(row)
        assert all(len(v)==1 or len(set(item[0] for item in v))==1 for v in data_uses.values())
        # Each seed site has one receiver CX on shared tick, with one two-qubit channel
        # immediately following, zero original source operation and no residual seed idle.
        for j,core in enumerate(cores):
            if not early or ti!=first[j]:continue
            for q in core:
                assert data_uses[int(q)]==[('R','CX')]
                sig=[]
                for part,row in ops:
                    if not row.startswith(('DEPOLARIZE','X_ERROR','Z_ERROR')):continue
                    if int(q) in list(map(int,row.split()[1:])):sig.append((part,row.split('(')[0]))
                assert sig==[('R','DEPOLARIZE2')]
            idle_checks.append((j,ti,7))
        output.append('TICK')
    assert len(dynamic['R'])==meta['records']
    available_before=[row for row in meta['hard_parities'] if max(record_ticks[dynamic['R'][i]] for i in row)<min(first)]
    for row in meta['hard_parities']+meta['source_parities']:
        output.append('DETECTOR '+' '.join(f'rec[{dynamic["R"][u]-total}]' for u in row))
    report=dict(physical_ticks=len(merged),source_ticks=39,source_first_receiver_contact=first,
        clocks_span=[min(merged),max(merged)],all_overlap_sites_verified=idle_checks,
        receiver_records=meta['records'],absolute_receiver_records=dynamic['R'],seed_heralds=14*k,hard_word_length=14*k+meta['hard']+6*k,
        early_receiver_parities=available_before,early_receiver_parity_count=len(available_before),
        hardware_measurements=total,physical_gate_counts=dict(gate_counts),
        note='Physical gate list with all independent cultivated sources. Output Pauli frame uses the two labelled record parities per lane in meta.json, indexed by receiver measurement order.')
    return '\n'.join(output)+'\n',report


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", choices=("half_gross", "gross12"))
    parser.add_argument("--output", type=Path, required=True)
    args=parser.parse_args()
    text,timing=assemble(ROOT/"circuits"/args.host)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(text)
    args.output.with_suffix(".json").write_text(json.dumps(timing,indent=2)+"\n")
