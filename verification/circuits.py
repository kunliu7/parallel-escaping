"""Check signed transfers, CSS maps and low-order recovery against the frozen circuits."""
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path
import gzip
import hashlib
import json
import sys
import numpy as np
import stim

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from pesc.channel import single_events
from pesc.half_controller import HalfGrossPolicy
from pesc.gross12_controller import ReleaseRule
from pesc.source_models import STEANE_CHECKS


def read(path):
    return json.loads(path.read_text())


def basis(rows):
    pivots={}
    for x in rows:
        while x:
            bit=x.bit_length()-1
            if bit not in pivots:
                pivots[bit]=x
                break
            x ^= pivots[bit]
    return pivots


def pack(row):
    return sum(1<<int(i) for i in row)


def triple(circuit,measurements):
    sim=stim.FlipSimulator(batch_size=1,disable_stabilizer_randomization=True)
    offset=0
    for op in circuit.without_noise():
        if op.name=="MX":
            targets=op.targets_copy()
            for j in measurements:
                if offset<=j<offset+len(targets):
                    sim.set_pauli_flip("Z",qubit_index=targets[j-offset].value,instance_index=0)
        sim.do(op)
        count=stim.Circuit()
        count.append(op)
        offset+=count.num_measurements
    assert not sim.get_detector_flips().any()
    assert np.flatnonzero(sim.get_observable_flips()[:,0]).tolist()==[1]


def recoverable(groups,words):
    conflicts=set()
    pair_count=0
    for word in words:
        recovery={0:0} if word==0 else {}
        def record(s,l):
            if recovery.setdefault(s,l)!=l:conflicts.add(word)
        for s,l in groups.get(word,()):record(s,l)
        for a,left in groups.items():
            b=word^a
            if a>b or b not in groups:continue
            for (s,l),(t,r) in combinations(left,2) if a==b else product(left,groups[b]):
                pair_count+=1
                record(s^t,l^r)
    return conflicts,pair_count


def hcnot(name):
    folder=ROOT/"circuits"/name
    meta=read(folder/"meta.json")
    raw=gzip.decompress((folder/"receiver.stim.gz").read_bytes())
    assert hashlib.sha256(raw).hexdigest()==meta["circuit_sha256"]
    circ=stim.Circuit(raw.decode())
    clean=circ.without_noise()
    m=meta["m"]; n=72 if m==4 else 144
    assert clean.num_observables==2*m and clean.detector_error_model().num_errors==0
    # Each literal OBSERVABLE_INCLUDE is a deterministic positive parity in the noiseless instrument.
    measurements=clean.compile_sampler(seed=91).sample(16)
    obs=np.zeros((len(measurements),2*m),dtype=bool)
    at=0
    for op in clean.flattened():
        if op.name=="OBSERVABLE_INCLUDE":
            for t in op.targets_copy():obs[:,int(op.gate_args_copy()[0])]^=measurements[:,at+t.value]
        one=stim.Circuit();one.append(op);at+=one.num_measurements
    assert not obs.any()
    prefix=stim.Circuit.from_file(folder/"choi_prefix.stim")
    assert clean[:len(prefix)]==prefix
    sim=stim.FlipSimulator(batch_size=6*m,disable_stabilizer_randomization=True)
    sim.do(prefix)
    for j in range(m):
        for a,axis in enumerate("XZ"):
            for face,check in enumerate(STEANE_CHECKS):
                for q in np.flatnonzero(check):
                    sim.set_pauli_flip(axis,qubit_index=288+7*j+int(q),instance_index=6*j+3*a+face)
    sim.do(clean[len(prefix):])
    assert not sim.get_detector_flips().any() and not sim.get_observable_flips().any()
    checks=read(folder/"checks.json")
    hx,hz=([pack(s) for s in checks[a]] for a in ("x","z"))
    joint=basis(hx+hz)
    assert n-len(joint)==(24 if m==4 else 32)
    assert len(basis([*joint.values(),(1<<n)-1]))==len(joint)
    layers=meta["layers"]
    assert (len(layers),sum(map(len,layers)))==((9,144) if m==4 else (11,594))
    matrix=[0]*(7*m)
    for layer in layers:
        assert len({q for edge in layer for q in edge})==2*len(layer)
        for src,target in layer:matrix[src-288]^=1<<target
    xbase=basis(hx)
    from functools import reduce
    from operator import xor
    for j in range(m):
        image=lambda row:reduce(xor,(matrix[7*j+int(i)] for i in np.flatnonzero(row)),0)
        for h in STEANE_CHECKS:assert len(basis([*xbase.values(),image(h)]))==len(xbase)
        assert len(basis([*xbase.values(),image(np.ones(7))^pack(meta["output_x"][j])]))==len(xbase)
        src_rows=[pack(np.flatnonzero(r)) for r in STEANE_CHECKS]
        for h in hz:
            back=sum(((h & matrix[j*7+i]).bit_count()%2)<<i for i in range(7))
            assert len(basis([*src_rows,back]))==3
        for k,z in enumerate(meta["output_z"]):
            z=pack(z)
            back=sum(((z & matrix[j*7+i]).bit_count()%2)<<i for i in range(7))
            assert len(basis([*src_rows,back^(127 if j==k else 0)]))==3
    bits=meta["hard"]+meta["source_bits"]
    groups=defaultdict(set);soft=defaultdict(set)
    for s,l,_ in single_events(circ):
        v=s%2**bits;h=s>>bits
        groups[v].add((h,l))
        label=(v>>36)^((v%2**36)<<42) if m==4 else v
        soft[label].add((h,l))
    audit=read(folder/"audit.json")
    assert sum(map(len,groups.values()))==audit["signatures"]
    conflicts,pairs=recoverable(groups,[0])
    assert not conflicts and pairs==audit["candidate_pairs"]
    triple(circ,audit["three_fault_witness"]["measurement_records"])
    columns={0,*[sum(((h>>i)&1)<<b for b,h in enumerate(hz)) for i in range(n)]}
    if m==4:
        conflicts,_=recoverable(soft,[c<<42 for c in columns])
        assert {hex(w) for w in conflicts}=={w for w,_ in read(folder/"soft_audit.json")["words_with_conflict"]}
        hard = HalfGrossPolicy()
        assert hard.allowed == {0} and hard.release(0, 0)
        assert not hard.release(1, 0) and not hard.release(0, 1 << 36)
        # An initial Z readout flip also changes the inter-round difference.
        canceled = (1 << 78) | 1
        assert hard.release(0, canceled) and not HalfGrossPolicy(None).release(0, canceled)
        policy=HalfGrossPolicy(58)
        assert columns-{w>>42 for w in conflicts}==policy.allowed
    else:
        rule=ReleaseRule(folder/"release_rule.json.gz")
        assert {w<<72 for w in columns}==set(rule.words)
        conflicts,_=recoverable(soft,[w<<6 for w in rule.words])
        assert not conflicts
    print(name,2*m,"signed logical flows;",pairs,"accepted hard pairs;",len(columns)-len(conflicts),"recoverable soft records")


def check_bb_census(folder, audit):
    # Weights 15/count represent the equally likely Pauli branches at one site.
    # Pair distinct sites in order, requiring equal physical detector signatures.
    prior = defaultdict(lambda: defaultdict(int))
    decoder = {}
    for line in (folder/"hard.txt").read_text().splitlines():
        hi, lo, correction = (int(x, 16) for x in line.split())
        decoder[(hi << 64) | lo] = correction
    counts = [0, 0]
    with (folder/"model.txt").open() as stream:
        k, n, width, sites = map(int, next(stream).split())
        for _ in range(k+1):
            next(stream)
        for _ in range(sites):
            tokens = next(stream).split()
            branches = int(tokens[0])
            weight = 15 // branches
            assert len(tokens) == 1+5*branches and 15 % branches == 0
            current = []
            for i in range(1, len(tokens), 5):
                a, b, c, d, logical = (int(x, 16) for x in tokens[i:i+5])
                visible, terminal = (a << 64) | b, (c << 64) | d
                if visible == 0:
                    assert decoder[terminal] == logical
                    counts[0] += weight
                for (other_terminal, other_logical), other_weight in prior[visible].items():
                    assert decoder[terminal ^ other_terminal] == logical ^ other_logical
                    counts[1] += weight * other_weight
                current.append((visible, terminal, logical))
            for visible, terminal, logical in current:
                prior[visible][terminal, logical] += weight
    for order, (value, reference) in enumerate(zip(counts, audit["exact_ideal_single_double"]), 1):
        np.testing.assert_allclose(value / 15**order, reference["accepted"], rtol=1e-12)
        assert reference["harmful"] == 0


def helper_preparations(circuit, cores):
    helpers = set(range(144)) - set(np.asarray(cores).ravel())
    first = {}
    for op in circuit:
        if op.name in {"R", "RX"}:
            for target in op.targets_copy():
                if target.value in helpers:
                    first.setdefault(target.value, op.name)
    assert set(first) == helpers and len(first) == 88
    return {gate: {q for q in first if first[q] == gate} for gate in ("RX", "R")}


def bb():
    for folder in sorted((ROOT/"circuits/bb").iterdir()):
        rows=read(folder/"rows.json")
        audit=read(folder/"audit.json")
        raw=(folder/"receiver.stim").read_bytes()
        assert hashlib.sha256(raw).hexdigest()==audit["hash"]
        instr=stim.Circuit.from_file(folder/"choi_prefix.stim")+stim.Circuit(raw.decode())
        assert instr.has_all_flows([stim.Flow(output=stim.PauliString(s)) for s in rows["choi_observables"]])
        assert len(rows["cores"])==audit["k"]
        check_bb_census(folder, audit)
        print(folder.name,len(rows["choi_observables"]),"signed logical correlations and exact one-/two-fault recovery")


def eight_state():
    folder=ROOT/"circuits/gross8"
    bare=folder/"bare"
    cert=read(bare/"certificate.json")
    fault=cert["first_fault_witness"]
    circ=stim.Circuit.from_file(bare/"receiver.stim")
    prefix=stim.Circuit.from_file(bare/"choi_prefix.stim")
    noisy=stim.Circuit()
    inserted=False
    for op in circ:
        noisy.append(op)
        if not inserted and op.name==fault["reset"] and fault["site"] in [q.value for q in op.targets_copy()]:
            noisy.append(fault["pauli_after_reset"],[fault["site"]])
            inserted=True
    assert inserted and len(cert["plus_helpers"])==len(cert["zero_helpers"])==44
    bare_helpers=helper_preparations(circ,cert["cores"])
    assert bare_helpers == {"RX":set(cert["plus_helpers"]), "R":set(cert["zero_helpers"])}
    ideal=prefix+circ
    faulty=prefix+noisy
    for item in cert["channel"]["outputs"]:
        ref=item["reference"]
        support=item["native_support"]+([] if ref is None else [circ.num_qubits+ref])
        op=stim.PauliString(ideal.num_qubits)
        for q in support:op[q]=item["axis"]
        bits=item["xor_records"]
        assert ideal.has_flow(stim.Flow(output=op,measurements=bits))
        if item["axis"]=="X" and ref in fault["logical_Z_lanes"]:op.sign=-1
        assert faulty.has_flow(stim.Flow(output=op,measurements=bits))
    for bits in cert["channel"]["deterministic_record_relations"]:
        assert faulty.has_flow(stim.Flow(measurements=bits))
    host=read(ROOT/"circuits/gross12/checks.json")
    for axis,offset in [("X",0),("Z",72)]:
        for j,support in enumerate(host[axis.lower()]):
            op=stim.PauliString(ideal.num_qubits)
            for q in support:op[q]=axis
            assert faulty.has_flow(stim.Flow(output=op,measurements=[offset+j]))
    layout=read(folder/"interface.json")
    circ=stim.Circuit(gzip.decompress((folder/"receiver.stim.gz").read_bytes()).decode())
    assert circ.without_noise().detector_error_model().num_errors==0
    visible=layout["visible_detectors"]
    groups=defaultdict(set)
    for s,l,_ in single_events(circ):
        groups[s%(1<<visible)].add((s>>visible,l))
    conflicts,pairs=recoverable(groups,[0])
    assert not conflicts
    # Inject three legal X branches at distinct data-idle noise locations.
    prefix=stim.Circuit.from_file(folder/"choi_prefix.stim")
    assert circ[:len(prefix)]==prefix
    bare_sites = set(np.asarray(cert["cores"]).ravel())
    protected_sites = set(np.asarray(layout["cores"]).ravel())
    assert len(bare_sites) == len(protected_sites) == 56
    assert len(bare_sites & protected_sites) == 25
    protected=helper_preparations(circ[len(prefix):],layout["cores"])
    assert [len(protected[gate]) for gate in ("RX","R")] == [40,48]
    sites=set(map(int,np.asarray(layout["cores"][0])[np.flatnonzero(1^STEANE_CHECKS[0])]))
    sim=stim.FlipSimulator(batch_size=1,disable_stabilizer_randomization=True)
    sim.do(prefix)
    inserted=False
    for op in circ[len(prefix):]:
        if not inserted and op.name=="DEPOLARIZE1" and sites<={t.value for t in op.targets_copy()}:
            for q in sites:sim.set_pauli_flip("X",qubit_index=q,instance_index=0)
            inserted=True
        clean=stim.Circuit()
        clean.append(op)
        sim.do(clean.without_noise())
    assert inserted
    assert not sim.get_detector_flips().any() and sim.get_observable_flips().any()
    print("Gross8: bare helper-reset witness; protected receiver",pairs,"accepted hard pairs, no recovery conflicts.")


if __name__=="__main__":
    bb()
    hcnot("half_gross")
    hcnot("gross12")
    eight_state()
