"""Verify the Appendix A and C constructions and regenerate low-order recovery maps."""
import argparse
from collections import defaultdict
import gzip
import hashlib
from itertools import combinations, permutations
from pathlib import Path
import sys

import numpy as np
import stim

from circuits import ROOT, basis, check_bb_census, pack, read, single_events, triple
sys.path.insert(0, str(ROOT / "reproduce"))
from bb56_hcnot_factory import CORES, INPLACE, MODEL, STEANE_CHECKS, mpp, receiver


def pauli(axis, sites, width):
    p = stim.PauliString(width)
    for site in sites:
        p[int(site)] = axis
    return p


def choi_prefix(cores, first_reference, checks):
    """Prepare independent Bell pairs between each reference and the encoded Steane lane."""
    generators = []
    for axis in ("X", "Z"):
        generators.extend(pauli(axis, np.flatnonzero(row), 8) for row in checks)
        generators.append(pauli(axis, range(8), 8))
    encoder = stim.Tableau.from_stabilizers(generators).to_circuit()
    prep = stim.Circuit()
    for lane, core in enumerate(cores):
        wires = [*map(int, core), first_reference+lane]
        prep.append("R", wires)
        for inst in encoder:
            prep.append(inst.name, [wires[t.value] for t in inst.targets_copy()])
    # Exact precondition check: the diagnostic preparation spans the six
    # Steane checks and XX / ZZ reference correlations on every lane.
    flows = [stim.Flow(output=pauli(axis, sites, first_reference+len(cores)))
             for lane, core in enumerate(cores) for axis in ("X", "Z")
             for sites in [*(core[np.flatnonzero(row)] for row in checks),
                           [*core, first_reference+lane]]]
    sim = stim.TableauSimulator(seed=1)
    sim.do(prep)
    if not prep.has_all_flows(flows, unsigned=True) or any(
        sim.peek_observable_expectation(f.output_copy()) != 1 for f in flows
    ):
        raise ValueError("Invalid encoded Bell input")
    return prep


def row_span(rows):
    words = {0}
    for row in rows:
        words |= {word ^ row for word in words}
    return tuple(sorted(words))


def overlap():
    local = [np.flatnonzero(check) for check in STEANE_CHECKS]
    placements = {row_span(pack(order[i] for i in check) for check in local): order
                  for order in permutations(range(7))}
    assert len(placements) == 30
    cyclic = row_span(pack(check) for check in local)
    assert {((x << 1) & 127) | (x >> 6) for x in cyclic} == set(cyclic)
    for folder in sorted((ROOT / "circuits/bb").glob("poly*")):
        rows = read(folder / "rows.json")
        host = [pack(x) for x in rows["checks"]]
        def common_rank(order):
            source = [pack(core[order[i]] for i in check) for core in rows["cores"] for check in local]
            return len(basis(source)) + len(basis(host)) - len(basis(source + host))
        actual = common_rank(range(7))
        assert actual == 3 * len(rows["cores"]) // 2 == max(map(common_rank, placements.values()))
        print(folder.name, "common stabilizer rank per CSS axis", actual)


def bb56():
    raw = receiver()
    assert raw == stim.Circuit.from_file(MODEL / "receiver.stim")
    audit = read(MODEL / "audit.json")
    cert = read(MODEL / "certificate.json")
    rows = read(INPLACE / "rows.json")
    source_space = [pack(lane * 7 + i for i in np.flatnonzero(face))
                    for lane in range(8) for face in STEANE_CHECKS]
    host_space = [pack(check) for check in rows["checks"]]
    # A column of the binary coupling matrix lists the targets of one source wire.
    targets = [[] for _ in range(56)]
    depth = gates = 0
    for op in raw:
        if op.name != "CX":
            continue
        wires = [t.value for t in op.targets_copy()]
        edges = [(s - 112, h) for s, h in zip(wires[::2], wires[1::2]) if 112 <= s < 168]
        if edges:
            assert len({s for s,h in edges}) == len({h for s,h in edges}) == len(edges)
            depth += 1
            gates += len(edges)
        for s, h in edges:
            targets[s].append(h)
    assert (depth, gates) == (7, 392)
    assert [sorted(h) for h in targets] == cert["target_ids_for_each_source"]
    columns = [pack(h) for h in targets]
    def forward(value):
        out = 0
        for i, col in enumerate(columns):
            if value & (1 << i):
                out ^= col
        return out
    def backward(value):
        return pack(i for i, col in enumerate(columns) if (value & col).bit_count() % 2)
    image = list(map(forward, source_space))
    pulled = list(map(backward, host_space))
    assert len(basis(columns)) == cert["binary_rank"] == 56
    assert len(basis(image)) == len(basis(image + host_space)) == cert["source_X_image_rank"] == 24
    assert len(basis(pulled)) == len(basis(pulled + source_space)) == cert["host_Z_pullback_rank"] == 24

    # Verify all signed output parities on encoded Bell inputs, and the response
    # of the physical parities to each of the 48 independent source generators.
    prefix = choi_prefix(CORES, raw.num_qubits, STEANE_CHECKS)
    diag = raw.copy()
    for row in audit["physical_parities"]:
        diag.append("DETECTOR", [stim.target_rec(i - raw.num_measurements) for i in row])
    for axis in ("X", "Z"):
        for i, check in enumerate(rows["checks"]):
            mpp(diag, axis, check)
            j = raw.num_measurements - 56 + (28 if axis == "Z" else 0) + i
            diag.append("DETECTOR", [stim.target_rec(-1), stim.target_rec(j - diag.num_measurements)])
    for out in audit["signed_channel"]["outputs"]:
        lane = int(out["label"][1:])
        mpp(diag, out["axis"], [*rows["cores"][lane], raw.num_qubits + lane])
        assert out["frame_constant"] == 0
        diag.append("OBSERVABLE_INCLUDE", [stim.target_rec(i - diag.num_measurements)
                    for i in out["xor_records"]] + [stim.target_rec(-1)], lane + 8 * (out["axis"] == "X"))
    prepared = prefix + diag
    assert prepared.num_observables == 16
    prepared.detector_error_model()
    # The detector error model uses a reference sample. Also check its actual logical signs.
    reference = prepared.reference_sample()
    obs = prepared.compile_m2d_converter(skip_reference_sample=True).convert(
        measurements=reference[None,:], separate_observables=True)[1]
    assert not obs.any()
    sim = stim.FlipSimulator(batch_size=48, disable_stabilizer_randomization=True)
    sim.do(prefix)
    codes = STEANE_CHECKS.T @ [1, 2, 4]
    for lane, core in enumerate(CORES):
        for g in range(6):
            for q in core[codes != 1 << (g % 3)]:
                sim.set_pauli_flip("Z" if g < 3 else "X", qubit_index=int(q), instance_index=6*lane+g)
    sim.do(diag)
    actual = sim.get_detector_flips().T
    vis = audit["visible_bits"]
    assert not actual[:, vis:].any() and not sim.get_observable_flips().any()
    models = (MODEL / "model.txt").read_text().splitlines()[2:10]
    words = []
    for i, record in enumerate(actual[:, :vis]):
        lane, g = divmod(i, 6)
        start = 2 * (1 << g)
        hi, lo = (int(v, 16) for v in models[lane].split()[start:start+2])
        word = int.from_bytes(np.packbits(record, bitorder="little").tobytes(), "little")
        assert word == (hi << 64 | lo)
        words.append(word)
    assert len(basis(words)) == 48
    check_bb_census(MODEL, {"exact_ideal_single_double": cert["single_double_census"]})
    sim = stim.FlipSimulator(batch_size=1, disable_stabilizer_randomization=True)
    witness = cert["physical_triple"]
    sim.do(prefix)
    for op in diag:
        if op.name == "MX":
            for q in set(t.value for t in op.targets_copy()) & set(witness["source_physical_ids"]):
                sim.set_pauli_flip("Z", qubit_index=q, instance_index=0)
        sim.do(op)
    assert not sim.get_detector_flips().any()
    assert np.flatnonzero(sim.get_observable_flips()[:,0]).tolist() == [8]
    print("BB56 hCNOT: 16 signed flows, 48 syndrome generators and exact ideal distance 3")


def precheck(folder, output=None):
    meta = read(folder / "meta.json")
    audit = read(folder / "audit.json")
    raw = gzip.decompress((folder / "receiver.stim.gz").read_bytes())
    assert hashlib.sha256(raw).hexdigest() == audit["circuit_sha256"] == meta["circuit_sha256"]
    circuit = stim.Circuit(raw.decode())
    bits = meta["hard"] + meta["source_bits"]
    assert bits == audit["visible"]
    groups = defaultdict(list)
    for signature, logical, _ in single_events(circuit):
        groups[signature % (1 << bits)].append((signature >> bits, logical))
    recovery = {0: 0}
    def register(terminal, logical):
        assert recovery.setdefault(terminal, logical) == logical
    for h, logical in groups[0]:
        register(h, logical)
    pairs = 0
    for group in groups.values():
        for (h, a), (k, b) in combinations(group, 2):
            register(h ^ k, a ^ b)
            pairs += 1
    assert len(groups[0]) == audit["accepted_single_signatures"]
    assert pairs == audit["candidate_pairs"] and len(recovery) == audit["terminal_words"]
    triple(circuit, audit["three_fault_witness"]["measurement_records"])
    if output:
        path = output / folder.parent.name
        path.mkdir(parents=True, exist_ok=True)
        with (path / (folder.name + ".txt")).open("w") as file:
            for terminal, logical in sorted(recovery.items()):
                print(hex(terminal), hex(logical), file=file)
    print(folder.parent.name, folder.name, len(recovery), "distinct terminal words; ideal distance 3")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recovery-output", type=Path, help="Write each hard low-order decoder as terminal and logical bitmasks.")
    args = parser.parse_args()
    overlap()
    bb56()
    for path in sorted((ROOT / "data/prechecks").glob("*/*/audit.json")):
        precheck(path.parent, args.recovery_output)
