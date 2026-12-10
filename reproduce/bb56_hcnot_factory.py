"""Export the synchronous eight-source open-output factory on its physical clock."""
from collections import defaultdict
import gzip
import json
from pathlib import Path
import argparse
import re
import numpy as np
import stim
from hcnot_factory import ROOT, STEANE_CHECKS, source_rows, ticks

MODEL = ROOT / "circuits/bb56_hcnot"
INPLACE = ROOT / "circuits/bb/poly4302_1_5602341720576143"
CORES = 112 + np.arange(56).reshape(8, 7)


def receiver():
    native = ticks((INPLACE / "receiver.stim").read_text().splitlines())
    cross = (MODEL / "cross_layers.txt").read_text().splitlines()
    schedule = defaultdict(list)
    schedule[0].append("R " + " ".join(map(str, range(56))))
    for i, block in enumerate(native):
        schedule[i].extend(block)
    for i, layer in enumerate(cross, 9):
        schedule[i].append(layer)
    schedule[16].append("MX " + " ".join(map(str, CORES.flat)))
    for i, block in enumerate(native, 15):
        schedule[i].extend(block)
    raw = stim.Circuit()
    for i in range(25):
        raw += stim.Circuit("\n".join(schedule[i]))
        raw.append("TICK")
    return raw


def with_noise(raw, meta):
    body = stim.Circuit()
    live = set()
    for i, block in enumerate(ticks(str(raw).splitlines())):
        if i == meta["first_source_contact"]:
            live.update(CORES.flat)
        touched = set()
        measured = set()
        for line in block:
            gate, *args = line.split()
            targets = list(map(int, args))
            if gate in ("R", "RX"):
                live.update(targets)
            assert touched.isdisjoint(targets)
            touched.update(targets)
            if gate in ("M", "MX"):
                measured.update(targets)
            body.append(gate, targets, .001 if gate in ("M", "MX") else [])
            channel = {"CX":"DEPOLARIZE2", "MX":"DEPOLARIZE1", "M":"DEPOLARIZE1",
                       "R":"X_ERROR", "RX":"Z_ERROR"}[gate]
            body.append(channel, targets, .001)
        assert touched <= live and len(live) == meta["live"][i]
        if live - touched:
            body.append("DEPOLARIZE1", sorted(live - touched), .001)
        live -= measured
        body.append("TICK")
    assert live == set(range(56))
    return body


def save_factory(folder, meta, cores, raw, noisy):
    chunks = defaultdict(list)
    touch = meta["first_source_contact"]
    for t, block in enumerate(ticks(str(noisy).splitlines())):
        chunks[39 - touch + t].append(("receiver", block))
    for lane, core in enumerate(cores):
        scratch = range(raw.num_qubits + 8 * lane, raw.num_qubits + 8 * (lane + 1))
        seed = ticks(source_rows(core, scratch, True))
        assert len(seed) == 39
        for t, block in enumerate(seed, 1):
            chunks[t].append((lane, block))
    out = []
    records = defaultdict(list)
    total = 0
    for t in range(1, max(chunks) + 1):
        owners = {}
        handoff = defaultdict(list)
        for part, block in chunks[t]:
            for line in block:
                gate, *args = line.split()
                op = gate.partition("(")[0]
                if op == "DETECTOR":
                    ids = [
                        records[part][int(re.fullmatch(r"rec\[(-?\d+)\]", s)[1])] for s in args if s.startswith("rec[")
                    ]
                    out.append("DETECTOR " + " ".join(f"rec[{r-total}]" for r in ids))
                    continue
                qs = list(map(int, args))
                for q in qs:
                    if q in owners and owners[q] != part:
                        raise ValueError(f"Overlapping operations at tick {t}, qubit {q}")
                    owners[q] = part
                    if t == 39 and 112 <= q < 168 and op.startswith("DEPOLARIZE"):
                        handoff[q].append((part, op))
                if op in ("M", "MX"):
                    records[part].extend(range(total, total + len(qs)))
                    total += len(qs)
                out.append(line)
        if t == 39:
            for q in cores.flat:
                assert handoff[int(q)] in ([("receiver", "DEPOLARIZE1")], [("receiver", "DEPOLARIZE2")])
        out.append("TICK")
    rr = records["receiver"]
    for row in meta["physical_parities"]:
        out.append("DETECTOR " + " ".join(f"rec[{rr[r]-total}]" for r in row))
    entry = [
        dict(
            logical=x["label"],
            observable=x["axis"],
            xor_absolute_records=[rr[r] for r in x["xor_records"]],
            constant=x["frame_constant"],
        )
        for x in meta["signed_channel"]["outputs"]
    ]
    text = "\n".join(out) + "\n"
    assert sum(line.startswith("DETECTOR") for line in out) == 112 + meta["visible_bits"]
    assert not any("MPP" in s for s in out)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "factory.stim.gz").write_bytes(gzip.compress(text.encode(), mtime=0))
    (folder / "output_frame.json").write_text(
        json.dumps(
            dict(
                physical_ticks=max(chunks),
                source_handoff_tick=39,
                receiver_measurement_indices=rr,
                row_correlation_frames=entry,
                output_data=list(range(56)),
                resource_convention="source logical T-dagger with the published known Pauli conversion to T",
                hard_detectors=112 + meta["visible_bits"],
            ),
            indent=2,
        )
        + "\n"
    )

def mpp(c, axis, sites):
    targets=[]
    for q in sites:
        if targets:
            targets.append(stim.target_combiner())
        targets.append((stim.target_x if axis=="X" else stim.target_z)(int(q)))
    c.append("MPP",targets)


def yield_assay():
    meta = json.loads((MODEL / "audit.json").read_text())
    raw = receiver()
    body = with_noise(raw, meta)
    for rel in meta["physical_parities"]:
        body.append("DETECTOR", [stim.target_rec(i - body.num_measurements) for i in rel])
    lines = []
    for j, core in enumerate(CORES):
        scratch = range(raw.num_qubits + 8 * j, raw.num_qubits + 8 * (j + 1))
        lines.extend(source_rows(core, scratch, True))
        ignored = stim.Circuit()
        for axis in ("X", "Z"):
            for row in STEANE_CHECKS:
                mpp(ignored, axis, core[np.flatnonzero(row)])
        mpp(ignored, "Z", core)
        ignored.append("M", scratch)
        lines.append(str(ignored))
    return "\n".join(lines + [str(body)]) + "\n"



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    folder = parser.parse_args().output
    folder.mkdir(parents=True, exist_ok=True)
    meta = json.loads((MODEL / "audit.json").read_text())
    raw = receiver()
    raw.to_file(folder / "receiver.stim")
    save_factory(folder, meta, CORES, raw, with_noise(raw, meta))


if __name__ == "__main__":
    main()
