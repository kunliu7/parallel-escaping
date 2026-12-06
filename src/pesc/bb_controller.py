"""Hardware decision on physical measurements from the self-dual BB receiver."""
from dataclasses import dataclass
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[2]

def parity_word(records, relations):
    return sum(((sum(records[j] for j in row) & 1) << i) for i, row in enumerate(relations))

@dataclass
class Policy:
    k: int
    measurements: int
    relations: list
    allowed: set
    target_qubits: int

    @classmethod
    def load(cls, model, early, soft_bin=None):
        audit = json.loads((ROOT / "circuits/bb" / model / "audit.json").read_text())
        allowed = {0}
        if soft_bin is not None:
            if soft_bin not in range(6):
                raise ValueError("Expected a soft bin from zero to five")
            path = ROOT / "data/bb/policies" / f"{model}-{early}.txt"
            for line in path.read_text().splitlines():
                hi, lo, group = line.split()
                if int(group) <= soft_bin:
                    allowed.add((int(hi, 16) << 64) | int(lo, 16))
        return cls(audit["k"], audit["readout"], audit["physical_relations"], allowed, audit["n"])

    def decide(self, heralds, records):
        if len(heralds) != 14*self.k or len(records) != self.measurements:
            raise ValueError("Wrong number of physical heralds or receiver readouts")
        return not any(heralds) and parity_word(records, self.relations) in self.allowed
