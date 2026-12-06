"""Hardware postselection on the four physical Steane heralds and receiver detector bits."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def half_word(physical):
    if not 0 <= physical < 1 << 182:
        raise ValueError("Expected the 182 physical receiver parities.")
    initial_z = physical % (1 << 36)
    paired = (physical >> 36) ^ (initial_z << 42)
    word = (paired >> 42) % (1 << 36)
    veto = (paired % (1 << 42)) | ((paired >> 78) << 42)
    return veto, word


class HalfGrossPolicy:
    def __init__(self, accepted_words=None):
        """Use full-hard by default, or release the first 1 through 58 risk-ranked records."""
        self.allowed = None
        if accepted_words is not None:
            if accepted_words not in range(1,59):
                raise ValueError("The frozen table has 58 words.")
            with (ROOT/"figures/halfgross_word_ranking.csv").open() as f:
                ranks = list(csv.DictReader(f))
            self.allowed = {int(r["physical_word"]) for r in ranks[:accepted_words]}

    def release(self, herald_bits, physical):
        if not 0 <= herald_bits < 1 << 56:
            raise ValueError("Expected the 56 physical source parities.")
        veto, word = half_word(physical)
        if self.allowed is None:
            return herald_bits == 0 and physical == 0
        return herald_bits == 0 and veto == 0 and word in self.allowed
