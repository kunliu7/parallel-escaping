"""The release decision takes only physical detector bits of the unchanged factory."""
import gzip
import json
from pathlib import Path

SOURCE_BITS = 168
RECEIVER_BITS = 426
LOW72 = (1 << 72) - 1

def public_word(receiver):
    """Input bit i is physical receiver detector i (the original packed12 order)."""
    if receiver < 0 or receiver >= 1 << RECEIVER_BITS:
        raise ValueError("Expected 426 public receiver bits")
    initial_z = receiver & LOW72
    dependency = (receiver >> 72) & 63
    interface_or_sector = receiver >> 222
    if dependency or interface_or_sector:
        return None
    x = (receiver >> 78) & LOW72
    final_z = initial_z ^ ((receiver >> 150) & LOW72)
    return x | (final_z << 72)

class ReleaseRule:
    def __init__(self, path):
        with gzip.open(path, "rt") as f:
            self.meta = json.load(f)
        self.source_bits = self.meta.get("source_bits", SOURCE_BITS)
        self.receiver_bits = self.meta.get("receiver_bits", RECEIVER_BITS)
        self.words = {int(v,16):(int(h,16),int(l,16)) for v,h,l in self.meta["records"]}
        if len(self.words)!=len(self.meta["records"]) or self.words[0]!=(0,0):
            raise ValueError("Invalid release table")

    def release(self, source_heralds, receiver):
        if source_heralds < 0 or source_heralds >= 1 << self.source_bits:
            raise ValueError(f"Expected {self.source_bits} source detector bits")
        if receiver < 0 or receiver >= 1 << self.receiver_bits:
            raise ValueError(f"Expected {self.receiver_bits} receiver detector bits")
        return source_heralds == 0 and public_word(receiver) in self.words

    def release_factory_record(self, detectors):
        """Packed little-endian DETECTOR outputs in the physical factory order."""
        if detectors < 0 or detectors >= 1 << (self.source_bits+self.receiver_bits):
            raise ValueError("Invalid public factory record width")
        return self.release(detectors & ((1<<self.source_bits)-1), detectors >> self.source_bits)

    def offsets(self, receiver):
        """For the accepted word, return terminal syndrome and logical Pauli offsets."""
        return self.words[public_word(receiver)]
