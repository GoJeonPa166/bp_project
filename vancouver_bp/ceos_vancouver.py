"""Read the Vancouver RADARSAT-1 textbook CD, following UBC read_CEOS_raw.m.

Line and range arguments are zero-based, half-open. The reader exposes the
19,432 lines documented in the book and ignores the remaining trailing bytes.
"""

from pathlib import Path
import numpy as np


class VancouverCEOS:
    lines = 19432
    cells = 9288
    header_bytes = 16252
    prefix_bytes = 242
    record_bytes = 18818
    replica_bytes = 2880
    group_bytes = 8 * record_bytes + replica_bytes

    def __init__(self, path):
        self.path = Path(path)
        self.raw = np.memmap(self.path, mode="r", dtype=np.uint8)
        if len(self.raw) < self.header_bytes + self.lines // 8 * self.group_bytes:
            raise ValueError("Incomplete Vancouver CD")
        if int.from_bytes(self.raw[8:12].tobytes(), "big") != self.header_bytes:
            raise ValueError("Unexpected CEOS file header")
        line = np.arange(self.lines)
        # Every seventh record in a group of eight carries a pulse replica
        # between its header/auxiliary fields and its echoes.
        base = self.header_bytes + line // 8 * self.group_bytes + line % 8 * self.record_bytes
        self.prefix = base + (line % 8 > 6) * self.replica_bytes
        self.echo = base + self.prefix_bytes + (line % 8 >= 6) * self.replica_bytes
        length = np.frombuffer(self.raw[self.prefix[:, None] + np.arange(8, 12)].tobytes(), dtype=">u4")
        if not np.all(length == self.record_bytes + (line % 8 == 6) * self.replica_bytes):
            raise ValueError("Unexpected length in CEOS record headers")
        code = (self.raw[self.prefix + self.prefix_bytes - 1] & 63).astype('int16')
        self.attenuation_db = code - 24 * (code > 31)
        self.levels = np.array([2 * (i if i < 8 else i - 16) + 1 for i in range(16)],
                               dtype="float32")

    def read(self, start, stop, first=0, last=9288, agc=True):
        if not (0 <= start < stop <= self.lines and 0 <= first < last <= self.cells):
            raise ValueError("Block outside textbook raw array")
        ix = self.echo[start:stop, None] + np.arange(2*first, 2*last)
        iq = self.raw[ix]
        if np.any(iq > 15):
            raise ValueError("Unexpected quantization level")
        z = np.empty((stop-start, last-first), dtype="complex64")
        z.real = self.levels[iq[:, ::2]]
        z.imag = self.levels[iq[:, 1::2]]
        if agc:
            gain = 1.5 * 10 ** (self.attenuation_db[start:stop].astype('float64') / 20)
            z *= gain.astype('float32')[:, None]
        return z
