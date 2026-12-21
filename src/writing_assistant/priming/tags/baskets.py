"""Compact per-work baskets, expanded only for the examples a batch consumes."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Baskets:
    values: np.ndarray
    offsets: np.ndarray

    @classmethod
    def padded(cls, values):
        return cls(values[values > 0], np.r_[0, np.count_nonzero(values, axis=1).cumsum()])

    @property
    def lengths(self):
        return np.diff(self.offsets)

    def __len__(self):
        return len(self.offsets) - 1

    def locations(self, rows):
        starts = self.offsets[rows]
        sizes = self.offsets[rows + 1] - starts
        lower = np.repeat(np.r_[0, sizes.cumsum()[:-1]], sizes)
        pos = np.repeat(starts, sizes) + np.arange(sizes.sum()) - lower
        return pos, sizes

    def __getitem__(self, rows):
        pos, sizes = self.locations(rows)
        out = np.zeros((len(rows), sizes.max(initial=0)), dtype=self.values.dtype)
        out[np.arange(out.shape[1]) < sizes[:, None]] = self.values[pos]
        return out

    def restrict(self, n):
        spans = np.repeat(np.arange(len(self)), self.lengths)
        keep = self.values <= n
        lengths = np.bincount(spans[keep], minlength=len(self))
        keep &= lengths[spans] >= 2
        return Baskets(self.values[keep], np.r_[0, lengths[lengths >= 2].cumsum()])
