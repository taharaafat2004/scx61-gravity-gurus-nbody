"""Body partitioning helpers supporting even and uneven N across P ranks."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np


def split_counts(total: int, size: int) -> np.ndarray:
    """Split ``total`` items as evenly as possible across ``size`` ranks."""
    if total < 0 or size <= 0:
        raise ValueError(f"Invalid total={total}, size={size}")
    base, extra = divmod(total, size)
    return np.array([base + (1 if r < extra else 0) for r in range(size)], dtype=np.int64)


def displacements(counts: np.ndarray) -> np.ndarray:
    """Compute element/row displacements from per-rank counts."""
    if len(counts) == 0:
        return np.array([], dtype=np.int64)
    return np.concatenate(([0], np.cumsum(counts[:-1]))).astype(np.int64)


def rank_bounds(total: int, size: int) -> List[Tuple[int, int]]:
    """Return inclusive-exclusive [start, end) global body index pairs per rank."""
    counts = split_counts(total, size)
    displs = displacements(counts)
    return [(int(d), int(d + c)) for d, c in zip(displs, counts)]
