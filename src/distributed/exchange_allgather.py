"""Collective Allgatherv position exchange and local force evaluation."""

from __future__ import annotations

import numpy as np
from mpi4py import MPI

from src.common.physics import compute_accelerations_against_block


def exchange_and_compute_accelerations_allgather(
    comm: MPI.Comm,
    local_positions: np.ndarray,
    all_positions: np.ndarray,
    all_masses: np.ndarray,
    counts_coords: np.ndarray,
    displs_coords: np.ndarray,
    g_const: float = 1.0,
    softening: float = 0.05,
) -> np.ndarray:
    """Gather all body positions via MPI Allgatherv, then compute local accelerations.

    Uses uppercase buffer-based ``comm.Allgatherv`` (no Python pickling) and
    supports both divisible and uneven body counts across ranks.
    """
    sendbuf = np.ascontiguousarray(local_positions, dtype=np.float64)
    comm.Allgatherv(
        sendbuf,
        [all_positions, counts_coords, displs_coords, MPI.DOUBLE],
    )
    return compute_accelerations_against_block(
        target_positions=sendbuf,
        source_positions=all_positions,
        source_masses=all_masses,
        g_const=g_const,
        softening=softening,
    )
