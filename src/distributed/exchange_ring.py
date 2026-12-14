"""Point-to-point Ring Sendrecv position exchange and local force evaluation."""

from __future__ import annotations

import numpy as np
from mpi4py import MPI

from src.common.physics import compute_accelerations_against_block


def exchange_and_compute_accelerations_ring(
    comm: MPI.Comm,
    local_positions: np.ndarray,
    all_masses: np.ndarray,
    counts_bodies: np.ndarray,
    displs_bodies: np.ndarray,
    g_const: float = 1.0,
    softening: float = 0.05,
) -> np.ndarray:
    """Circulate position blocks around a logical ring via MPI Sendrecv.

    Each rank starts with its own block (round 0) and performs ``size - 1``
    point-to-point Sendrecv shifts to ``(rank + 1) % size`` from
    ``(rank - 1) % size``, accumulating partial gravitational accelerations
    without storing all N positions simultaneously.
    """
    rank = comm.Get_rank()
    size = comm.Get_size()

    n_local = int(counts_bodies[rank])
    local_pos = np.ascontiguousarray(local_positions, dtype=np.float64)
    local_acc = np.zeros((n_local, 3), dtype=np.float64)

    max_block = int(np.max(counts_bodies))
    send_buf = np.empty((max_block, 3), dtype=np.float64)
    recv_buf = np.empty((max_block, 3), dtype=np.float64)
    send_buf[:n_local] = local_pos

    next_rank = (rank + 1) % size
    prev_rank = (rank - 1) % size

    for step_round in range(size):
        owner = (rank - step_round) % size
        cur_count = int(counts_bodies[owner])
        if cur_count > 0 and n_local > 0:
            src_start = int(displs_bodies[owner])
            src_masses = all_masses[src_start : src_start + cur_count]
            local_acc += compute_accelerations_against_block(
                target_positions=local_pos,
                source_positions=send_buf[:cur_count],
                source_masses=src_masses,
                g_const=g_const,
                softening=softening,
            )

        if step_round < size - 1:
            next_owner = (rank - (step_round + 1)) % size
            recv_count = int(counts_bodies[next_owner])
            # Sendrecv requires distinct send and receive buffers to avoid aliasing.
            comm.Sendrecv(
                sendbuf=[send_buf, cur_count * 3, MPI.DOUBLE],
                dest=next_rank,
                sendtag=100,
                recvbuf=[recv_buf, recv_count * 3, MPI.DOUBLE],
                source=prev_rank,
                recvtag=100,
            )
            send_buf, recv_buf = recv_buf, send_buf

    return local_acc
