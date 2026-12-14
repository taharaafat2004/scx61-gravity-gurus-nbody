"""Distributed MPI N-body gravity simulation (Velocity-Verlet)."""

from __future__ import annotations

import argparse
from typing import List, Optional

import numpy as np
from mpi4py import MPI

from src.common.ic import generate_initial_conditions, load_state, save_state
from src.common.integrator import advance_positions, advance_velocities
from src.common.physics import compute_energy
from src.distributed.exchange_allgather import (
    exchange_and_compute_accelerations_allgather,
)
from src.distributed.exchange_ring import exchange_and_compute_accelerations_ring
from src.distributed.partitioning import displacements, split_counts


def gather_state_to_root(
    comm: MPI.Comm,
    local_arr: np.ndarray,
    counts_coords: np.ndarray,
    displs_coords: np.ndarray,
    n_bodies: int,
) -> Optional[np.ndarray]:
    """Gather (n_local, 3) float64 arrays from all ranks onto rank 0."""
    rank = comm.Get_rank()
    sendbuf = np.ascontiguousarray(local_arr, dtype=np.float64)
    recvbuf = np.empty((n_bodies, 3), dtype=np.float64) if rank == 0 else None
    comm.Gatherv(
        sendbuf,
        [recvbuf, counts_coords, displs_coords, MPI.DOUBLE] if rank == 0 else None,
        root=0,
    )
    return recvbuf


def compute_step_accelerations(
    mode: str,
    comm: MPI.Comm,
    local_pos: np.ndarray,
    all_positions: Optional[np.ndarray],
    all_masses: np.ndarray,
    counts_bodies: np.ndarray,
    displs_bodies: np.ndarray,
    counts_coords: np.ndarray,
    displs_coords: np.ndarray,
    g_const: float,
    softening: float,
) -> np.ndarray:
    """Dispatch position exchange and force calculation for the selected MPI mode."""
    if mode == "allgather":
        return exchange_and_compute_accelerations_allgather(
            comm=comm,
            local_positions=local_pos,
            all_positions=all_positions,
            all_masses=all_masses,
            counts_coords=counts_coords,
            displs_coords=displs_coords,
            g_const=g_const,
            softening=softening,
        )
    if mode == "ring":
        return exchange_and_compute_accelerations_ring(
            comm=comm,
            local_positions=local_pos,
            all_masses=all_masses,
            counts_bodies=counts_bodies,
            displs_bodies=displs_bodies,
            g_const=g_const,
            softening=softening,
        )
    raise ValueError(f"Unsupported MPI mode: {mode}")


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="MPI N-body gravity simulation.")
    parser.add_argument("--input", type=str, default=None, help="Optional .npz input file")
    parser.add_argument("--n", type=int, default=240, help="Number of bodies if --input is omitted")
    parser.add_argument("--seed", type=int, default=42, help="Random seed if --input is omitted")
    parser.add_argument("--steps", type=int, default=100, help="Number of integration steps")
    parser.add_argument("--dt", type=float, default=0.005, help="Time step size")
    parser.add_argument("--G", type=float, default=1.0, dest="g_const", help="Gravitational constant")
    parser.add_argument("--softening", type=float, default=0.05, help="Plummer softening parameter")
    parser.add_argument(
        "--mode",
        choices=["allgather", "ring"],
        default="allgather",
        help="Position-exchange communication strategy",
    )
    parser.add_argument(
        "--energy-every",
        type=int,
        default=0,
        help="Diagnostic energy check every k steps (0 disables inside loop for pure timing)",
    )
    parser.add_argument("--out", type=str, default=None, help="Optional .npz output path (rank 0)")
    args = parser.parse_args(argv)

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    if rank == 0:
        if args.input:
            pos0, vel0, mass0 = load_state(args.input)
        else:
            pos0, vel0, mass0 = generate_initial_conditions(n_bodies=args.n, seed=args.seed)
        n_bodies = int(pos0.shape[0])
    else:
        pos0 = None
        vel0 = None
        mass0 = None
        n_bodies = 0

    n_bodies = comm.bcast(n_bodies, root=0)
    counts_bodies = split_counts(n_bodies, size)
    displs_bodies = displacements(counts_bodies)
    counts_coords = counts_bodies * 3
    displs_coords = displs_bodies * 3

    n_local = int(counts_bodies[rank])
    local_pos = np.empty((n_local, 3), dtype=np.float64)
    local_vel = np.empty((n_local, 3), dtype=np.float64)
    all_masses = np.empty(n_bodies, dtype=np.float64) if rank != 0 else mass0
    all_positions = np.empty((n_bodies, 3), dtype=np.float64) if args.mode == "allgather" else None

    comm.Bcast(all_masses, root=0)
    comm.Scatterv(
        [pos0, counts_coords, displs_coords, MPI.DOUBLE] if rank == 0 else None,
        local_pos,
        root=0,
    )
    comm.Scatterv(
        [vel0, counts_coords, displs_coords, MPI.DOUBLE] if rank == 0 else None,
        local_vel,
        root=0,
    )

    if rank == 0 and args.energy_every > 0:
        e0, _, _ = compute_energy(pos0, vel0, all_masses, g_const=args.g_const, softening=args.softening)
        energy_steps = [0]
        energy_totals = [e0]
    else:
        e0 = None
        energy_steps = []
        energy_totals = []

    # Initial acceleration at t=0 (not included in per-step benchmark loop).
    local_acc = compute_step_accelerations(
        mode=args.mode,
        comm=comm,
        local_pos=local_pos,
        all_positions=all_positions,
        all_masses=all_masses,
        counts_bodies=counts_bodies,
        displs_bodies=displs_bodies,
        counts_coords=counts_coords,
        displs_coords=displs_coords,
        g_const=args.g_const,
        softening=args.softening,
    )

    comm.Barrier()
    t_start = MPI.Wtime()

    for step in range(1, args.steps + 1):
        local_pos = advance_positions(local_pos, local_vel, local_acc, args.dt)
        next_acc = compute_step_accelerations(
            mode=args.mode,
            comm=comm,
            local_pos=local_pos,
            all_positions=all_positions,
            all_masses=all_masses,
            counts_bodies=counts_bodies,
            displs_bodies=displs_bodies,
            counts_coords=counts_coords,
            displs_coords=displs_coords,
            g_const=args.g_const,
            softening=args.softening,
        )
        local_vel = advance_velocities(local_vel, local_acc, next_acc, args.dt)
        local_acc = next_acc

        if args.energy_every > 0 and (step % args.energy_every == 0 or step == args.steps):
            gathered_pos = gather_state_to_root(comm, local_pos, counts_coords, displs_coords, n_bodies)
            gathered_vel = gather_state_to_root(comm, local_vel, counts_coords, displs_coords, n_bodies)
            if rank == 0:
                e_cur, _, _ = compute_energy(
                    gathered_pos,
                    gathered_vel,
                    all_masses,
                    g_const=args.g_const,
                    softening=args.softening,
                )
                energy_steps.append(step)
                energy_totals.append(e_cur)

    local_elapsed = np.array([MPI.Wtime() - t_start], dtype=np.float64)
    max_elapsed = np.empty(1, dtype=np.float64)
    comm.Reduce(local_elapsed, max_elapsed, op=MPI.MAX, root=0)

    final_pos = gather_state_to_root(comm, local_pos, counts_coords, displs_coords, n_bodies)
    final_vel = gather_state_to_root(comm, local_vel, counts_coords, displs_coords, n_bodies)

    if rank == 0:
        elapsed_s = float(max_elapsed[0])
        ms_per_step = (elapsed_s / args.steps) * 1000.0 if args.steps > 0 else 0.0

        extra = {}
        drift_str = ""
        if args.energy_every > 0 and e0 is not None:
            e_arr = np.array(energy_totals, dtype=np.float64)
            drift_pct = float(np.max(np.abs(e_arr - e0)) / abs(e0) * 100.0) if e0 != 0.0 else 0.0
            extra = {
                "e0": e0,
                "e_final": float(e_arr[-1]),
                "max_rel_drift_pct": drift_pct,
                "energy_steps": np.array(energy_steps, dtype=np.int64),
                "energy_totals": e_arr,
            }
            drift_str = f" E0={e0:.6f} Ef={e_arr[-1]:.6f} max_drift={drift_pct:.6f}%"

        if args.out:
            save_state(
                args.out,
                final_pos,
                final_vel,
                all_masses,
                elapsed_s=elapsed_s,
                ms_per_step=ms_per_step,
                ranks=size,
                mode=args.mode,
                **extra,
            )

        print(
            f"[mpi:{args.mode} P={size}] N={n_bodies} steps={args.steps} dt={args.dt} "
            f"elapsed={elapsed_s:.4f}s ({ms_per_step:.3f} ms/step){drift_str}",
            flush=True,
        )


if __name__ == "__main__":
    main()
