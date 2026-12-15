"""Distributed Ray N-body gravity simulation (Velocity-Verlet)."""

from __future__ import annotations

import argparse
import time
from typing import List, Optional, Tuple

import numpy as np
import ray

from src.common.ic import generate_initial_conditions, load_state, save_state
from src.common.integrator import advance_positions, advance_velocities
from src.common.physics import compute_accelerations_against_block, compute_energy
from src.distributed.partitioning import rank_bounds
from src.distributed.ray_connect import connect


@ray.remote
def compute_accel_chunk(
    all_positions: np.ndarray,
    all_masses: np.ndarray,
    start: int,
    end: int,
    g_const: float,
    softening: float,
) -> np.ndarray:
    """Compute gravitational accelerations for bodies in [start, end)."""
    return compute_accelerations_against_block(
        target_positions=all_positions[start:end],
        source_positions=all_positions,
        source_masses=all_masses,
        g_const=g_const,
        softening=softening,
    )


@ray.remote
def _warmup_worker() -> int:
    return 1


def compute_accelerations_ray(
    positions: np.ndarray,
    mass_ref: ray.ObjectRef,
    bounds: List[Tuple[int, int]],
    g_const: float,
    softening: float,
) -> np.ndarray:
    """Broadcast positions via ray.put and assemble parallel chunk accelerations."""
    pos_ref = ray.put(np.ascontiguousarray(positions, dtype=np.float64))
    refs = [
        compute_accel_chunk.remote(pos_ref, mass_ref, start, end, g_const, softening)
        for start, end in bounds
        if end > start
    ]
    chunks = ray.get(refs)
    return np.vstack(chunks)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Ray distributed N-body gravity simulation.")
    parser.add_argument("--input", type=str, default=None, help="Optional .npz input file")
    parser.add_argument("--n", type=int, default=240, help="Number of bodies if --input is omitted")
    parser.add_argument("--seed", type=int, default=42, help="Random seed if --input is omitted")
    parser.add_argument("--steps", type=int, default=100, help="Number of integration steps")
    parser.add_argument("--dt", type=float, default=0.005, help="Time step size")
    parser.add_argument("--G", type=float, default=1.0, dest="g_const", help="Gravitational constant")
    parser.add_argument("--softening", type=float, default=0.05, help="Plummer softening parameter")
    parser.add_argument("--workers", type=int, default=10, help="Number of parallel task partitions per step")
    parser.add_argument(
        "--warmup",
        action="store_true",
        help="Pre-warm Ray worker processes before starting the timer",
    )
    parser.add_argument(
        "--energy-every",
        type=int,
        default=0,
        help="Diagnostic energy check every k steps (0 disables inside loop for pure timing)",
    )
    parser.add_argument("--out", type=str, default=None, help="Optional .npz output path")
    args = parser.parse_args(argv)

    if args.input:
        pos, vel, mass = load_state(args.input)
    else:
        pos, vel, mass = generate_initial_conditions(n_bodies=args.n, seed=args.seed)

    n_bodies = int(pos.shape[0])
    connect()

    try:
        if args.warmup:
            ray.get([_warmup_worker.remote() for _ in range(args.workers)])

        mass_ref = ray.put(np.ascontiguousarray(mass, dtype=np.float64))
        bounds = rank_bounds(n_bodies, args.workers)

        if args.energy_every > 0:
            e0, _, _ = compute_energy(pos, vel, mass, g_const=args.g_const, softening=args.softening)
            energy_steps = [0]
            energy_totals = [e0]
        else:
            e0 = None
            energy_steps = []
            energy_totals = []

        # Initial acceleration at t=0 (excluded from per-step benchmark loop).
        acc = compute_accelerations_ray(pos, mass_ref, bounds, args.g_const, args.softening)

        t_start = time.perf_counter()
        for step in range(1, args.steps + 1):
            pos = advance_positions(pos, vel, acc, args.dt)
            next_acc = compute_accelerations_ray(pos, mass_ref, bounds, args.g_const, args.softening)
            vel = advance_velocities(vel, acc, next_acc, args.dt)
            acc = next_acc

            if args.energy_every > 0 and (step % args.energy_every == 0 or step == args.steps):
                e_cur, _, _ = compute_energy(pos, vel, mass, g_const=args.g_const, softening=args.softening)
                energy_steps.append(step)
                energy_totals.append(e_cur)

        elapsed_s = time.perf_counter() - t_start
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
                pos,
                vel,
                mass,
                elapsed_s=elapsed_s,
                ms_per_step=ms_per_step,
                workers=args.workers,
                mode="ray",
                **extra,
            )

        print(
            f"[ray P={args.workers}] N={n_bodies} steps={args.steps} dt={args.dt} "
            f"elapsed={elapsed_s:.4f}s ({ms_per_step:.3f} ms/step){drift_str}",
            flush=True,
        )
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
