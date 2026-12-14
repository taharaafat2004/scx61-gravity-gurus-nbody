"""Plain one-process Python/NumPy N-body serial baseline (oracle)."""

from __future__ import annotations

import argparse
import time
from typing import Dict, List, Optional

import numpy as np

from src.common.ic import generate_initial_conditions, load_state, save_state
from src.common.integrator import velocity_verlet_step_serial
from src.common.physics import compute_accelerations, compute_energy


def run_serial_simulation(
    positions: np.ndarray,
    velocities: np.ndarray,
    masses: np.ndarray,
    steps: int = 100,
    dt: float = 0.005,
    g_const: float = 1.0,
    softening: float = 0.05,
    energy_every: int = 10,
) -> Dict[str, object]:
    """Run Velocity-Verlet N-body simulation on a single process.

    Energy diagnostics are computed only at t=0, every ``energy_every`` steps
    (if > 0), and at t=steps; timing excludes initial energy calculation.
    """
    pos = np.array(positions, dtype=np.float64, copy=True)
    vel = np.array(velocities, dtype=np.float64, copy=True)
    mass = np.array(masses, dtype=np.float64, copy=True)

    e0, k0, u0 = compute_energy(pos, vel, mass, g_const=g_const, softening=softening)
    energy_steps: List[int] = [0]
    energy_totals: List[float] = [e0]

    acc = compute_accelerations(pos, mass, g_const=g_const, softening=softening)

    t_start = time.perf_counter()
    for step in range(1, steps + 1):
        pos, vel, acc = velocity_verlet_step_serial(
            pos, vel, mass, acc, dt=dt, g_const=g_const, softening=softening
        )
        if energy_every > 0 and (step % energy_every == 0 or step == steps):
            e_cur, _, _ = compute_energy(pos, vel, mass, g_const=g_const, softening=softening)
            energy_steps.append(step)
            energy_totals.append(e_cur)
    elapsed_s = time.perf_counter() - t_start

    e_final, k_final, u_final = compute_energy(pos, vel, mass, g_const=g_const, softening=softening)
    if energy_steps[-1] != steps:
        energy_steps.append(steps)
        energy_totals.append(e_final)

    e_arr = np.array(energy_totals, dtype=np.float64)
    max_rel_drift_pct = float(np.max(np.abs(e_arr - e0)) / abs(e0) * 100.0) if e0 != 0.0 else 0.0

    return {
        "positions": pos,
        "velocities": vel,
        "masses": mass,
        "elapsed_s": elapsed_s,
        "ms_per_step": (elapsed_s / steps) * 1000.0 if steps > 0 else 0.0,
        "e0": e0,
        "e_final": e_final,
        "k0": k0,
        "u0": u0,
        "k_final": k_final,
        "u_final": u_final,
        "max_rel_drift_pct": max_rel_drift_pct,
        "energy_steps": np.array(energy_steps, dtype=np.int64),
        "energy_totals": e_arr,
    }


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Serial N-body gravity simulation (Velocity-Verlet).")
    parser.add_argument("--input", type=str, default=None, help="Optional .npz input file")
    parser.add_argument("--n", type=int, default=240, help="Number of bodies if --input is omitted")
    parser.add_argument("--seed", type=int, default=42, help="Seed if --input is omitted")
    parser.add_argument("--steps", type=int, default=100, help="Number of integration steps")
    parser.add_argument("--dt", type=float, default=0.005, help="Time step size")
    parser.add_argument("--G", type=float, default=1.0, dest="g_const", help="Gravitational constant")
    parser.add_argument("--softening", type=float, default=0.05, help="Plummer softening parameter epsilon")
    parser.add_argument("--energy-every", type=int, default=10, help="Record energy every k steps (0=start/end only)")
    parser.add_argument("--out", type=str, default=None, help="Optional .npz output path for final state")
    args = parser.parse_args(argv)

    if args.steps < 1:
        parser.error("--steps must be at least 1")
    if args.dt <= 0:
        parser.error("--dt must be positive")
    if args.softening < 0:
        parser.error("--softening cannot be negative")

    if args.input:
        pos, vel, mass = load_state(args.input)
    else:
        pos, vel, mass = generate_initial_conditions(n_bodies=args.n, seed=args.seed)

    result = run_serial_simulation(
        positions=pos,
        velocities=vel,
        masses=mass,
        steps=args.steps,
        dt=args.dt,
        g_const=args.g_const,
        softening=args.softening,
        energy_every=args.energy_every,
    )

    if args.out:
        save_state(
            args.out,
            result["positions"],
            result["velocities"],
            result["masses"],
            elapsed_s=result["elapsed_s"],
            ms_per_step=result["ms_per_step"],
            e0=result["e0"],
            e_final=result["e_final"],
            max_rel_drift_pct=result["max_rel_drift_pct"],
            energy_steps=result["energy_steps"],
            energy_totals=result["energy_totals"],
        )

    n_bodies = pos.shape[0]
    print(
        f"[serial] N={n_bodies} steps={args.steps} dt={args.dt} eps={args.softening} "
        f"elapsed={result['elapsed_s']:.4f}s ({result['ms_per_step']:.3f} ms/step) "
        f"E0={result['e0']:.6f} Ef={result['e_final']:.6f} "
        f"max_drift={result['max_rel_drift_pct']:.6f}%"
    )


if __name__ == "__main__":
    main()
