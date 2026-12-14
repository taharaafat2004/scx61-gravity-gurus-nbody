"""Numerical correctness and energy-conservation verification.

Verifies Serial oracle vs. MPI Allgatherv, MPI Ring Sendrecv, and Ray.

Run inside node0 (via `make test`):
    PYTHONPATH=/home/student/work python3 -m tests.test_correctness
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Tuple

import numpy as np

from src.common.ic import generate_initial_conditions, load_state, save_state
from src.serial.nbody_serial import run_serial_simulation

RTOL = 1e-10
ATOL = 1e-12
MAX_DRIFT_PCT = 0.05


def build_command(
    mode: str,
    workers: int,
    in_path: Path,
    out_path: Path,
    steps: int,
    dt: float,
    softening: float,
) -> List[str]:
    """Build subprocess command for MPI (allgather/ring) or Ray."""
    if mode in ("allgather", "ring"):
        return [
            "mpirun",
            "--hostfile",
            "hostfile",
            "-n",
            str(workers),
            "python3",
            "-m",
            "src.distributed.nbody_mpi",
            "--input",
            str(in_path),
            "--steps",
            str(steps),
            "--dt",
            str(dt),
            "--softening",
            str(softening),
            "--mode",
            mode,
            "--energy-every",
            "10",
            "--out",
            str(out_path),
        ]
    if mode == "ray":
        return [
            "python3",
            "-m",
            "src.distributed.nbody_ray",
            "--input",
            str(in_path),
            "--steps",
            str(steps),
            "--dt",
            str(dt),
            "--softening",
            str(softening),
            "--workers",
            str(workers),
            "--energy-every",
            "10",
            "--out",
            str(out_path),
        ]
    raise ValueError(f"Unknown mode: {mode}")


def run_case(
    mode: str,
    workers: int,
    n_bodies: int,
    steps: int,
    dt: float,
    softening: float,
    seed: int,
    rtol: float,
    atol: float,
) -> Tuple[bool, float, float, float]:
    """Run serial oracle and distributed mode on identical inputs; compare outputs."""
    pos0, vel0, mass0 = generate_initial_conditions(n_bodies=n_bodies, seed=seed)
    serial_res = run_serial_simulation(
        positions=pos0,
        velocities=vel0,
        masses=mass0,
        steps=steps,
        dt=dt,
        softening=softening,
        energy_every=10,
    )

    with tempfile.TemporaryDirectory(prefix="nbody_test_") as tmpdir:
        in_path = Path(tmpdir) / "input.npz"
        out_path = Path(tmpdir) / f"{mode}_p{workers}.npz"
        save_state(in_path, pos0, vel0, mass0, seed=seed, n_bodies=n_bodies)

        cmd = build_command(mode, workers, in_path, out_path, steps, dt, softening)
        env = os.environ.copy()
        env["PYTHONPATH"] = "/home/student/work"
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=90)
        if proc.returncode != 0:
            print(f"[FAIL] {mode} P={workers} N={n_bodies} exited {proc.returncode}")
            print(proc.stdout)
            print(proc.stderr)
            return False, float("inf"), float("inf"), float("inf")

        dist_pos, dist_vel, _ = load_state(out_path)
        with np.load(out_path) as d:
            dist_drift = float(d["max_rel_drift_pct"])

    pos_ok = np.allclose(serial_res["positions"], dist_pos, rtol=rtol, atol=atol)
    vel_ok = np.allclose(serial_res["velocities"], dist_vel, rtol=rtol, atol=atol)
    drift_ok = dist_drift <= MAX_DRIFT_PCT

    max_pos_diff = float(np.max(np.abs(serial_res["positions"] - dist_pos)))
    max_vel_diff = float(np.max(np.abs(serial_res["velocities"] - dist_vel)))

    passed = bool(pos_ok and vel_ok and drift_ok)
    return passed, max_pos_diff, max_vel_diff, dist_drift


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify distributed N-body matches serial oracle.")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["allgather", "ring", "ray"],
        help="Modes to verify (allgather, ring, ray)",
    )
    parser.add_argument("--steps", type=int, default=60, help="Integration steps per test case")
    parser.add_argument("--dt", type=float, default=0.005, help="Time step size")
    parser.add_argument("--softening", type=float, default=0.05, help="Softening epsilon")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--rtol", type=float, default=RTOL, help="Relative tolerance")
    parser.add_argument("--atol", type=float, default=ATOL, help="Absolute tolerance")
    args = parser.parse_args()

    # Include divisible N=240 across P={2,4,6,10} and uneven N=103 across P=6.
    cases: List[Tuple[int, int]] = [(2, 240), (4, 240), (6, 240), (10, 240), (6, 103)]

    print(f"Tolerance: rtol={args.rtol:.1e}, atol={args.atol:.1e}, max_drift<={MAX_DRIFT_PCT:.3f}%")
    print(f"{'mode':<10} {'P':>3} {'N':>5} {'max|dr|':>12} {'max|dv|':>12} {'drift%':>10} {'status':>8}")
    print("-" * 66)

    all_passed = True
    for mode in args.modes:
        for workers, n_bodies in cases:
            ok, dr, dv, drift = run_case(
                mode=mode,
                workers=workers,
                n_bodies=n_bodies,
                steps=args.steps,
                dt=args.dt,
                softening=args.softening,
                seed=args.seed,
                rtol=args.rtol,
                atol=args.atol,
            )
            status = "PASS" if ok else "FAIL"
            all_passed = all_passed and ok
            print(f"{mode:<10} {workers:>3} {n_bodies:>5} {dr:12.3e} {dv:12.3e} {drift:9.5f}% {status:>8}")

    if not all_passed:
        print("FAIL")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
