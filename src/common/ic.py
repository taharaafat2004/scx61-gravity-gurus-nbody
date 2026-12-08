"""Deterministic initial condition generator and I/O helpers for N-body."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np


def generate_initial_conditions(
    n_bodies: int,
    seed: int = 42,
    total_mass: float = 1.0,
    radius: float = 1.0,
    vel_scale: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate reproducible 3D positions, velocities, and masses.

    Particles are sampled uniformly inside a sphere of given radius with
    zero-mean velocities and equal masses summing to ``total_mass``.
    """
    if n_bodies <= 0:
        raise ValueError(f"n_bodies must be positive, got {n_bodies}")

    rng = np.random.default_rng(seed)

    # Sample uniformly in volume inside a sphere of radius `radius`.
    directions = rng.normal(size=(n_bodies, 3))
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    unit_dirs = directions / norms
    radii = radius * np.cbrt(rng.random((n_bodies, 1)))
    positions = (unit_dirs * radii).astype(np.float64)

    velocities = rng.normal(loc=0.0, scale=vel_scale, size=(n_bodies, 3)).astype(np.float64)
    velocities -= velocities.mean(axis=0, keepdims=True)

    masses = np.full(n_bodies, total_mass / n_bodies, dtype=np.float64)
    return positions, velocities, masses


def save_state(
    path: str | Path,
    positions: np.ndarray,
    velocities: np.ndarray,
    masses: np.ndarray,
    **metadata: float | int | str,
) -> None:
    """Save particle state arrays and optional scalar metadata to an .npz file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        positions=np.asarray(positions, dtype=np.float64),
        velocities=np.asarray(velocities, dtype=np.float64),
        masses=np.asarray(masses, dtype=np.float64),
        **metadata,
    )


def load_state(path: str | Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load particle positions, velocities, and masses from an .npz file."""
    with np.load(path) as data:
        positions = np.array(data["positions"], dtype=np.float64, copy=True)
        velocities = np.array(data["velocities"], dtype=np.float64, copy=True)
        masses = np.array(data["masses"], dtype=np.float64, copy=True)
    return positions, velocities, masses


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate seeded N-body initial conditions.")
    parser.add_argument("--n", type=int, default=240, help="Number of bodies (default: 240)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--out", type=str, default="data/sample/sample_n240_seed42.npz", help="Output .npz path")
    args = parser.parse_args()

    pos, vel, mass = generate_initial_conditions(n_bodies=args.n, seed=args.seed)
    save_state(args.out, pos, vel, mass, seed=args.seed, n_bodies=args.n)
    size_kb = Path(args.out).stat().st_size / 1024.0
    print(f"Generated {args.out}: N={args.n}, seed={args.seed}, size={size_kb:.2f} KB")


if __name__ == "__main__":
    main()
