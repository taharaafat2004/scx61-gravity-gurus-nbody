"""Softened Newtonian gravity forces and total mechanical energy."""

from __future__ import annotations

from typing import Tuple

import numpy as np


def compute_accelerations_against_block(
    target_positions: np.ndarray,
    source_positions: np.ndarray,
    source_masses: np.ndarray,
    g_const: float = 1.0,
    softening: float = 0.05,
    chunk_size: int = 256,
) -> np.ndarray:
    """Compute gravitational acceleration on target bodies from source bodies.

    Uses chunked NumPy broadcasting to keep memory bounded O(chunk_size * N_src)
    while remaining vectorized. Self-interactions (r_j == r_i) naturally yield
    zero displacement numerator (and are explicitly zeroed when softening == 0).
    """
    n_targets = target_positions.shape[0]
    acc = np.zeros((n_targets, 3), dtype=np.float64)
    if n_targets == 0 or source_positions.shape[0] == 0:
        return acc

    eps2 = float(softening) ** 2

    for start in range(0, n_targets, chunk_size):
        end = min(start + chunk_size, n_targets)
        # diff shape: (chunk, n_source, 3)
        diff = source_positions[None, :, :] - target_positions[start:end, None, :]
        dist2 = np.sum(diff * diff, axis=2) + eps2

        if eps2 == 0.0:
            with np.errstate(divide="ignore", invalid="ignore"):
                inv_r3 = np.where(dist2 > 0.0, dist2 ** (-1.5), 0.0)
        else:
            inv_r3 = dist2 ** (-1.5)

        weights = inv_r3 * source_masses[None, :]
        acc[start:end] = g_const * np.einsum("ij,ijk->ik", weights, diff)

    return acc


def compute_accelerations(
    positions: np.ndarray,
    masses: np.ndarray,
    g_const: float = 1.0,
    softening: float = 0.05,
    chunk_size: int = 256,
) -> np.ndarray:
    """Compute gravitational accelerations for all bodies in a single array."""
    return compute_accelerations_against_block(
        target_positions=positions,
        source_positions=positions,
        source_masses=masses,
        g_const=g_const,
        softening=softening,
        chunk_size=chunk_size,
    )


def compute_energy(
    positions: np.ndarray,
    velocities: np.ndarray,
    masses: np.ndarray,
    g_const: float = 1.0,
    softening: float = 0.05,
    chunk_size: int = 256,
) -> Tuple[float, float, float]:
    """Compute (total_energy, kinetic_energy, potential_energy) for all bodies.

    Potential energy sums unique pairs i < j with softening epsilon:
        U = -G * sum_{i < j} m_i * m_j / sqrt(|r_j - r_i|^2 + eps^2)
    """
    speed2 = np.sum(velocities * velocities, axis=1)
    kinetic = 0.5 * float(np.sum(masses * speed2))

    n_bodies = positions.shape[0]
    eps2 = float(softening) ** 2
    potential = 0.0

    for start in range(0, n_bodies - 1, chunk_size):
        end = min(start + chunk_size, n_bodies - 1)
        # Compute interactions against all bodies j > start, then mask j <= i.
        src_pos = positions[start + 1 :]
        src_mass = masses[start + 1 :]
        diff = src_pos[None, :, :] - positions[start:end, None, :]
        dist = np.sqrt(np.sum(diff * diff, axis=2) + eps2)

        # Row k corresponds to body i = start + k; column c corresponds to j = start + 1 + c.
        # Valid pairs satisfy j > i  <=>  c >= k.
        rows = np.arange(end - start)[:, None]
        cols = np.arange(src_pos.shape[0])[None, :]
        upper_mask = cols >= rows

        inv_dist = np.where(upper_mask & (dist > 0.0), 1.0 / np.where(dist > 0.0, dist, 1.0), 0.0)
        pair_masses = masses[start:end, None] * src_mass[None, :]
        potential -= g_const * float(np.sum(pair_masses * inv_dist))

    return kinetic + potential, kinetic, potential
