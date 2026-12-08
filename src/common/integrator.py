"""Velocity-Verlet time integration helpers."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from src.common.physics import compute_accelerations


def advance_positions(
    positions: np.ndarray,
    velocities: np.ndarray,
    accelerations: np.ndarray,
    dt: float,
) -> np.ndarray:
    """First half-step update of Velocity-Verlet: r(t + dt)."""
    return positions + velocities * dt + 0.5 * accelerations * (dt * dt)


def advance_velocities(
    velocities: np.ndarray,
    accel_old: np.ndarray,
    accel_new: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Second half-step update of Velocity-Verlet: v(t + dt)."""
    return velocities + 0.5 * (accel_old + accel_new) * dt


def velocity_verlet_step_serial(
    positions: np.ndarray,
    velocities: np.ndarray,
    masses: np.ndarray,
    accelerations: np.ndarray,
    dt: float,
    g_const: float = 1.0,
    softening: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Execute one complete serial Velocity-Verlet integration step."""
    next_positions = advance_positions(positions, velocities, accelerations, dt)
    next_accelerations = compute_accelerations(
        next_positions,
        masses,
        g_const=g_const,
        softening=softening,
    )
    next_velocities = advance_velocities(velocities, accelerations, next_accelerations, dt)
    return next_positions, next_velocities, next_accelerations
