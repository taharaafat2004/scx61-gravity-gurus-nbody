
import numpy as np
from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

def generate_initial_conditions(
    n_bodies,
    seed=42,
    mass_range=(1.0, 10.0),
    position_range=(-100.0, 100.0),
    velocity_range=(-1.0, 1.0)
):
    """
    Generate initial conditions for N-body simulation.

    Returns:
        masses: (N,)
        positions: (N, 3)
        velocities: (N, 3)
    """

    if not isinstance(n_bodies, (int, np.integer)) or isinstance(n_bodies, (bool, np.bool_)) or n_bodies <= 0:
        raise ValueError("n_bodies must be a positive integer")

    if mass_range[0] <= 0 or mass_range[0] > mass_range[1]:
        raise ValueError("Invalid mass range")

    if position_range[0] > position_range[1]:
        raise ValueError("Invalid position range")

    if velocity_range[0] > velocity_range[1]:
        raise ValueError("Invalid velocity range")

    # Create reproducible random generator
    rng = np.random.default_rng(seed)

    # Generate masses
    masses = rng.uniform(
        mass_range[0],
        mass_range[1],
        size=n_bodies
    )

    # Generate 3D positions
    positions = rng.uniform(
        position_range[0],
        position_range[1],
        size=(n_bodies, 3)
    )

    # Generate 3D velocities
    velocities = rng.uniform(
        velocity_range[0],
        velocity_range[1],
        size=(n_bodies, 3)
    )

    return masses, positions, velocities

def save_initial_conditions(
    masses,
    positions,
    velocities,
    filename="initial_conditions.npz"
):
    """Save initial conditions to a compressed file."""

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    file_path = DATA_DIR / filename

    np.savez_compressed(
        file_path,
        masses=masses,
        positions=positions,
        velocities=velocities
    )

    return file_path

def load_initial_conditions(
    filename="initial_conditions.npz"
):
    """Load initial conditions from a saved file."""

    file_path = DATA_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    with np.load(file_path, allow_pickle=False) as data:
        masses = data["masses"]
        positions = data["positions"]
        velocities = data["velocities"]

    return masses, positions, velocities