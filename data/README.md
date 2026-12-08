# Simulation Input Data

This project uses a deterministic, seeded 3D particle generator (`src/common/ic.py`) so serial, `Allgatherv`, and Ring `Sendrecv` runs start from bit-identical initial conditions.

## Offline Sample (`data/sample/`)
- **File:** `data/sample/sample_n240_seed42.npz` (< 5 MB; works offline for `make run`)
- **Bodies:** `N = 240` (divisible by 1, 2, 4, and 6)
- **Seed:** `42` (`numpy.random.default_rng(42)`)
- **Schema (`.npz` arrays):**
  - `positions`: `float64` array of shape `(N, 3)` sampled uniformly inside unit sphere ($R = 1.0$)
  - `velocities`: `float64` array of shape `(N, 3)` zero-mean Gaussian ($\sigma = 0.25$)
  - `masses`: `float64` array of shape `(N,)` equal masses summing to $M = 1.0$

## Regenerate Sample
```bash
bash data/download.sh
```

## License / Source
Synthetic initial conditions generated deterministically in-repo by `src/common/ic.py` (no external download or license restrictions).
