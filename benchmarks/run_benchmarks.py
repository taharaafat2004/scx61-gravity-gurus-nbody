"""Automated benchmark runner for Serial, MPI Allgatherv, MPI Ring, and Ray.

Produces:
  - benchmarks/results.csv (raw runs + medians + speedup + efficiency)
  - benchmarks/energy_trace.npz (200-step energy conservation trace for plotting)
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import statistics
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from src.common.ic import generate_initial_conditions, save_state
from src.serial.nbody_serial import run_serial_simulation

ELAPSED_RE = re.compile(r"elapsed=([0-9]+\.[0-9]+)s\s+\(([0-9]+\.[0-9]+)\s+ms/step\)")


def run_once(
    mode: str,
    workers: int,
    input_path: Path,
    steps: int,
    dt: float,
    softening: float,
) -> Tuple[float, float]:
    """Execute one untimed-diagnostic benchmark run and return (elapsed_s, ms_per_step)."""
    env = os.environ.copy()
    env["PYTHONPATH"] = "/home/student/work"

    if mode == "serial":
        cmd = [
            "python3",
            "-m",
            "src.serial.nbody_serial",
            "--input",
            str(input_path),
            "--steps",
            str(steps),
            "--dt",
            str(dt),
            "--softening",
            str(softening),
            "--energy-every",
            "0",
        ]
    elif mode in ("allgather", "ring"):
        cmd = [
            "mpirun",
            "--hostfile",
            "hostfile",
            "-n",
            str(workers),
            "python3",
            "-m",
            "src.distributed.nbody_mpi",
            "--input",
            str(input_path),
            "--steps",
            str(steps),
            "--dt",
            str(dt),
            "--softening",
            str(softening),
            "--mode",
            mode,
            "--energy-every",
            "0",
        ]
    elif mode == "ray":
        cmd = [
            "python3",
            "-m",
            "src.distributed.nbody_ray",
            "--input",
            str(input_path),
            "--steps",
            str(steps),
            "--dt",
            str(dt),
            "--softening",
            str(softening),
            "--workers",
            str(workers),
            "--warmup",
            "--energy-every",
            "0",
        ]
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Benchmark failed ({mode}, P={workers}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    match = ELAPSED_RE.search(proc.stdout)
    if not match:
        raise RuntimeError(f"Could not parse timing from stdout:\n{proc.stdout}")
    return float(match.group(1)), float(match.group(2))


def record_energy_trace(out_path: Path, steps: int = 200, dt: float = 0.005, softening: float = 0.05) -> None:
    """Capture 200-step energy conservation trace for serial and 10-worker modes."""
    n_bodies = 240
    pos0, vel0, mass0 = generate_initial_conditions(n_bodies=n_bodies, seed=42)
    serial_res = run_serial_simulation(
        positions=pos0,
        velocities=vel0,
        masses=mass0,
        steps=steps,
        dt=dt,
        softening=softening,
        energy_every=5,
    )

    with tempfile.TemporaryDirectory(prefix="nbody_energy_") as tmpdir:
        in_path = Path(tmpdir) / "ic.npz"
        save_state(in_path, pos0, vel0, mass0, seed=42, n_bodies=n_bodies)

        traces: Dict[str, np.ndarray] = {
            "steps": serial_res["energy_steps"],
            "serial_E": serial_res["energy_totals"],
        }

        env = os.environ.copy()
        env["PYTHONPATH"] = "/home/student/work"
        for mode in ("allgather", "ring", "ray"):
            mode_out = Path(tmpdir) / f"{mode}.npz"
            if mode in ("allgather", "ring"):
                cmd = [
                    "mpirun", "--hostfile", "hostfile", "-n", "10",
                    "python3", "-m", "src.distributed.nbody_mpi",
                    "--input", str(in_path), "--steps", str(steps),
                    "--dt", str(dt), "--softening", str(softening),
                    "--mode", mode, "--energy-every", "5", "--out", str(mode_out),
                ]
            else:
                cmd = [
                    "python3", "-m", "src.distributed.nbody_ray",
                    "--input", str(in_path), "--steps", str(steps),
                    "--dt", str(dt), "--softening", str(softening),
                    "--workers", "10", "--warmup", "--energy-every", "5", "--out", str(mode_out),
                ]
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
            if proc.returncode != 0:
                raise RuntimeError(f"Energy trace failed for {mode}:\n{proc.stderr}")
            with np.load(mode_out) as d:
                traces[f"{mode}_E"] = np.array(d["energy_totals"], copy=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **traces)
    print(f"Saved energy trace to {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run N-body scaling and extension benchmarks.")
    parser.add_argument("--reps", type=int, default=3, help="Repetitions per configuration (default: 3)")
    parser.add_argument("--steps", type=int, default=10, help="Steps per benchmark run (default: 10)")
    parser.add_argument("--scaling-n", type=int, default=2400, help="N for scaling suite (default: 2400)")
    parser.add_argument("--nsweep-p", type=int, default=10, help="Workers for N-sweep suite (default: 10)")
    parser.add_argument("--out", type=str, default="benchmarks/results.csv", help="Output CSV path")
    args = parser.parse_args()

    dt = 0.005
    softening = 0.05
    worker_counts = [1, 2, 4, 6, 8, 10]
    n_sweep_values = [240, 600, 1200, 2400, 3600]
    dist_modes = ["allgather", "ring", "ray"]

    rows: List[Dict[str, object]] = []

    with tempfile.TemporaryDirectory(prefix="nbody_bench_") as tmpdir:
        tmp = Path(tmpdir)
        ic_paths: Dict[int, Path] = {}
        for n_val in sorted(set([args.scaling_n] + n_sweep_values)):
            pos0, vel0, mass0 = generate_initial_conditions(n_bodies=n_val, seed=42)
            p = tmp / f"ic_n{n_val}.npz"
            save_state(p, pos0, vel0, mass0, seed=42, n_bodies=n_val)
            ic_paths[n_val] = p

        # --- Suite 1: Strong Scaling (fixed N, varying P) ---
        print(f"=== Suite 1: Scaling (N={args.scaling_n}, steps={args.steps}, reps={args.reps}) ===", flush=True)
        serial_runs = [run_once("serial", 1, ic_paths[args.scaling_n], args.steps, dt, softening)[0] for _ in range(args.reps)]
        serial_med = statistics.median(serial_runs)
        rows.append({
            "suite": "scaling",
            "mode": "serial",
            "n_bodies": args.scaling_n,
            "workers": 1,
            "steps": args.steps,
            "run1_s": f"{serial_runs[0]:.4f}",
            "run2_s": f"{serial_runs[1]:.4f}",
            "run3_s": f"{serial_runs[2]:.4f}",
            "median_s": f"{serial_med:.4f}",
            "ms_per_step": f"{(serial_med / args.steps) * 1000.0:.3f}",
            "speedup": "1.000",
            "efficiency": "1.000",
        })
        print(f"  serial    P= 1 N={args.scaling_n} -> median={serial_med:.4f}s ({(serial_med/args.steps)*1000:.2f} ms/step)", flush=True)

        for mode in dist_modes:
            t1_med = None
            for p_workers in worker_counts:
                runs = [run_once(mode, p_workers, ic_paths[args.scaling_n], args.steps, dt, softening)[0] for _ in range(args.reps)]
                med = statistics.median(runs)
                if p_workers == 1:
                    t1_med = med
                speedup = t1_med / med if med > 0 else 0.0
                efficiency = speedup / p_workers
                rows.append({
                    "suite": "scaling",
                    "mode": mode,
                    "n_bodies": args.scaling_n,
                    "workers": p_workers,
                    "steps": args.steps,
                    "run1_s": f"{runs[0]:.4f}",
                    "run2_s": f"{runs[1]:.4f}",
                    "run3_s": f"{runs[2]:.4f}",
                    "median_s": f"{med:.4f}",
                    "ms_per_step": f"{(med / args.steps) * 1000.0:.3f}",
                    "speedup": f"{speedup:.3f}",
                    "efficiency": f"{efficiency:.3f}",
                })
                print(
                    f"  {mode:<9} P={p_workers:>2} N={args.scaling_n} -> median={med:.4f}s "
                    f"({(med/args.steps)*1000:.2f} ms/step) speedup={speedup:.2f}x eff={efficiency:.2f}",
                    flush=True,
                )

        # --- Suite 2: N-Sweep Extension (fixed P, varying N) ---
        print(f"=== Suite 2: N-Sweep (P={args.nsweep_p}, steps={args.steps}, reps={args.reps}) ===", flush=True)
        for n_val in n_sweep_values:
            ser_runs = [run_once("serial", 1, ic_paths[n_val], args.steps, dt, softening)[0] for _ in range(args.reps)]
            ser_med = statistics.median(ser_runs)
            rows.append({
                "suite": "nsweep",
                "mode": "serial",
                "n_bodies": n_val,
                "workers": 1,
                "steps": args.steps,
                "run1_s": f"{ser_runs[0]:.4f}",
                "run2_s": f"{ser_runs[1]:.4f}",
                "run3_s": f"{ser_runs[2]:.4f}",
                "median_s": f"{ser_med:.4f}",
                "ms_per_step": f"{(ser_med / args.steps) * 1000.0:.3f}",
                "speedup": "1.000",
                "efficiency": "1.000",
            })
            print(f"  serial    P= 1 N={n_val:>4} -> median={ser_med:.4f}s ({(ser_med/args.steps)*1000:.2f} ms/step)", flush=True)

            for mode in dist_modes:
                runs = [run_once(mode, args.nsweep_p, ic_paths[n_val], args.steps, dt, softening)[0] for _ in range(args.reps)]
                med = statistics.median(runs)
                sp_vs_ser = ser_med / med if med > 0 else 0.0
                eff_vs_ser = sp_vs_ser / args.nsweep_p
                rows.append({
                    "suite": "nsweep",
                    "mode": mode,
                    "n_bodies": n_val,
                    "workers": args.nsweep_p,
                    "steps": args.steps,
                    "run1_s": f"{runs[0]:.4f}",
                    "run2_s": f"{runs[1]:.4f}",
                    "run3_s": f"{runs[2]:.4f}",
                    "median_s": f"{med:.4f}",
                    "ms_per_step": f"{(med / args.steps) * 1000.0:.3f}",
                    "speedup": f"{sp_vs_ser:.3f}",
                    "efficiency": f"{eff_vs_ser:.3f}",
                })
                print(
                    f"  {mode:<9} P={args.nsweep_p:>2} N={n_val:>4} -> median={med:.4f}s "
                    f"({(med/args.steps)*1000:.2f} ms/step) vs_serial={sp_vs_ser:.2f}x",
                    flush=True,
                )

    out_csv = Path(args.out)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "suite", "mode", "n_bodies", "workers", "steps",
        "run1_s", "run2_s", "run3_s", "median_s", "ms_per_step",
        "speedup", "efficiency",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} benchmark rows to {out_csv}", flush=True)

    record_energy_trace(Path("benchmarks/energy_trace.npz"))


if __name__ == "__main__":
    main()
