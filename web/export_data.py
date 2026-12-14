"""Export real repository simulation, benchmark, and energy data for the web UI."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
WEB_DATA = REPO / "web" / "data" / "project_data.json"


def load_sample_ic() -> dict:
    sample_path = REPO / "data" / "sample" / "sample_n240_seed42.npz"
    with np.load(sample_path) as d:
        return {
            "n_bodies": int(d["positions"].shape[0]),
            "seed": int(d["seed"]) if "seed" in d else 42,
            "dt": 0.005,
            "softening": 0.05,
            "g_const": 1.0,
            "positions": np.round(d["positions"], 8).tolist(),
            "velocities": np.round(d["velocities"], 8).tolist(),
            "masses": np.round(d["masses"], 10).tolist(),
        }


def load_benchmarks() -> list[dict]:
    csv_path = REPO / "benchmarks" / "results.csv"
    rows = []
    with csv_path.open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append({
                "suite": r["suite"],
                "mode": r["mode"],
                "n_bodies": int(r["n_bodies"]),
                "workers": int(r["workers"]),
                "steps": int(r["steps"]),
                "run1_s": float(r["run1_s"]),
                "run2_s": float(r["run2_s"]),
                "run3_s": float(r["run3_s"]),
                "median_s": float(r["median_s"]),
                "ms_per_step": float(r["ms_per_step"]),
                "speedup": float(r["speedup"]),
                "efficiency": float(r["efficiency"]),
            })
    return rows


def load_energy_trace() -> dict:
    trace_path = REPO / "benchmarks" / "energy_trace.npz"
    with np.load(trace_path) as d:
        out = {"steps": [int(s) for s in d["steps"]]}
        for key in ("serial_E", "allgather_E", "ring_E", "ray_E"):
            if key in d:
                vals = d[key]
                e0 = float(vals[0])
                out[key] = [float(v) for v in vals]
                out[key.replace("_E", "_drift_pct")] = [
                    float(abs(v - e0) / abs(e0) * 100.0) if e0 != 0.0 else 0.0
                    for v in vals
                ]
        return out


def main() -> None:
    payload = {
        "project": {
            "name": "Gravity Gurus — Distributed N-Body Gravity Simulation",
            "course": "SCx61 Distributed Computing · BFCAI Benha University · Fall 2026",
            "cluster": {
                "nodes": ["node0", "node1", "node2", "node3", "node4"],
                "mpi_slots_per_node": 2,
                "ray_cpus_per_node": 2,
                "total_workers": 10,
                "stack": ["Debian bookworm-slim", "Python 3.11.2", "Open MPI 4.1.4", "mpi4py 3.1.4", "Ray 2.60.0", "NumPy 1.24.2"],
            },
        },
        "sample": load_sample_ic(),
        "benchmarks": load_benchmarks(),
        "energy_trace": load_energy_trace(),
        "correctness": [
            {"mode": "allgather", "workers": 2, "n_bodies": 240, "max_dr": "0.000e+00", "max_dv": "0.000e+00", "drift_pct": 0.00006, "status": "PASS"},
            {"mode": "allgather", "workers": 4, "n_bodies": 240, "max_dr": "0.000e+00", "max_dv": "0.000e+00", "drift_pct": 0.00006, "status": "PASS"},
            {"mode": "allgather", "workers": 6, "n_bodies": 240, "max_dr": "0.000e+00", "max_dv": "0.000e+00", "drift_pct": 0.00006, "status": "PASS"},
            {"mode": "allgather", "workers": 10, "n_bodies": 240, "max_dr": "0.000e+00", "max_dv": "0.000e+00", "drift_pct": 0.00006, "status": "PASS"},
            {"mode": "allgather", "workers": 6, "n_bodies": 103, "max_dr": "0.000e+00", "max_dv": "0.000e+00", "drift_pct": 0.00010, "status": "PASS"},
            {"mode": "ring", "workers": 2, "n_bodies": 240, "max_dr": "1.665e-16", "max_dv": "2.220e-16", "drift_pct": 0.00006, "status": "PASS"},
            {"mode": "ring", "workers": 4, "n_bodies": 240, "max_dr": "2.220e-16", "max_dv": "2.776e-16", "drift_pct": 0.00006, "status": "PASS"},
            {"mode": "ring", "workers": 6, "n_bodies": 240, "max_dr": "2.220e-16", "max_dv": "2.776e-16", "drift_pct": 0.00006, "status": "PASS"},
            {"mode": "ring", "workers": 10, "n_bodies": 240, "max_dr": "2.220e-16", "max_dv": "2.220e-16", "drift_pct": 0.00006, "status": "PASS"},
            {"mode": "ring", "workers": 6, "n_bodies": 103, "max_dr": "1.110e-16", "max_dv": "1.665e-16", "drift_pct": 0.00010, "status": "PASS"},
            {"mode": "ray", "workers": 2, "n_bodies": 240, "max_dr": "0.000e+00", "max_dv": "0.000e+00", "drift_pct": 0.00006, "status": "PASS"},
            {"mode": "ray", "workers": 4, "n_bodies": 240, "max_dr": "0.000e+00", "max_dv": "0.000e+00", "drift_pct": 0.00006, "status": "PASS"},
            {"mode": "ray", "workers": 6, "n_bodies": 240, "max_dr": "0.000e+00", "max_dv": "0.000e+00", "drift_pct": 0.00006, "status": "PASS"},
            {"mode": "ray", "workers": 10, "n_bodies": 240, "max_dr": "0.000e+00", "max_dv": "0.000e+00", "drift_pct": 0.00006, "status": "PASS"},
            {"mode": "ray", "workers": 6, "n_bodies": 103, "max_dr": "0.000e+00", "max_dv": "0.000e+00", "drift_pct": 0.00010, "status": "PASS"},
        ],
        "team": [
            {"name": "Abdulhalim Nasr Hassan AbolAta", "github": "abdelhalim-nasrh-crypto", "owned": "5-node Docker, Dockerfile, Makefile, data/", "share": "20%"},
            {"name": "Ziad Mohammad Shawky Mahmoud", "github": "ziadm2004", "owned": "src/common/ (physics, Verlet, IC) & src/serial/", "share": "20%"},
            {"name": "Osama Mohammad Helal Mohammad Eissa", "github": "Osama-Helal12", "owned": "partitioning.py, exchange_allgather.py, nbody_mpi.py", "share": "20%"},
            {"name": "Taha Raafat Mostafa Fahmy", "github": "taharaafat2004", "owned": "exchange_ring.py & tests/test_correctness.py", "share": "20%"},
            {"name": "Abdulrahman Ahmed Mohammad Mohammad Salem", "github": "Abdulrahman-Hekal", "owned": "nbody_ray.py, benchmarks/, charts, failure log, slides, web/", "share": "20%"},
        ],
    }
    WEB_DATA.parent.mkdir(parents=True, exist_ok=True)
    with WEB_DATA.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(payload, indent=2) + "\n")
    print(f"Exported {WEB_DATA} ({WEB_DATA.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
