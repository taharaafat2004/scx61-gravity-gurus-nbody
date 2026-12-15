"""Generate docs/speedup.png, docs/extension_time_vs_n.png, and docs/energy_drift.png.

Uses matplotlib when installed on the host, or falls back to Pillow (PIL)
inside the Debian course container so `make bench` works everywhere.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def plot_with_matplotlib(rows: List[Dict[str, str]], trace_path: Path, docs_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {
        "serial": "#4b5563",
        "allgather": "#2563eb",
        "ring": "#dc2626",
        "ray": "#16a34a",
    }
    labels = {
        "serial": "Serial",
        "allgather": "MPI Allgatherv",
        "ring": "MPI Ring Sendrecv",
        "ray": "Ray",
    }

    # 1) docs/speedup.png
    scaling = [r for r in rows if r["suite"] == "scaling" and r["mode"] != "serial"]
    workers_all = sorted({int(r["workers"]) for r in scaling})
    n_scaling = scaling[0]["n_bodies"] if scaling else "2400"

    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.plot(workers_all, workers_all, "--", color="#9ca3af", linewidth=1.8, label="Ideal Speedup (P)")
    for mode in ("allgather", "ring", "ray"):
        m_rows = sorted([r for r in scaling if r["mode"] == mode], key=lambda x: int(x["workers"]))
        xs = [int(r["workers"]) for r in m_rows]
        ys = [float(r["speedup"]) for r in m_rows]
        ax.plot(xs, ys, marker="o", linewidth=2.2, color=colors[mode], label=labels[mode])

    ax.set_title(f"Strong Scaling Speedup vs. Workers (N={n_scaling}, 5-Node Cluster)")
    ax.set_xlabel("MPI Ranks / Ray Workers (P)")
    ax.set_ylabel("Speedup  T(1) / T(P)")
    ax.set_xticks(workers_all)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(docs_dir / "speedup.png")
    plt.close(fig)

    # 2) docs/extension_time_vs_n.png
    nsweep = [r for r in rows if r["suite"] == "nsweep"]
    p_fixed = next((r["workers"] for r in nsweep if r["mode"] != "serial"), "10")
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    for mode in ("serial", "allgather", "ring", "ray"):
        m_rows = sorted([r for r in nsweep if r["mode"] == mode], key=lambda x: int(x["n_bodies"]))
        xs = [int(r["n_bodies"]) for r in m_rows]
        ys = [float(r["ms_per_step"]) for r in m_rows]
        style = "-." if mode == "serial" else "-"
        ax.plot(xs, ys, linestyle=style, marker="o", linewidth=2.2, color=colors[mode], label=labels[mode])

    ax.set_title(f"Time per Step vs. Number of Bodies N (Distributed at P={p_fixed})")
    ax.set_xlabel("Number of Bodies (N)")
    ax.set_ylabel("Median Time per Step (ms/step)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(docs_dir / "extension_time_vs_n.png")
    plt.close(fig)

    # 3) docs/energy_drift.png
    if trace_path.exists():
        with np.load(trace_path) as d:
            steps = d["steps"]
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), dpi=150, sharex=True)
            for key, mode in [("serial_E", "serial"), ("allgather_E", "allgather"), ("ring_E", "ring"), ("ray_E", "ray")]:
                if key in d:
                    e = d[key]
                    drift = np.abs(e - e[0]) / abs(e[0]) * 100.0
                    ax1.plot(steps, e, linewidth=1.8, color=colors[mode], label=labels[mode])
                    ax2.plot(steps, drift, linewidth=1.8, color=colors[mode], label=labels[mode])

            ax1.set_title("Total Mechanical Energy & Relative Drift (N=240, 200 Velocity-Verlet Steps)")
            ax1.set_ylabel("Total Energy E = K + U")
            ax1.grid(True, linestyle=":", alpha=0.6)
            ax1.legend()

            ax2.set_xlabel("Simulation Step")
            ax2.set_ylabel("Relative Drift |E(t)-E(0)|/|E(0)| (%)")
            ax2.grid(True, linestyle=":", alpha=0.6)
            fig.tight_layout()
            fig.savefig(docs_dir / "energy_drift.png")
            plt.close(fig)


def _pil_draw_chart(
    out_path: Path,
    title: str,
    xlabel: str,
    ylabel: str,
    series: List[Tuple[str, Tuple[int, int, int], List[float], List[float]]],
) -> None:
    from PIL import Image, ImageDraw, ImageFont

    w, h = 960, 600
    pad_l, pad_r, pad_t, pad_b = 95, 40, 65, 85
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    all_x = [x for _, _, xs, _ in series for x in xs]
    all_y = [y for _, _, _, ys in series for y in ys]
    xmin, xmax = min(all_x), max(all_x)
    ymin, ymax = 0.0, max(all_y) * 1.1 if max(all_y) > 0 else 1.0
    if xmax == xmin:
        xmax += 1.0

    def px(x: float) -> float:
        return pad_l + (x - xmin) / (xmax - xmin) * (w - pad_l - pad_r)

    def py(y: float) -> float:
        return h - pad_b - (y - ymin) / (ymax - ymin) * (h - pad_t - pad_b)

    # Grid & axes
    for k in range(6):
        yv = ymin + k * (ymax - ymin) / 5.0
        yy = py(yv)
        draw.line([(pad_l, yy), (w - pad_r, yy)], fill=(230, 230, 230), width=1)
        draw.text((15, yy - 6), f"{yv:.2f}", fill=(60, 60, 60), font=font)

    for xv in sorted(set(all_x)):
        xx = px(xv)
        draw.line([(xx, pad_t), (xx, h - pad_b)], fill=(235, 235, 235), width=1)
        draw.text((xx - 10, h - pad_b + 10), f"{int(xv)}", fill=(60, 60, 60), font=font)

    draw.rectangle([(pad_l, pad_t), (w - pad_r, h - pad_b)], outline=(80, 80, 80), width=2)
    draw.text((pad_l, 20), title, fill=(20, 20, 20), font=font)
    draw.text((w // 2 - 60, h - 35), xlabel, fill=(20, 20, 20), font=font)
    draw.text((10, 40), ylabel, fill=(20, 20, 20), font=font)

    # Series & legend
    lx, ly = pad_l + 15, pad_t + 12
    for name, color, xs, ys in series:
        pts = [(px(x), py(y)) for x, y in zip(xs, ys)]
        if len(pts) >= 2:
            draw.line(pts, fill=color, width=3)
        for x, y in pts:
            draw.ellipse([(x - 4, y - 4), (x + 4, y + 4)], fill=color)
        draw.rectangle([(lx, ly), (lx + 14, ly + 10)], fill=color)
        draw.text((lx + 20, ly - 1), name, fill=(20, 20, 20), font=font)
        ly += 18

    img.save(out_path)


def plot_with_pil(rows: List[Dict[str, str]], trace_path: Path, docs_dir: Path) -> None:
    colors = {
        "ideal": (156, 163, 175),
        "serial": (75, 85, 99),
        "allgather": (37, 99, 235),
        "ring": (220, 38, 38),
        "ray": (22, 163, 74),
    }
    scaling = [r for r in rows if r["suite"] == "scaling" and r["mode"] != "serial"]
    workers_all = sorted({int(r["workers"]) for r in scaling})
    sp_series: List[Tuple[str, Tuple[int, int, int], List[float], List[float]]] = [
        ("Ideal (P)", colors["ideal"], [float(w) for w in workers_all], [float(w) for w in workers_all])
    ]
    for mode in ("allgather", "ring", "ray"):
        m_rows = sorted([r for r in scaling if r["mode"] == mode], key=lambda x: int(x["workers"]))
        sp_series.append((mode, colors[mode], [float(r["workers"]) for r in m_rows], [float(r["speedup"]) for r in m_rows]))
    _pil_draw_chart(docs_dir / "speedup.png", "Strong Scaling Speedup vs. Workers", "Workers (P)", "Speedup", sp_series)

    nsweep = [r for r in rows if r["suite"] == "nsweep"]
    ns_series = []
    for mode in ("serial", "allgather", "ring", "ray"):
        m_rows = sorted([r for r in nsweep if r["mode"] == mode], key=lambda x: int(x["n_bodies"]))
        ns_series.append((mode, colors[mode], [float(r["n_bodies"]) for r in m_rows], [float(r["ms_per_step"]) for r in m_rows]))
    _pil_draw_chart(docs_dir / "extension_time_vs_n.png", "Time per Step vs. Bodies (N)", "Bodies (N)", "ms/step", ns_series)

    if trace_path.exists():
        with np.load(trace_path) as d:
            steps = [float(s) for s in d["steps"]]
            en_series = []
            for key, mode in [("serial_E", "serial"), ("allgather_E", "allgather"), ("ring_E", "ring"), ("ray_E", "ray")]:
                if key in d:
                    e = d[key]
                    drift = [float(abs(val - e[0]) / abs(e[0]) * 100.0) for val in e]
                    en_series.append((mode, colors[mode], steps, drift))
            _pil_draw_chart(docs_dir / "energy_drift.png", "Relative Energy Drift (%)", "Step", "Drift (%)", en_series)


def main() -> None:
    rows = load_csv(Path("benchmarks/results.csv"))
    trace_path = Path("benchmarks/energy_trace.npz")
    docs_dir = Path("docs")
    docs_dir.mkdir(parents=True, exist_ok=True)

    try:
        plot_with_matplotlib(rows, trace_path, docs_dir)
        print("Generated charts using matplotlib.")
    except ImportError:
        plot_with_pil(rows, trace_path, docs_dir)
        print("Generated charts using Pillow fallback.")


if __name__ == "__main__":
    main()
