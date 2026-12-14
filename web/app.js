/**
 * Gravity Gurus — Interactive N-Body Observatory & Distributed Comparator
 * Driven by real repository data exported to ./data/project_data.json.
 */

const WORKER_STEPS = [1, 2, 4, 6, 8, 10];

const SERIES_META = {
  serial: { label: "Serial", color: "oklch(0.780 0.012 250)", dash: "6 3 2 3", shape: "diamond" },
  allgather: { label: "MPI Allgatherv", color: "oklch(0.700 0.145 235)", dash: "none", shape: "circle" },
  ring: { label: "MPI Ring Sendrecv", color: "oklch(0.710 0.165 40)", dash: "7 3", shape: "square" },
  ray: { label: "Ray", color: "oklch(0.740 0.145 162)", dash: "2 3", shape: "triangle" },
  ideal: { label: "Ideal (P)", color: "oklch(0.560 0.008 330)", dash: "5 4", shape: "none" },
};

const RANK_COLORS = [
  "oklch(0.700 0.145 235)",
  "oklch(0.710 0.165 40)",
  "oklch(0.740 0.145 162)",
  "oklch(0.680 0.165 330)",
  "oklch(0.780 0.145 85)",
  "oklch(0.680 0.140 280)",
  "oklch(0.740 0.130 195)",
  "oklch(0.720 0.155 15)",
  "oklch(0.760 0.135 125)",
  "oklch(0.710 0.125 355)",
];

const state = {
  data: null,
  activeView: "observatory",
  mode: "allgather",
  workers: 10,
  compareN: 2400,
  playing: !window.matchMedia("(prefers-reduced-motion: reduce)").matches,
  stepsPerFrame: 2,
  showTrails: true,
  colorByRank: true,
  showAxes: true,
  commRound: 0,
  frameTick: 0,
  camYaw: 0.45,
  camPitch: 0.35,
  camZoom: 1.0,
  dragging: false,
  lastPointerX: 0,
  lastPointerY: 0,
  sim: null,
};

function formatBytes(bytes) {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${Math.round(bytes)} B`;
}

function splitCounts(total, size) {
  const base = Math.floor(total / size);
  const extra = total % size;
  const counts = [];
  for (let r = 0; r < size; r += 1) {
    counts.push(base + (r < extra ? 1 : 0));
  }
  return counts;
}

function rankForBody(index, counts) {
  let acc = 0;
  for (let r = 0; r < counts.length; r += 1) {
    acc += counts[r];
    if (index < acc) return r;
  }
  return counts.length - 1;
}

/* --- Velocity-Verlet Physics Engine (matches src/common/physics.py) --- */
class NBodySim {
  constructor(sample) {
    this.n = sample.n_bodies;
    this.dt = sample.dt;
    this.eps2 = sample.softening * sample.softening;
    this.g = sample.g_const;
    this.initial = sample;

    this.pos = new Float64Array(this.n * 3);
    this.vel = new Float64Array(this.n * 3);
    this.acc = new Float64Array(this.n * 3);
    this.nextAcc = new Float64Array(this.n * 3);
    this.mass = new Float64Array(this.n);
    this.trails = Array.from({ length: this.n }, () => []);

    this.reset();
  }

  reset() {
    const { positions, velocities, masses } = this.initial;
    for (let i = 0; i < this.n; i += 1) {
      const i3 = i * 3;
      this.pos[i3] = positions[i][0];
      this.pos[i3 + 1] = positions[i][1];
      this.pos[i3 + 2] = positions[i][2];
      this.vel[i3] = velocities[i][0];
      this.vel[i3 + 1] = velocities[i][1];
      this.vel[i3 + 2] = velocities[i][2];
      this.mass[i] = masses[i];
      this.trails[i].length = 0;
    }
    this.stepCount = 0;
    this.computeAccelerations(this.acc);
    const e = this.computeEnergy();
    this.e0 = e.total;
    this.maxDriftPct = 0;
    this.lastEnergy = e;
  }

  computeAccelerations(out) {
    out.fill(0);
    const n = this.n;
    const pos = this.pos;
    const mass = this.mass;
    const eps2 = this.eps2;
    const g = this.g;

    for (let i = 0; i < n; i += 1) {
      const i3 = i * 3;
      const xi = pos[i3];
      const yi = pos[i3 + 1];
      const zi = pos[i3 + 2];
      let ax = 0;
      let ay = 0;
      let az = 0;

      for (let j = 0; j < n; j += 1) {
        if (i === j) continue;
        const j3 = j * 3;
        const dx = pos[j3] - xi;
        const dy = pos[j3 + 1] - yi;
        const dz = pos[j3 + 2] - zi;
        const r2 = dx * dx + dy * dy + dz * dz + eps2;
        const invR3 = g * mass[j] / (r2 * Math.sqrt(r2));
        ax += dx * invR3;
        ay += dy * invR3;
        az += dz * invR3;
      }
      out[i3] = ax;
      out[i3 + 1] = ay;
      out[i3 + 2] = az;
    }
  }

  computeEnergy() {
    let kinetic = 0;
    let potential = 0;
    const n = this.n;
    const pos = this.pos;
    const vel = this.vel;
    const mass = this.mass;
    const eps2 = this.eps2;
    const g = this.g;

    for (let i = 0; i < n; i += 1) {
      const i3 = i * 3;
      const vx = vel[i3];
      const vy = vel[i3 + 1];
      const vz = vel[i3 + 2];
      kinetic += 0.5 * mass[i] * (vx * vx + vy * vy + vz * vz);

      const xi = pos[i3];
      const yi = pos[i3 + 1];
      const zi = pos[i3 + 2];
      const mi = mass[i];
      for (let j = i + 1; j < n; j += 1) {
        const j3 = j * 3;
        const dx = pos[j3] - xi;
        const dy = pos[j3 + 1] - yi;
        const dz = pos[j3 + 2] - zi;
        const dist = Math.sqrt(dx * dx + dy * dy + dz * dz + eps2);
        potential -= (g * mi * mass[j]) / dist;
      }
    }
    return { total: kinetic + potential, kinetic, potential };
  }

  step(recordTrail = true) {
    const n = this.n;
    const dt = this.dt;
    const halfDt2 = 0.5 * dt * dt;
    const halfDt = 0.5 * dt;

    for (let i = 0; i < n; i += 1) {
      const i3 = i * 3;
      if (recordTrail && this.stepCount % 2 === 0) {
        const tr = this.trails[i];
        tr.push(this.pos[i3], this.pos[i3 + 1], this.pos[i3 + 2]);
        if (tr.length > 36) tr.splice(0, 3);
      }
      this.pos[i3] += this.vel[i3] * dt + this.acc[i3] * halfDt2;
      this.pos[i3 + 1] += this.vel[i3 + 1] * dt + this.acc[i3 + 1] * halfDt2;
      this.pos[i3 + 2] += this.vel[i3 + 2] * dt + this.acc[i3 + 2] * halfDt2;
    }

    this.computeAccelerations(this.nextAcc);

    for (let i = 0; i < n * 3; i += 1) {
      this.vel[i] += (this.acc[i] + this.nextAcc[i]) * halfDt;
      this.acc[i] = this.nextAcc[i];
    }

    this.stepCount += 1;
    if (this.stepCount % 2 === 0 || this.stepCount < 10) {
      const e = this.computeEnergy();
      this.lastEnergy = e;
      const drift = this.e0 !== 0 ? (Math.abs(e.total - this.e0) / Math.abs(this.e0)) * 100 : 0;
      if (drift > this.maxDriftPct) this.maxDriftPct = drift;
    }
  }
}

/* --- 3D Projection & Observatory Canvas --- */
function projectPoint(x, y, z, w, h) {
  const cy = Math.cos(state.camYaw);
  const sy = Math.sin(state.camYaw);
  const cp = Math.cos(state.camPitch);
  const sp = Math.sin(state.camPitch);

  const rx = cy * x - sy * z;
  const rz1 = sy * x + cy * z;
  const ry = cp * y - sp * rz1;
  const rz = sp * y + cp * rz1;

  const camDist = 3.6 / state.camZoom;
  const depth = Math.max(0.4, camDist + rz);
  const scale = (Math.min(w, h) * 0.72) / depth;

  return {
    sx: w * 0.5 + rx * scale,
    sy: h * 0.5 - ry * scale,
    depth,
    scale,
  };
}

function drawObservatory() {
  const canvas = document.getElementById("nbody-canvas");
  const ctx = canvas.getContext("2d");
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const targetW = Math.max(320, Math.round(rect.width * dpr));
  const targetH = Math.max(200, Math.round(rect.height * dpr));
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }

  const w = canvas.width;
  const h = canvas.height;
  ctx.fillStyle = "oklch(0.085 0.005 330)";
  ctx.fillRect(0, 0, w, h);

  if (!state.sim) return;

  // Spatial coordinate axes + unit sphere reference circle
  if (state.showAxes) {
    ctx.lineWidth = 1 * dpr;
    const origin = projectPoint(0, 0, 0, w, h);
    const axes = [
      { vec: [1.1, 0, 0], label: "X", color: "oklch(0.55 0.08 20 / 0.55)" },
      { vec: [0, 1.1, 0], label: "Y", color: "oklch(0.55 0.08 160 / 0.55)" },
      { vec: [0, 0, 1.1], label: "Z", color: "oklch(0.55 0.08 240 / 0.55)" },
    ];
    ctx.font = `${11 * dpr}px "IBM Plex Mono", monospace`;
    for (const ax of axes) {
      const tip = projectPoint(ax.vec[0], ax.vec[1], ax.vec[2], w, h);
      ctx.strokeStyle = ax.color;
      ctx.beginPath();
      ctx.moveTo(origin.sx, origin.sy);
      ctx.lineTo(tip.sx, tip.sy);
      ctx.stroke();
      ctx.fillStyle = ax.color;
      ctx.fillText(ax.label, tip.sx + 4 * dpr, tip.sy);
    }
  }

  const pCount = state.mode === "serial" ? 1 : state.workers;
  const counts = splitCounts(state.sim.n, pCount);
  const projected = [];

  for (let i = 0; i < state.sim.n; i += 1) {
    const i3 = i * 3;
    const pt = projectPoint(state.sim.pos[i3], state.sim.pos[i3 + 1], state.sim.pos[i3 + 2], w, h);
    const rank = state.colorByRank ? rankForBody(i, counts) : 0;
    projected.push({ i, ...pt, rank });
  }

  // Draw trails first
  if (state.showTrails) {
    ctx.lineWidth = 1.1 * dpr;
    for (let i = 0; i < state.sim.n; i += 1) {
      const tr = state.sim.trails[i];
      if (tr.length < 6) continue;
      const rank = state.colorByRank ? rankForBody(i, counts) : 0;
      const color = state.colorByRank
        ? RANK_COLORS[rank % RANK_COLORS.length]
        : SERIES_META[state.mode].color;
      ctx.strokeStyle = color.replace(")", " / 0.25)");
      ctx.beginPath();
      for (let k = 0; k < tr.length; k += 3) {
        const pt = projectPoint(tr[k], tr[k + 1], tr[k + 2], w, h);
        if (k === 0) ctx.moveTo(pt.sx, pt.sy);
        else ctx.lineTo(pt.sx, pt.sy);
      }
      ctx.stroke();
    }
  }

  // Painter's sort back-to-front
  projected.sort((a, b) => b.depth - a.depth);

  for (const b of projected) {
    const color = state.colorByRank
      ? RANK_COLORS[b.rank % RANK_COLORS.length]
      : SERIES_META[state.mode].color;
    const radius = Math.max(1.8, Math.min(5.5, (b.scale / 115))) * dpr;
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(b.sx, b.sy, radius, 0, Math.PI * 2);
    ctx.fill();
  }
}

/* --- Communication Topology Visualizer --- */
function drawTopology() {
  const canvas = document.getElementById("topology-canvas");
  const ctx = canvas.getContext("2d");
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const targetW = Math.max(320, Math.round(rect.width * dpr));
  const targetH = Math.round(215 * dpr);
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }

  const w = canvas.width;
  const h = canvas.height;
  ctx.fillStyle = "oklch(0.105 0.005 330)";
  ctx.fillRect(0, 0, w, h);

  const mode = state.mode;
  const p = mode === "serial" ? 1 : state.workers;
  const explainEl = document.getElementById("topology-explain");
  const captionEl = document.getElementById("topology-caption");

  ctx.font = `600 ${11.5 * dpr}px "IBM Plex Mono", monospace`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";

  if (mode === "serial") {
    const cx = w * 0.5;
    const cy = h * 0.5;
    ctx.fillStyle = "oklch(0.19 0.008 330)";
    ctx.strokeStyle = SERIES_META.serial.color;
    ctx.lineWidth = 2 * dpr;
    ctx.beginPath();
    ctx.roundRect(cx - 110 * dpr, cy - 34 * dpr, 220 * dpr, 68 * dpr, 8 * dpr);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = "oklch(0.95 0.004 330)";
    ctx.fillText("Rank 0 (Single Process)", cx, cy - 10 * dpr);
    ctx.font = `${10.5 * dpr}px "IBM Plex Mono", monospace`;
    ctx.fillStyle = "oklch(0.75 0.008 330)";
    ctx.fillText(`Owns all N = ${state.compareN} bodies · 0 B network`, cx, cy + 12 * dpr);

    captionEl.textContent = "Serial baseline: 1 process evaluates all N² pairs locally.";
    explainEl.textContent =
      "No MPI or Ray communication overhead. At N = 240, Serial (8.66 ms/step) beats 10 workers; by N = 3,600, O(N²) compute slows Serial to 1,352.95 ms/step.";
    return;
  }

  if (mode === "allgather") {
    const spacing = Math.min(78 * dpr, (w - 80 * dpr) / Math.max(p, 1));
    const startX = w * 0.5 - ((p - 1) * spacing) / 2;
    const topY = 48 * dpr;
    const botY = h - 42 * dpr;

    // Collective bus
    ctx.strokeStyle = "oklch(0.700 0.145 235 / 0.45)";
    ctx.lineWidth = 2 * dpr;
    ctx.beginPath();
    ctx.moveTo(startX, h * 0.5);
    ctx.lineTo(startX + (p - 1) * spacing, h * 0.5);
    ctx.stroke();

    for (let r = 0; r < p; r += 1) {
      const rx = startX + r * spacing;
      const color = RANK_COLORS[r % RANK_COLORS.length];

      // Vertical gather/bcast arrows
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.6 * dpr;
      ctx.beginPath();
      ctx.moveTo(rx, topY + 20 * dpr);
      ctx.lineTo(rx, botY - 20 * dpr);
      ctx.stroke();

      // Top rank box (local N/P)
      ctx.fillStyle = "oklch(0.18 0.008 330)";
      ctx.strokeStyle = color;
      ctx.beginPath();
      ctx.roundRect(rx - 24 * dpr, topY - 16 * dpr, 48 * dpr, 32 * dpr, 6 * dpr);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "oklch(0.95 0.004 330)";
      ctx.fillText(`R${r}`, rx, topY);

      // Bottom gathered buffer (full N)
      ctx.fillStyle = "oklch(0.22 0.025 235)";
      ctx.beginPath();
      ctx.roundRect(rx - 24 * dpr, botY - 16 * dpr, 48 * dpr, 32 * dpr, 6 * dpr);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "oklch(0.92 0.02 235)";
      ctx.fillText(`N`, rx, botY);
    }

    ctx.fillStyle = "oklch(0.82 0.03 235)";
    ctx.font = `${10.5 * dpr}px "IBM Plex Mono", monospace`;
    ctx.fillText("comm.Allgatherv() -> every rank holds all N positions", w * 0.5, h * 0.5 - 12 * dpr);

    captionEl.textContent = `MPI Allgatherv across ${p} ranks (2 slots/node on node0..node4).`;
    explainEl.textContent =
      `Each rank scatters its ~${Math.round(state.compareN / p)} local positions and receives all other (P-1) blocks in one collective step, handling uneven N natively via counts/displs.`;
    return;
  }

  if (mode === "ring") {
    const cx = w * 0.5;
    const cy = h * 0.5;
    const radiusX = Math.min(w * 0.34, 240 * dpr);
    const radiusY = h * 0.32;
    const round = p > 1 ? state.commRound % p : 0;

    // Ring edges
    for (let r = 0; r < p; r += 1) {
      const a1 = (r / p) * Math.PI * 2 - Math.PI * 0.5;
      const a2 = (((r + 1) % p) / p) * Math.PI * 2 - Math.PI * 0.5;
      const x1 = cx + Math.cos(a1) * radiusX;
      const y1 = cy + Math.sin(a1) * radiusY;
      const x2 = cx + Math.cos(a2) * radiusX;
      const y2 = cy + Math.sin(a2) * radiusY;

      ctx.strokeStyle = "oklch(0.710 0.165 40 / 0.45)";
      ctx.lineWidth = 1.8 * dpr;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    }

    for (let r = 0; r < p; r += 1) {
      const a = (r / p) * Math.PI * 2 - Math.PI * 0.5;
      const x = cx + Math.cos(a) * radiusX;
      const y = cy + Math.sin(a) * radiusY;
      const owner = (r - round + p) % p;
      const color = RANK_COLORS[owner % RANK_COLORS.length];

      ctx.fillStyle = "oklch(0.18 0.008 330)";
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.2 * dpr;
      ctx.beginPath();
      ctx.roundRect(x - 32 * dpr, y - 16 * dpr, 64 * dpr, 32 * dpr, 6 * dpr);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = "oklch(0.95 0.004 330)";
      ctx.font = `600 ${10.5 * dpr}px "IBM Plex Mono", monospace`;
      ctx.fillText(`R${r}<-B${owner}`, x, y);
    }

    ctx.fillStyle = "oklch(0.86 0.06 40)";
    ctx.font = `600 ${11 * dpr}px "IBM Plex Mono", monospace`;
    ctx.fillText(`Round ${round} / ${Math.max(p - 1, 0)}  (Sendrecv shift)`, cx, cy);

    captionEl.textContent = `MPI Ring Sendrecv: ${Math.max(p - 1, 0)} sequential shifts across ${p} ranks.`;
    explainEl.textContent =
      `Rank r sends its current block to (r+1)%${p} and receives from (r-1)%${p} using distinct send_buf/recv_buf. Peak memory stays O(N/P), but P-1 sequential hops slow P=10.`;
    return;
  }

  // Ray mode
  const headX = w * 0.5;
  const headY = 44 * dpr;
  const workerY = h - 42 * dpr;
  const spacing = Math.min(78 * dpr, (w - 80 * dpr) / Math.max(p, 1));
  const startX = w * 0.5 - ((p - 1) * spacing) / 2;

  for (let r = 0; r < p; r += 1) {
    const wx = startX + r * spacing;
    const color = RANK_COLORS[r % RANK_COLORS.length];
    ctx.strokeStyle = "oklch(0.740 0.145 162 / 0.55)";
    ctx.lineWidth = 1.6 * dpr;
    ctx.beginPath();
    ctx.moveTo(headX, headY + 18 * dpr);
    ctx.lineTo(wx, workerY - 18 * dpr);
    ctx.stroke();

    ctx.fillStyle = "oklch(0.18 0.008 330)";
    ctx.strokeStyle = color;
    ctx.beginPath();
    ctx.roundRect(wx - 26 * dpr, workerY - 16 * dpr, 52 * dpr, 32 * dpr, 6 * dpr);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "oklch(0.95 0.004 330)";
    ctx.fillText(`W${r}`, wx, workerY);
  }

  ctx.fillStyle = "oklch(0.22 0.03 162)";
  ctx.strokeStyle = SERIES_META.ray.color;
  ctx.lineWidth = 2 * dpr;
  ctx.beginPath();
  ctx.roundRect(headX - 135 * dpr, headY - 18 * dpr, 270 * dpr, 36 * dpr, 8 * dpr);
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = "oklch(0.95 0.004 330)";
  ctx.fillText("node0 Driver + Object Store (ray.put)", headX, headY);

  captionEl.textContent = `Ray: 1 ray.put(pos) + ${p} @ray.remote chunk tasks + ray.get(refs).`;
  explainEl.textContent =
    "Driver puts positions into the object store and dispatches independent force tasks across node0..node4 (10 CPUs). Outperforms MPI at N=3,600 (603.64 ms/step) once compute amortizes scheduling latency.";
}

/* --- Telemetry & Measured Comparison Panel --- */
function updateTelemetry() {
  if (!state.sim) return;
  const p = state.mode === "serial" ? 1 : state.workers;
  const n = state.compareN;
  const e = state.sim.lastEnergy;

  document.getElementById("hud-step").textContent = `Step ${state.sim.stepCount}`;
  document.getElementById("hud-time").textContent = `t = ${(state.sim.stepCount * state.sim.dt).toFixed(3)}`;
  const modeLabel = SERIES_META[state.mode].label;
  document.getElementById("hud-mode-chip").textContent =
    state.mode === "serial" ? `Mode: ${modeLabel} (P=1)` : `Mode: ${modeLabel} (P=${p})`;

  document.getElementById("metric-energy").textContent = e.total.toFixed(6);
  document.getElementById("metric-ku").textContent = `${e.kinetic.toFixed(3)} / ${e.potential.toFixed(3)}`;
  document.getElementById("metric-drift").textContent = `${state.sim.maxDriftPct.toFixed(6)}%`;
  document.getElementById("metric-bodies-per-rank").textContent = `${(n / p).toFixed(n % p === 0 ? 0 : 1)}`;

  const bytesPerRank = state.mode === "serial" ? 0 : 24 * (n / p) * (p - 1);
  const bytesCluster = state.mode === "serial" ? 0 : 24 * n * (p - 1);
  document.getElementById("metric-bytes-rank").textContent = formatBytes(bytesPerRank);
  document.getElementById("metric-bytes-total").textContent = formatBytes(bytesCluster);
}

function updateLiveComparisonBars() {
  const container = document.getElementById("live-comparison-bars");
  if (!state.data) return;

  const rows = state.data.benchmarks;
  const p = state.mode === "serial" ? 1 : state.workers;
  const n = state.compareN;

  // Prefer nsweep at P=10 when N varies, or scaling at N=2400 when P varies
  let matched = [];
  let contextNote = "";
  if (n === 2400) {
    const ser = rows.find((r) => r.suite === "scaling" && r.mode === "serial");
    if (ser) matched.push(ser);
    for (const m of ["allgather", "ring", "ray"]) {
      const hit = rows.find((r) => r.suite === "scaling" && r.mode === m && r.workers === p);
      if (hit) matched.push(hit);
    }
    contextNote = `N = 2,400 scaling suite at P = ${p} (3-run median)`;
  } else {
    for (const m of ["serial", "allgather", "ring", "ray"]) {
      const hit = rows.find((r) => r.suite === "nsweep" && r.mode === m && r.n_bodies === n);
      if (hit) matched.push(hit);
    }
    contextNote = `N = ${n.toLocaleString()} sweep (distributed at P = 10, 3-run median)`;
  }

  document.getElementById("compare-subtitle").textContent = contextNote;
  const maxMs = Math.max(...matched.map((r) => r.ms_per_step), 1);

  container.innerHTML = "";
  for (const r of matched) {
    const meta = SERIES_META[r.mode];
    const pct = Math.max(4, (r.ms_per_step / maxMs) * 100);
    const item = document.createElement("div");
    item.className = "bar-item";
    item.innerHTML = `
      <div class="bar-label-row">
        <span>${meta.label} ${r.mode === "serial" ? "(P=1)" : `(P=${r.workers})`}</span>
        <span class="mono-val">${r.ms_per_step.toFixed(2)} ms/step · ${r.speedup.toFixed(2)}×</span>
      </div>
      <div class="bar-track">
        <div class="bar-fill" style="transform: scaleX(${(pct / 100).toFixed(3)}); background-color: ${meta.color};"></div>
      </div>
    `;
    container.appendChild(item);
  }
}

/* --- SVG Chart Renderer --- */
function createSvgEl(tag, attrs = {}) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) {
    el.setAttribute(k, String(v));
  }
  return el;
}

function drawMarker(svg, x, y, shape, color) {
  if (shape === "circle") {
    svg.appendChild(createSvgEl("circle", { cx: x, cy: y, r: 4, fill: color }));
  } else if (shape === "square") {
    svg.appendChild(createSvgEl("rect", { x: x - 3.6, y: y - 3.6, width: 7.2, height: 7.2, fill: color }));
  } else if (shape === "triangle") {
    const pts = `${x},${y - 4.5} ${x - 4.2},${y + 3.5} ${x + 4.2},${y + 3.5}`;
    svg.appendChild(createSvgEl("polygon", { points: pts, fill: color }));
  } else if (shape === "diamond") {
    const pts = `${x},${y - 4.5} ${x + 4.5},${y} ${x},${y + 4.5} ${x - 4.5},${y}`;
    svg.appendChild(createSvgEl("polygon", { points: pts, fill: color }));
  }
}

function renderLineChart(svgId, tooltipId, config) {
  const svg = document.getElementById(svgId);
  const tooltip = document.getElementById(tooltipId);
  svg.innerHTML = "";

  const width = 640;
  const height = config.height || 340;
  const pad = { l: 64, r: 24, t: 22, b: 46 };
  const plotW = width - pad.l - pad.r;
  const plotH = height - pad.t - pad.b;

  const allX = config.series.flatMap((s) => s.points.map((pt) => pt.x));
  const allY = config.series.flatMap((s) => s.points.map((pt) => pt.y));
  const minX = config.minX ?? Math.min(...allX);
  const maxX = config.maxX ?? Math.max(...allX);
  const minY = config.minY ?? 0;
  const maxY = config.maxY ?? Math.max(...allY) * 1.12;

  const sx = (x) => pad.l + ((x - minX) / Math.max(maxX - minX, 1e-9)) * plotW;
  const sy = (y) => pad.t + plotH - ((y - minY) / Math.max(maxY - minY, 1e-9)) * plotH;

  // Grid lines
  const yTicks = 5;
  for (let k = 0; k <= yTicks; k += 1) {
    const yVal = minY + (k * (maxY - minY)) / yTicks;
    const py = sy(yVal);
    svg.appendChild(createSvgEl("line", {
      x1: pad.l, y1: py, x2: width - pad.r, y2: py,
      stroke: "oklch(0.26 0.008 330)", "stroke-dasharray": "2 3",
    }));
    const lbl = createSvgEl("text", {
      x: pad.l - 8, y: py + 4, "text-anchor": "end",
      fill: "oklch(0.70 0.008 330)", "font-size": 11, "font-family": "IBM Plex Mono, monospace",
    });
    lbl.textContent = config.yFormat ? config.yFormat(yVal) : yVal.toFixed(1);
    svg.appendChild(lbl);
  }

  const uniqueXs = config.xTicks || [...new Set(allX)].sort((a, b) => a - b);
  for (const xv of uniqueXs) {
    const px = sx(xv);
    svg.appendChild(createSvgEl("line", {
      x1: px, y1: pad.t, x2: px, y2: height - pad.b,
      stroke: "oklch(0.24 0.008 330)", "stroke-dasharray": "2 3",
    }));
    const lbl = createSvgEl("text", {
      x: px, y: height - pad.b + 18, "text-anchor": "middle",
      fill: "oklch(0.70 0.008 330)", "font-size": 11, "font-family": "IBM Plex Mono, monospace",
    });
    lbl.textContent = config.xFormat ? config.xFormat(xv) : String(xv);
    svg.appendChild(lbl);
  }

  // Axis frame & labels
  svg.appendChild(createSvgEl("rect", {
    x: pad.l, y: pad.t, width: plotW, height: plotH,
    fill: "none", stroke: "oklch(0.32 0.010 330)",
  }));

  const xLabel = createSvgEl("text", {
    x: pad.l + plotW / 2, y: height - 8, "text-anchor": "middle",
    fill: "oklch(0.80 0.006 330)", "font-size": 12,
  });
  xLabel.textContent = config.xLabel;
  svg.appendChild(xLabel);

  const yLabel = createSvgEl("text", {
    x: 16, y: pad.t + plotH / 2, "text-anchor": "middle",
    transform: `rotate(-90 16 ${pad.t + plotH / 2})`,
    fill: "oklch(0.80 0.006 330)", "font-size": 12,
  });
  yLabel.textContent = config.yLabel;
  svg.appendChild(yLabel);

  // Series paths + interactive hit targets
  for (const s of config.series) {
    const pts = s.points.map((pt) => `${sx(pt.x).toFixed(1)},${sy(pt.y).toFixed(1)}`).join(" ");
    svg.appendChild(createSvgEl("polyline", {
      points: pts,
      fill: "none",
      stroke: s.color,
      "stroke-width": s.strokeWidth || 2.3,
      "stroke-dasharray": s.dash || "none",
    }));

    if (s.shape !== "none") {
      for (const pt of s.points) {
        const px = sx(pt.x);
        const py = sy(pt.y);
        drawMarker(svg, px, py, s.shape, s.color);

        const hit = createSvgEl("circle", {
          cx: px, cy: py, r: 11, fill: "transparent", style: "cursor: crosshair;",
        });
        hit.addEventListener("mouseenter", () => {
          tooltip.textContent = `${s.label} · ${pt.tip}`;
          tooltip.hidden = false;
          const wrapRect = svg.parentElement.getBoundingClientRect();
          const left = Math.min(wrapRect.width - 190, Math.max(8, (px / width) * wrapRect.width + 10));
          const top = Math.max(8, (py / height) * wrapRect.height - 34);
          tooltip.style.left = `${left}px`;
          tooltip.style.top = `${top}px`;
        });
        hit.addEventListener("mouseleave", () => {
          tooltip.hidden = true;
        });
        svg.appendChild(hit);
      }
    }
  }
}

function renderLegend(containerId, keys) {
  const el = document.getElementById(containerId);
  if (!el) return;
  el.innerHTML = keys
    .map((k) => {
      const m = SERIES_META[k];
      return `<span class="legend-item"><span class="series-dot" style="background:${m.color}"></span>${m.label}</span>`;
    })
    .join("");
}

function renderBenchmarksView() {
  if (!state.data) return;
  const rows = state.data.benchmarks;

  // 1) Strong scaling speedup
  const scalingRows = rows.filter((r) => r.suite === "scaling" && r.mode !== "serial");
  const pVals = [...new Set(scalingRows.map((r) => r.workers))].sort((a, b) => a - b);
  const scalingSeries = [
    {
      ...SERIES_META.ideal,
      strokeWidth: 1.6,
      points: pVals.map((p) => ({ x: p, y: p, tip: `Ideal P=${p}: ${p.toFixed(1)}×` })),
    },
    ...["allgather", "ring", "ray"].map((mode) => ({
      ...SERIES_META[mode],
      points: scalingRows
        .filter((r) => r.mode === mode)
        .sort((a, b) => a.workers - b.workers)
        .map((r) => ({
          x: r.workers,
          y: r.speedup,
          tip: `P=${r.workers}: ${r.speedup.toFixed(2)}× (${r.ms_per_step.toFixed(1)} ms/step)`,
        })),
    })),
  ];
  renderLegend("legend-scaling", ["ideal", "allgather", "ring", "ray"]);
  renderLineChart("chart-speedup", "tooltip-speedup", {
    xLabel: "MPI Ranks / Ray Workers (P)",
    yLabel: "Speedup T(1) / T(P)",
    xTicks: pVals,
    yFormat: (v) => `${v.toFixed(0)}×`,
    series: scalingSeries,
  });

  // 2) N-Sweep Extension
  const nsweepRows = rows.filter((r) => r.suite === "nsweep");
  const nVals = [...new Set(nsweepRows.map((r) => r.n_bodies))].sort((a, b) => a - b);
  const nsweepSeries = ["serial", "allgather", "ring", "ray"].map((mode) => ({
    ...SERIES_META[mode],
    points: nsweepRows
      .filter((r) => r.mode === mode)
      .sort((a, b) => a.n_bodies - b.n_bodies)
      .map((r) => ({
        x: r.n_bodies,
        y: r.ms_per_step,
        tip: `N=${r.n_bodies}: ${r.ms_per_step.toFixed(2)} ms/step (${r.speedup.toFixed(2)}× vs serial)`,
      })),
  }));
  renderLegend("legend-nsweep", ["serial", "allgather", "ring", "ray"]);
  renderLineChart("chart-nsweep", "tooltip-nsweep", {
    xLabel: "Number of Bodies (N)",
    yLabel: "Median ms / step",
    xTicks: nVals,
    yFormat: (v) => `${v.toFixed(0)}`,
    series: nsweepSeries,
  });

  // 3) Parallel Efficiency
  const effSeries = ["allgather", "ring", "ray"].map((mode) => ({
    ...SERIES_META[mode],
    points: scalingRows
      .filter((r) => r.mode === mode)
      .sort((a, b) => a.workers - b.workers)
      .map((r) => ({
        x: r.workers,
        y: r.efficiency * 100,
        tip: `P=${r.workers}: ${(r.efficiency * 100).toFixed(1)}% efficiency`,
      })),
  }));
  renderLineChart("chart-efficiency", "tooltip-efficiency", {
    height: 280,
    xLabel: "MPI Ranks / Ray Workers (P)",
    yLabel: "Efficiency (%)",
    xTicks: pVals,
    maxY: 115,
    yFormat: (v) => `${v.toFixed(0)}%`,
    series: effSeries,
  });

  renderResultsTable();
}

function renderResultsTable() {
  if (!state.data) return;
  const suiteFilter = document.getElementById("filter-suite").value;
  const modeFilter = document.getElementById("filter-mode").value;
  const tbody = document.getElementById("results-tbody");
  const emptyEl = document.getElementById("results-empty");

  const filtered = state.data.benchmarks.filter((r) => {
    const suiteOk = suiteFilter === "all" || r.suite === suiteFilter;
    const modeOk = modeFilter === "all" || r.mode === modeFilter;
    return suiteOk && modeOk;
  });

  document.getElementById("table-count-note").textContent =
    `Showing ${filtered.length} of ${state.data.benchmarks.length} measured configurations`;

  tbody.innerHTML = "";
  emptyEl.hidden = filtered.length > 0;

  for (const r of filtered) {
    const tr = document.createElement("tr");
    const meta = SERIES_META[r.mode];
    tr.innerHTML = `
      <td>${r.suite === "scaling" ? "Scaling" : "N-Sweep"}</td>
      <td><span class="series-dot" style="background:${meta.color}; margin-right:6px;"></span>${meta.label}</td>
      <td class="num">${r.n_bodies.toLocaleString()}</td>
      <td class="num">${r.workers}</td>
      <td class="num">${r.run1_s.toFixed(4)}</td>
      <td class="num">${r.run2_s.toFixed(4)}</td>
      <td class="num">${r.run3_s.toFixed(4)}</td>
      <td class="num"><strong>${r.median_s.toFixed(4)}</strong></td>
      <td class="num">${r.ms_per_step.toFixed(3)}</td>
      <td class="num">${r.speedup.toFixed(3)}×</td>
      <td class="num">${(r.efficiency * 100).toFixed(1)}%</td>
    `;
    tbody.appendChild(tr);
  }
}

function renderEvidenceView() {
  if (!state.data) return;

  // Energy Drift chart
  const trace = state.data.energy_trace;
  const stepTicks = [0, 50, 100, 150, 200];
  const energySeries = ["serial", "allgather", "ring", "ray"].map((mode) => {
    const arr = trace[`${mode}_drift_pct`] || [];
    return {
      ...SERIES_META[mode],
      points: trace.steps.map((s, idx) => ({
        x: s,
        y: arr[idx] ?? 0,
        tip: `step ${s}: ${(arr[idx] ?? 0).toFixed(5)}%`,
      })),
    };
  });
  renderLineChart("chart-energy", "tooltip-energy", {
    height: 300,
    xLabel: "Simulation Step",
    yLabel: "Relative Drift (%)",
    xTicks: stepTicks,
    yFormat: (v) => `${v.toFixed(4)}%`,
    series: energySeries,
  });

  // Correctness table
  const cBody = document.getElementById("correctness-tbody");
  cBody.innerHTML = "";
  for (const row of state.data.correctness) {
    const meta = SERIES_META[row.mode];
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><span class="series-dot" style="background:${meta.color}; margin-right:6px;"></span>${meta.label}</td>
      <td class="num">${row.workers}</td>
      <td class="num">${row.n_bodies}</td>
      <td class="num">${row.max_dr}</td>
      <td class="num">${row.max_dv}</td>
      <td class="num">${row.drift_pct.toFixed(5)}%</td>
      <td><span class="badge-pass">${row.status}</span></td>
    `;
    cBody.appendChild(tr);
  }

  // Team table
  const tBody = document.getElementById("team-tbody");
  tBody.innerHTML = "";
  for (const m of state.data.team) {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${m.name}</td>
      <td><code>@${m.github}</code></td>
      <td>${m.owned}</td>
      <td class="num">${m.share}</td>
    `;
    tBody.appendChild(tr);
  }
}

function updateByteCalculator() {
  const n = Number(document.getElementById("calc-n").value);
  const p = Number(document.getElementById("calc-p").value);
  document.getElementById("calc-n-val").textContent = n.toLocaleString();
  document.getElementById("calc-p-val").textContent = String(p);

  const perRank = 24 * (n / p) * (p - 1);
  const aggregate = 24 * n * (p - 1);
  const allgatherMem = 24 * n;
  const ringMem = 2 * 24 * (n / p);

  document.getElementById("calc-per-rank").textContent = formatBytes(perRank);
  document.getElementById("calc-aggregate").textContent = formatBytes(aggregate);
  document.getElementById("calc-allgather-mem").textContent = formatBytes(allgatherMem);
  document.getElementById("calc-ring-mem").textContent = formatBytes(ringMem);
}

/* --- View Switching & Event Wiring --- */
function switchView(viewName) {
  state.activeView = viewName;
  const tabs = document.querySelectorAll(".tab-btn");
  const panels = document.querySelectorAll(".view-panel");

  tabs.forEach((tab) => {
    const active = tab.dataset.view === viewName;
    tab.setAttribute("aria-selected", active ? "true" : "false");
  });

  panels.forEach((panel) => {
    panel.hidden = panel.id !== `panel-${viewName}`;
  });
}

function setMode(mode) {
  state.mode = mode;
  document.querySelectorAll(".mode-option").forEach((btn) => {
    btn.setAttribute("aria-checked", btn.dataset.mode === mode ? "true" : "false");
  });
  const workersRange = document.getElementById("workers-range");
  workersRange.disabled = mode === "serial";
  document.getElementById("workers-value").textContent = mode === "serial" ? "1 (serial)" : String(state.workers);
  state.commRound = 0;
  updateTelemetry();
  updateLiveComparisonBars();
  drawTopology();
}

function togglePlayback(forceState = null) {
  state.playing = forceState !== null ? forceState : !state.playing;
  const btn = document.getElementById("play-pause-btn");
  btn.textContent = state.playing ? "Pause" : "Play";
}

function wireEvents() {
  document.querySelectorAll(".tab-btn").forEach((btn, idx, list) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
    btn.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight") {
        const next = list[(idx + 1) % list.length];
        next.focus();
        switchView(next.dataset.view);
      } else if (e.key === "ArrowLeft") {
        const prev = list[(idx - 1 + list.length) % list.length];
        prev.focus();
        switchView(prev.dataset.view);
      }
    });
  });

  document.querySelectorAll(".mode-option").forEach((btn) => {
    btn.addEventListener("click", () => setMode(btn.dataset.mode));
  });

  document.getElementById("workers-range").addEventListener("input", (e) => {
    state.workers = WORKER_STEPS[Number(e.target.value)];
    document.getElementById("workers-value").textContent = String(state.workers);
    state.commRound = 0;
    updateTelemetry();
    updateLiveComparisonBars();
    drawTopology();
  });

  document.getElementById("n-compare-select").addEventListener("change", (e) => {
    state.compareN = Number(e.target.value);
    updateTelemetry();
    updateLiveComparisonBars();
    drawTopology();
  });

  document.getElementById("play-pause-btn").addEventListener("click", () => togglePlayback());

  document.getElementById("step-btn").addEventListener("click", () => {
    if (!state.sim) return;
    togglePlayback(false);
    state.sim.step(true);
    state.commRound += 1;
    updateTelemetry();
    drawObservatory();
    drawTopology();
  });

  document.getElementById("reset-sim-btn").addEventListener("click", () => {
    if (!state.sim) return;
    state.sim.reset();
    state.commRound = 0;
    updateTelemetry();
    drawObservatory();
    drawTopology();
  });

  document.getElementById("reset-cam-btn").addEventListener("click", () => {
    state.camYaw = 0.45;
    state.camPitch = 0.35;
    state.camZoom = 1.0;
    drawObservatory();
  });

  document.getElementById("speed-select").addEventListener("change", (e) => {
    state.stepsPerFrame = Number(e.target.value);
  });

  document.getElementById("trails-toggle").addEventListener("change", (e) => {
    state.showTrails = e.target.checked;
    drawObservatory();
  });

  document.getElementById("partition-color-toggle").addEventListener("change", (e) => {
    state.colorByRank = e.target.checked;
    drawObservatory();
  });

  document.getElementById("axes-toggle").addEventListener("change", (e) => {
    state.showAxes = e.target.checked;
    drawObservatory();
  });

  document.getElementById("topo-step-btn").addEventListener("click", () => {
    state.commRound += 1;
    drawTopology();
  });

  // Canvas pointer orbit & zoom
  const canvas = document.getElementById("nbody-canvas");
  canvas.addEventListener("pointerdown", (e) => {
    state.dragging = true;
    state.lastPointerX = e.clientX;
    state.lastPointerY = e.clientY;
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!state.dragging) return;
    const dx = e.clientX - state.lastPointerX;
    const dy = e.clientY - state.lastPointerY;
    state.lastPointerX = e.clientX;
    state.lastPointerY = e.clientY;
    state.camYaw += dx * 0.008;
    state.camPitch = Math.max(-1.45, Math.min(1.45, state.camPitch + dy * 0.008));
    if (!state.playing) drawObservatory();
  });
  canvas.addEventListener("pointerup", () => {
    state.dragging = false;
  });
  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      const factor = e.deltaY > 0 ? 0.92 : 1.08;
      state.camZoom = Math.max(0.45, Math.min(3.5, state.camZoom * factor));
      if (!state.playing) drawObservatory();
    },
    { passive: false }
  );

  // Filters & calculator
  document.getElementById("filter-suite").addEventListener("change", renderResultsTable);
  document.getElementById("filter-mode").addEventListener("change", renderResultsTable);
  document.getElementById("calc-n").addEventListener("input", updateByteCalculator);
  document.getElementById("calc-p").addEventListener("input", updateByteCalculator);
  document.getElementById("retry-load-btn").addEventListener("click", initData);

  // Global keyboard shortcuts
  window.addEventListener("keydown", (e) => {
    if (["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) return;
    if (e.key === "1") switchView("observatory");
    else if (e.key === "2") switchView("benchmarks");
    else if (e.key === "3") switchView("evidence");
    else if (e.code === "Space" && state.activeView === "observatory") {
      e.preventDefault();
      togglePlayback();
    } else if (e.key === "." && state.activeView === "observatory" && state.sim) {
      togglePlayback(false);
      state.sim.step(true);
      state.commRound += 1;
      updateTelemetry();
      drawObservatory();
      drawTopology();
    }
  });
}

function animate() {
  state.frameTick += 1;
  if (state.sim && state.activeView === "observatory" && state.playing) {
    for (let s = 0; s < state.stepsPerFrame; s += 1) {
      state.sim.step(true);
    }
    if (state.frameTick % 28 === 0) {
      state.commRound += 1;
      drawTopology();
    }
    updateTelemetry();
    drawObservatory();
  }
  requestAnimationFrame(animate);
}

async function initData() {
  const badge = document.getElementById("data-status-badge");
  const errBanner = document.getElementById("load-error");
  badge.className = "status-badge";
  badge.textContent = "Loading dataset…";
  errBanner.hidden = true;

  try {
    const res = await fetch("./data/project_data.json");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    state.data = data;
    state.sim = new NBodySim(data.sample);

    badge.className = "status-badge ready";
    badge.textContent = "39 Benchmarks · 15/15 PASS";

    document.getElementById("play-pause-btn").textContent = state.playing ? "Pause" : "Play";
    setMode(state.mode);
    renderBenchmarksView();
    renderEvidenceView();
    updateByteCalculator();
    drawObservatory();
    drawTopology();
  } catch (err) {
    badge.className = "status-badge error";
    badge.textContent = "Data load failed";
    document.getElementById("load-error-detail").textContent =
      `Could not fetch ./data/project_data.json (${err.message}). Run "make web" from repo root.`;
    errBanner.hidden = false;
  }
}

wireEvents();
initData();
requestAnimationFrame(animate);
