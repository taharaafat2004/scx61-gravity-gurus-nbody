# Gravity Gurus — Distributed N-Body Gravity Simulation

> **1. Title + one-line pitch:** Distributed 3D N-Body Gravity Simulation on a 5-node Docker cluster comparing Serial, MPI `Allgatherv`, MPI Ring `Sendrecv`, and Ray: up to **2.69× self-speedup** (`P=6`, `N=2400`) and **2.24× vs. serial** (`P=10`, `N=3600`).

## 2. Team

- **Team Name:** Gravity Gurus
- **Members:**
  - Abdulhalim Nasr Hassan AbolAta (`@abdelhalim-nasrh-crypto`)
  - Ziad Mohammad Shawky Mahmoud (`@ziadm2004`)
  - Osama Mohammad Helal Mohammad Eissa (`@Osama-Helal12`)
  - Taha Raafat Mostafa Fahmy (`@taharaafat2004`)
  - Abdulrahman Ahmed Mohammad Mohammad Salem (`@Abdulrahman-Hekal`)
- **Course:** SCx61 Distributed Computing, BFCAI Benha University, Fall 2026

## 3. Demo

- **Demo Video:** https://youtu.be/ebZdEiUtuek
- **Screenshots & Live Preview:**
  - Cluster & MPI Smoke (`make up`, `make ps`, `make smoke`): ![5-Node Cluster & MPI Check](docs/screenshots/environment_check.jpg)
  - Ray 5-Node Cluster (`make smoke-ray`): ![Ray 5-Node Connectivity](docs/screenshots/ray_connectivity.jpg)
  - 4-Engine Sample Run (`make run`): ![4-Mode Run Output](docs/screenshots/run_output.jpg)
  - Correctness Verification (`make test`, 15/15 PASS): ![Correctness Suite Output](docs/screenshots/test_output.jpg)
  - Interactive Web Observatory (`make web` → `http://localhost:8080` in `web/`).

## 4. The problem

Direct gravitational $N$-body simulation computes pairwise interactions between every pair of particles, requiring $O(N^2)$ force evaluations per time step. For large particle counts and long Velocity-Verlet integrations, a single process becomes too slow, so distributing body force calculations across multiple nodes is required while exchanging particle positions every step.

## 5. Architecture

![System Architecture](docs/architecture.png)

- **Nodes & Processes:** 5 Docker containers (`node0`, `node1`, `node2`, `node3`, `node4`) on `clusternet`, with `hostfile` defining 2 MPI slots per node (10 slots total) and Ray configured with 2 CPUs per node (10 CPUs total; `node0` head, `node1..node4` workers).
- **Work Split:** Each MPI rank or Ray task owns a contiguous subset of bodies ($n_{\text{local}} \approx N/P$) and computes gravitational accelerations for its local bodies.
- **Communication:** Every Velocity-Verlet step, updated positions are shared via MPI `Allgatherv`, explicit MPI Ring `Sendrecv` rounds, or Ray's distributed object store (`ray.put` + `ray.get`).

## 6. Quick start

> Run all commands from the repository root (`make run`, `make test`, and `make bench` execute inside `node0` across the 5-node Docker cluster).

```bash
git clone https://github.com/taharaafat2004/scx61-gravity-gurus-nbody.git && cd scx61-gravity-gurus-nbody
docker compose up -d --build
make smoke
make smoke-ray
make run
make test
make bench
make web        # optional: launch interactive N-body & benchmark comparator at http://localhost:8080
docker compose down
```

## 7. Results

Full raw measurements (3 repetitions per configuration + medians) are stored in [benchmarks/results.csv](benchmarks/results.csv).

### Strong Scaling (`N = 2400`, `10` steps, median of 3 runs)

| Workers (`P`) | MPI `Allgatherv` (s / speedup / eff) | MPI Ring `Sendrecv` (s / speedup / eff) |   Ray (s / speedup / eff)    |
| :-----------: | :----------------------------------: | :-------------------------------------: | :--------------------------: |
|       1       |       4.9523s / 1.000× / 1.000       |        6.1604s / 1.000× / 1.000         |   5.9235s / 1.000× / 1.000   |
|       2       |       3.9628s / 1.250× / 0.625       |        2.9699s / 2.074× / 1.037         |   4.1334s / 1.433× / 0.717   |
|       4       |       2.1107s / 2.346× / 0.587       |        2.6383s / 2.335× / 0.584         |   3.0360s / 1.951× / 0.488   |
|       6       |     **2.0615s / 2.402× / 0.400**     |      **2.2936s / 2.686× / 0.448**       | **2.7154s / 2.181× / 0.364** |
|       8       |       2.3547s / 2.103× / 0.263       |        2.4705s / 2.494× / 0.312         |   2.9209s / 2.028× / 0.253   |
|      10       |       2.6959s / 1.837× / 0.184       |        3.5274s / 1.746× / 0.175         |   3.8738s / 1.529× / 0.153   |

_(Serial baseline at `N = 2400`: `5.1441s`, `514.410 ms/step`.)_

![Strong Scaling Speedup](docs/speedup.png)

**Why scaling stops after `P = 6`:** Every simulation step still requires exchanging all $N$ body positions across the cluster ($24N(P-1)$ aggregate MPI payload bytes), while `P = 8` and `P = 10` oversubscribe the host laptop's physical CPU cores across five Docker containers on a virtual bridge network, increasing synchronization and communication latency faster than compute shrinks.

## Our extension

**Problem it solves:** Galaxy and particle simulations spend significant time exchanging positions across workers; both the communication pattern (`Allgatherv` vs. Ring `Sendrecv`) and the distributed runtime paradigm (MPI vs. Ray) decide scalability and overhead.  
**Course concept used:** Week 2 Point-to-Point (`Sendrecv`) vs. Week 3 Collectives (`Allgather` / `Allgatherv`) vs. Week 5 Distributed Python (`Ray` object store & remote tasks).  
**What we built:** Three distributed N-body engines (`MPI Allgatherv`, `MPI Ring Sendrecv`, and `Ray`) sharing identical Velocity-Verlet physics and initial conditions on a 5-node Docker cluster.  
**Baseline:** Plain serial Python/NumPy oracle and collective `MPI Allgatherv` on identical seeded inputs, softening $\epsilon$, $\Delta t$, and step count.  
**Result:** At `P = 10`, `MPI Allgatherv` reaches **1.95×** vs. serial at `N = 1200` (`74.77` vs. `145.98 ms/step`) and **2.10×** at `N = 3600` (`644.65` vs. `1352.95 ms/step`), outperforming `Ring Sendrecv` (`695.16 ms/step`, `1.95×`); `Ray` overtakes both at `N = 3600` (**`603.64 ms/step`, `2.24×`**). Energy drift stays below `0.0017%` over 200 steps.  
**Proof:** Reproduce via `make bench`, raw table in [benchmarks/results.csv](benchmarks/results.csv), and charts [docs/extension_time_vs_n.png](docs/extension_time_vs_n.png) and [docs/energy_drift.png](docs/energy_drift.png).  
**Limits:** For small `N <= 600` at `P = 10`, all three distributed engines are **slower than serial** (`0.10×–0.81×`) because communication/task-scheduling overhead exceeds $O(N^2)$ compute; Ring `Sendrecv` also pays $P-1$ sequential point-to-point hops per step (slower than `Allgatherv` at `P = 10`, `352.74` vs. `269.59 ms/step` for `N = 2400`).

![Time per Step vs N](docs/extension_time_vs_n.png)
![Energy Drift](docs/energy_drift.png)

## 8. Correctness

`tests/test_correctness.py` runs the plain serial oracle against MPI `Allgatherv`, MPI Ring `Sendrecv`, and Ray on identical seeded initial conditions, checks both final positions and final velocities with `np.allclose` (`rtol=1e-10, atol=1e-12`), and verifies mechanical energy conservation (`max_rel_drift_pct <= 0.05%`), printing `PASS` across all 15 test cases (`P = 2, 4, 6, 10` for `N = 240`, plus uneven `N = 103` at `P = 6`). _(Observed max diffs: `0.000e+00` for `Allgatherv` and `Ray`; `<= 2.776e-16` for `Ring` due to cyclic block summation order.)_

## 9. What broke and how we fixed it

`make smoke-ray` reported all 5 Ray nodes (`0.0/10.0 CPU`) during startup and immediately failed on the next command with `Ray is not running at node0:6379`. Container logs and `ps aux` showed `node0`'s Ray head died from PTY `SIGHUP` when an interactive `docker compose exec` exited; detaching with `nohup setsid` in `src/distributed/ray_up.sh` and adding `-T` in `Makefile` fixed it permanently. See [docs/FAILURE_LOG.md](docs/FAILURE_LOG.md) for full evidence.

## 10. Limitations and next steps

- **Small-$N$ overhead:** At `N = 240` (`P = 10`), distributed runs are slower than serial (`28.19–82.76 ms/step` vs. `8.66 ms/step`) due to collective/task-dispatch latency.
- **Host-core oversubscription:** All 5 Docker containers run on a single host machine, so pushing past `P = 6` to `P = 8, 10` degrades speedup across all three distributed backends.
- **Algorithmic & fault-tolerance limits:** Direct summation remains $O(N^2)$ per step; MPI jobs are not fault-tolerant if a rank exits, whereas Ray tasks are stateless and retryable on worker failure (next steps: Barnes–Hut $O(N \log N)$ tree forces and MPI vs. Ray fault-injection comparison).

## 11. Tech stack with versions

- **OS / Container:** Debian `bookworm-slim` + Docker Compose (5 nodes: `node0..node4`)
- **Python:** 3.11.2
- **MPI:** Open MPI 4.1.4 + `mpi4py` 3.1.4
- **Distributed Tasks:** Ray 2.60.0
- **Numerical:** NumPy 1.24.2

## 12. Acknowledgements

- **Course:** SCx61 Distributed Computing, Faculty of Computers and AI, Benha University (Instructor & TAs).
- **References:** Barnes & Hut (1986), _Nature_ 324, 446–449; `mpi4py` official documentation; Ray documentation; SCx61 Weeks 1–5 course reference labs.
