# Gravity Gurus — Distributed N-Body Gravity Simulation

Distributed 3D N-Body Gravity Simulation on a 3-node Docker MPI cluster comparing `Allgatherv` vs. Ring `Sendrecv` communication *(measured speedup will be added after Phase 3 benchmarking)*.

## 1. Team
- **Team Name:** Gravity Gurus
- **Members and GitHub accounts:**
  - **Member 1 — Abdulhalim Nasr Hassan AbolAta AbolAta** (`@abdelhalim-nasrh-crypto`) — Docker & cluster infrastructure
  - **Member 2 — Ziad Mohammad Shawky Mahmoud** (`@ziadm2004`) — repository structure, tests/docs/benchmarks skeleton, distributed module structure
  - **Member 3 — Osama Mohammad Helal Mohammad Eissa** (`@Osama-Helal12`) — initial conditions and input data
  - **Member 4 — Taha Raafat Mostafa Fahmy** (`@taharaafat2004`) — physics engine and numerical integration
  - **Member 5 — Abdulrahman Ahmed Mohammad Mohammad** (`@Abdulrahman-Hekal`) — serial baseline, Makefile, and project documentation
- **Course:** SCx61 Distributed Computing, BFCAI Benha University, Fall 2026

## 2. Demo
- **Demo Video:** `[pending-demo-video-link]` *(to be added in Phase 4)*
- **LinkedIn Post:** `[pending-linkedin-post-link]` *(to be added by Sat 26/12)*
- **Screenshot / Preview:** *(to be added to `docs/screenshots/` in Phase 2–4)*

## 3. The problem
Direct gravitational $N$-body simulation computes pairwise interactions between every pair of particles, requiring $O(N^2)$ force evaluations per time step. For large particle counts and long Velocity-Verlet integrations, a single process becomes too slow, so distributing body force calculations across multiple MPI nodes is required while exchanging particle positions every step.

## 4. Architecture
- **Cluster Diagram:** `docs/architecture.png` *(to be added in Phase 4)*
- **Nodes & Processes:** 3 Docker containers (`node0`, `node1`, `node2`) on `clusternet`, with `hostfile` defining 2 MPI slots per node (6 slots total).
- **Work Split:** Each rank owns a contiguous subset of bodies ($n_{\text{local}} \approx N/P$) and computes Velocity-Verlet updates and gravitational accelerations for its local bodies.
- **Communication:** Every step, ranks exchange updated body positions either via collective `Allgatherv` or explicit point-to-point Ring `Sendrecv` rounds.

## 5. Quick start
> Currently at **Phase 1 (Serial Baseline)**. `make run` executes the serial baseline on `data/sample/sample_n240_seed42.npz`; `make test` and `make bench` will be enabled in Phases 2–3.

```bash
git clone https://github.com/[org-or-user]/scx61-gravity-gurus-nbody.git && cd scx61-gravity-gurus-nbody
docker compose up -d --build
make smoke
make run
make test
make bench
docker compose down
```

## 6. Results
*(Pending Phase 3 benchmarks — `benchmarks/results.csv` and `docs/speedup.png` will be placed here.)*

## Our extension
**Problem it solves:** Galaxy and particle simulations spend significant time exchanging positions across ranks; the communication pattern decides scalability and memory overhead.  
**Course concept used:** Week 2 Point-to-Point (`Sendrecv`) vs. Week 3 Collectives (`Allgather` / `Allgatherv`).  
**What we built:** Two interchangeable position-exchange strategies (`Allgatherv` collective vs. explicit $P-1$ Ring `Sendrecv` block circulation) inside the same Velocity-Verlet N-body engine.  
**Baseline:** Collective `Allgatherv` on identical seeded initial conditions, softening $\epsilon$, $\Delta t$, and step count.  
**Result:** `[pending measured ms/step vs. N and speedup]`  
**Proof:** `[pending reproducible command + docs/extension_time_vs_n.png]`  
**Limits:** `[pending honest findings after Phase 3 experiments]`

## 7. Correctness
*(Pending Phase 2 — `tests/test_correctness.py` will verify serial vs. `Allgatherv` vs. Ring `Sendrecv` positions/velocities via `np.allclose` and check mechanical energy conservation.)*

## 8. What broke and how we fixed it
*(Pending genuine debugging incident in `docs/FAILURE_LOG.md`.)*

## 9. Limitations and next steps
*(Pending empirical analysis in Phase 3–4.)*

## 10. Tech stack with versions
- **OS / Container:** Debian `bookworm-slim` + Docker Compose (`node0`, `node1`, `node2`)
- **Python:** 3.11.2
- **MPI:** Open MPI 4.1.4 + `mpi4py` 3.1.4
- **Numerical:** NumPy 1.24.2

## 11. Acknowledgements
- **Course:** SCx61 Distributed Computing, Faculty of Computers and AI, Benha University (Instructor & TAs).
- **References:** Barnes & Hut (1986), *Nature* 324, 446–449; `mpi4py` official documentation; SCx61 Weeks 1–4 course reference labs.

## 12. Team contribution map
See [`CONTRIBUTIONS.md`](CONTRIBUTIONS.md) for the agreed file ownership and commit responsibilities for all five members.
