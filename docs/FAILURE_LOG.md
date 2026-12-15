# Failure Log

## Failure: Ray head process dies immediately after `make smoke-ray` starts all 5 nodes (`Ray is not running at node0:6379`)

- **Symptom:**
  Running `make smoke-ray` from an interactive WSL terminal reported all 5 Ray nodes (`0.0/10.0 CPU`) during `ray_up.sh`, and then failed on the very next `Makefile` command:
  ```text
  == waiting for 5 nodes
  == cluster status:
   1 node_e8597c000d70d27eede6084c1eb5cff8d7e7dd67d3e037dfc1deca43
   1 node_87cc187b3564e2e7c2e9a91b3f68c761cfebe103624057f187ac5b6b
   1 node_34b73389bf64d9a9bcba1c99fb8969f79e59fc349ff7f966ee66230d
   1 node_cea3581fab9be3521f435c329e5d763894980361b484be673410a2fa
   1 node_3f5906ddbe33a927abfc039eaf1c18f238e01456be7ab802fcc8f192
   0.0/10.0 CPU
  docker compose exec -u student -w /home/student/work node0 bash -lc "PYTHONPATH=/home/student/work python3 -c '...'"
  Ray is not running at node0:6379.
  Fix: run `make ray-up` (or `bash src/distributed/ray_up.sh` on node0), then try again.
  make: *** [Makefile:22: smoke-ray] Error 1
  ```

- **Hypotheses:**
  1. `node0` DNS resolution or `ray start --head` listening address mismatch caused `socket.create_connection(("node0", 6379))` to fail even while Ray was still running.
  2. Ray's head process (`gcs_server` / `raylet`) crashed on `node0` right after worker registration due to a configuration or port error.
  3. `docker compose exec` (without `-T`) allocated a pseudo-TTY from the interactive WSL shell, so exiting `ray_up.sh` closed the PTY and delivered `SIGHUP` to Ray's background head processes on `node0`.

- **Tests:**
  1. Checked host resolution and listening sockets inside `node0`:
     ```bash
     docker compose exec -T -u student -w /home/student/work node0 bash -lc "getent hosts node0; ss -tlnp | grep 6379 || true; ps aux | grep -E 'ray|gcs' || true"
     ```
     Observed `172.18.0.2      node0`, no listener on `6379`, and no `gcs_server` or `raylet` process running on `node0`. Hypothesis 1 rejected.
  2. Inspected Ray logs on `node0` (`/tmp/ray/session_latest/logs/gcs_server.out`, `gcs_server.err`, `raylet.out`) and `node1` (`/tmp/ray/session_latest/logs/raylet.out`):
     - `node0` `gcs_server.out` showed all 5 nodes (`172.18.0.2`–`172.18.0.6`) registering cleanly with empty `gcs_server.err` and `raylet.err` logs.
     - `node1` `raylet.out` showed `ray_syncer.cc:108: Connection to the node was broken, reconnecting. node_id=0000...` starting right after `node0` disappeared. Hypothesis 2 rejected.
  3. Compared non-TTY execution (`wsl bash -lc "... make smoke-ray"`, which kept `gcs_server` alive across separate `docker compose exec` calls) against an interactive PTY terminal (`make smoke-ray` in user's shell, which failed consistently). Confirmed PTY teardown `SIGHUP` behavior on `docker compose exec`. Hypothesis 3 confirmed.

- **Root cause:**
  Running `docker compose exec` from an interactive terminal without `-T` allocates a pseudo-TTY for `bash -lc "bash src/distributed/ray_up.sh"`. When `ray_up.sh` finishes and the PTY closes, `node0`'s `ray start --head` background processes (`gcs_server`, `raylet`) receive `SIGHUP` and terminate, leaving `node0:6379` unreachable for the next command. (In the Week 5 lab, students stayed inside an interactive `docker exec -it ... bash` shell so the PTY never closed.)

- **Fix:**
  - Detached Ray head and worker processes from any controlling TTY using `nohup setsid ... </dev/null` and `ssh -n` in `src/distributed/ray_up.sh`.
  - Added `-T` (disable pseudo-TTY allocation) to non-interactive `docker compose exec` targets in `Makefile`.

- **Verification:**
  - Command used (simulating an interactive PTY in WSL):
    ```bash
    script -q -e -c 'make smoke-ray' /dev/null
    ```
  - Actual output:
    ```text
    == cluster status:
     1 node_06fafb65f883818b7926d8882ac23bbc6e5a5a82bb8fcd65fce29309
     1 node_6722dceae3ae15a7648b197667c98cb2a2d109635f77783a29d80afe
     1 node_55d8a47369bdb2e5bc131b7dc7787f37e883604c0f6c6cc82782c611
     1 node_6dd6f1e08e2732f995869f45b4251ccf39e155c9a6139a6e45b30482
     1 node_8c8797cf01b5de52459d541cb784d6d817b19aa736d82d38984e5ae8
     0.0/10.0 CPU
    2026-12-10 03:58:28,925	INFO worker.py:1841 -- Connecting to existing Ray cluster at address: node0:6379...
    2026-12-10 03:58:28,955	INFO worker.py:2038 -- Connected to Ray cluster.
    Ray CPUs: 10 Tasks per node: {'node0': 1, 'node1': 3, 'node3': 3, 'node4': 3}
    ```

- **AI use:**
  - **What we asked the AI:** Shared the exact `make smoke-ray` terminal error (`Ray is not running at node0:6379` immediately after `0.0/10.0 CPU`).
  - **What it proposed:** First tested a TCP readiness check in `ray_up.sh`; when the failure reproduced in an interactive terminal, proposed diagnosing `ps aux`, `ss -tlnp`, and `/tmp/ray/session_latest/logs/*` across `node0` and `node1`, then traced it to `docker compose exec` PTY `SIGHUP` and proposed `nohup setsid` + `docker compose exec -T`.
  - **What we verified or rejected:** Rejected the idea that a TCP startup race alone explained it after reproducing the crash in an interactive shell; independently verified empty `.err` logs, `node1`'s broken-connection log, and the final fix under `script -q -e -c 'make smoke-ray' /dev/null`.
