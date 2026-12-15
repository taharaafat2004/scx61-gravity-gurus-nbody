"""Connect to the 5-node Ray cluster or local fallback cleanly.

Adapted from reference_labs/5-Ray/work/ray_connect.py.
"""

from __future__ import annotations

import os
import socket
import sys

import ray

HEAD = "node0"
PORT = 6379


def connect(**kwargs) -> None:
    """Connect to the Ray head at node0:6379 (or local mode if RAY_ADDRESS=local)."""
    if "runtime_env" not in kwargs:
        kwargs["runtime_env"] = {"env_vars": {"PYTHONPATH": "/home/student/work"}}

    if os.environ.get("RAY_ADDRESS") == "local":
        ray.init(address="local", **kwargs)
        print("LOCAL MODE: one machine, no cluster", flush=True)
        return

    try:
        socket.create_connection((HEAD, PORT), timeout=2).close()
    except OSError:
        sys.exit(
            f"Ray is not running at {HEAD}:{PORT}.\n"
            f"Fix: run `make ray-up` (or `bash src/distributed/ray_up.sh` on node0), then try again."
        )

    ray.init(address=f"{HEAD}:{PORT}", **kwargs)
