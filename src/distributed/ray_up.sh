#!/usr/bin/env bash
# Adapted from reference_labs/5-Ray/work/ray_up.sh for a 5-node cluster.
# Run ON node0 (or via `make ray-up`):
#     bash src/distributed/ray_up.sh
# node0 = head, node1..node4 = workers (2 CPUs each = 10 CPUs total).
set -u

CPUS=2
MEM=200000000
NODES=(node0 node1 node2 node3 node4)
WORKERS=(node1 node2 node3 node4)

echo "== stopping any old Ray processes on ${NODES[*]}"
for n in "${NODES[@]}"; do
    ssh -n "$n" "ray stop --force" >/dev/null 2>&1
done

echo "== starting Ray head on node0"
nohup setsid ray start --head --port=6379 --num-cpus=$CPUS --object-store-memory=$MEM \
    --disable-usage-stats </dev/null >/tmp/ray_head.log 2>&1 || { cat /tmp/ray_head.log; exit 1; }

for n in "${WORKERS[@]}"; do
    echo "== starting Ray worker on $n"
    ssh -n "$n" "nohup setsid ray start --address=node0:6379 --num-cpus=$CPUS --object-store-memory=$MEM \
        --disable-usage-stats </dev/null >/tmp/ray_$n.log 2>&1" || { echo "FAILED on $n:"; tail -5 /tmp/ray_$n.log; }
done

echo "== waiting for 5 nodes"
for _ in $(seq 1 30); do
    [ "$(ray status 2>/dev/null | grep -c '^ 1 node_')" = 5 ] && break
    sleep 1
done

python3 -c "import socket; socket.create_connection(('node0', 6379), timeout=5).close()"

echo "== cluster status:"
ray status 2>/dev/null | grep -E "^ [0-9]+ node_|CPU$"
