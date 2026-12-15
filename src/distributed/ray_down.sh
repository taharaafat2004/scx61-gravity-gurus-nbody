#!/usr/bin/env bash
# Adapted from reference_labs/5-Ray/work/ray_down.sh for 5 nodes.
for n in node4 node3 node2 node1 node0; do
    echo "== stopping Ray on $n"
    ssh "$n" "ray stop --force" 2>&1 | tail -1
done
