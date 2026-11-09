#!/bin/bash
# Rebuild the RL v2 pool from screening every 30 minutes, until the run stops.
cd "$(dirname "$0")/../data"
while [ ! -e /home/cs769_dhruv/runs/rl-v2/STOP ]; do
  echo "$(date -u +%T) $(python3 build_rl_pool.py --out /home/cs769_dhruv/runs/rl-v2/pool.txt 2>&1 | tail -1)"
  sleep 1800
done
