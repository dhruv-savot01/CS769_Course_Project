# Shared memory of nodes that refused our jobs recently (busy GPUs, full Docker disk, no /fsx), so every submit
# helper skips them for two hours instead of finding them again one by one. Sourced by the helpers.
BUSY_FILE=/home/cs769_dhruv/runs/busy_nodes.txt
busy_exclude() {  # prints a comma list: static exclusions plus nodes refused in the last two hours
  local now cutoff; now=$(date +%s); cutoff=$((now - 7200))
  { echo "${1:-}" | tr ',' '\n'; [ -f "$BUSY_FILE" ] && awk -v c=$cutoff '$1 >= c {print $2}' "$BUSY_FILE"; } | grep -v '^$' | sort -u | paste -sd,
}
busy_add() { echo "$(date +%s) $1" >> "$BUSY_FILE"; }
