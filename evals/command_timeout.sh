#!/bin/bash
# Cap every agent command in the SWE-bench task containers at LIMIT seconds (default 30 min),
# for all models. EvalScope runs each bash tool call as `timeout -s TERM -k 5s <T>s bash -lc ...`
# with T chosen by the model and no upper bound (gpt-oss passes 10000-180000 s), so a command
# that hangs (e.g. `grep -R ... ..` reading /proc) can block a task, and with it the whole
# batch, for hours. This sends SIGTERM to any such `timeout` older than LIMIT; timeout forwards
# it to the command's process group, exactly as if its own limit had fired, and the model gets
# the result and continues. Test runs during scoring don't use this wrapper and are not touched.
LIMIT=${LIMIT:-1800}
LOG=${LOG:?set LOG}
IMAGES=${IMAGES:?set IMAGES}  # Images this run pulled. Containers from anything else may be someone else's, so they're left alone.

exec 9> /tmp/cs769-command_timeout.lock
flock -n 9 || { echo "command_timeout.sh is already running"; exit 1; }
echo "$(date -u '+%F %T') started, limit ${LIMIT}s" >> "$LOG"
while true; do
  touch "$IMAGES"
  for c in $(docker ps --format '{{.ID}}:{{.Image}}' | grep -F -f "$IMAGES"); do
    id=${c%%:*}; img=${c#*swebench/sweb.eval.x86_64.}
    docker exec "$id" ps -eo pid=,etimes=,args= 2>/dev/null \
      | awk -v lim="$LIMIT" '$2 > lim && $3 == "timeout" && $4 == "-s" && $5 == "TERM"' \
      | while read -r pid secs args; do
          docker exec "$id" kill -TERM "$pid" 2>/dev/null \
            && echo "$(date -u '+%F %T') $img $id: stopped after $((secs / 60)) min: ${args:0:200}" >> "$LOG"
        done
  done
  sleep 30
done
