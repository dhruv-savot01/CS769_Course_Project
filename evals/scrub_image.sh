#!/bin/bash
# Replace our copy of a task image with one whose repo has no future, and prove it still works. See scrub_git.sh.
#   evals/scrub_image.sh <image>
# Building on top of the image keeps its start command. Fails unless a container from the new image stays up,
# runs commands, and can't see commits past its checkout.
set -euo pipefail
image=$1
here=$(cd "$(dirname "$0")" && pwd)
# The script goes in encoded, so that no copy of it stays in the image for the agent to find.
script=$(base64 -w0 "$here/scrub_git.sh")
docker build -q --no-cache -t "$image" -f - "$here" >/dev/null <<EOF
FROM $image
RUN echo $script | base64 -d | bash
EOF
check=$(docker run -d --rm --label cs769.runner=1 "$image" tail -f /dev/null)
trap 'docker stop -t 0 "$check" >/dev/null' EXIT
sleep 1
[ "$(docker inspect -f '{{.State.Running}}' "$check")" = true ] || { echo "container from $image is not running"; exit 1; }
all=$(docker exec "$check" bash -c 'cd /testbed && git log --all --format=%H | wc -l')
ancestors=$(docker exec "$check" bash -c 'cd /testbed && git log --format=%H | wc -l')
[ "$all" = "$ancestors" ] || { echo "$image still has commits past its checkout: $all vs $ancestors"; exit 1; }
echo "scrubbed $image: $ancestors commits, start command $(docker inspect -f '{{json .Config.Entrypoint}} {{json .Config.Cmd}}' "$image")"
