#!/bin/bash
# Build the sandbox image for one task from a prebuilt task image (SWE-rebench-V2, MEnvData-SWE).
#   evals/prepare_image.sh <tag> <task image> <repo dir in the image> <base commit> ["<paths to delete>"]
# The repo is put at the task's base commit with no future history (see scrub_git.sh), and /testbed points at it,
# so the agent gets the same prompt and paths as on SWE-bench. Grading uses the original image.
# Base "HEAD" keeps the image's own checkout (R2E-Gym images are already at the task's commit). Paths to delete are
# files the agent must not see, such as R2E-Gym's hidden tests (/r2e_tests) and its test script.
set -euo pipefail
tag=$1; image=$2; workdir=$3; base=$4; hide=${5:-}
if docker image inspect "$tag" >/dev/null 2>&1; then echo "$tag"; exit 0; fi
docker image inspect "$image" >/dev/null 2>&1 || docker pull -q "$image" >/dev/null
here=$(cd "$(dirname "$0")" && pwd)
script=$(base64 -w0 "$here/scrub_git.sh")
link=true
[ "$workdir" != /testbed ] && link="ln -sfn $workdir /testbed"
hide_cmd=""
# With paths to hide (R2E-Gym), the image's uncommitted environment edits (compatibility fixes to old code, setup
# scripts) are committed after the paths are deleted, so the agent starts from a clean tree and its git diff holds only
# its own changes. Grading applies that diff to the original image, which has the same edits. "git reset --hard" would
# undo them and the old code then fails to import (seen on aiohttp and pandas).
[ -n "$hide" ] && hide_cmd=" && rm -rf $hide && git add -A && git -c user.name=env -c user.email=env@localhost commit -q --allow-empty -m 'environment setup'"
docker build -q --no-cache --label cs769.runner=1 -t "$tag" -f - "$here" >/dev/null <<EOF
FROM $image
RUN $link && cd $workdir && git config --global --add safe.directory '*' && { [ "$base" = HEAD ] || git reset -q --hard $base; } \
 && echo $script | base64 -d | bash >/dev/null$hide_cmd
WORKDIR /testbed
EOF
check=$(docker run -d --rm --label cs769.runner=1 "$tag" tail -f /dev/null)
trap 'docker stop -t 0 "$check" >/dev/null' EXIT
head=$(docker exec "$check" bash -c 'cd /testbed && git rev-parse HEAD')
[ "$base" = HEAD ] || [ "$head" = "$base" ] || { echo "$tag is at $head, expected $base" >&2; exit 1; }
for h in $hide; do docker exec "$check" test -e "$h" && { echo "$tag still has $h" >&2; exit 1; }; done
all=$(docker exec "$check" bash -c 'cd /testbed && git log --all --format=%H | wc -l')
ancestors=$(docker exec "$check" bash -c 'cd /testbed && git log --format=%H | wc -l')
[ "$all" = "$ancestors" ] || { echo "$tag still has commits past its base: $all vs $ancestors" >&2; exit 1; }
echo "$tag"
