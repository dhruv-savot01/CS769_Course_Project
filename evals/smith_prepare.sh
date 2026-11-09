#!/bin/bash
# Build the sandbox image for one SWE-smith task, tagged cs769-smith/<instance>:v1.
#   evals/smith_prepare.sh <instance_id> <mirror, e.g. swesmith/owner__repo.abc12345> <base image>
# SWE-smith keeps each task on a branch of its GitHub mirror: the first commit adds the bug, the second removes the
# tests that show it. The sandbox gets that branch's files as one commit with no history, so the agent can't read
# the bug or the removed tests from git. Grading uses the original image and SWE-smith's own harness (grade_smith.py).
set -euo pipefail
instance=$1
mirror=$2
base=$3
tag="cs769-smith/$(echo "$instance" | tr '[:upper:]' '[:lower:]'):v1"
if docker image inspect "$tag" >/dev/null 2>&1; then echo "$tag"; exit 0; fi
docker image inspect "$base" >/dev/null 2>&1 || docker pull -q "$base" >/dev/null
here=$(cd "$(dirname "$0")" && pwd)
script=$(base64 -w0 "$here/scrub_git.sh")
docker build -q --no-cache --label cs769.runner=1 -t "$tag" -f - "$here" >/dev/null <<EOF
FROM $base
RUN cd /testbed && git fetch -q https://github.com/$mirror.git $instance && git checkout -q -f FETCH_HEAD \
 && git checkout -q --orphan cs769-task && git add -A \
 && git -c core.hooksPath=/dev/null -c user.name=cs769 -c user.email=cs769@localhost commit -q --no-verify -m task \
 && echo $script | base64 -d | bash >/dev/null
EOF
check=$(docker run -d --rm --label cs769.runner=1 "$tag" tail -f /dev/null)
trap 'docker stop -t 0 "$check" >/dev/null' EXIT
commits=$(docker exec "$check" bash -c 'cd /testbed && git log --all --format=%H | wc -l')
[ "$commits" = 1 ] || { echo "$tag has $commits commits, expected 1" >&2; exit 1; }
echo "$tag"
