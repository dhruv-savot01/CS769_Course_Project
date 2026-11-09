#!/bin/bash
# Build the sandbox image for one task from a prebuilt task image (SWE-rebench-V2, MEnvData-SWE).
#   evals/prepare_image.sh <tag> <task image> <repo dir in the image> <base commit>
# The repo is put at the task's base commit with no future history (see scrub_git.sh), and /testbed points at it,
# so the agent gets the same prompt and paths as on SWE-bench. Grading uses the original image.
set -euo pipefail
tag=$1; image=$2; workdir=$3; base=$4
if docker image inspect "$tag" >/dev/null 2>&1; then echo "$tag"; exit 0; fi
docker image inspect "$image" >/dev/null 2>&1 || docker pull -q "$image" >/dev/null
here=$(cd "$(dirname "$0")" && pwd)
script=$(base64 -w0 "$here/scrub_git.sh")
link=true
[ "$workdir" != /testbed ] && link="ln -sfn $workdir /testbed"
docker build -q --no-cache --label cs769.runner=1 -t "$tag" -f - "$here" >/dev/null <<EOF
FROM $image
RUN $link && cd $workdir && git config --global --add safe.directory '*' && git reset -q --hard $base \
 && echo $script | base64 -d | bash >/dev/null
WORKDIR /testbed
EOF
check=$(docker run -d --rm --label cs769.runner=1 "$tag" tail -f /dev/null)
trap 'docker stop -t 0 "$check" >/dev/null' EXIT
head=$(docker exec "$check" bash -c 'cd /testbed && git rev-parse HEAD')
[ "$head" = "$base" ] || { echo "$tag is at $head, expected $base" >&2; exit 1; }
all=$(docker exec "$check" bash -c 'cd /testbed && git log --all --format=%H | wc -l')
ancestors=$(docker exec "$check" bash -c 'cd /testbed && git log --format=%H | wc -l')
[ "$all" = "$ancestors" ] || { echo "$tag still has commits past its base: $all vs $ancestors" >&2; exit 1; }
echo "$tag"
