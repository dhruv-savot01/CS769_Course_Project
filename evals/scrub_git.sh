#!/bin/bash
# Remove everything in a task's repo that isn't an ancestor of its checked-out commit, so an agent can't read the
# fix from the repo's future. SWE-Gym images hold the whole history, with commits from years after the task.
# Runs inside the image build. Prints the commit it kept.
set -euo pipefail
cd /testbed
branch=$(git symbolic-ref -q --short HEAD || true)
# Tags on the checkout's own history stay: they reveal nothing new, and pandas and others take their version from them.
git for-each-ref --format='%(refname)' | { grep -vx "refs/heads/$branch" || true; } | while read -r ref; do
  case "$ref" in
    refs/tags/*) git merge-base --is-ancestor "$ref^{commit}" HEAD 2>/dev/null && continue ;;
  esac
  git update-ref -d "$ref"
done
for remote in $(git remote); do git remote remove "$remote"; done
for pseudo in ORIG_HEAD FETCH_HEAD MERGE_HEAD; do git update-ref -d "$pseudo" 2>/dev/null || true; done
# Old git (e.g. Ubuntu 16.04 in Multi-SWE-bench's ponyc images) leaves a dangling refs/remotes/origin/HEAD after the
# remote is removed, and `git gc` then fails; remote refs are already meant to be gone.
rm -rf "$(git rev-parse --git-dir)/refs/remotes"; sed -i '/ refs\/remotes\//d' "$(git rev-parse --git-dir)/packed-refs" 2>/dev/null || true
git stash clear
git reflog expire --expire=now --all
git gc -q --prune=now
git rev-parse HEAD
