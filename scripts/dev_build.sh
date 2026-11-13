#!/usr/bin/env bash
# Publish a spforge checkout as an unchecked dev build, in seconds.
#
#     scripts/dev_build.sh NAME          # this checkout (the current directory's)
#
# Commits HEAD plus every uncommitted change (tracked and untracked, not
# ignored) without touching your branch or index, and pushes it to
# origin dev/NAME. No check runs: the commit is plumbing (no commit hooks),
# and the dev/* push skips hooks, so a checkout on an old base (the
# monorepo's pin) never runs its old, slow push hook; CI ignores dev/*.
# Only dev/* is pushed this way: every other push runs its hooks.
# Prints the dev commit, which a monorepo staged run installs with
#     deploy/aws/candidate.py run nba --spforge dev/NAME ...
# (candidate.py --spforge PATH runs this script, from origin/main, on PATH.)
#
# A dev build is an experiment, never a release: monorepo main refuses to pin
# it and promotion refuses what it fits. Keep the change by pushing it to main
# the checked way; drop it with
#     ~/bin/agent_cleanup dev-build --repo ~/code/player-performance-ratings NAME
set -euo pipefail
name=${1:?usage: scripts/dev_build.sh NAME}
case $name in dev/*) name=${name#dev/} ;; esac
[[ $name =~ ^[A-Za-z0-9._-]+$ ]] || { echo "NAME: letters, digits, . _ - only" >&2; exit 2; }
started=$(date +%s%N)
top=$(git rev-parse --show-toplevel)
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
index=$scratch/index
GIT_INDEX_FILE=$index git -C "$top" read-tree HEAD
GIT_INDEX_FILE=$index git -C "$top" add -A
tree=$(GIT_INDEX_FILE=$index git -C "$top" write-tree)
if [ "$tree" = "$(git -C "$top" rev-parse 'HEAD^{tree}')" ]; then
    commit=$(git -C "$top" rev-parse HEAD)
else
    commit=$(git -C "$top" commit-tree "$tree" -p HEAD -m "dev build $name (unchecked; HEAD plus working tree)")
fi
git -C "$top" push --quiet --no-verify --force origin "$commit:refs/heads/dev/$name"
git -C "$top" update-ref "refs/remotes/origin/dev/$name" "$commit"
echo "dev/$name $commit ($(( ($(date +%s%N) - started) / 1000000 )) ms)"
