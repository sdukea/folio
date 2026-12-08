#!/usr/bin/env bash
# Check out every commit on the `reference` branch after SINCE and run ruff and pytest on it,
# including the tests that need the real model weights. Prints one line per commit.
#
#   roadmap/scripts/check_reference.sh <path to python env bin dir> [SINCE]
#
# Example: roadmap/scripts/check_reference.sh ~/folio-env/bin main
set -u
BIN=${1:?"give the bin/ folder of a Python env with folio's dependencies"}
SINCE=${2:-main}
ROOT=$(git rev-parse --show-toplevel)
WT=$(mktemp -d)/check
git worktree add -q --detach "$WT" main
ln -sfn "$ROOT/models" "$WT/models"
ln -sfn "$ROOT/data" "$WT/data"
status=0
for c in $(git rev-list --reverse "$SINCE..reference"); do
  git -C "$WT" checkout -q "$c"
  day=$(git -C "$WT" log -1 --format=%B | sed -n 's/^Day: //p')
  lint="ok"
  if grep -q tool.ruff "$WT/pyproject.toml" 2>/dev/null; then
    (cd "$WT" && "$BIN/ruff" check -q . >/dev/null 2>&1 && "$BIN/ruff" format -q --check . >/dev/null 2>&1) || { lint="FAIL"; status=1; }
  fi
  if [ -d "$WT/tests" ]; then
    res=$(cd "$WT" && PYTHONPATH="$WT" "$BIN/python" -m pytest -q -p no:cacheprovider 2>&1 | tail -1)
    case "$res" in *failed*|*error*) status=1 ;; esac
  else
    res="no tests"
  fi
  printf '%-10s lint:%-4s %s | %s\n' "${day:--}" "$lint" "$res" "$(git -C "$WT" log -1 --format=%s | cut -c1-50)"
done
git worktree remove --force "$WT"
exit $status
