#!/usr/bin/env bash
# Fork-local: run one heavy command (a cargo build/test/check, or blaze over a large workspace)
# in one of this machine's build slots, waiting for a free one. Every agent working on the fork
# goes through this, so at most $BUILD_SLOTS (default 2) heavy commands run at once.
#
# Usage: ~/dev/blaze/fork/buildslot.sh <command> [args...]
# Put `timeout` inside (`buildslot.sh timeout 1800 nice -n 19 cargo ...`) so queueing time
# does not count against it. The slot is released when the command exits, however it exits.
set -uo pipefail
[ $# -gt 0 ] || { echo "usage: $0 <command> [args...]" >&2; exit 2; }
src=$(cd "$(dirname "$0")/.." && pwd -P)
locks=$src/.fork/locks
slots=${BUILD_SLOTS:-2}
mkdir -p "$locks"
waited=0
while :; do
  for i in $(seq 1 "$slots"); do
    exec 9>>"$locks/slot$i"
    if flock -n 9; then
      [ "$waited" -gt 0 ] && echo "buildslot: got slot $i after ${waited}s" >&2
      "$@" 9>&-   # the command does not inherit the lock: only this shell holds it
      exit $?
    fi
    exec 9>&-
  done
  [ "$waited" -eq 0 ] && echo "buildslot: both slots busy, waiting" >&2
  sleep 10
  waited=$((waited + 10))
done
