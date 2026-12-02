#!/usr/bin/env bash
# Fork-local: run one heavy command (a cargo build/test/check, or blaze over a large workspace)
# in one of this machine's build slots, waiting for a free one. Every agent working on the fork
# goes through this, so at most $BUILD_SLOTS (default 2) heavy commands run at once.
#
# Usage: ~/dev/blaze/fork/buildslot.sh <command> [args...]
# Put `timeout` inside (`buildslot.sh timeout 1800 nice -n 19 cargo ...`) so queueing time
# does not count against it. The slot is released when the command exits, however it exits.
#
# While .fork/locks/PAUSED exists nothing starts (the coordinator's pause switch).
#
# Waiters are served oldest first: each takes a numbered ticket, and only the $BUILD_SLOTS
# oldest live tickets may try for a slot. A ticket whose process has died is dropped.
set -uo pipefail
[ $# -gt 0 ] || { echo "usage: $0 <command> [args...]" >&2; exit 2; }
src=$(cd "$(dirname "$0")/.." && pwd -P)
locks=$src/.fork/locks
tickets=$locks/tickets
slots=${BUILD_SLOTS:-2}
mkdir -p "$tickets"
# BUILDSLOT_FIRST=1 puts this waiter at the head of the line (the coordinator's builds of `main`).
ticket=$tickets/${BUILDSLOT_FIRST:+0}$(date +%s%N).$$
: >"$ticket"
trap 'rm -f "$ticket"' EXIT
waited=0
my_turn() {
  local n=0 t pid
  for t in $(ls "$tickets" | sort); do
    pid=${t##*.}
    if ! kill -0 "$pid" 2>/dev/null; then rm -f "$tickets/$t"; continue; fi
    [ "$tickets/$t" = "$ticket" ] && return 0
    n=$((n + 1))
    [ "$n" -ge "$slots" ] && return 1
  done
  return 0
}
paused_said=0
while :; do
  # The owner needs the machine: no heavy command starts while $locks/PAUSED exists. Waiters keep
  # their place in line. The coordinator removes the file to resume.
  if [ -e "$locks/PAUSED" ]; then
    [ "$paused_said" -eq 0 ] && echo "buildslot: PAUSED by the coordinator (the owner is using the machine); waiting, place in line kept. Do not work around this: keep to reading and writing code until it resumes." >&2
    paused_said=1; sleep 20; waited=$((waited + 20)); continue
  fi
  if my_turn; then
    for i in $(seq 1 "$slots"); do
      exec 9>>"$locks/slot$i"
      if flock -n 9; then
        rm -f "$ticket"
        [ "$waited" -gt 0 ] && echo "buildslot: got slot $i after ${waited}s" >&2
        "$@" 9>&-   # the command does not inherit the lock: only this shell holds it
        exit $?
      fi
      exec 9>&-
    done
  fi
  [ "$waited" -eq 0 ] && echo "buildslot: slots busy, waiting in line" >&2
  sleep 10
  waited=$((waited + 10))
done
