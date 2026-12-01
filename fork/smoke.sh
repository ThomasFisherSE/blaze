#!/usr/bin/env bash
# Fork-local: run stage-0 blaze over a fixture crate and report each command's result.
# Usage: fork/smoke.sh [fixture-dir]   (default: $BF/fixtures/hello-x86)
# Each command's output goes to $BF/logs/smoke-<cmd>.log; a summary line per command is printed.
set -uo pipefail
src=$(cd "$(dirname "$0")/.." && pwd -P)
BF=${BF:-/mnt/fast-storage/blaze-fork}   # workspace for toolchain, target, store; outside the checkout
fixture=${1:-$BF/fixtures/hello-x86}
workers=${BLAZE_WORKERS:-3}   # fewer io_uring rings: ENOMEM under memory fragmentation (FORK.md)
mkdir -p "$BF/logs" "$BF/tmp"
cd "$fixture"
for cmd in check build "build --release" run test; do
  name=$(echo "$cmd" | tr ' -' '__')
  HOME=$BF/home TMPDIR=$BF/tmp timeout 1800 nice -n 19 "$BF/stage0/blaze" $cmd --workers "$workers" \
    >"$BF/logs/smoke-$name.log" 2>&1
  rc=$?
  printf '%-16s rc=%-3s %s\n' "$cmd" "$rc" "$(grep -v '^\s*$' "$BF/logs/smoke-$name.log" | tail -1 | cut -c1-160)"
done
