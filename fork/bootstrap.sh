#!/usr/bin/env bash
# Fork-local: fresh stage-0 bootstrap of blaze on an x86-64 Linux desktop, fully isolated.
# Builds blaze with cargo + the pinned nightly (as upstream's v0.20261127.0 seed release did),
# cuts the toolchain shelf into an isolated blaze home, and leaves the user's ~/.blaze,
# ~/.cargo, ~/.rustup and rustup default untouched.
#
# Usage: fork/bootstrap.sh            (everything goes in the checkout's ignored .fork/ and target/)
# Output: $BF/stage0/{blaze,blaze-launcher,blaze-fact-shim}, shelf in $BF/home/.blaze/v2/toolchain
set -euo pipefail
src=$(cd "$(dirname "$0")/.." && pwd -P)
. "$src/fork/env.sh"   # BF=$src/.fork, isolated rustup/cargo, CARGO_TARGET_DIR=$src/target
# Keep the workspace out of git on every branch (patch/* branches don't carry fork files).
grep -qx '/.fork/' "$(git -C "$src" rev-parse --git-path info/exclude)" 2>/dev/null \
  || echo '/.fork/' >> "$(git -C "$src" rev-parse --git-path info/exclude)"
mkdir -p "$BF"/{logs,tmp,stage0,registry-cache,home/.blaze/v2/toolchain}
log=$BF/logs

echo "toolchain $RUSTUP_TOOLCHAIN -> $RUSTUP_HOME"
nice -n 19 rustup toolchain install "$RUSTUP_TOOLCHAIN" --profile minimal >"$log/rustup-install.log" 2>&1

echo "stage-0 blaze (cargo, -j$CARGO_BUILD_JOBS) -> $log/stage0-cargo.log"
(cd "$src" && nice -n 19 cargo build --locked --release -p blaze-cli --bin blaze --bin blaze-fact-shim \
  -p blaze-launcher --bin blaze-launcher -p scripts --bin toolchain_cut) >"$log/stage0-cargo.log" 2>&1
cp "$CARGO_TARGET_DIR"/release/{blaze,blaze-launcher,blaze-fact-shim} "$BF/stage0/"

echo "toolchain shelf (check mode: PINNED must be this tree's cut) -> $log/toolchain-cut.log"
targets='["aarch64-apple-darwin", "aarch64-unknown-linux-gnu", "wasm64-blaze-wasip1", "x86_64-unknown-linux-gnu"]'
(cd "$src" && HOME=$BF/home nice -n 19 "$CARGO_TARGET_DIR/release/toolchain_cut" \
  "{\"tree\": \"$src\", \"targets\": $targets, \"registry\": \"$BF/registry-cache\", \"sources\": \"\", \"shelf\": \"$BF/home/.blaze/v2/toolchain\", \"write_pin\": false, \"check\": true, \"macro_side\": true, \"fetch\": true}" \
  && HOME=$BF/home nice -n 19 "$CARGO_TARGET_DIR/release/toolchain_cut" \
  "{\"tree\": \"$src\", \"targets\": $targets, \"registry\": \"$BF/registry-cache\", \"sources\": \"\", \"shelf\": \"$BF/home/.blaze/v2/toolchain\", \"write_pin\": false, \"check\": false, \"macro_side\": true, \"fetch\": true}") \
  >"$log/toolchain-cut.log" 2>&1
echo "clang shelf (the pinned x64 LLVM, about 2 GB to download, 688M unpacked) -> $log/clang-shelf.log"
"$src/fork/clang-shelf.sh" "$BF/home" >"$log/clang-shelf.log" 2>&1
"$BF/stage0/blaze" --version
echo "done: run blaze as  HOME=$BF/home $BF/stage0/blaze <cmd> --workers 3"
