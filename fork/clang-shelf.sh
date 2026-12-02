#!/usr/bin/env bash
# The upstream CI shelf step (.github/actions/blaze/action.yml "ensure Linux ARM64 clang shelf"), X64 row of pins/clang.json.
set -euo pipefail
home="$1"
shelf_sha="25d814fda50d5fb0084b42be09605d8b1595d49d5e2e03a3345d7e112ff6f9f3"
top="LLVM-23.1.4-Linux-X64"
shelf_root="$home/.blaze/v2/toolchain/clang"
shelf_dir="$shelf_root/$shelf_sha"
start=$(date +%s)
if [ ! -x "$shelf_dir/bin/clang-23" ] || [ ! -d "$shelf_dir/lib/clang/23" ]; then
  mkdir -p "$shelf_root"
  archive="$shelf_root/$shelf_sha.tar.xz"
  if [ ! -f "$archive" ]; then
    timeout -k 30 1800 curl --proto '=https' --tlsv1.2 -fsSL --retry 3 \
      "https://github.com/llvm/llvm-project/releases/download/llvmorg-23.1.4/$top.tar.xz" -o "$archive.part"
    echo "$shelf_sha  $archive.part" | sha256sum -c -
    mv -f "$archive.part" "$archive"
  fi
  echo "downloaded after $(( $(date +%s) - start )) s; size $(stat -c %s "$archive")"
  stage="$shelf_dir.stage.$$"
  rm -rf "$stage" && mkdir -p "$stage"
  timeout -k 30 900 nice -n 19 tar -xJf "$archive" -C "$stage" --strip-components=1 \
    $top/bin/clang $top/bin/clang++ $top/bin/clang-23 $top/bin/lld $top/bin/ld.lld \
    $top/bin/llvm-ar $top/bin/llvm-nm $top/lib/clang
  rm -rf "$shelf_dir" && mv "$stage" "$shelf_dir"
fi
echo "done after $(( $(date +%s) - start )) s"
du -sh "$shelf_dir"
