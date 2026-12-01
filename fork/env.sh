# Source from bash or zsh before any fork build:  . fork/env.sh
# Everything large lives in the checkout's ignored .fork/ (and Cargo's target/); nothing here
# touches ~/.blaze, ~/.cargo, ~/.rustup or the default rustup toolchain.
_fork_src=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd -P)
export BF=$_fork_src/.fork               # isolated workspace (git-ignored via .git/info/exclude)
export RUSTUP_HOME=$BF/rustup            # isolated rustup (pinned nightly only)
export CARGO_HOME=$BF/cargo-home         # isolated cargo registry / bin
export RUSTUP_TOOLCHAIN=$(cat "$_fork_src/pins/toolchain")
export CARGO_TARGET_DIR=$_fork_src/target
export CARGO_BUILD_JOBS=4
export TMPDIR=$BF/tmp                    # keep large temporaries off /tmp
export PATH=$BF/bin:$CARGO_HOME/bin:/usr/bin:/bin
mkdir -p "$TMPDIR" "$BF/bin" "$BF/logs"
# Under ~ Cargo also reads ~/.cargo/config.toml as a parent-directory config. The owner's names
# `cargo-linker` (a machine-wide link queue in ~/.local/bin); expose just that tool.
if [ -x "$HOME/.local/bin/cargo-linker" ]; then ln -sf "$HOME/.local/bin/cargo-linker" "$BF/bin/cargo-linker"; fi
unset _fork_src
# blaze itself: HOME=$BF/home "$BF/stage0/blaze" <cmd> --workers 3   (v2 reads its home from HOME)
