# Local fork: native x86-64 Linux

A personal fork of `indexable-inc/blaze`, published as the GitHub fork
<https://github.com/ThomasFisherSE/blaze> (branch `main`, tag `fork-base`). It is a
project-agnostic proof of concept that fixes the Blaze problems the owner actually hits,
starting with native x86-64 Linux on the owner's desktop. GitHub forks of public repositories
are always public. Nothing is proposed upstream: no PRs, issues or other contact.

Keep project-specific dependencies, workarounds and tests (such as Big Pit) out of the fork.

Upstream's AGENTS.md assumes a Mac and blaze building blaze. Here, stage-0 is built with cargo
on x86-64 Linux (see Verification), because no blaze runs on this host yet.

## Working here (read first)

These override upstream's AGENTS.md and skills where they conflict.

- **Machine:** a shared x86-64 Linux desktop, not a Mac.
  - Source `. fork/env.sh` (bash) for every cargo build.
  - Prefix builds with `nice -n 19` and keep `CARGO_BUILD_JOBS=4`.
  - Run blaze as `HOME=$BF/home "$BF/stage0/blaze" <cmd> --workers 3`.
  - Send cargo and blaze output to files in `$BF/logs`; never pipe it.
  - Never touch `~/.blaze`, `~/.cargo/bin/blaze` or rustup's default toolchain.
  - Leave no build running when you finish.
- **Building blaze:** with cargo. Rebuild stage-0 with `fork/bootstrap.sh`. Run a crate's tests
  with `cargo test --locked -p <crate>`. `blaze test` cannot run on x86-64 yet (status table
  below). Upstream's no-cargo rule is the goal, not today's reality here.
- **Getting a real project to build:**
  - Run blaze against it from outside, like `fork/smoke.sh` does over the fixture. Never vendor the project into this repo.
  - Every fix is generic, on a `patch/*` branch, with the smallest regression test that fails
    without it.
  - Keep project-specific code, workarounds and names out of blaze.
  - Record findings in this file's status table and remaining-work list.
- **Remotes:** push `main` and `patch/*` to `origin`, the owner's fork. Never open PRs or issues on, or
  push to, `indexable-inc/blaze`. A PR tool that defaults to upstream is wrong here.
- **Subagents:** a coordinator thread delegates work to child threads (owner, 2026-12-01).
  - Each child works in its own git worktree, on `patch/*` branches cut from `fork-base`.
  - A child sources the main checkout's `~/dev/blaze/fork/env.sh` (one shared toolchain and blaze
    home), then sets `CARGO_TARGET_DIR` to a `target/` inside its own worktree.
  - Any number of children may work, but at most two heavy commands run at once. Every cargo
    build, test or check, and every blaze run over a large workspace, goes through
    `~/dev/blaze/fork/buildslot.sh <command>`, which waits for a free slot.
  - Only the coordinator merges into `main`, rebuilds stage-0 and pushes.
  - Upstream's "lane" workflow (one shared directory, `land.py`, PRs) still does not apply.
- **Goal (owner, 2026-12-01):** `check`, `build`, `run` and `test` all work on a real Bevy
  workspace, so blaze replaces cargo for local development there.
- **Native build scripts** (`cc`, `cmake`): the fork may run them unsandboxed on the host behind
  an explicit, named opt-out, on its own `patch/*` branch. Upstream's design is the micro-VM
  sandbox, so that patch is not proposable as is.

## Branches

| Branch | Starts from | Holds |
|---|---|---|
| `main` (default) | `fork-base` | The fork-only commits (this file, `fork/`, the AGENTS.md line) plus a `--no-ff` merge of each `patch/*`. Build and use this. |
| `patch/<topic>` | `fork-base`, or the `patch/*` it depends on | One change that could go upstream, with its test, and nothing fork-only. |

- Start a change with `git switch -c patch/<topic> fork-base`. Never branch from `main`.
- Changes only go from a patch branch into `main`, never back. Commit fork-only edits on `main`.
- Something meant for upstream landed on `main` by mistake? Cherry-pick it onto a `patch/*`
  branch and revert it on `main`.
- A patch passes its own tests alone. End-to-end testing happens on `main`.
- To propose one later, rebase that branch onto current upstream:
  `git rebase --onto upstream/main fork-base patch/<topic>`.
- AGENTS.md is generated. Edit `INTRO` in `scripts/src/bin/rules.rs`, then run
  `target/release/rules '{"command": "write", "root": "."}'`, which is built by cargo with
  `-p scripts --bin rules`. It must stay at or under 140 lines.

## Layout on this machine

| What | Where |
|---|---|
| Fork checkout (branch `main`) | `~/dev/blaze` |
| Isolated rustup and cargo (pinned nightly only) | `$BF/rustup`, `$BF/cargo-home` |
| Stage-0 cargo outputs | `target/` (Cargo's default, already ignored upstream) |
| Stage-0 binaries | `$BF/stage0/{blaze,blaze-launcher,blaze-fact-shim}` |
| Isolated blaze home (shelf, store) | `$BF/home` (blaze runs with `HOME=$BF/home`) |
| Fixture (its own `[workspace]`, not a member of blaze's) | `fork/fixtures/hello-x86` |
| Logs | `$BF/logs` |
| Shell environment (bash/zsh: `. fork/env.sh`) | `fork/env.sh` |

`$BF` is the checkout's `.fork/`. Git ignores it through `.git/info/exclude` (`fork/bootstrap.sh`
adds the line), so it stays ignored on `patch/*` branches too.
The owner's `~/.blaze`, `~/.cargo/bin/blaze`, `~/.rustup` and rustup default (`stable`) are
not touched.

**v2's home comes from `HOME`, not `BLAZE_HOME`.** blaze-core `home::decide` reads only
`HOME`, so isolation needs `HOME=$BF/home`.

## Upstream base

- Remote `upstream` is `https://github.com/indexable-inc/blaze.git`. Its push URL is
  `DISABLED--read-only-upstream`, so a push fails.
- Remote `origin` is the owner's fork, `git@github.com:ThomasFisherSE/blaze.git`. Push
  `main`, `patch/*` and `fork-base` there only. Never open PRs or issues upstream.
- The base is tag **`v0.20261127.0`**, commit `d4aa9b55df87bf41271804b47c087306e48b1dda`,
  dated 2026-11-27. The local tag `fork-base` points at it.
- Why this base:
  - It is upstream's "Latest" (stable) release.
  - It is the last release seeded by a plain `cargo +nightly-2026-10-27 build`
    (release.yaml's "Temporary seed build"). Every later release is built only by a previous
    blaze, and no x86-64 blaze exists to start that chain.
  - It already contains PR #2338 (`b02b176f1`, the x86-64 Sota backend).
  - As of 2026-12-01, upstream `main` (`6ccd12aa9`, 2026-11-29, about 1,400 commits later)
    has not had a green `blaze` gate run in its last 200 runs.
- At survey time, upstream/main was `6ccd12aa99b0c70890c699aa4feb8dc712295ff3`.

## What upstream already has, and what it lacks (surveyed 2026-12-01)

What upstream has:

- `crates/blaze-emit/src/sota/{x86_64.rs,enc_x64.rs}` and `table_gen/x86_64.rs`: an
  x86-64 machine-code emitter, reachable only from its unit tests. No commit after the base
  touches these files.
- `site/install.sh` maps x86_64 Linux to an `x86_64-unknown-linux-gnu` archive. The 11-27
  releases publish none: they ship arm64 only (`b0f2631d8`).

Linux-generic upstream commits after the base that are worth taking when those paths are
reached:

- `d44ca426e`: `DT_NEEDED libm.so.6` in the launcher and ELF exports.
- `bccf3c4aa`: `.init_array` statics.
- `8cd860408`: NixOS glibc sysroot.
- `b0d5c65ae`: `--build-id=sha1`.

No upstream commit claims, or tests, x86-64 Linux end to end.

The status of each command on x86-64 Linux, at this branch's head (from `fork/smoke.sh`):

| Command | Result | Where it stops |
|---|---|---|
| `check` | **works**: 0 errors, and a planted type error is reported (E0308) | |
| `build` (JIT default) | refused | `engine_native.rs image_for`: blaze-native `Platform` is `{MacosArm64, LinuxArm64}` |
| `build --release` | refused | `engine_export.rs host_platform()` is arm64 only |
| `run` | refused | same as `build` |
| `test` | refused | `run_parent::isa()`: "code records are AArch64 and this machine is not" |

### Before the backend: what stops `check` on a large Bevy workspace (measured 2026-12-01)

A cold `check --workers 3` over an 819-package Bevy workspace exited 1 after 755 s, peaking at
7.3 GiB, and left 3136 items unchecked. blaze fetched the registry crates itself and self-compiled
51 build scripts and 31 of 33 proc-macro crates to wasm64. What stopped it, earliest first:

1. **`pkg-config` build scripts** (`libudev-sys`, `alsa-sys`, `wayland-sys`, `x11-dl`): "the
   command gave no pins for derived facts". Fact pins exist only for `aarch64-unknown-linux-gnu`
   (`fact_pins.rs`, `linux_triple`). Behind that, the pinned pkg-config database is always empty.
2. **`cc` build scripts** (`blake3`; `ring`, `aws-lc-sys` not reached): the pinned x64 clang in
   `pins/clang.json` was never put on the shelf, and the x86-64 sysroot entry is `null`.
3. **A build script that calls git** from a linked worktree: `NoRepository`.
4. **Two proc-macro crates fail to self-compile** (`variadics_please`, `bevy_scene_macros`):
   front-end gaps. A failed macro module does not visibly block its dependents.
5. **Two borrow errors that look false** (a `thread::spawn` closure capturing an `impl Trait`
   whose trait is `Send + 'static`), and two bodies refused with `CalleeValueUnknown`.

Also: `check` has no `-p`; `rust-toolchain.toml` is ignored without a message.

### The remaining work (MULTI-DAY)

These are ordered by dependency. Each item was read in code at the base.

1. **A record format for x86-64.** `blaze-code` `SiteKind` (Load, Call, Relro) encodes
   only AArch64 `adrp`/`ldr`/`blr` sequences. x86-64 needs RIP-relative GOT load, call and
   `lea` site kinds, and the record must carry its architecture.
2. **Emit records for `Machine { arch: X86_64 }`.**
   - `emit_sota_record_for_machine_with_abi` (sota/mod.rs) always runs the AArch64 core and
     falls back to the AArch64 Reference emitter. It ignores `machine.arch`.
   - `x86_64::emit_sota_x64` emits `Pc32`/`GotPc32`, which the bzcode08 placer refuses
     (blaze-tier `record/place.rs`).
   - What's needed: an x86-64 record adapter, then thread an arch through
     `blaze_emit::Isa`, `run_parent::isa()`, `code_records::{triple, export_machine}`
     (which hard-code Arm64), and the code key.
   - The Reference tier, which makes every JIT entry and is every export fallback, is
     AArch64 only. x86-64 needs a fallback of its own, or a refusal by name.
3. **The ELF writer.**
   - `blaze-export`: add `Platform::LinuxX86_64`, `EM_X86_64`, `/lib64/ld-linux-x86-64.so.2`,
     and the `R_X86_64_{RELATIVE,GLOB_DAT,64,TPOFF64,TLSDESC}` relocations.
   - Write an x86-64 `_start` (start.rs).
   - Thread-locals: x86-64 uses `%fs`, so `blaze-launch-rt` `tls::thunk` and the export's
     TLS runtime need x86-64 forms.
4. **The native image**: blaze-native `Platform::LinuxX86_64` (`engine_native.rs`).
5. **`run`/`test`**: launcher run mode on x86-64. `blaze-launch-rt` `run_mode.rs` refuses
   it, and `ladder` `stub.rs`/`trap.rs` are AArch64 only.

The shortest route to a first native executable is `build --release` (items 1–4). That avoids
the JIT launcher entirely.

## Patches (oldest first)

| Branch and commit | Fixes | Proposable alone | Test |
|---|---|---|---|
| `patch/x86-shelf`: `toolchain: cut the pinned shelf for x86_64-unknown-linux-gnu too` | Every command on x86-64 stopped at "the pinned toolchain … not there" or NoCut: `PINNED` was cut for arm64 and wasm only. Adds the triple to the three CI and release cut lists and re-cuts `PINNED` (`77c414…` becomes `4b7f70…`). Re-cutting the old list reproduces `77c414…` byte for byte. | yes | `toolchain_cut … "check": true` passes |
| `patch/x86-std-cfg`: `blaze-world: std's build-script cfg row for x86_64-unknown-linux-gnu` | `check` resolved no names: "std's build-script cfg is not known for x86_64-unknown-linux-gnu". Adds the row, which is identical to aarch64 Linux's (library/std/build.rs). | yes (independent of the shelf patch) | `blaze-world` `script_cfg_tests`: 2 tests; the first fails without the row |
| `patch/checkout-folder-must-exist`: `fix(cli): refuse a checkout folder argument that is not there` | `blaze test some_filter` took the filter as a folder, found none, and ran everything. A missing folder is now refused, pointing to `blaze test -- some_filter`. | yes | `blaze-cli` `run_package::tests` |
| `patch/check-package-selection`: `` feat(cli): `check` takes cargo's member selection `` | `check -p <member>` was refused and `check crates/<member>` checked the whole workspace. `check` now takes `-p`, a member folder, and `--workspace --exclude`, reusing `CheckScope::Test`. | yes | `blaze-cli-spec`; `blaze-cli` `run_package::tests`, `main::tests` |
| `patch/toolchain-file-notice`: `feat(cli): say each cargo input blaze does not apply` | `rust-toolchain.toml`, unread `.cargo/config.toml` keys and `debug-assertions = false` were dropped without a word. New note `input-not-applied` names each. | yes (it reverses a line in `docs/toolchain.md`) | `blaze-manifest` `rustflags_tests`; `blaze-cli` `units::tests` |
| `patch/x86-fact-pins`: x86-64 row in `linux_triple`, `is_pinned_linux` | Build scripts' `pkg-config`/`cc` spawns were refused: "the command gave no pins for derived facts". | yes | `blaze-build-script` `x86_64_linux_has_fact_pins` |
| `patch/x86-linux-sysroot`: `pins/clang.json` x86-64 Linux sysroot | The x86-64 sysroot entry was `null`. C headers now come from the host `/usr`, as on aarch64 Linux. | yes | `blaze-build-script` lib |
| `patch/script-git-worktree`: build-script git emulation in a linked worktree | A build script calling git from a linked worktree, or from an ancestor of its manifest folder, got `NoRepository`. Also answers `rev-parse --git-path` and `symbolic-ref -q HEAD`. | yes | `blaze-build-script`, `blaze-proc-macro` lib (4 new tests) |
| `patch/script-host-tools-optout` (on `x86-fact-pins`): `BLAZE_SANDBOX=off:pkg-config` | The sandbox's pkg-config database is empty, so no system library is found. The opt-out answers build scripts' `pkg-config` from the host's, outside the sandbox. Off by default; every run with it on says so; replies are in the scripts' keys. | **no**: unsandboxed, and its records describe this machine | `blaze-build-script`, `blaze-proc-macro` lib |
| `patch/borrowck-capture-components`: a `'static` closure's captures are walked by their own types | False "a lifetime must outlive another" on a `'static` closure (`thread::spawn`) whose body passes a captured `Box<dyn FnMut(&T)>` to a call; the same shape in `async move` was "not checked". | yes | `blaze-borrow`, `blaze-flow-lower` lib; ladder `front2_borrows_capture_components` |
| `patch/borrowck-callee-value`: fn-pointer callees traced through indexing and `enumerate` | `arr[i](…)` over an array of fn pointers, and a closure from `.iter().enumerate()`, were refused with `CalleeValueUnknown`. Matches `iter`, `get`, `unwrap` and friends by name. | yes | `blaze-flow-lower` lib; ladder `front2_borrows_callee_elements` |
| `patch/dep-proc-macro-module-exports`: a dependency's proc-macro crate takes its exports from its compiled module | `no ShaderType in this scope`: a dependency's proc-macro crate whose derives are declared by another crate's macro (`encase_derive`, `bevy_encase_derive`, `asn1-rs-derive`) declared none, silently. | yes | `blaze-scope` `dep_proc_macro_exports`; red/green end to end only (no CLI unit test) |
| `patch/front-const-expr-path-segments`: constant text is scanned by a path's first segment only | In `const MAX: usize = { usize::MAX }` the segment `MAX` was taken for the const parameter, so every impl over the type was refused (`unsynn`, so `variadics_please`). | yes | ladder `front2_const_open`; `anon::tests` |
| `patch/front-macro-const-path`: a constant inside an expansion reads by the expansion's marks | `$crate` in a macro-built array length was refused (syn `custom_punctuation!`, so `bevy_scene_macros`). Without it a def-site macro's length could read the caller's constant and check clean. | yes | ladder `front2_head_const_marks` |
| `patch/expand-alloc-error-handler`: expand `#[alloc_error_handler]` | `std::alloc::rust_oom` was silently missing from std's names. Needed before the next patch, or `std` is refused. | yes | `blaze-expand`, `blaze-scope` |
| `patch/macro-module-failure-blocks-callers` (on `expand-alloc-error-handler`) | A refused macro call in a non-member crate was dropped silently; dependents got false errors and a check that claimed to be complete. The crate's `CrateScope` now fails, naming the macro. **Strict:** any refused call in any dependency blocks everything downstream. | yes | `blaze-cli` `engine_body_reads_memory_tests` |
| `main` only: the `fork:` commits | Fork bookkeeping: this file, `fork/`, the AGENTS.md line. **Never propose.** | no | `rules check` |

## Host notes (this desktop)

**blaze can fail to start with "io_uring_setup failed with ENOMEM".** This is intermittent:
the same `check --workers 3` has both failed and passed minutes apart. blaze-core `uring.rs`
makes one SQPOLL ring per driver (`ENTRIES` 4096, `COMPLETIONS` 16384). Each needs roughly
256–512 KiB of physically contiguous memory.

- **The cause is most likely memory fragmentation, not `RLIMIT_MEMLOCK`.** On kernel 7.3 a raw
  `io_uring_setup` probe (`fork/tools/uringprobe`, run with `4096 16384 138`) made 64 such rings under the
  8 MiB memlock limit. While `check` was failing, `/proc/buddyinfo` showed no free blocks of
  1 MiB or more, and `compact_fail` was about half of `compact_stall`. An earlier reading
  that "memlock allows about 5 rings" was taken under the same memory pressure and was wrong.
- blaze's message suggests raising memlock. That doesn't apply on kernels from 5.12 on.
- **What to do:** retry, or free memory or compact it (`echo 1 > /proc/sys/vm/compact_memory`, as
  root). Fewer workers means fewer rings, so `--workers 3` fails less often than 4.
- **A blaze-side fix is upstream's call:** smaller rings, or naming fragmentation in the
  error. Retrying quietly would break its "no fallback" rule.

**`std::env::consts::ARCH` does not build under blaze on any target.** `STD_ENV_ARCH` is
not carried (see the comment above `STD_SCRIPT_CFG`). The fixture uses
`cfg!(target_arch)` instead.

## Verification

```sh
. fork/env.sh                            # isolated toolchain and dirs (bash/zsh)
fork/bootstrap.sh                       # stage-0 (about 21 min cold at -j4, nice 19), shelf cut and checked
fork/smoke.sh                           # check, build, build --release, run, test over the fixture
# patch tests:
cargo test --locked -p blaze-world --lib script_cfg_tests   # inside env.sh's environment
```

Every build is under `nice -n 19` with `CARGO_BUILD_JOBS=4` and at most 4 blaze workers.
Output goes to `$BF/logs`. No daemon is left running: blaze v2 has none, and each command
exits.

## Updating the fork

```sh
git fetch upstream --tags
git log --oneline fork-base..upstream/main -- crates/blaze-emit/src/sota/x86_64.rs \
    crates/blaze-export crates/blaze-native crates/blaze-world/src/toolchain.rs \
    crates/blaze-toolchain scripts/src/bin/toolchain_cut.rs .github/workflows/release.yaml
```

Pick the new base:

- **Prefer a release tag.** If upstream ships an x86-64 release, or `main` gets a green gate,
  move to it.
- If it is still cargo-buildable, tag the current `main` for rollback, then move everything
  in one step:
  ```sh
  git tag main-$(date +%F) main
  git config rerere.enabled true    # remembers conflict resolutions between updates
  git rebase --rebase-merges --update-refs --onto <new-base> fork-base main
  git tag -f fork-base <new-base>
  ```
  `--update-refs` moves every `patch/*` that is merged into `main`, and the stacked ones too.
  Rebase a patch that isn't merged yet by itself, with `git rebase --onto <new-base> fork-base patch/<topic>`.
- **Re-cut `PINNED`.** Run `toolchain_cut` with `write_pin: true` and the four targets, and
  amend the shelf commit. `PINNED` changes whenever `library/` or the crates beneath bstd change.
- **Drop the std cfg patch** if upstream adds the x86-64 `STD_SCRIPT_CFG` row or runs std's
  build script.
- **Bootstrap problem.** If the new base no longer builds with cargo, a stage-0 needs an
  existing blaze that runs on this host, and none exists for x86-64. Either stay on a
  cargo-buildable base, or cross-build from an arm64 machine.

Then rerun `fork/bootstrap.sh` and `fork/smoke.sh`, and update the tables above. A rebase
rewrites the branches, so publish them with `git push --force-with-lease origin main 'refs/heads/patch/*:refs/heads/patch/*'`
and `git push -f origin fork-base`.
