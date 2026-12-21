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
  with `cargo test --locked -p <crate>`. `blaze test` runs a small fixture on x86-64, but blaze cannot
  build blaze here yet. Upstream's no-cargo rule is the goal, not today's reality here.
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
    home), then sets `CARGO_TARGET_DIR` to `~/dev/blaze/.fork/targets/<topic>` (on `/home`; the
    worktrees' volume fills up) and deletes it when done.
  - Any number of children may work, but at most two heavy commands run at once. Every cargo
    build, test or check, and every blaze run over a large workspace, goes through
    `~/dev/blaze/fork/buildslot.sh <command>`, which waits its turn, oldest first.
    While `.fork/locks/PAUSED` exists nothing heavy starts: `touch` it when the owner needs the
    machine, and remove it to resume.
  - Only the coordinator merges into `main`, rebuilds stage-0 and pushes.
  - Upstream's "lane" workflow (one shared directory, `land.py`, PRs) still does not apply.
- **Goal (owner, 2026-12-02):** agents working in several worktrees of a real Bevy workspace
  use blaze instead of cargo to build and test it: quicker builds, and less disk than one cargo
  `target/` per worktree. In order: `check`, `build` and `test` correct and reliable there;
  several worktrees sharing one blaze home at once; disk and build time against cargo; test run
  time. Playing the game under `blaze run` at speed is not the goal.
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

Linux-generic upstream commits after the base:

- `d44ca426e`: `DT_NEEDED libm.so.6` in the launcher and ELF exports. **Taken**, as
  `patch/linux-libm`.
- `bccf3c4aa`: `.init_array` statics. Worth taking when reached.
- `8cd860408`: NixOS glibc sysroot.
- `b0d5c65ae`: `--build-id=sha1`.

No upstream commit claims, or tests, x86-64 Linux end to end.

The status of each command on x86-64 Linux, from `fork/smoke.sh` over the hello-world fixture
with a stage-0 built from `main` at `ea86b2901` (2026-12-02):

| Command | Result |
|---|---|
| `check` | **works**: 0 errors |
| `build` (JIT default) | **works**: built in 415 ms |
| `build --release` | **works**: an x86-64 PIE ELF, 9835 functions, **1 unbuilt stub** (below) |
| `run` | **works**: prints the expected output |
| `test` | **works**: 3 passed |

That is pure Rust only. A large Bevy workspace does not check, build or run yet.

### What stopped `check` on a large Bevy workspace (measured 2026-12-01, before any patch)

A cold `check --workers 3` over an 819-package Bevy workspace exited 1 after 755 s, peaking at
7.3 GiB, and left 3136 items unchecked. blaze fetched the registry crates itself and self-compiled
51 build scripts and 31 of 33 proc-macro crates to wasm64. What stopped it, earliest first, and
the patch that answers each:

1. **`pkg-config` build scripts** (`libudev-sys`, `alsa-sys`, `wayland-sys`, `x11-dl`): no fact
   pins for x86-64, and behind that an always-empty pkg-config database. Fixed by
   `patch/x86-fact-pins` and `BLAZE_SANDBOX=off:pkg-config`, except `libudev-sys`, which links a
   probe program (**open**).
2. **`cc` build scripts** (`blake3`, `ring`, `aws-lc-sys`): no clang on the shelf, no x86-64
   sysroot. Fixed by `fork/clang-shelf.sh` and `patch/x86-linux-sysroot`.
3. **A build script that calls git** from a linked worktree. Fixed by `patch/script-git-worktree`.
4. **Two proc-macro crates failed to self-compile** (`variadics_please`, `bevy_scene_macros`).
   Fixed by the two `patch/front-*` branches.
5. **Two false borrow errors**, and two bodies refused with `CalleeValueUnknown`. Fixed by the
   two `patch/borrowck-*` branches.
6. **`no ShaderType in this scope`** (seen once 1–3 were fixed). Fixed by
   `patch/dep-proc-macro-module-exports`.

### The remaining work

Each is a known stop between today and a large Bevy workspace building and running.

1. **Build scripts need `BLAZE_SANDBOX=off:pkg-config,ld`.** With both, no build script is
   stopped and scripts are kept between runs. Open: switching the opt-out from on to off once
   stopped the whole command with an engine error in Bodies (`engine_bodies.rs` `groups`); C
   compile-and-link probes are not answered; whether the C crates' records hold linker-usable
   outputs was not confirmed.
2. **Proc-macro span positions.** `bsn!` asks `Span::call_site()` for its file, line and column,
   and blaze refuses. Since `patch/macro-module-failure-blocks-callers`, one refused macro call
   in a dependency blocks everything downstream of it.
3. **Native objects in a real program.** C and assembly objects link and run in small
   fixtures (constructors, `__thread`, archives, `-lz`, `dlopen`). Not yet shown on a real
   crate: `blake3` waits on x86-64 `asm!`, and `ring` and `aws-lc` were not re-run after the
   last fixes. Missing: gc-sections, `__start_`/`__stop_` symbols, RUNPATH, versioned imports,
   IFUNC, and a build script's `rustc-link-search` folders for shared libraries.
4. **Speed.** The x86-64 Sota tier is wired in, but `blaze run` emits every body at the Fast
   profile with no mid-end and no inlining, and nothing promotes hot code: a warm numeric loop
   ran about 50x slower than `cargo --release` (measured 2026-12-02). `build --release`
   binaries were 4–10x slower than cargo's. `i128` bodies (the hash path of `foldhash`) still
   take the Reference tier. `opt-level` in `[profile.*]` is read by nothing.
5. **`#[rustc_legacy_const_generics]` in the borrow check, and `#[target_feature]`.** A call
   such as `_mm_shuffle_ps(a, a, IMM)` passes three value arguments to a function declaring two;
   the borrow check's call lowering refuses it (`ValueArgs`), which leaves 388 of glam's SSE2
   bodies unchecked, and an unchecked workspace body is not run. Separately, `#[target_feature]`
   does not reach LIR: the Sota tier picks instructions from the build machine's features, which
   is wrong for a `build --release` binary run on an older CPU.
6. **Features and profiles.** Under `-p`, features are unified across the whole workspace,
   unlike cargo; dev-dependency features leak into `build` and `run`; `opt-level` and the other
   codegen profile keys are dropped without a note.
7. **A failed run kept as a pass.** After a transient failure (io_uring ENOMEM) an incomplete
   answer was saved and stood as a certificate on every later run of the same ask;
   `blaze clean .` does not clear it.
8. **Cleanup against a running command.** A command can race the background `blaze gc`: its
   commit is refused when a sweep slice replaced a record its root names (rc 125; a rerun
   passes). After one such sweep, `blaze run` in that checkout kept reporting "check is
   incomplete" while `blaze check` was fine. Repro script: `$BF/logs/consteval/revert-gc.sh`.
9. **Smaller:** the build script of a member that calls git reruns on every command; the native
   build-script runner ignores `BLAZE_SANDBOX`; reverting an edit recompiled the function once;
   cargo's `[lints]` levels are not applied; `check` cannot start inside a member folder.

Tests that fail on this host for reasons older than the fork: `blaze-report --test backticks`;
three `blaze-cli` tests; `blaze-ladder` `front2_local_inner_hygiene` (does not compile);
`read_back` tests, which run AArch64 code on any host.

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
| `patch/borrowck-legacy-const-generics` (from `fork-base`) | Calls of `#[rustc_legacy_const_generics]` fns (stdarch's shuffles, so glam with SSE2) were refused by the borrow check (`ValueArgs`). typeck now decides once which written arguments are the callee's const generics and every later stage reads that. A `char` constant in the const position is not handled. | yes | 19-case class table red/green; a glam workspace member goes from 388 unchecked bodies to 0 and its tests pass |
| `patch/fn-pointer-shim-row` (from `fork-base`) | A fn pointer used as `&dyn Fn`/`&mut dyn FnMut` from two bodies stopped `run` and `test` with "the instance of symbol .. is declared as tabled under fn .. and under fn ..". The pointer shim is tabled at the `Fn*` method's own row, so no answer depends on the caller (the design upstream took in e439a64014). | yes (upstream has it) | three `d106_callables` rows red at the walk, green past it (the run step of that harness is AArch64-only); a two-member test run of a large workspace goes from stopped to 882 tests run |
| `patch/workspace-guest-paths` (from `fork-base`) | A test or program that read `env!("CARGO_MANIFEST_DIR")` at run time got the virtual `/workspace/..` path and NotFound. The launcher's path wrappers map it to the checkout for `test` and `run`; `open` also reads its mode for `O_TMPFILE`. `/package`, `OUT_DIR` and `CARGO_TARGET_TMPDIR` are still not mapped. | yes | launcher unit tests with a no-tree control; end-to-end read NotFound before, served after |
| `patch/test-entered-lists-heap` (from `fork-base`) | Each test's entered-function list went into the command's bump allocator and was never freed (about 1.4 MB per test). | yes | measured: anonymous memory at the last of 763 tests 5.59 to 3.99 GB (no regression test) |
| `patch/target-feature-to-lir` (from `fork-base`) | `#[target_feature(enable = ..)]` did not reach LIR. It is parsed, closed under rustc's implications, kept per fn row and set on each body; the inliner inlines a callee only into a caller with at least its features. `-C target-feature` in RUSTFLAGS is still not applied. | yes | unit tests green (not run red: the tested fns do not exist on the base) |
| `patch/x86-baseline-features-test` (on `patch/x86-sota-records`) | Proves the x86-64 Sota emitter at feature set 0 emits only x86-64-v1 instructions, with an independent decoder checked against every encoder fn, and adds `Machine::for_fn` (fn features joined to the baseline). The BMI2 bit still stands for bmi1+lzcnt+popcnt. | yes | 5 tests green with a planted `lzcnt` control |
| `patch/sota-emit-spans` (on `patch/x86-baseline-features-test`) | Spans over each Sota emitter phase and each form tried, with each refusal recorded on its form's span. | yes | census shows them |
| `patch/x86-sota-i128` (on `sota-emit-spans`) | x86-64 Sota refused i128 params and returns, stacked params, variadic and non-C signatures, `pause`. i128 travels as register pairs; the rest are emitted. Refusals over a 19,654-body bench go from 1,286 to 231. Fixes two miscompiles (an i8 `uadd_overflow` made as i128; `ctz` under 32 bits by `tzcnt`). | yes | 10 run tests red/green; five fixtures agree with cargo |
| `patch/x86-sota-emit-cost` (on `x86-sota-i128`) | Fast-profile block layout was Ext-TSP, cubic on switch-heavy fns (178 ms for one fn). Fast takes the linear layout; Hot's Ext-TSP gains are incremental. Fast emission 90 to 60 us per body. | yes | random-CFG test with a planted bug; census before/after |
| `patch/x86-sota-count-bits` (on `x86-sota-emit-cost`) | Separate LZCNT, POPCNT and BMI1 machine bits; BMI2 no longer stands for them. | yes | unit test red/green; decoder-test rows |
| `patch/x86-sota-invoke-pairs` (on `x86-sota-count-bits`) | An `invoke` returning two values was refused. Refusals 231 to 115 (f16/f128 only). | yes | test green (not run red on its base) |
| `patch/jit-optimized-records` (on `patch/x86-sota-records` + `target-feature-to-lir`) | `run` and `test` code had no mid-end and no inlining. A code record is made at a grade (Fast, Small, Full) that is part of its key, with an inline cover; a graded make inlines toolchain and locked-dependency callees and runs the mid-end. Workspace callees are not inlined (a test's kept verdict is keyed by the fns it entered). `BLAZE_CODE_GRADE` forces one grade. | yes | key unit tests; outputs equal cargo's under every grade; a real 93-test suite warm 651 s to 415 s |
| `patch/opt-level-selects-grade` (on `patch/profile-keys-noted` + the above) | `[profile.dev] opt-level` (with `package."*"` and named overrides) picks the grade: 0 Fast; 1, s, z Small; 2, 3 Full; toolchain crates always Full. | yes | unit tests red/green |
| `patch/dep-proc-macro-module-exports`: a dependency's proc-macro crate takes its exports from its compiled module | `no ShaderType in this scope`: a dependency's proc-macro crate whose derives are declared by another crate's macro (`encase_derive`, `bevy_encase_derive`, `asn1-rs-derive`) declared none, silently. | yes | `blaze-scope` `dep_proc_macro_exports`; red/green end to end only (no CLI unit test) |
| `patch/front-const-expr-path-segments`: constant text is scanned by a path's first segment only | In `const MAX: usize = { usize::MAX }` the segment `MAX` was taken for the const parameter, so every impl over the type was refused (`unsynn`, so `variadics_please`). | yes | ladder `front2_const_open`; `anon::tests` |
| `patch/front-macro-const-path`: a constant inside an expansion reads by the expansion's marks | `$crate` in a macro-built array length was refused (syn `custom_punctuation!`, so `bevy_scene_macros`). Without it a def-site macro's length could read the caller's constant and check clean. | yes | ladder `front2_head_const_marks` |
| `patch/expand-alloc-error-handler`: expand `#[alloc_error_handler]` | `std::alloc::rust_oom` was silently missing from std's names. Needed before the next patch, or `std` is refused. | yes | `blaze-expand`, `blaze-scope` |
| `patch/macro-module-failure-blocks-callers` (on `expand-alloc-error-handler`) | A refused macro call in a non-member crate was dropped silently; dependents got false errors and a check that claimed to be complete. The crate's `CrateScope` now fails, naming the macro. **Strict:** any refused call in any dependency blocks everything downstream. | yes | `blaze-cli` `engine_body_reads_memory_tests` |
| **The x86-64 backend stack**, in merge order: `patch/x86-code-records` → `x86-emit-records` → `x86-unwind` → `x86-reference-tier` | Records carry their architecture and x86-64 site kinds; records are emitted for x86-64; unwind tables; an x86-64 Reference tier (rbp frame, SysV calls through the GOT, `ud1` traps, `%fs` TLS) that makes every x86-64 record. | yes, as a stack | `blaze-emit` 323, `blaze-code`, ladder `code_records` |
| **The launcher stack**, on `x86-reference-tier`: `patch/x86-launcher-faults` → `x86-launcher-tls` → `x86-run-mode` → `x86-test-purity` → `x86-run-fault-names` | Crash reports read x86-64 registers; run-mode TLS root as a signed offset; the x86-64 refusals in `run`/`test` removed and a record of another architecture refused; the test-cache purity scan covers x86-64 (it scanned nothing before); crash lines name x86-64 traps. | yes, on the backend stack | `blaze-launch-rt`, `blaze-sys`, `blaze-code`, `blaze-cli` `run_parent` |
| `patch/x86-linux-exe` (on the two stacks) | x86-64 ELF executables and `LinuxX86_64` native images (libraries only). | yes | `blaze-export`, `blaze-native`, `blaze-cunit`; `x86_64_run` |
| `patch/linux-libm` (on `x86-linux-exe`) | Cherry-pick of upstream `d44ca426e`, adapted for x86-64. | it is upstream's | `blaze-export`; `blaze-cli` `engine_native` |
| `patch/x86-spin-pause` (on `x86-reference-tier`) | `llvm.x86.sse2.pause`, the intrinsic behind `spin_loop`. | yes | target tests, an x86 run test |
| `patch/x86-resolver-vector-state` (on `x86-run-fault-names`) | The x86-64 resolver saved only the low 128 bits of `xmm0–7`, so a first call passing `__m256`/`__m512` by value could lose its upper halves. Now XSAVE. AVX-512 untested (no such host). | yes, a fix to upstream code | one test with its own control |
| `patch/consteval-simd-splat` (from `fork-base`) | Const eval of `simd_splat` (`Simd::ZERO`, which hashbrown's `HashMap` reaches on x86). | yes | `simd_splat_fills_every_lane` |
| `patch/feature-selection` (on `check-package-selection`) | `--features`/`-F`, `--all-features`, `--no-default-features` were refused on every command. They now apply to the selected packages and are hashed into the graph's ask and the stored answer's root name. Unification is still whole-workspace under `-p`, unlike cargo. | yes | `blaze-unit-graph`, `blaze-cli-spec`, `blaze-cli` |
| `patch/debug-assertions-by-profile` (on `toolchain-file-notice`; contains a merge of `feature-selection`) | `cfg(debug_assertions)` was on for every unit in every profile. Now on in dev, off in release, with the root `[profile.dev]`/`[profile.release]` setting honoured. Host units and std keep it on. | yes, after `feature-selection` | `blaze-manifest`, `blaze-unit-graph` `unit_cfgs` |
| `patch/incomplete-answer-no-certificate` (from `fork-base`) | A check the machine stopped (a home pack that could not be opened, a panic) filed what it made of the missing text as a normal result, and the certificate then stood on it forever (the stuck `build --release`). Such a result is now saved as owed: the next request re-enters it. | yes | simulation test with a planted bug (names part); one-binary run with packs made unreadable then restored (bodies part) |
| `patch/profile-keys-noted` (on `debug-assertions-by-profile`) | Every `[profile]` key blaze does not apply gets an `input-not-applied` note. | yes | unit test red/green |
| `patch/selection-scoped-unification` (on `debug-assertions-by-profile`) | Features unified over the whole workspace under `-p`, and dev-dependency features leaked into `run`/`build`. They now unify over the selection's closure, as cargo does; each selection stores its own answer root. | yes | unit tests red/green; five cases compared with cargo |
| `patch/bin-pick-required-features` (on `selection-scoped-unification`) | `default-run`, `--bin`, and `required-features` pick and refuse as cargo does. | yes | unit test red/green; compared with cargo |
| `patch/answer-readers-take-selection` (on `bin-pick-required-features`) | `why`, `engine-dry` and `engine-keys` take check's selection and feature flags. | yes | unit tests red/green |
| `patch/moved-file-owed` (on `incomplete-answer-no-certificate`) | A file saved while a command ran: names, heads and bodies re-read it and filed results made from the new bytes under the old bytes' cells, which then stood (every later `build --release` in that checkout refused). Each phase's results are owed when a file it read differs from what the sweep took, and blaze says the file changed while the command ran. | yes | simulation test with a planted bug |
| `patch/scoped-test-selection` (on `selection-scoped-unification`) | A warm `blaze test -p` planned a different unit set from the cold run (a wider stored answer's features leaked in), so a no-change rerun reused nothing. | yes | unit test red/green |
| `patch/release-after-check` (on `selection-scoped-unification`) | `build --release` after a `test` or `check` in the same home stopped with "pending readers with no runnable producer": a names task of a crate the release graph leaves out was woken with nothing to make it. Such a task is retired. Heads and Bodies rows of a gone crate are not covered. | yes | the four-command sequence fails on main and passes (no red unit test) |
| `patch/consteval-pointer-values` (from `fork-base`) | A fn item cast to a raw pointer in a constant (`static FN: AtomicPtr<()> = AtomicPtr::new(f as *mut ())`, memchr's dispatch) was refused as "a pointer used as an integer". It is now one relocated word. | yes | `blaze-consteval` `tests/pointer_values.rs` |
| `patch/code-record-revert-reuse` (from `fork-base`) | A program's root named only the last run's code, so a cleanup sweep deleted an earlier text's records and reverting an edit compiled again. The root now keeps 7 earlier generations. | yes | `store/reach_tests.rs` (simulation, with a planted bug) |
| `patch/store-sweep-leases` (on `patch/code-record-revert-reuse`) | A command running beside `blaze gc` (or another command's cleanup) could be refused with "another process's cleanup slice replaced". Five causes fixed: a slice drops nothing if a root key or a lease appeared since its plan; a commit re-checks reuse on a re-keyed root; an aborted slice's copy is retired, not deleted; pointer rows are carried and the three-round carry cap is gone. | yes | cleanup simulation with a planted bug per cause (the carry-cap removal has none); 20-minute three-checkout stress beside a `gc` loop: 0 refusals |
| `patch/root-names-reachable` (on `patch/store-sweep-leases`) | A root naming a record no segment holds stopped every later command until the store was wiped. Such a root is now dropped at the next flip, and a verified-test pointer whose target is gone is a miss. | yes | simulation with a planted bug; a store `main` wedged recovers without a wipe (the verified-test miss has no unit test) |
| `patch/consteval-simd-lanes` (on `consteval-simd-splat`) | Const eval of `simd_extract`/`insert`, lane arithmetic, comparisons and `simd_bitmask`. | yes | `blaze-consteval` `tests/simd_lanes.rs` |
| `patch/proc-macro-tests-local-inner` (from `fork-base`) | `blaze-proc-macro`'s lib tests did not compile at the base (`local_inner` missing at `server.rs:1167`). | yes (upstream main has it) | the tests compile |
| `patch/proc-macro-span-positions` (on `patch/proc-macro-tests-local-inner`) | A proc macro that asked its call site's line, column or file was refused (`bsn!` and others). The call site's `line`, `column`, `file` and `local_file` are answered; a call that asks its line or column also reads its calling file's bytes, so it re-runs when the line moves. A token's own position, a derive's or attribute's call-site line, and a call written by `macro_rules!` stay refused. | yes | red/green unit tests; edit-loop runs on a release build (asking call re-runs on a moved line, non-asking does not, a copied checkout reuses every answer) |
| `patch/elf-shared-reader` (from `fork-base`) | `blaze-native` reads a shared library's dynamic symbols, a linker script and an archive's symbol index. | yes | `blaze-native` 34 |
| `patch/script-link-probe` (on `elf-shared-reader`) | A build script's rustc compile-and-link probe (`-l udev`, does the symbol exist) was `CannotAnswerYet`. Decided in the sandbox, resolving the link as GNU ld does. The snippet is read by a narrow text grammar; C link probes are not covered. | yes | `blaze-build-script` lib 165 |
| `patch/script-git-common-cell` (on `script-git-worktree`) | A linked worktree's reads of the shared git folder had no cell, so the script ran again on every command. | yes | 4 new tests, a simulation with plant controls |
| `patch/fact-shim-optout` (on `script-host-tools-optout`) | The native fact shim ignored the opt-out; both routes now take the pkg-config decision from one function. | **no**: extends the opt-out | shim tests |
| `patch/script-link-probe-host` (on `fact-shim-optout`, with `script-link-probe` merged in) | `BLAZE_SANDBOX=off:ld` answers a link probe from this machine's libraries. | **no**: extends the opt-out | `blaze-proc-macro` 17, `blaze-build-script` 13 |
| `patch/uring-ring-sizing` (from `fork-base`) | Rings sized 512/1024 so the kernel needs two order-3 blocks, not an order-7 and an order-6; the ENOMEM message names the real cause; ring counters in `--stats`. | yes | `uring::tests` 49 (short `TMPDIR`) |
| `patch/uring-driver-per-root` (from `fork-base`) | One driver ring per root instead of one per `Io::beside`/`Fs::home` call; the proc-macro runner's panic on a refused ring is a typed error. | yes | `io/tests.rs`; a simulation of a refused second tree, with a planted bug |
| `patch/wasm-host-imports-complete` (from `fork-base`) | A proc-macro module that imports a host call the sandbox never defined (`blaze_seed::create_dir`, in `logos-derive`) failed to load. Every host now defines the whole import surface from one table; an ungranted call is denied at the call (`EPERM`). | yes | `blaze-wasi` 5; `blaze-proc-macro` `seed_imports_tests` |
| `patch/read-back-host-isa` (on `x86-reference-tier`) | The read-back test harness emitted AArch64 on any host, so those tests segfaulted on x86-64. | yes | `read_back` 3 |
| `patch/lir-eval-atomics` (on `linux-libm`) | The LIR evaluator runs atomics (single-threaded), so differential tests cover them. | yes | `blaze-lir` 386 |
| `patch/lir-add-self-i1` (on `lir-eval-atomics`) | **A mid-end miscompile shared with arm64:** `add x, x` was rewritten to `shl x, 1`, which is wrong at `i1`. | yes | `blaze-lir` 387 |
| `patch/x86-sota-records` (on `lir-add-self-i1`) | The x86-64 Sota tier makes records: about 93% of reached bodies (1,286 of 19,652 still go to the Reference tier, 90% of those for `i128`). Sota first, Reference per function when it refuses, as on arm64. | yes | `blaze-emit` 334; `sota_x64_run_tests` 20/20 incl. 1,878 random programs against the evaluator |
| `patch/x86-native-objects` (on `linux-libm`) | An x86-64 native image held shared libraries only. x86-64 objects are now read, laid out and exported: the `R_X86_64_*` relocations real C and assembly use, the TLS models, `.init_array` priority order. Local-exec TLS, 32-bit absolute relocations and IFUNC are refused by name. | yes | `blaze-native` `layout_x86_64`; `blaze-export` `x86_64_native_run` |
| `patch/native-fini-array` (on `x86-native-objects`) | `.fini_array` was refused (`aws-lc`'s archive has one). ELF now runs it at exit and at `dlclose`. | yes | `x86_64_native_fini` |
| `patch/linux-library-sonames` (on `linux-libm` + `elf-shared-reader`) | `-l<name>` outside glibc's table was refused. The soname is read from the library and is part of the image key. Only the host's default library folders are searched. | yes | `link_inputs`; `engine_native` |
| `patch/c-assembler-helper` (on `linux-libm`) | A `.S` compile in the C sandbox was refused, because clang starts its assembler as a helper process. | yes | end to end only: its unit test was not run |
| `patch/x86-inline-asm` (on `x86-spin-pause`) | x86-64 inline `asm!` was not built (so `__cpuid` was an unbuilt stub). blaze's own assembler for the templates (Intel and AT&T syntax, 630 mnemonics, checked byte for byte against the shelf clang) and the lowering in the Reference tier. `ymm`/`zmm`/`k` operands, pinned `rbx`/`r12–r15`, `asm goto` and EVEX are refused. | yes | `blaze-emit` asm tests incl. the clang oracle; cpuid against the host |
| `patch/x86-cpu-intrinsics` (on `x86-inline-asm`) | 87 `llvm.x86.*` intrinsics from one table (`xgetbv`, `rdtsc`, `rdrand`, CRC32, BMI, AES, SHA, PCLMULQDQ, the SSE/AVX2 rows the workload uses), each tested against `core::arch` or a portable model. AVX-512 rows stay refused. | yes | `blaze-emit` 350, `blaze-lir`, `blaze-build` |
| `main` only: the `fork:` commits | Fork bookkeeping: this file, `fork/`, the AGENTS.md line. **Never propose.** | no | `rules check` |

## Host notes (this desktop)

**io_uring rings and memory (fixed by `patch/uring-ring-sizing` and `patch/uring-driver-per-root`).**
Before them, blaze could fail with "io_uring_setup failed with ENOMEM", at start or mid-run
(once as a panic of the proc-macro runner after 45 s).

- **Cause (Linux 7.3 sources):** the kernel allocates a ring's rings and its submission entries
  each as one block of physically contiguous pages. blaze's 4096/16384 ring asked for an order-7
  (512 KiB) and an order-6 (256 KiB) block. Above order 3 the page allocator compacts once and
  gives up. Memory being cut into pieces refused it, not memlock: `RLIMIT_MEMLOCK` is not charged
  for rings from 5.12. On this host, old-size rings failed in 43 of 479 samples over 2 hours;
  new-size rings failed in none.
- **Now:** rings are 512/1024, two order-3 (32 KiB) blocks, which fail only when memory is
  gone. A command opens 2–5 driver rings, not 7–18. A refused driver in the proc-macro runner
  is a typed error. An ENOMEM message names the blocks and `memory.max`.
- `--workers 3` no longer matters for this, and retrying or compacting memory is not needed.
- Still open: several native build-script and fetch sites create a ring each, and one cleanup
  path skips quietly when its ring cannot be made.
- blaze-core's socket tests need a short `TMPDIR` (a Unix socket path is at most 108 bytes).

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
