# Testing the Cargo and rustc JIT forks

Run these commands from the rust checkout. The Cargo checkout should be its sibling.

```sh
cargo build --locked --manifest-path ../cargo/Cargo.toml -p cargo --bin cargo
cargo build --locked --manifest-path cargo-jit/Cargo.toml -p jit-daemon
cargo test --locked --manifest-path cargo-jit/Cargo.toml --workspace
cargo test --locked -p rustc_jit_hooks
client=../cargo/target/debug/cargo
daemon=cargo-jit/target/debug/jit-daemon
python3 cargo-jit/scripts/smoke.py "$client" "$daemon"
python3 cargo-jit/scripts/projects.py "$client" "$daemon"
```

For resident execution, build this fork with the Cranelift JIT backend and a matching
sysroot including std and proc_macro. Set RUSTC to the resulting absolute rustc
path and add `--resident` to either Python command. Restart any running workspace
daemon after changing the compiler or daemon binary. The project script copies
tracked files from the sibling Aevia and RSSN checkouts and compares passing test
names against ordinary Cargo. Use `--edits` for timestamp-preserving source and fixture edits, and `--root-codec` for the larger RSSN target.

## Checking and building

`cargo jit check` and `cargo jit build` accept the flags of the corresponding
Cargo commands. For example, `cargo jit check --workspace --all-targets`
checks a workspace and `cargo jit build -p app --release` produces the
ordinary release artifacts. Cargo owns the graph, build scripts, profile,
target directory, fingerprints and diagnostic stream. Fresh targets need
no daemon. These commands do not execute the resulting program.

On Linux (GNU), macOS and Windows (MSVC), both x86-64 and ARM64,
eligible path crates use a pool of rustc processes with the
matching JIT driver. Cargo continues to schedule units and consume metadata
notifications. Workers run normal compiler callbacks with the selected
backend and Cargo's normal on-disk incremental settings. They do not use
the JIT metadata store or async borrow checking. The pool retains up to
four idle compilers per workspace. Reuse requires the same compiler,
arguments, directory and environment. Cargo holds the job slot for each
invocation. Jobserver file descriptors cannot be forwarded by number to
another process, so native workers cannot borrow additional Cargo tokens.

Other platforms, build scripts, wrappers, proc macros, explicit sysroots
and unsupported drivers use Cargo's ordinary
executor. A worker that fails after accepting a job cannot trigger a second
compilation. Set `CARGO_JIT_NATIVE_WORKERS=0` on the client to bypass the pool.
With `CARGO_JIT_TRACE` set, look for `native pid=… reused=true`.
Run `python3 cargo-jit/scripts/native.py "$client" "$daemon"` with the
matching stage1 RUSTC to verify artifacts, diagnostics and restarts.

## Native release builds

Rust 1.100.0 and 1.100.1 both pin Cargo commit `3acc79c0c` (Cargo repository
tag `0.101.0`). The corresponding executable reports `cargo 1.100.0`. Base
the Cargo fork on this commit and apply the JIT changes before tagging it.

The [release workflow](../.github/workflows/cargo-jit-release.yml) resolves
one Cargo fork commit for the six native builds. The Rust checkout's Cargo
submodule can point to an upstream revision without the JIT command. The
workflow builds the client separately with stable Cargo and checks the JIT
sources, command and public major/minor version before bootstrapping.

1. For a private sibling repository, configure `CARGO_FORK_TOKEN` with read
   access to the Cargo repository. The default workflow token is scoped to
   the Rust repository.
2. Push a matching `cargo-jit-vX.Y.Z` tag to the Cargo fork first, or set
   the repository variable `CARGO_JIT_CARGO_REF` to the desired commit.
   Manual runs also accept `cargo_ref`, which takes priority. Each matrix
   job checks out the same resolved SHA.
3. Use a manual run to build and verify artifacts without publishing.
   A push of the Rust release tag publishes after the native tests and all
   six archive checksums pass. The release notes record the Cargo SHA.

For local packaging use Python 3.12 or newer. From the Rust checkout with
a native stage1 sysroot and both release binaries already built, run

```sh
host=$(rustc -vV | sed -n 's/^host: //p')
python3 cargo-jit/scripts/test_package.py
python3 cargo-jit/scripts/package-release.py \
  --version v0.1.0 --target "$host" --sysroot-dir "build/$host/stage1" \
  --cargo-bin ../cargo/target/release/cargo --jit-target-dir cargo-jit/target \
  --out-dir dist/cargo-jit
python3 cargo-jit/scripts/verify-release.py "dist/cargo-jit/cargo-jit-v0.1.0-$host.tar.gz"
```

On Windows use `cargo.exe` and the generated zip. The packager includes
runtime libraries, the target sysroot, compiler, client, daemon, installer
and licenses. Bootstrap links to the repository are excluded. The verifier
validates the checksum and host triple, runs `jit check` and `jit build`,
executes the resulting binary and runs the same project twice with JIT.
It leaves the user's rustup configuration alone.

## Concurrent resident requests

The daemon starts compiler processes on demand. Set `CARGO_JIT_WORKERS` before
starting the daemon to choose the maximum number per workspace (default 2,
range 1–16). Use 1 to limit memory use and serialize resident requests. Each
worker owns its compiler state, environment, standard streams and incremental
directory. Additional workers keep their files under `target/jit-daemon/worker-N`.
On Linux, workers start from the coordinator's running executable through
`/proc/self/exe`. Rebuilding the daemon cannot switch the private protocol
under a live pool. Restart the daemon to adopt the new binary.

A second request can compile and execute a new revision while the first program
is still running. This can duplicate cold compilation and increase peak memory.
Once all workers are busy, additional requests wait. The daemon prefers the
most recently assigned idle worker with matching target, compiler arguments,
features and environment, even if an older revision finished later. A worker crash fails the request. The daemon never automatically
replays code that may have produced side effects.

On Unix, identical cold dependency bundles share one locked, versioned output
under `target/jit-daemon/cold-bundles`. Windows keeps DLLs in each worker's
`clif-deps` directory because loaded libraries can remain locked. Windows
input stamps include volume, file index and change time to catch replacement
and same-length edits with restored modification times.
With a matching driver and absolute paths, a new cold link runs
alongside parsing, analysis and monomorphization. The daemon starts the child
before the driver changes its environment. A waiter rechecks each input and
atomically publishes the library before the backend loads symbols. Frontend
failure still drains the child. Older drivers link
synchronously. Run `python3 cargo-jit/scripts/cold_link.py "$client" "$daemon"`
with a matching stage1 RUSTC to verify overlap, failure and retry. Linux
also exercises replacement of a running daemon binary.

A worker can reuse its previous request snapshot when every field matches.
Cargo continues to validate its capture and send a full request to the daemon.
The coordinator relays worker output in the original framed encoding, checks
the frame size and decodes control events. A partial length prefix is an error.

## Preparing code while editing

From a trusted workspace with the matching forks on PATH, start a new daemon
with the desired settings. These environment variables take effect at startup.

```sh
export CARGO_JIT_WATCH=1
export CARGO_JIT_IDLE_SECS=900
export CARGO_JIT_POOL_MB=4096
export CARGO_JIT_TRACE="$PWD/target/jit-trace.log"
cargo jit daemon restart
cargo jit test --lib
```

* `CARGO_JIT_WATCH=1` enables background compilation for each resident worker's
  last target. Workers prioritize foreground requests over change events.
  Linux uses inotify. macOS uses kqueue on files and parent directories,
  reserving at least half the descriptor limit for other work. Windows waits
  on a mailbox event and up to 63 directory notifications. Directory watches
  catch atomic saves. Workers periodically revalidate inputs and fall back
  to timed checks if the watch set exceeds platform limits. After a
  change, workers wait for 50 ms of stable input before preparing. A worker
  checks for queued requests and superseding edits between crate compilations.
  During primary preparation a monitor checks for further edits every 40 ms.
  A matching driver can stop after expansion, analysis or between codegen
  batches. The monitor is joined and its cancellation flag cleared before
  another invocation. A running compiler query or macro can still delay a
  request. Foreground builds are never cancelled by the monitor.
  If a foreground compilation succeeds but the daemon cannot capture its read
  set, it schedules one background retry. This covers saves made while the
  first execution is still running, before directory watches are installed.
* Background builds use `-Zjit-prepare-only` on the primary crate and never
  invoke main or the test harness. Compilation can still execute proc macros.
  Preparation uses the last Cargo capture. Cargo must refresh build scripts,
  features and manifests on the next foreground request. A failed preparation
  cannot establish a passing baseline or suppress foreground diagnostics.
* `CARGO_JIT_IDLE_SECS` expires idle workers. `CARGO_JIT_POOL_MB` sets a soft
  budget in MiB based on reported worker RSS. The coordinator checks once per
  second and evicts idle workers in request order. Active foreground requests
  can exceed this budget. Each setting defaults to disabled.
* Run `python3 cargo-jit/scripts/background.py "$client" "$daemon"` from the
  rust checkout to test layout edits, compile failures, repair and side effects
  with the matching stage1 RUSTC.
* Run `python3 cargo-jit/scripts/relocations.py "$client" "$daemon"` with the
  same RUSTC to compare edited constants, cyclic statics, vtables, moved caller
  locations and function pointers against native output with one and four
  compiler threads.

## Reusing revisions and compiling hot libraries

The worker retains up to 16 previous compiler read sets and the backend keeps
up to 16 recent executable entries. An undo can reuse an executable only
after checking the original inputs, including absent module alternatives,
environment, compiler options and upstream generations. A successful test
run on a restored executable cannot justify skipping tests against a different
rustc dependency graph. Uncaptured or changed inputs invalidate reuse.

All six release targets default to `CARGO_JIT_DAG=auto`. Set the variable **before starting
the daemon**. Restart a running daemon with `cargo jit daemon stop` and
the next JIT command. Set `0` to keep hot libraries in the resident driver,
or `1` to force isolated compilation of eligible upstream libraries. Isolated
compilation requires a matching rustc with its default backend and Cranelift.
Uncaptured targets, targets without hot libraries and other operating systems
use the resident path.

* The coordinator selects a strategy when assigning a new target or starting
  a worker. It weights each library's measured compile time by its estimated
  miss rate, including one cold load per five requests. It compares total
  work with the longest dependency path. With multiple frontend threads,
  auto selects isolated compilation for over 500 ms of potential overlap
  or at least 3 seconds of estimated work. These are heuristic thresholds.
  The first estimate uses a bounded scan of Rust files next to each crate root.
* Workers update moving averages after compilation and batch warm observations.
  A bounded background queue writes per-slot `schedule-*.json` files under
  the daemon output directory. Missing or malformed history falls back to
  the size estimate. History never authorizes reuse. A warm target keeps its
  strategy so live pointers remain valid. A strategy change starts a fresh
  worker. Look for `dag_schedule` in the trace to inspect the decision.
* Each isolated build removes validated cache hits from the scheduling graph.
  Among ready crates, the longest remaining path runs first. The width of
  the remaining graph controls concurrency, with capacity for overlap between
  a producer and its consumer. Trace lines for `dag_start` include the assigned
  thread count and estimated remaining path cost in milliseconds.
* Up to four concurrent archive compilers per resident worker share the frontend thread
  budget. Each library has its own incremental directory. A metadata artifact
  notification releases its direct dependents. A completed parent also
  releases them if there was no notification. The scheduler cancels remaining
  children on error and commits new read sets only after the graph succeeds.
* Children transfer ordinary Rust metadata and archives. The driver uses one
  dependency bundle for all archives to keep shared statics consistent.
  With the matching driver and absolute paths, the primary starts
  with fresh `.rmeta` files as soon as the last producer reports metadata.
  Cached libraries supply their existing archives. Each child uses Cranelift,
  stable `--emit` kinds and a unique `--out-dir`. Explicit output filenames
  would change rustc's incremental options hash on every edit.
* The daemon starts the linker process before the resident compiler changes
  process-wide state. Unix reads linker arguments from a pipe via
  `/dev/stdin`. Windows starts a relay with the original environment that
  writes a response file and launches rustc after validation. The daemon sends the
  arguments only after every producer exits successfully and the new read
  sets validate. The backend waits for a successful, atomically published
  bundle before loading symbols. A late failure closes the pipe, fails the
  barrier and prevents execution. Older drivers finish the archives first.
* Run `python3 cargo-jit/scripts/dag.py "$client" "$daemon"` with the matching
  stage1 RUSTC to check a diamond graph, edits to one branch, failed parents,
  recovery and undo. Run `dag_barrier.py` with the same arguments to force
  an upstream failure after primary analysis. Trace events `dag_start`,
  `dag_metadata`, `dag_primary_start`, `dag_done` and `dag_restore` distinguish
  overlap from reuse.

## Archive workers and restart reuse

The DAG keeps a pool of archive compiler processes inside each
resident worker. Set these variables before starting the daemon.

| Variable | Default | Effect |
| --- | --- | --- |
| `CARGO_JIT_DAG_WORKERS` | `4` | Number of archive processes retained per resident worker, up to 16. Zero uses one-shot rustc for misses. |
| `CARGO_JIT_SHM` | `1` | Linux only. Set to zero to place DAG work products and generation directories under the worker's target directory. |
| `CARGO_JIT_PERSIST` | `1` | Set to zero to disable archive and JIT query checkpoints. |
| `CARGO_JIT_PERSIST_QUERIES` | `1` | Set to zero to retain memory-only query storage and allow parking the primary compiler context. |
| `CARGO_JIT_DISK_MB` | `512` | Soft cache budget in MiB per target directory. Zero disables JIT checkpoints and reclaims eligible artifacts when idle. |

**Process memory.** A compiler keeps the driver loaded and reuses rustc's
in-memory incremental store for dependency graphs, query results and work
product indexes. Matching includes the crate, compiler, arguments, working
directory, environment and cold artifacts. Changes to upstream generations
are passed as fresh compiler inputs. A compiler failure discards that process.
A dead idle worker can be replaced before dispatch. Losing an active worker
fails the request without replaying it. Metadata notifications and terminal
status travel separately over private pipes. Script wrappers run as ordinary
subprocesses. Use `CARGO_JIT_DAG_WORKERS=0` for native executable wrappers
that need to intercept rustc. Archive worker RSS is included in the resident
worker's memory report. The pool limit is per resident worker, so adjust it
along with `CARGO_JIT_WORKERS` on small machines.

**Platform memory.** Apple Silicon separates executable MAP_JIT pages from
a demand-paged mapping shared by constants and writable data. Windows keeps
unwind records within the code arena for relative addressing. Linux uses
the system page size for RSS, including ARM64 hosts with larger pages.

**Shared artifacts.** On Linux a private mode-0700 directory under `/dev/shm` holds
DAG metadata and rlibs. With query persistence disabled, it can also
hold DAG incremental sessions and their work products. The driver
and compiler children can access them without sharing rustc pointers.
On macOS and Windows the daemon uses the target directory. On Linux it
also uses the target directory when scratch space is unavailable or has
at most 256 MiB free at selection time. This check cannot reserve space for
an entire compile. A worker's scratch tree is disposable. The coordinator
also looks for abandoned trees after worker exit and at startup.

**Restart checkpoints.** After validating the graph, a bounded background
queue saves each rebuilt archive together with its input manifest and
generation token. Publication uses a single atomic rename. Restart lookup
checks the compiler and backend identities, compile configuration, parent
tokens, BLAKE3 checksums, source dependencies and absent module alternatives.
Large archive copies overlap input validation. A restored generation keeps
its token so the matching shared library can be reused after checking its
file identity. Truncated, incompatible or missing entries cause compilation.
A full queue or an interrupted write can lose an optimization. No execution
or test-pass result is restored from these files. The cache is local to
trusted builds on one machine with a common view of process IDs.

**JIT query persistence.** For `run` and `test`, resident compilers first
consult memory. On a miss rustc can map its previous finalized session
under `clif-incr-*`, including the dep graph, query cache and work product
index. When the complete memory entry is unavailable, the driver checks
the three BLAKE3 digests in `jit-session-v1.blake3` under the session lock.
A missing or corrupt member rejects the entire generation before rustc can
mark any node green. Rustc then applies its normal format and dependency
checks to valid snapshots.
The trace records `query_cache=disk` or `query_cache=memory` when the query
index opens successfully. It does not count individual green queries.

Persistence requires finishing the primary compiler context before replying.
Unchanged runs can still reuse the cached executable. Large graph and query
buffers are written in parallel under rustc's session lock. Publication waits
for both before the session directory rename. This adds work on edits and
avoids a race with shutdown and garbage collection. Failed writes discard
the new checkpoint. The in-memory store remains usable. These options do
not affect Cargo's own `check` or `build` incremental directories.

Run `python3 cargo-jit/scripts/dag_resident.py "$client" "$daemon"` with
the matching stage1 RUSTC to check process reuse, idle and active worker
death, restart, edited inputs, archive corruption and one-shot fallback.
Trace events `dag_start` include the worker PID and reuse status.
`dag_checkpoint_hit` records a restored archive.

## Disk cache collection

The shared budget covers cold bundles, archive checkpoints and reclaimable
`clif-incr-*` directories across worker slots. The collector keeps at most
64 eligible groups and expires groups unused for seven days. It approximates
recent use through lock sidecars and checkpoint timestamps.

Collection runs in the background after the first request, on new async
links and periodically on subsequent requests. A shared execution lease
protects active requests. Workers also pin incremental directories while
their compilers may hold mappings. The collector can reclaim an old compiler
version as a unit or an unpinned configuration within an active version.
It skips unknown files and symlinks. It rechecks directory identity and
acquires exclusive access before renaming a retired directory. Recursive
removal happens after releasing the shared cache lock. Rustc still manages
the sessions inside a live configuration.

The budget excludes pinned directories, live DAG generations, Cargo outputs,
scheduler history and RAM. Active builds can temporarily exceed the limit.
The collector never clears Cargo's general incremental directory.

## Reading performance traces

Set `CARGO_JIT_TRACE` to an absolute writable path with an existing parent.
Cargo records snapshot, connection, send and response durations. The daemon
records queue delay, snapshot reuse, input and bundle preparation, compiler
invocations and background outcomes. Rustc reports time through macro expansion,
then dep-info and analysis. The backend reports monomorphization and test
collection, declaration prewarming and declarations. Validation, lowering
and machine-code compilation now overlap within the first stage. The second
stage handles sharing, cache publication and relocation fallbacks. The `stage1_lower_done` through
`finalize_done` times are cumulative from `start_run_jit`. Subtract adjacent
values for per-stage durations. `green_hits` counts functions that bypassed
lowering. `slots` counts functions lowered this time. The later `misses` count
excludes both machine-code hits and duplicate shapes. `rebound` counts cache
hits with anonymous data bindings from this lowering pass. `shared` counts
duplicate shapes bound to a single compilation in this batch. `replayed`
counts green functions that used a saved constant graph. `cold_link_async`
marks asynchronous link launches and `bundle_wait_us` measures the time
spent at the loading barrier, excluding work overlapped with the front end.

## Invariants for rebases

Run `python3 cargo-jit/scripts/check-boundary.py <upstream-commit>` to
flag changes to the protected parser, analysis, MIR and query crates. Without
an argument it checks the working tree against HEAD. Review existing hooks
in the interface, driver, metadata and incremental persistence separately.

* Keep Cargo command capture separate from fingerprint publication and output
  cleanup. The executor needs the final build-script arguments. Linked dependencies
  still go through Cargo. Local custom builds require Cargo to check freshness.
* Cold and warm execution use the same test selection by default. Code reuse
  never implies that a test still passes. Only use `--changed-tests` when tests
  are independent of runtime inputs outside the compiler graph.
* Keep rustc's analysis barrier before user code. The parallel borrow-checking
  path must validate unused bodies too. The compiler worker may park a live
  type context. Invalidation waits until that context has been dropped.
* Only the first codegen pass on a compiler context may register per-item
  dependency tasks. Require a green rustc node, its previous code fingerprint,
  matching ISA and hot crate configuration, and resolvable relocations before
  bypassing lowering. Rebuild functions that require fresh data or inline asm.
* Lower independent functions in isolated batches on rustc's worker pool.
  Keep module publication ordered on the owner thread. Declare every object
  in a batch before replaying its definitions and remap all local IDs.
  Rebase compiled relocations, including local function offsets. Keep IR
  for duplicates until the producer has transferable relocations. Debug
  context and IR output still use serial lowering.
* Share machine code by CLIF shape using symbolic relocations. Resolve local
  offsets against the current function. Restore imported functions with their
  original signatures. A green function referencing anonymous data also needs
  its exact immutable constant graph, keyed by bytes, alignment, roots and
  pointer offsets. Recreate objects with fresh IDs. Validate the source hashes
  and rendered paths for embedded caller locations. Lower again on a miss,
  for mutable data or when the graph references external objects or functions.
* Publish read sets from successful rustc dep-info only. Failed builds, missing
  reports and concurrent file changes must not authorize new cache hits.
  Check for newly ambiguous module paths such as `foo.rs` and `foo/mod.rs`.
  Each read set can retain up to 512 KiB of input bytes for exact comparisons
  after a save. Other inputs invalidate on metadata changes.
  The legacy protocol without captured arguments still scans source directories.
* External compilations use bounded lanes. Resident requests share the
  invalidation gate and hold exclusive access to one worker. Keep draining
  worker output after client disconnect. Release the worker before forwarding
  the terminal exit code. Only consecutive requests to the same worker and
  target can reuse a passing baseline for `--changed-tests`.
* A warm hit should be visible in verbose metrics. For a stronger check set
  CARGO_JIT_TRACE to an absolute path and inspect codegen, type-context and
  execution events. The smoke test checks live output, concurrent status, edits,
  repeated failures, selection and recovery.

The resident path executes trusted workspace code and compiler plugins. Unix
fork isolation does not provide a security boundary. File freshness uses OS
metadata. Filesystems with coarse timestamps or no change time can miss writes
that preserve both size and modification time. Rebuild through Cargo when the
underlying toolchain, native libraries or generated inputs change outside the
tracked graph.
