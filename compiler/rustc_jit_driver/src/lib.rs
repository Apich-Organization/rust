//! In-process multi-crate driver for `cargo-jit`.
//!
//! Wires `rustc_jit_hooks` and `rustc_jit_poly` into `rustc_driver_impl::Callbacks`,
//! extracts dirty (`Red`) `#[test]` items from `DepGraph`, and monitors hot
//! `TyCtxt` arena growth so it can be dropped and rebuilt from the cold pool.

pub mod arena_guard;
pub mod dep_tests;

pub use arena_guard::HotArenaGuard;
pub use dep_tests::collect_dirty_tests;
use rustc_driver_impl::{Callbacks, Compilation};
use rustc_interface::interface::Compiler;
use rustc_jit_poly as _;
use rustc_middle::ty::TyCtxt;

pub struct JitDriverConfig {
    pub arena_reset_threshold_bytes: usize,
    pub enable_mem_rmeta: bool,
    pub enable_polymorphic: bool,
}

impl Default for JitDriverConfig {
    fn default() -> Self {
        let arena_reset_threshold_bytes = std::env::var("CARGO_JIT_ARENA_RESET_MB")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|mb| mb.saturating_mul(1024 * 1024))
            .unwrap_or(10 * 1024 * 1024 * 1024);
        Self { arena_reset_threshold_bytes, enable_mem_rmeta: true, enable_polymorphic: true }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rustc_jit_cancel(cancel: u8) {
    rustc_jit_hooks::cancel_preparation(cancel != 0);
}

/// Optional daemon ABI. Older drivers link dependencies synchronously.
#[unsafe(no_mangle)]
pub extern "C" fn rustc_jit_bundle_state(state: u8) {
    use rustc_jit_hooks::BundleState;
    rustc_jit_hooks::set_bundle_state(match state {
        0 => BundleState::Ready,
        1 => BundleState::Building,
        _ => BundleState::Failed,
    });
}

// Set once at startup in a dedicated Cargo compiler worker. Never mix
// native compilation with the JIT metadata store or execution callbacks.
static CARGO_MODE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[unsafe(no_mangle)]
pub extern "C" fn rustc_jit_enable_cargo_mode() {
    CARGO_MODE.store(true, std::sync::atomic::Ordering::Release);
}

struct CargoCallbacks;
impl Callbacks for CargoCallbacks {}

pub struct JitCallbacks {
    pub config: JitDriverConfig,
    pub arena_guard: HotArenaGuard,
    phase_start: std::time::Instant,
}

impl JitCallbacks {
    pub fn new(config: JitDriverConfig) -> Self {
        let arena_guard = HotArenaGuard::new(config.arena_reset_threshold_bytes);
        rustc_jit_hooks::mem_rmeta().set_enabled(config.enable_mem_rmeta);
        rustc_jit_hooks::mem_incr().set_enabled(config.enable_mem_rmeta);
        if config.enable_polymorphic {
            rustc_jit_hooks::poly_mir().set_handler(|_crate_name| true);
        }
        Self { config, arena_guard, phase_start: std::time::Instant::now() }
    }

    fn trace_phase(&mut self, phase: &str) {
        use std::io::Write;
        let elapsed = self.phase_start.elapsed().as_micros();
        if let Some(path) = std::env::var_os("CARGO_JIT_TRACE")
            && let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(path)
        {
            let _ = file.write_all(
                format!("rustc pid={} phase={phase} us={elapsed}\n", std::process::id()).as_bytes(),
            );
        }
        self.phase_start = std::time::Instant::now();
    }
}

impl Callbacks for JitCallbacks {
    fn after_expansion<'tcx>(&mut self, _compiler: &Compiler, _tcx: TyCtxt<'tcx>) -> Compilation {
        self.trace_phase("startup_parse_expand");
        if rustc_jit_hooks::preparation_cancelled() {
            return Compilation::Stop;
        }
        Compilation::Continue
    }

    fn after_analysis<'tcx>(&mut self, _compiler: &Compiler, tcx: TyCtxt<'tcx>) -> Compilation {
        if rustc_jit_hooks::preparation_cancelled() {
            return Compilation::Stop;
        }
        if (tcx.sess.opts.test || std::env::var("CARGO_JIT_TEST_MODE").as_deref() == Ok("1"))
            && std::env::var("CARGO_JIT_PRECISION_DEPGRAPH").as_deref() == Ok("1")
        {
            let dirty = collect_dirty_tests(tcx);
            rustc_jit_hooks::dep_tests().set_dirty_tests(dirty);
        }
        self.arena_guard.observe_tcx(tcx);
        self.trace_phase("dep_info_analysis");
        Compilation::Continue
    }
}

/// Reads polymorphic MIR & async borrowck telemetry counters.
///
/// # Safety
/// Non-null pointers must be valid for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rustc_jit_telemetry(
    out_poly: *mut u64,
    out_fallback: *mut u64,
    out_invalidated: *mut u8,
) {
    let (poly, fallback) = rustc_jit_hooks::poly_mir().stats();
    let invalidated = rustc_jit_hooks::async_borrowck().is_run_invalidated();
    if !out_poly.is_null() {
        unsafe { *out_poly = poly };
    }
    if !out_fallback.is_null() {
        unsafe { *out_fallback = fallback };
    }
    if !out_invalidated.is_null() {
        unsafe { *out_invalidated = u8::from(invalidated) };
    }
}

/// Extended telemetry v2 for `jit-daemon` (per-run stats + early cutoff + RSS).
///
/// # Safety
/// Non-null pointers must be valid for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rustc_jit_telemetry_v2(
    out_poly: *mut u64,
    out_fallback: *mut u64,
    out_invalidated: *mut u8,
    out_skipped_clean: *mut u64,
    out_rmeta_changed: *mut u8,
    out_rss_bytes: *mut u64,
) {
    unsafe {
        rustc_jit_telemetry(out_poly, out_fallback, out_invalidated);
    }
    if !out_skipped_clean.is_null() {
        unsafe { *out_skipped_clean = rustc_jit_hooks::dep_tests().skipped_clean_count() as u64 };
    }
    if !out_rmeta_changed.is_null() {
        unsafe {
            *out_rmeta_changed = u8::from(rustc_jit_hooks::mem_rmeta().take_last_rmeta_changed());
        }
    }
    if !out_rss_bytes.is_null() {
        unsafe { *out_rss_bytes = arena_guard::current_process_rss_bytes() as u64 };
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rustc_jit_take_execution_ms() -> u64 {
    rustc_jit_hooks::take_execution_ms()
}

/// Returns `1` if the last resident compile succeeded (reached JIT finalization), `0` otherwise.
#[unsafe(no_mangle)]
pub extern "C" fn rustc_jit_last_compile_ok() -> u8 {
    u8::from(rustc_jit_hooks::mem_rmeta().last_compile_succeeded())
}

/// Clears all resident compiler-side caches (`.rmeta` VFS, proc-macro cache,
/// call-graph cache, lazy debuginfo, backend JIT caches, and arena telemetry).
#[unsafe(no_mangle)]
pub extern "C" fn rustc_jit_clear_caches() {
    rustc_jit_hooks::resident_session().invalidate_active();
    rustc_jit_hooks::mem_rmeta().clear();
    rustc_jit_hooks::mem_incr().clear();
    rustc_jit_hooks::proc_macro_cache().clear();
    rustc_jit_hooks::call_graph().clear();
    rustc_jit_hooks::lazy_debuginfo().clear();
    rustc_jit_hooks::arena_telemetry().reset();
    rustc_jit_hooks::cached_exec().clear_backend_caches();
}

/// Attempts to execute a previously finalized resident JIT module directly
/// without invoking `rustc_driver_impl::run_compiler`.
/// Returns `i32::MIN` on cache miss.
///
/// # Safety
/// All non-null string pointers must be valid NUL-terminated C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rustc_jit_exec_cached(
    cache_key: *const std::ffi::c_char,
    is_test: u8,
    test_filter: *const std::ffi::c_char,
    test_args: *const std::ffi::c_char,
    run_args: *const std::ffi::c_char,
) -> i32 {
    rustc_jit_hooks::take_execution_ms();
    let to_str = |ptr: *const std::ffi::c_char| -> String {
        if ptr.is_null() {
            String::new()
        } else {
            unsafe { std::ffi::CStr::from_ptr(ptr) }.to_string_lossy().into_owned()
        }
    };
    let key = to_str(cache_key);
    let filter = to_str(test_filter);
    let targs = to_str(test_args);
    let rargs = to_str(run_args);
    rustc_jit_hooks::cached_exec()
        .try_exec_cached(&key, is_test != 0, &filter, &targs, &rargs)
        .unwrap_or(i32::MIN)
}

/// Resident in-process compiler entry point exported by `rustc_driver.dll`.
///
/// Invokes `rustc_driver_impl::run_compiler` without spawning a `rustc.exe`
/// subprocess. When `rustc_codegen_cranelift` executes `main()` in resident
/// `jit-mode`, it unwinds with `"__CARGO_JIT_EXIT__:<code>"` which is caught
/// cleanly here and returned as the exit code.
///
/// # Safety
/// `argv` must point to `argc` valid NUL-terminated C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rustc_jit_invoke(
    argc: usize,
    argv: *const *const std::ffi::c_char,
) -> i32 {
    rustc_jit_hooks::take_execution_ms();
    static HOOK_INSTALLED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    HOOK_INSTALLED.get_or_init(|| {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if let Some(msg) = info.payload().downcast_ref::<String>()
                && msg.starts_with("__CARGO_JIT_EXIT__:")
            {
                return;
            }
            prev(info);
        }));
    });

    let mut args = Vec::with_capacity(argc);
    for i in 0..argc {
        let ptr = unsafe { *argv.add(i) };
        if !ptr.is_null() {
            let cstr = unsafe { std::ffi::CStr::from_ptr(ptr) };
            args.push(cstr.to_string_lossy().into_owned());
        }
    }

    // Reuse a persistent compiler worker thread to eliminate per-run OS thread spawn overhead.
    type CompileJob = (Vec<String>, std::sync::mpsc::Sender<i32>);
    static WORKER: std::sync::OnceLock<std::sync::Mutex<std::sync::mpsc::Sender<CompileJob>>> =
        std::sync::OnceLock::new();
    let tx_lock = WORKER.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<CompileJob>();
        std::thread::Builder::new()
            .name("rustc-jit-worker".into())
            .stack_size(64 * 1024 * 1024)
            .spawn(move || {
                loop {
                    let (job_args, reply_tx) = if let Some(pending) =
                        rustc_jit_hooks::resident_session().take_pending_outer()
                    {
                        pending
                    } else if let Ok(job) = rx.recv() {
                        job
                    } else {
                        break;
                    };
                    rustc_jit_hooks::resident_session().set_active_reply_tx(reply_tx);
                    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        if CARGO_MODE.load(std::sync::atomic::Ordering::Acquire) {
                            return rustc_driver_impl::run_compiler(&job_args, &mut CargoCallbacks);
                        }
                        let _ = rustc_jit_hooks::take_resident_exit_code();
                        let _ = rustc_jit_hooks::dep_tests().take_dirty_tests();
                        rustc_jit_hooks::dep_tests().set_counts(0, 0);
                        rustc_jit_hooks::poly_mir().reset_stats();
                        rustc_jit_hooks::lazy_debuginfo().clear();
                        rustc_jit_hooks::mem_rmeta().set_last_rmeta_changed(false);
                        rustc_jit_hooks::mem_rmeta().set_compile_succeeded(false);
                        rustc_jit_hooks::hot_crates().refresh_from_env();
                        rustc_jit_hooks::async_borrowck().reset_invalidation();
                        let mut callbacks = JitCallbacks::new(JitDriverConfig::default());
                        rustc_driver_impl::run_compiler(&job_args, &mut callbacks);
                    }));
                    if res.is_err() {
                        rustc_jit_hooks::mem_rmeta().set_compile_succeeded(false);
                    }
                    rustc_jit_hooks::resident_session().clear_active_key();
                    let resident_code = rustc_jit_hooks::take_resident_exit_code();
                    let code = match res {
                        Ok(()) => resident_code.unwrap_or(0),
                        Err(payload) => {
                            if let Some(msg) = payload.downcast_ref::<String>()
                                && let Some(code_str) = msg.strip_prefix("__CARGO_JIT_EXIT__:")
                                && let Ok(c) = code_str.parse::<i32>()
                            {
                                c
                            } else if payload.is::<rustc_errors::FatalErrorMarker>() {
                                1
                            } else {
                                101
                            }
                        }
                    };
                    if let Some(tx) = rustc_jit_hooks::resident_session().take_active_reply_tx() {
                        let _ = tx.send(code);
                    }
                }
            })
            .expect("failed to spawn rustc-jit-worker thread");
        std::sync::Mutex::new(tx)
    });

    let (reply_tx, reply_rx) = std::sync::mpsc::channel();
    let session_key = std::env::var("CARGO_JIT_SESSION_KEY").unwrap_or_default();
    if !rustc_jit_hooks::resident_session().submit_job(args.clone(), session_key, reply_tx.clone())
    {
        let Ok(tx) = tx_lock.lock() else { return 101 };
        if tx.send((args, reply_tx)).is_err() {
            return 101;
        }
    } else {
        // Only the worker should own a sender while we wait. A lost session
        // must disconnect the receiver instead of hanging the daemon.
        drop(reply_tx);
    }
    reply_rx.recv().unwrap_or(101)
}
