//! `jit-daemon`: resident compilation & JIT execution server for `cargo jit`.
//!
//! Validate rustc read sets before reusing a compiled target. Stream program
//! output and compilation metrics back to Cargo while the daemon stays live.

mod archive_worker;
mod background;
mod bundle;
mod checkpoint;
mod dag;
mod disk;
mod inputs;
mod output;
mod platform;
mod scheduler;
#[cfg(target_os = "linux")]
mod scratch;
#[cfg(target_os = "linux")]
mod wake;
#[cfg(target_os = "macos")]
#[path = "wake_macos.rs"]
mod wake;
#[cfg(windows)]
#[path = "wake_windows.rs"]
mod wake;
mod workers;
use std::collections::HashMap;
use std::ffi::CString;
use std::io::{self, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

use cargo_jit_proto::{
    ClientRequest, CompileMetrics, CrateUnit, DaemonEvent, DaemonStatus, PROTOCOL_VERSION,
    TestSummary, WorkspaceSnapshot, default_endpoint_for_workspace, read_frame, write_frame,
};
use inputs::fingerprint;
use jit_engine::JitCache;

#[derive(Clone, Debug)]
struct CompiledArtifact {
    source_hash: u64,
    inputs: inputs::Dependencies,
    exe_path: PathBuf,
}

type RustcJitInvokeFn = unsafe extern "C" fn(usize, *const *const std::ffi::c_char) -> i32;
type RustcJitTelemetryFn = unsafe extern "C" fn(*mut u64, *mut u64, *mut u8);
type RustcJitTelemetryV2Fn =
    unsafe extern "C" fn(*mut u64, *mut u64, *mut u8, *mut u64, *mut u8, *mut u64);
type RustcJitExecCachedFn = unsafe extern "C" fn(
    *const std::ffi::c_char,
    u8,
    *const std::ffi::c_char,
    *const std::ffi::c_char,
    *const std::ffi::c_char,
) -> i32;
type RustcJitClearCachesFn = extern "C" fn();
type RustcJitLastCompileOkFn = extern "C" fn() -> u8;

struct ResidentDriver {
    compiler_id: u64,
    cancel: Option<extern "C" fn(u8)>,
    bundle_state: Option<bundle::Signal>,
    rustc_path: PathBuf,
    _lib: libloading::Library,
    invoke: RustcJitInvokeFn,
    telemetry: Option<RustcJitTelemetryFn>,
    telemetry_v2: Option<RustcJitTelemetryV2Fn>,
    exec_cached: Option<RustcJitExecCachedFn>,
    clear_caches_fn: Option<RustcJitClearCachesFn>,
    execution_ms: Option<extern "C" fn() -> u64>,
    last_compile_ok_fn: Option<RustcJitLastCompileOkFn>,
}

unsafe impl Send for ResidentDriver {}
unsafe impl Sync for ResidentDriver {}

impl ResidentDriver {
    fn driver_path(rustc_path: &Path) -> Result<PathBuf, String> {
        let bin_dir = rustc_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .ok_or_else(|| format!("cannot determine bin dir for {}", rustc_path.display()))?;

        // Find `rustc_driver-*.dll` / `librustc_driver-*.so` / `librustc_driver-*.dylib`.
        // On Windows it lives in `<sysroot>/bin`; on Linux/macOS it lives in `<sysroot>/lib`.
        let mut search_dirs = vec![bin_dir.to_path_buf()];
        if let Some(sysroot) = bin_dir.parent() {
            search_dirs.push(sysroot.join("lib"));
        }
        let mut driver_path = None;
        'search: for dir in &search_dirs {
            if let Ok(entries) = std::fs::read_dir(dir) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                        let is_driver = if cfg!(windows) {
                            name.starts_with("rustc_driver-") && name.ends_with(".dll")
                        } else if cfg!(target_os = "macos") {
                            name.starts_with("librustc_driver-") && name.ends_with(".dylib")
                        } else {
                            name.starts_with("librustc_driver-") && name.ends_with(".so")
                        };
                        if is_driver {
                            driver_path = Some(p);
                            break 'search;
                        }
                    }
                }
            }
        }
        let driver_path = driver_path.ok_or_else(|| {
            format!("rustc_driver shared library not found near {}", bin_dir.display())
        })?;

        Ok(driver_path)
    }

    fn load_for_rustc(rustc_path: &Path) -> Result<Self, String> {
        let driver_path = Self::driver_path(rustc_path)?;
        let lib = unsafe { libloading::Library::new(&driver_path) }
            .map_err(|e| format!("failed to load {}: {e}", driver_path.display()))?;
        let sym: libloading::Symbol<'_, RustcJitInvokeFn> =
            unsafe { lib.get(b"rustc_jit_invoke\0") }.map_err(|e| {
                format!("rustc_jit_invoke symbol missing in {}: {e}", driver_path.display())
            })?;
        let invoke = *sym;
        let telemetry =
            unsafe { lib.get::<RustcJitTelemetryFn>(b"rustc_jit_telemetry\0") }.ok().map(|s| *s);
        let telemetry_v2 = unsafe { lib.get::<RustcJitTelemetryV2Fn>(b"rustc_jit_telemetry_v2\0") }
            .ok()
            .map(|s| *s);
        let exec_cached =
            unsafe { lib.get::<RustcJitExecCachedFn>(b"rustc_jit_exec_cached\0") }.ok().map(|s| *s);
        let clear_caches_fn =
            unsafe { lib.get::<RustcJitClearCachesFn>(b"rustc_jit_clear_caches\0") }
                .ok()
                .map(|s| *s);
        let last_compile_ok_fn =
            unsafe { lib.get::<RustcJitLastCompileOkFn>(b"rustc_jit_last_compile_ok\0") }
                .ok()
                .map(|s| *s);
        unsafe {
            if std::env::var_os("RUST_MIN_STACK").is_none() {
                std::env::set_var("RUST_MIN_STACK", "67108864");
            }
            std::env::set_var("CARGO_JIT_RESIDENT", "1");
            std::env::set_var("CARGO_JIT_QUIET", "1");
            std::env::set_var("RUSTC_BOOTSTRAP", "1");
        }
        Ok(Self {
            compiler_id: inputs::compiler_id(&driver_path),
            rustc_path: rustc_path.to_path_buf(),
            execution_ms: unsafe {
                lib.get::<extern "C" fn() -> u64>(b"rustc_jit_take_execution_ms\0")
            }
            .ok()
            .map(|f| *f),
            cancel: unsafe { lib.get::<extern "C" fn(u8)>(b"rustc_jit_cancel\0") }.ok().map(|s| *s),
            bundle_state: unsafe { lib.get::<bundle::Signal>(b"rustc_jit_bundle_state\0") }
                .ok()
                .map(|s| *s),
            _lib: lib,
            invoke,
            telemetry,
            telemetry_v2,
            exec_cached,
            clear_caches_fn,
            last_compile_ok_fn,
        })
    }

    fn last_compile_succeeded(&self) -> bool {
        self.last_compile_ok_fn.is_none_or(|f| f() != 0)
    }

    fn clear_caches(&self) {
        if let Some(f) = self.clear_caches_fn {
            f();
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_cached_captured(
        &self,
        cache_key: &str,
        is_test: bool,
        test_filter: &str,
        test_args: &str,
        run_args: &str,
        env_vars: &std::collections::BTreeMap<String, String>,
        cwd: &Path,
        tx: output::Sender,
    ) -> Option<(String, String, i32)> {
        let exec_fn = self.exec_cached?;
        let c_key = CString::new(cache_key).ok()?;
        let c_filter = CString::new(test_filter).ok()?;
        let c_targs = CString::new(test_args).ok()?;
        let c_rargs = CString::new(run_args).ok()?;

        let _guard = EnvScopeGuard::enter(&[], env_vars, cwd);
        let (stdout, stderr, code) = redirect_stdio_pipes(Some(tx), || unsafe {
            exec_fn(
                c_key.as_ptr(),
                u8::from(is_test),
                c_filter.as_ptr(),
                c_targs.as_ptr(),
                c_rargs.as_ptr(),
            )
        });
        if code == i32::MIN { None } else { Some((stdout, stderr, code)) }
    }
}

struct EnvScopeGuard {
    prev_cwd: Option<PathBuf>,
    prev_path: Option<Option<std::ffi::OsString>>,
    #[cfg(unix)]
    prev_lib_path: Option<(&'static str, Option<std::ffi::OsString>)>,
    saved_vars: Vec<(String, Option<std::ffi::OsString>)>,
}

impl EnvScopeGuard {
    fn enter(
        extra_path_entries: &[PathBuf],
        env_vars: &std::collections::BTreeMap<String, String>,
        cwd: &Path,
    ) -> Self {
        let mut saved_vars = Vec::new();
        // The daemon inherited its first caller's environment. An unset
        // variable in a subsequent request must also disappear from env! and
        // the program. Preserve the driver's own bootstrap controls.
        if !env_vars.is_empty() {
            for (key, value) in std::env::vars_os() {
                let Ok(key) = key.into_string() else { continue };
                if !env_vars.contains_key(&key)
                    && !matches!(
                        key.as_str(),
                        "CARGO_JIT_RESIDENT"
                            | "CARGO_JIT_QUIET"
                            | "RUSTC_BOOTSTRAP"
                            | "RUST_MIN_STACK"
                    )
                {
                    unsafe { std::env::remove_var(&key) };
                    saved_vars.push((key, Some(value)));
                }
            }
        }
        for (k, v) in env_vars {
            let cur = std::env::var_os(k);
            if cur.as_deref() != Some(std::ffi::OsStr::new(v)) {
                saved_vars.push((k.clone(), cur));
                unsafe { std::env::set_var(k, v) };
            }
        }
        #[cfg(unix)]
        let lib_var_name: &'static str =
            if cfg!(target_os = "macos") { "DYLD_LIBRARY_PATH" } else { "LD_LIBRARY_PATH" };
        let prev_path = if !extra_path_entries.is_empty() {
            let p = std::env::var_os("PATH");
            let mut existing_paths: Vec<PathBuf> =
                p.as_ref().map(|cur_p| std::env::split_paths(cur_p).collect()).unwrap_or_default();
            let mut seen = std::collections::HashSet::new();
            let norm_key = |pb: &Path| -> String {
                let s = pb.to_string_lossy();
                if cfg!(windows) { s.to_ascii_lowercase() } else { s.into_owned() }
            };
            for pb in &existing_paths {
                seen.insert(norm_key(pb));
            }
            let existing_chars: usize =
                existing_paths.iter().map(|pb| pb.as_os_str().len() + 1).sum();
            let mut total_chars = existing_chars;
            let mut prepend_paths: Vec<PathBuf> = Vec::new();
            for entry in extra_path_entries {
                if !entry.exists() {
                    continue;
                }
                let k = norm_key(entry);
                if !seen.insert(k) {
                    continue;
                }
                let entry_chars = entry.as_os_str().len() + 1;
                if cfg!(windows) && total_chars.saturating_add(entry_chars) > 30_000 {
                    continue;
                }
                total_chars = total_chars.saturating_add(entry_chars);
                prepend_paths.push(entry.clone());
            }
            if prepend_paths.is_empty() {
                None
            } else {
                prepend_paths.append(&mut existing_paths);
                if let Ok(joined) = std::env::join_paths(&prepend_paths) {
                    unsafe { std::env::set_var("PATH", joined) };
                }
                Some(p)
            }
        } else {
            None
        };
        #[cfg(unix)]
        let prev_lib_path = if !extra_path_entries.is_empty() {
            let p = std::env::var_os(lib_var_name);
            let mut lib_paths = extra_path_entries.to_vec();
            if let Some(ref cur_p) = p {
                lib_paths.extend(std::env::split_paths(cur_p));
            }
            if let Ok(joined) = std::env::join_paths(&lib_paths) {
                unsafe { std::env::set_var(lib_var_name, joined) };
            }
            Some((lib_var_name, p))
        } else {
            None
        };
        let cur_cwd = std::env::current_dir().ok();
        let prev_cwd = if cur_cwd.as_deref() != Some(cwd) {
            let _ = std::env::set_current_dir(cwd);
            cur_cwd
        } else {
            None
        };
        Self {
            prev_cwd,
            prev_path,
            #[cfg(unix)]
            prev_lib_path,
            saved_vars,
        }
    }
}

impl Drop for EnvScopeGuard {
    fn drop(&mut self) {
        if let Some(ref d) = self.prev_cwd {
            let _ = std::env::set_current_dir(d);
        }
        unsafe {
            #[cfg(unix)]
            if let Some((var_name, ref prev_lib)) = self.prev_lib_path {
                match prev_lib {
                    Some(p) => std::env::set_var(var_name, p),
                    None => std::env::remove_var(var_name),
                }
            }
            if let Some(ref p) = self.prev_path {
                match p {
                    Some(path) => std::env::set_var("PATH", path),
                    None => std::env::remove_var("PATH"),
                }
            }
            for (k, prev) in self.saved_vars.drain(..).rev() {
                match prev {
                    Some(v) => std::env::set_var(&k, v),
                    None => std::env::remove_var(&k),
                }
            }
        }
    }
}

impl ResidentDriver {
    fn invoke_captured(
        &self,
        args: &[String],
        extra_path_entries: &[PathBuf],
        env_vars: &std::collections::BTreeMap<String, String>,
        cwd: &Path,
        tx: Option<output::Sender>,
    ) -> Result<(String, String, i32), String> {
        let mut cstrings = Vec::with_capacity(args.len() + 1);
        cstrings.push(CString::new("rustc").map_err(|e| e.to_string())?);
        for a in args {
            cstrings.push(CString::new(a.as_str()).map_err(|e| e.to_string())?);
        }
        let ptrs: Vec<*const std::ffi::c_char> = cstrings.iter().map(|s| s.as_ptr()).collect();
        let _guard = EnvScopeGuard::enter(extra_path_entries, env_vars, cwd);

        let (stdout, stderr, code) =
            redirect_stdio_pipes(tx, || unsafe { (self.invoke)(ptrs.len(), ptrs.as_ptr()) });

        Ok((stdout, stderr, code))
    }
}

fn redirect_stdio_pipes<F: FnOnce() -> i32>(
    tx: Option<output::Sender>,
    f: F,
) -> (String, String, i32) {
    let _ = io::stdout().flush();
    let _ = io::stderr().flush();

    #[cfg(windows)]
    {
        use std::os::windows::io::FromRawHandle;
        #[repr(C)]
        struct SecurityAttributes {
            n_length: u32,
            lp_security_descriptor: *mut std::ffi::c_void,
            b_inherit_handle: i32,
        }
        unsafe extern "system" {
            fn CreatePipe(
                read_pipe: *mut *mut std::ffi::c_void,
                write_pipe: *mut *mut std::ffi::c_void,
                security: *mut SecurityAttributes,
                size: u32,
            ) -> i32;
            fn GetStdHandle(n_std_handle: u32) -> *mut std::ffi::c_void;
            fn SetStdHandle(n_std_handle: u32, h_handle: *mut std::ffi::c_void) -> i32;
            fn CloseHandle(h_object: *mut std::ffi::c_void) -> i32;
        }
        unsafe extern "C" {
            fn _open_osfhandle(osfhandle: isize, flags: i32) -> i32;
            fn _get_osfhandle(fd: i32) -> isize;
            fn _dup(fd: i32) -> i32;
            fn _dup2(fd1: i32, fd2: i32) -> i32;
            fn _close(fd: i32) -> i32;
            fn fflush(stream: *mut std::ffi::c_void) -> i32;
        }
        const STD_OUTPUT_HANDLE: u32 = -11i32 as u32;
        const STD_ERROR_HANDLE: u32 = -12i32 as u32;

        // Save FD 1 and FD 2 BEFORE CreatePipe/_open_osfhandle so a closed FD 1/2
        // never aliases the newly opened pipe write handle.
        let saved_out = unsafe { _dup(1) };
        let saved_err = unsafe { _dup(2) };
        let saved_std_out = unsafe { GetStdHandle(STD_OUTPUT_HANDLE) };
        let saved_std_err = unsafe { GetStdHandle(STD_ERROR_HANDLE) };

        let mut sa = SecurityAttributes {
            n_length: std::mem::size_of::<SecurityAttributes>() as u32,
            lp_security_descriptor: std::ptr::null_mut(),
            b_inherit_handle: 0,
        };
        let mut out_r = std::ptr::null_mut();
        let mut out_w = std::ptr::null_mut();
        if unsafe { CreatePipe(&mut out_r, &mut out_w, &mut sa, 65536) } == 0 {
            unsafe {
                if saved_out >= 0 {
                    _close(saved_out);
                }
                if saved_err >= 0 {
                    _close(saved_err);
                }
            }
            return (String::new(), String::new(), f());
        }
        let mut err_r = std::ptr::null_mut();
        let mut err_w = std::ptr::null_mut();
        if unsafe { CreatePipe(&mut err_r, &mut err_w, &mut sa, 65536) } == 0 {
            unsafe {
                CloseHandle(out_r);
                CloseHandle(out_w);
                if saved_out >= 0 {
                    _close(saved_out);
                }
                if saved_err >= 0 {
                    _close(saved_err);
                }
            }
            return (String::new(), String::new(), f());
        }

        let out_reader_file = unsafe { std::fs::File::from_raw_handle(out_r) };
        let err_reader_file = unsafe { std::fs::File::from_raw_handle(err_r) };
        let out_thread = output::reader(out_reader_file, false, tx.clone());
        let err_thread = output::reader(err_reader_file, true, tx);

        let out_crt = unsafe { _open_osfhandle(out_w as isize, 0) };
        if out_crt < 0 {
            unsafe { CloseHandle(out_w) };
        }
        let err_crt = unsafe { _open_osfhandle(err_w as isize, 0) };
        if err_crt < 0 {
            unsafe { CloseHandle(err_w) };
        }
        unsafe {
            if out_crt >= 0 {
                if out_crt != 1 {
                    _dup2(out_crt, 1);
                    _close(out_crt);
                }
                SetStdHandle(STD_OUTPUT_HANDLE, _get_osfhandle(1) as *mut std::ffi::c_void);
            }
            if err_crt >= 0 {
                if err_crt != 2 {
                    _dup2(err_crt, 2);
                    _close(err_crt);
                }
                SetStdHandle(STD_ERROR_HANDLE, _get_osfhandle(2) as *mut std::ffi::c_void);
            }
        }
        struct WinPipeRestore {
            saved_out: i32,
            saved_err: i32,
            saved_std_out: *mut std::ffi::c_void,
            saved_std_err: *mut std::ffi::c_void,
        }
        impl Drop for WinPipeRestore {
            fn drop(&mut self) {
                let _ = io::stdout().flush();
                let _ = io::stderr().flush();
                unsafe {
                    fflush(std::ptr::null_mut());
                    if self.saved_out >= 0 {
                        _dup2(self.saved_out, 1);
                        _close(self.saved_out);
                        SetStdHandle(STD_OUTPUT_HANDLE, _get_osfhandle(1) as *mut std::ffi::c_void);
                    } else {
                        _close(1);
                        SetStdHandle(STD_OUTPUT_HANDLE, self.saved_std_out);
                    }
                    if self.saved_err >= 0 {
                        _dup2(self.saved_err, 2);
                        _close(self.saved_err);
                        SetStdHandle(STD_ERROR_HANDLE, _get_osfhandle(2) as *mut std::ffi::c_void);
                    } else {
                        _close(2);
                        SetStdHandle(STD_ERROR_HANDLE, self.saved_std_err);
                    }
                }
            }
        }
        let _restore = WinPipeRestore { saved_out, saved_err, saved_std_out, saved_std_err };
        let code = f();
        drop(_restore);
        let stdout = out_thread.join().unwrap_or_default();
        let stderr = err_thread.join().unwrap_or_default();
        (stdout, stderr, code)
    }

    #[cfg(unix)]
    {
        use std::os::unix::io::FromRawFd;
        unsafe extern "C" {
            fn pipe(fds: *mut i32) -> i32;
            fn dup(oldfd: i32) -> i32;
            fn dup2(oldfd: i32, newfd: i32) -> i32;
            fn close(fd: i32) -> i32;
            fn fflush(stream: *mut std::ffi::c_void) -> i32;
        }
        let saved_out = unsafe { dup(1) };
        let saved_err = unsafe { dup(2) };
        let mut out_fds = [0i32; 2];
        let mut err_fds = [0i32; 2];
        if unsafe { pipe(out_fds.as_mut_ptr()) } != 0 {
            unsafe {
                if saved_out >= 0 {
                    close(saved_out);
                }
                if saved_err >= 0 {
                    close(saved_err);
                }
            }
            return (String::new(), String::new(), f());
        }
        if unsafe { pipe(err_fds.as_mut_ptr()) } != 0 {
            unsafe {
                close(out_fds[0]);
                close(out_fds[1]);
                if saved_out >= 0 {
                    close(saved_out);
                }
                if saved_err >= 0 {
                    close(saved_err);
                }
            }
            return (String::new(), String::new(), f());
        }
        let out_reader_file = unsafe { std::fs::File::from_raw_fd(out_fds[0]) };
        let err_reader_file = unsafe { std::fs::File::from_raw_fd(err_fds[0]) };
        let out_thread = output::reader(out_reader_file, false, tx.clone());
        let err_thread = output::reader(err_reader_file, true, tx);
        unsafe {
            if out_fds[1] != 1 {
                dup2(out_fds[1], 1);
                close(out_fds[1]);
            }
            if err_fds[1] != 2 {
                dup2(err_fds[1], 2);
                close(err_fds[1]);
            }
        }
        struct UnixPipeRestore {
            saved_out: i32,
            saved_err: i32,
        }
        impl Drop for UnixPipeRestore {
            fn drop(&mut self) {
                let _ = io::stdout().flush();
                let _ = io::stderr().flush();
                unsafe {
                    fflush(std::ptr::null_mut());
                    if self.saved_out >= 0 {
                        dup2(self.saved_out, 1);
                        close(self.saved_out);
                    } else {
                        close(1);
                    }
                    if self.saved_err >= 0 {
                        dup2(self.saved_err, 2);
                        close(self.saved_err);
                    } else {
                        close(2);
                    }
                }
            }
        }
        let _restore = UnixPipeRestore { saved_out, saved_err };
        let code = f();
        drop(_restore);
        let stdout = out_thread.join().unwrap_or_default();
        let stderr = err_thread.join().unwrap_or_default();
        (stdout, stderr, code)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Suite {
    config: u64,
    sources: u64,
    total: usize,
}

struct DaemonState {
    workers: Option<workers::Pool>,
    worker_index: usize,
    started_at: Instant,
    cache: JitCache,
    artifacts: RwLock<HashMap<String, CompiledArtifact>>,
    // Only the most recent validated suite can justify skipping tests. A
    // filtered or failed compile may still advance rustc's incremental graph.
    suite: Mutex<Option<Suite>>,
    inputs: Mutex<inputs::Index>,
    dag: Mutex<dag::Cache>,
    pins: disk::Pins,
    archives: archive_worker::Pool,
    scheduler: Mutex<scheduler::Scheduler>,
    hot_lib_hashes: RwLock<HashMap<String, (u64, PathBuf, usize)>>,
    generation: AtomicUsize,
    executables: Mutex<std::collections::VecDeque<String>>,
    // Running a historical executable does not roll back rustc's dep graph.
    graph_head: Mutex<Option<u64>>,
    last_rss_bytes: AtomicUsize,
    // Resident rustc owns process-global env/cwd/stdio exclusively. External
    // compilers only need a shared lease. Stripe by output directory to
    // coalesce concurrent misses and bound the number of compiler processes.
    resident_driver: RwLock<Option<ResidentDriver>>,
    compile_lanes: [Mutex<()>; 4],
    active_sessions: AtomicUsize,
    shutdown: AtomicBool,
}

struct CapturedDepFlags {
    l_flags: Vec<String>,
    link_flags: Vec<String>,
    rlib_externs: Vec<(String, String)>,
    native_dirs: Vec<PathBuf>,
    target_triple: Option<String>,
}

fn parse_captured_deps(rustc_args: &[String]) -> CapturedDepFlags {
    let mut l_flags = Vec::new();
    let mut link_flags = Vec::new();
    let mut rlib_externs = Vec::new();
    let mut native_dirs = Vec::new();
    let mut target_triple = None;
    let mut i = 0;
    while i < rustc_args.len() {
        let arg = &rustc_args[i];
        if arg == "-L" && i + 1 < rustc_args.len() {
            let val = &rustc_args[i + 1];
            l_flags.push("-L".to_string());
            l_flags.push(val.clone());
            if !val.starts_with("dependency=") {
                let dir = val.split_once('=').map(|(_, p)| p).unwrap_or(val.as_str());
                native_dirs.push(PathBuf::from(dir));
            }
            i += 2;
            continue;
        } else if let Some(val) = arg.strip_prefix("-L")
            && !val.is_empty()
        {
            l_flags.push(arg.clone());
            if !val.starts_with("dependency=") {
                let dir = val.split_once('=').map(|(_, p)| p).unwrap_or(val);
                native_dirs.push(PathBuf::from(dir));
            }
        } else if arg == "-l" && i + 1 < rustc_args.len() {
            link_flags.push("-l".to_string());
            link_flags.push(rustc_args[i + 1].clone());
            i += 2;
            continue;
        } else if let Some(val) = arg.strip_prefix("-l")
            && !val.is_empty()
        {
            link_flags.push(arg.clone());
        } else if arg == "--target" && i + 1 < rustc_args.len() {
            target_triple = Some(rustc_args[i + 1].clone());
            i += 2;
            continue;
        } else if let Some(val) = arg.strip_prefix("--target=") {
            target_triple = Some(val.to_string());
        } else if arg == "-C" && i + 1 < rustc_args.len() {
            let val = &rustc_args[i + 1];
            if val.starts_with("link-arg=") || val.starts_with("link-args=") {
                link_flags.push("-C".to_string());
                link_flags.push(val.clone());
            }
            i += 2;
            continue;
        } else if let Some(val) = arg.strip_prefix("-C")
            && (val.starts_with("link-arg=") || val.starts_with("link-args="))
        {
            link_flags.push(arg.clone());
        } else if arg == "--extern" && i + 1 < rustc_args.len() {
            let val = &rustc_args[i + 1];
            if let Some((name, path)) = val.split_once('=')
                && !name.starts_with("noprelude:")
            {
                if path.ends_with(".rlib") {
                    rlib_externs.push((name.to_string(), path.to_string()));
                } else if let Some(stem) = path.strip_suffix(".rmeta") {
                    let rlib = format!("{stem}.rlib");
                    if Path::new(&rlib).exists() {
                        rlib_externs.push((name.to_string(), rlib));
                    }
                }
            }
            i += 2;
            continue;
        } else if let Some(val) = arg.strip_prefix("--extern=")
            && let Some((name, path)) = val.split_once('=')
            && !name.starts_with("noprelude:")
        {
            if path.ends_with(".rlib") {
                rlib_externs.push((name.to_string(), path.to_string()));
            } else if let Some(stem) = path.strip_suffix(".rmeta") {
                let rlib = format!("{stem}.rlib");
                if Path::new(&rlib).exists() {
                    rlib_externs.push((name.to_string(), rlib));
                }
            }
        }
        i += 1;
    }
    CapturedDepFlags { l_flags, link_flags, rlib_externs, native_dirs, target_triple }
}

struct CompileContext<'a> {
    driver: &'a ResidentDriver,
    sources: &'a inputs::Sources,
    extra_paths: &'a [PathBuf],
    cwd: &'a Path,
}

fn sanitize_captured_rustc_args(rustc_args: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(rustc_args.len());
    let mut i = 0;
    while i < rustc_args.len() {
        let arg = &rustc_args[i];
        if matches!(
            arg.as_str(),
            "--emit"
                | "--out-dir"
                | "-o"
                | "--crate-type"
                | "--error-format"
                | "--json"
                | "--color"
        ) {
            i += 2;
            continue;
        }
        if arg == "--test"
            || arg.starts_with("--emit=")
            || arg.starts_with("--out-dir=")
            || arg.starts_with("--crate-type=")
            || arg.starts_with("--error-format=")
            || arg.starts_with("--json=")
            || arg.starts_with("--color=")
        {
            i += 1;
            continue;
        }
        if arg == "-C" && i + 1 < rustc_args.len() {
            let val = &rustc_args[i + 1];
            let key = val.split_once('=').map(|(k, _)| k).unwrap_or(val.as_str());
            if matches!(
                key,
                "metadata"
                    | "extra-filename"
                    | "incremental"
                    | "debuginfo"
                    | "split-debuginfo"
                    | "strip"
                    | "opt-level"
                    | "embed-bitcode"
                    | "lto"
                    | "codegen-units"
                    | "prefer-dynamic"
            ) {
                i += 2;
                continue;
            }
        }
        if let Some(val) = arg.strip_prefix("-C")
            && !val.is_empty()
        {
            let key = val.split_once('=').map(|(k, _)| k).unwrap_or(val);
            if matches!(
                key,
                "metadata"
                    | "extra-filename"
                    | "incremental"
                    | "debuginfo"
                    | "split-debuginfo"
                    | "strip"
                    | "opt-level"
                    | "embed-bitcode"
                    | "lto"
                    | "codegen-units"
                    | "prefer-dynamic"
            ) {
                i += 1;
                continue;
            }
        }
        out.push(arg.clone());
        i += 1;
    }
    out
}

impl DaemonState {
    fn new(_arena_bytes: usize) -> Result<Self, String> {
        jit_rt::install_panic_hook();
        Ok(Self {
            workers: None,
            worker_index: 0,
            started_at: Instant::now(),
            cache: JitCache::new(),
            artifacts: RwLock::new(HashMap::new()),
            suite: Mutex::default(),
            inputs: Mutex::default(),
            dag: Mutex::default(),
            pins: disk::Pins::default(),
            archives: archive_worker::Pool::default(),
            scheduler: Mutex::default(),
            generation: AtomicUsize::new(0),
            hot_lib_hashes: RwLock::new(HashMap::new()),
            executables: Mutex::default(),
            graph_head: Mutex::default(),
            last_rss_bytes: AtomicUsize::new(0),
            resident_driver: RwLock::new(None),
            compile_lanes: Default::default(),
            active_sessions: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
        })
    }

    fn scan(&self, snapshot: &WorkspaceSnapshot) -> Result<inputs::Sources, String> {
        self.inputs
            .lock()
            .map_err(|_| "source index poisoned")?
            .scan(&snapshot.hot_crates)
            .map_err(|e| format!("cannot scan JIT inputs: {e}"))
    }

    fn validate(&self, snapshot: &WorkspaceSnapshot) -> Result<inputs::Sources, String> {
        self.inputs
            .lock()
            .map_err(|_| "source index poisoned")?
            .validate(&snapshot.hot_crates)
            .map_err(|e| format!("cannot validate JIT inputs: {e}"))
    }

    /// The caller holds the resident driver lock through collection and publication.
    /// A reused TyCtxt does not emit a new report. Never associate an old report
    /// with a new revision after a failed compilation or a concurrent edit.
    fn invoke_tracked(
        &self,
        context: &CompileContext<'_>,
        unit: &CrateUnit,
        args: &mut Vec<String>,
        env: &std::collections::BTreeMap<String, String>,
        report: &Path,
        tx: Option<output::Sender>,
    ) -> Result<(String, String, i32), String> {
        let CompileContext { driver, sources, extra_paths, cwd } = *context;
        if unit.rustc_args.is_empty() {
            return driver.invoke_captured(args, extra_paths, env, cwd, tx);
        }
        if let Err(e) = std::fs::remove_file(report)
            && e.kind() != io::ErrorKind::NotFound
        {
            return Err(format!("cannot reset {}: {e}", report.display()));
        }
        if unit.is_primary {
            args.push("--emit=link".into());
        }
        args.push(format!("--emit=dep-info={}", report.display()));
        let started = std::time::SystemTime::now();
        let timer = Instant::now();
        let result = driver.invoke_captured(args, extra_paths, env, cwd, tx)?;
        background::trace_env(
            env,
            format_args!(
                "invoke crate={} primary={} wall_us={} code={}",
                unit.crate_name,
                unit.is_primary,
                timer.elapsed().as_micros(),
                result.2
            ),
        );
        if driver.last_compile_succeeded() {
            match inputs::Dependencies::capture(cwd, &[report.to_owned()], started) {
                Ok(deps) => self.inputs.lock().unwrap().publish(unit, sources, deps),
                Err(_) => self.inputs.lock().unwrap().capture_failed = true,
            }
        }
        Ok(result)
    }

    fn invalidate(&self) -> io::Result<()> {
        // Acquire the session lock before clearing any layer. A compiling request
        // must not republish a stale entry after invalidation has returned.
        let guard =
            self.resident_driver.write().map_err(|_| io::Error::other("driver poisoned"))?;
        if let Some(pool) = &self.workers {
            pool.invalidate();
        }
        if let Some(driver) = guard.as_ref() {
            driver.clear_caches();
        }
        self.cache.clear_all();
        self.artifacts.write().unwrap().clear();
        *self.suite.lock().unwrap() = None;
        *self.inputs.lock().unwrap() = inputs::Index::default();
        *self.dag.lock().unwrap() = dag::Cache::default();
        self.archives.clear();
        self.hot_lib_hashes.write().unwrap().clear();
        self.executables.lock().unwrap().clear();
        *self.graph_head.lock().unwrap() = None;
        Ok(())
    }

    fn status(&self) -> DaemonStatus {
        let (cold, rmeta, _misses, _hits) = self.cache.counts();
        let rss = self
            .workers
            .as_ref()
            .map_or_else(|| self.last_rss_bytes.load(Ordering::Relaxed), workers::Pool::rss);
        DaemonStatus {
            protocol_version: PROTOCOL_VERSION,
            pid: std::process::id(),
            uptime_secs: self.started_at.elapsed().as_secs(),
            cached_cold_crates: cold,
            cached_rmeta_entries: rmeta,
            cached_proc_macros: 0,
            code_arena_reserved_bytes: 0,
            code_arena_used_bytes: 0,
            hot_arena_bytes: rss.saturating_add(self.archives.rss()),
            active_sessions: self.active_sessions.load(Ordering::Relaxed),
        }
    }

    fn handle_snapshot<W: Write + Send>(
        &self,
        snapshot: &WorkspaceSnapshot,
        is_test: bool,
        out: &mut W,
    ) -> io::Result<()> {
        let t_front = Instant::now();
        let mut cache_hits = 0usize;

        for cold in &snapshot.cold_crates {
            if self.cache.get_cold_crate(&cold.name).is_none() {
                self.cache.insert_cold_crate(jit_engine::cache::CachedColdCrate {
                    name: cold.name.clone(),
                    rmeta_bytes: Arc::from(&b""[..]),
                    dylib_path: cold.dylib_path.clone(),
                    content_hash: 0,
                });
            }
        }

        let frontend_ms = t_front.elapsed().as_millis() as u64;

        let t_jit = Instant::now();
        let use_cranelift =
            snapshot.use_cranelift || std::env::var("CARGO_JIT_CRANELIFT").as_deref() == Ok("1");

        if use_cranelift {
            if let Some(pool) = &self.workers {
                let _gate =
                    self.resident_driver.read().map_err(|_| io::Error::other("driver poisoned"))?;
                return pool.dispatch(snapshot, is_test, out).or_else(|e| {
                    write_frame(
                        out,
                        &DaemonEvent::Error { message: format!("resident worker failed: {e}") },
                    )
                });
            }
            match output::forward(out, |tx| {
                self.run_cranelift_resident(snapshot, is_test, tx, None)
            })? {
                Ok(res) => {
                    let total_ms = t_jit.elapsed().as_millis() as u64;
                    let exec_ms = res.exec_ms;
                    cache_hits += res.dep_hits;
                    if res.invalidated {
                        write_frame(
                            out,
                            &DaemonEvent::AsyncBorrowckWarning {
                                diagnostics: vec![
                                    "background borrowck reported errors; run invalidated".into(),
                                ],
                            },
                        )?;
                    }
                    if is_test {
                        let (passed, failed) = if res.stdout.is_empty() && res.exit_code == 0 {
                            (0, 0)
                        } else {
                            parse_libtest_counts(&res.stdout, res.exit_code == 0)
                        };
                        write_frame(
                            out,
                            &DaemonEvent::TestSummary(TestSummary {
                                passed,
                                failed,
                                skipped_clean: res.skipped_clean,
                                isolation_mode: if cfg!(unix)
                                    && snapshot_flag(&snapshot.env, "CARGO_JIT_FORK_ISOLATION")
                                        != Some("0")
                                {
                                    "cranelift-mem-jit-fork".into()
                                } else {
                                    "cranelift-mem-jit".into()
                                },
                            }),
                        )?;
                    }
                    write_frame(
                        out,
                        &DaemonEvent::CompileMetrics(CompileMetrics {
                            frontend_ms,
                            jit_ms: total_ms.saturating_sub(exec_ms),
                            exec_ms,
                            tier0_functions: 0,
                            tier1_functions: 0,
                            poly_functions: res.poly_cnt,
                            mono_fallback_functions: res.fallback_cnt,
                            cache_hits,
                            hot_arena_bytes: res.rss_bytes.saturating_add(self.archives.rss()),
                        }),
                    )?;
                    write_frame(
                        out,
                        &DaemonEvent::ExitCode {
                            code: res.exit_code,
                            invalidated_by_borrowck: res.invalidated,
                        },
                    )?;
                    return Ok(());
                }
                Err(err_msg) => {
                    write_frame(
                        out,
                        &DaemonEvent::Diagnostic { message: err_msg, is_error: true },
                    )?;
                    write_frame(
                        out,
                        &DaemonEvent::ExitCode { code: 101, invalidated_by_borrowck: false },
                    )?;
                    return Ok(());
                }
            }
        }

        let units: Vec<_> = snapshot
            .hot_crates
            .iter()
            .map(|u| {
                (&u.crate_root, &u.crate_name, &u.edition, &u.rustc_args, &u.env, u.is_primary)
            })
            .collect();
        let config = fingerprint((
            &snapshot.workspace_root,
            &snapshot.target_dir,
            &snapshot.rustc_path,
            &snapshot.target_triple,
            &snapshot.features_key,
            &snapshot.target_kind,
            &snapshot.binary_or_test_target,
            &snapshot.jit_opt_level,
            units,
            is_test,
        ));
        let artifact_key = format!("{config:016x}");

        let lane = self.compile_lanes[config as usize % self.compile_lanes.len()]
            .lock()
            .map_err(|_| io::Error::other("compile lane poisoned"))?;
        let session =
            self.resident_driver.read().map_err(|_| io::Error::other("driver poisoned"))?;
        let linked = match inputs::linked_inputs(snapshot) {
            Ok(linked) => linked,
            Err(error) => {
                let message = error.to_string();
                drop(session);
                drop(lane);
                write_frame(out, &DaemonEvent::Diagnostic { message, is_error: true })?;
                return write_frame(
                    out,
                    &DaemonEvent::ExitCode { code: 101, invalidated_by_borrowck: false },
                );
            }
        };
        let source_hash = fingerprint((linked, &snapshot.env));
        let cached_exe = self
            .artifacts
            .read()
            .ok()
            .and_then(|g| g.get(&artifact_key).cloned())
            .filter(|a| a.source_hash == source_hash && a.inputs.unchanged());

        let frontend_ms = t_front.elapsed().as_millis() as u64;
        let t_jit = Instant::now();
        let exe_path = if let Some(hit) = cached_exe {
            cache_hits += 1;
            hit.exe_path
        } else {
            // Do not retain a hit for an output that rustc is about to replace.
            self.artifacts.write().unwrap().remove(&artifact_key);
            match compile_hot_workspace(snapshot, is_test, &artifact_key) {
                Ok((path, inputs)) => {
                    if let Some(inputs) = inputs
                        && let Ok(mut g) = self.artifacts.write()
                    {
                        g.insert(
                            artifact_key.clone(),
                            CompiledArtifact { source_hash, inputs, exe_path: path.clone() },
                        );
                    }
                    self.cache.register_symbol(artifact_key, path.as_os_str().len());
                    path
                }
                Err(err_msg) => {
                    drop(session);
                    drop(lane);
                    write_frame(
                        out,
                        &DaemonEvent::Diagnostic { message: err_msg, is_error: true },
                    )?;
                    write_frame(
                        out,
                        &DaemonEvent::ExitCode { code: 101, invalidated_by_borrowck: false },
                    )?;
                    return Ok(());
                }
            }
        };
        let jit_ms = t_jit.elapsed().as_millis() as u64;

        let t_exec = Instant::now();
        let mut cmd = Command::new(&exe_path);
        let primary = select_primary_hot_crate(snapshot);
        let exec_cwd = if is_test && let Some(unit) = primary {
            &unit.source_root
        } else if !snapshot.cwd.as_os_str().is_empty() && snapshot.cwd.exists() {
            &snapshot.cwd
        } else {
            &snapshot.workspace_root
        };
        cmd.current_dir(exec_cwd);
        if !snapshot.env.is_empty() {
            cmd.env_clear();
        }
        cmd.envs(&snapshot.env);
        if let Some(unit) = primary {
            cmd.envs(unit.env.iter().filter(|(k, _)| {
                k.starts_with("CARGO_PKG_")
                    || matches!(
                        k.as_str(),
                        "CARGO_MANIFEST_DIR" | "CARGO_MANIFEST_PATH" | "OUT_DIR"
                    )
            }));
        }
        if is_test {
            if let Some(ref filter) = snapshot.test_filter {
                cmd.arg(filter);
            }
            cmd.args(&snapshot.test_args);
        } else {
            cmd.args(&snapshot.args);
        }

        use std::process::Stdio;
        let child =
            cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()?;
        drop(session);
        drop(lane);
        let (exit_code, stdout_str) = output::stream(child, out, is_test)?;
        let exec_ms = t_exec.elapsed().as_millis() as u64;
        if is_test {
            let (passed, failed) = parse_libtest_counts(&stdout_str, exit_code == 0);
            write_frame(
                out,
                &DaemonEvent::TestSummary(TestSummary {
                    passed,
                    failed,
                    skipped_clean: 0,
                    isolation_mode: "subprocess".into(),
                }),
            )?;
        }

        write_frame(
            out,
            &DaemonEvent::CompileMetrics(CompileMetrics {
                frontend_ms,
                jit_ms,
                exec_ms,
                // LLVM reports whole artifacts, not individual JIT functions.
                tier0_functions: 0,
                tier1_functions: 0,
                poly_functions: 0,
                mono_fallback_functions: 0,
                cache_hits,
                hot_arena_bytes: self.last_rss_bytes.load(Ordering::Relaxed),
            }),
        )?;
        write_frame(
            out,
            &DaemonEvent::ExitCode { code: exit_code, invalidated_by_borrowck: false },
        )?;
        Ok(())
    }
}

struct ResidentRunResult {
    exec_ms: u64,
    stdout: String,
    exit_code: i32,
    dep_hits: usize,
    poly_cnt: usize,
    fallback_cnt: usize,
    skipped_clean: usize,
    rss_bytes: usize,
    invalidated: bool,
}

fn rewrite_extern_args_for_hot(
    args: Vec<String>,
    hot_rmetas: &HashMap<String, PathBuf>,
) -> Vec<String> {
    if hot_rmetas.is_empty() {
        return args;
    }
    let mut out = Vec::with_capacity(args.len());
    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        if arg == "--extern" && i + 1 < args.len() {
            let val = &args[i + 1];
            if let Some((name, _)) = val.split_once('=') {
                let bare = name.split_once(':').map(|(_, r)| r).unwrap_or(name);
                let norm = bare.replace('-', "_");
                if let Some(rmeta_path) = hot_rmetas.get(&norm) {
                    out.push("--extern".to_string());
                    out.push(format!("{name}={}", rmeta_path.display()));
                    i += 2;
                    continue;
                }
            }
            out.push(arg.clone());
            out.push(args[i + 1].clone());
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--extern=")
            && let Some((name, _)) = val.split_once('=')
        {
            let bare = name.split_once(':').map(|(_, r)| r).unwrap_or(name);
            let norm = bare.replace('-', "_");
            if let Some(rmeta_path) = hot_rmetas.get(&norm) {
                out.push(format!("--extern={name}={}", rmeta_path.display()));
                i += 1;
                continue;
            }
        }
        out.push(arg.clone());
        i += 1;
    }
    out
}

fn read_driver_telemetry(driver: &ResidentDriver) -> (u64, u64, bool, usize, bool, usize) {
    let mut poly = 0u64;
    let mut fallback = 0u64;
    let mut invalidated = 0u8;
    let mut skipped_clean = 0u64;
    let mut rmeta_changed = 1u8;
    let mut rss_bytes = 0u64;
    if let Some(tel2) = driver.telemetry_v2 {
        unsafe {
            tel2(
                &mut poly,
                &mut fallback,
                &mut invalidated,
                &mut skipped_clean,
                &mut rmeta_changed,
                &mut rss_bytes,
            );
        }
    } else if let Some(tel) = driver.telemetry {
        unsafe {
            tel(&mut poly, &mut fallback, &mut invalidated);
        }
    }
    (
        poly,
        fallback,
        invalidated != 0,
        skipped_clean as usize,
        rmeta_changed != 0,
        rss_bytes as usize,
    )
}

impl DaemonState {
    fn run_cranelift_resident(
        &self,
        snapshot: &WorkspaceSnapshot,
        is_test: bool,
        tx: output::Sender,
        prepare: Option<&background::Preparation<'_>>,
    ) -> Result<ResidentRunResult, String> {
        let started = Instant::now();
        if let Some(job) = prepare {
            job.checkpoint()?;
            if snapshot.hot_crates.iter().any(|u| u.rustc_args.is_empty()) {
                return Err("preparation requires captured compiler arguments".into());
            }
            // Even a failed speculative compile can advance an incremental graph.
            *self.suite.lock().unwrap() = None;
        }
        let rustc = if snapshot.rustc_path.as_os_str().is_empty() {
            PathBuf::from(if cfg!(windows) { "rustc.exe" } else { "rustc" })
        } else {
            snapshot.rustc_path.clone()
        };

        let mut driver_guard = self
            .resident_driver
            .write()
            .map_err(|_| "resident_driver mutex poisoned".to_string())?;
        if let Some(ref loaded) = *driver_guard
            && loaded.rustc_path != rustc
        {
            return Err(format!(
                "jit-daemon already loaded rustc_driver for {}; restart daemon to switch to {}",
                loaded.rustc_path.display(),
                rustc.display()
            ));
        }
        if driver_guard.is_none() {
            match ResidentDriver::load_for_rustc(&rustc) {
                Ok(loaded) => *driver_guard = Some(loaded),
                Err(message) if snapshot.hot_crates.iter().any(|u| !u.rustc_args.is_empty()) => {
                    // The legacy subprocess path cannot replay Cargo's captured
                    // argument graph. Never silently run a different build.
                    return Err(format!("{message}. Use the matching JIT toolchain or --llvm"));
                }
                Err(_) => {}
            }
        }

        let Some(driver) = driver_guard.as_ref() else {
            let sources = self.scan(snapshot)?;
            let (out, err, code, hits) =
                run_cranelift_jit_mode(snapshot, is_test, &self.cache, &sources)?;
            return Ok(ResidentRunResult {
                exec_ms: 0,
                stdout: {
                    let _ = tx.send(DaemonEvent::Stdout { data: out.clone() });
                    let _ = tx.send(DaemonEvent::Stderr { data: err });
                    out
                },
                exit_code: code,
                dep_hits: hits,
                poly_cnt: snapshot.hot_crates.len(),
                fallback_cnt: 0,
                skipped_clean: 0,
                rss_bytes: 0,
                invalidated: false,
            });
        };

        let base_out = output_root(snapshot);
        let shared = base_out.join("cold-bundles");
        let base_out = worker_dir(base_out, self.worker_index);
        let deps_dir = base_out.join("clif-deps");
        // Windows mega-bundles contain mutable link specifications.
        let bundle_dir = if cfg!(windows) { &deps_dir } else { &shared };
        let mut disk_lease =
            disk::Lease::enter(bundle_dir, &deps_dir).map_err(|e| e.to_string())?;
        let rustc_bin_hash = {
            let mut h: u64 = 0xcbf29ce484222325;
            if let Ok(meta) = std::fs::metadata(&rustc) {
                for &b in &meta.len().to_le_bytes() {
                    h ^= b as u64;
                    h = h.wrapping_mul(0x100000001b3);
                }
                if let Ok(mtime) = meta.modified()
                    && let Ok(dur) = mtime.duration_since(std::time::UNIX_EPOCH)
                {
                    for &b in &(dur.as_nanos() as u64).to_le_bytes() {
                        h ^= b as u64;
                        h = h.wrapping_mul(0x100000001b3);
                    }
                }
            }
            h
        };
        let rustc_bin_hash = fingerprint((rustc_bin_hash, driver.compiler_id));
        let incr_dir = base_out.join(format!("clif-incr-{rustc_bin_hash:016x}"));
        let _ = std::fs::create_dir_all(&deps_dir);
        let _ = std::fs::create_dir_all(&incr_dir);

        self.pins.hold(&incr_dir).map_err(|e| e.to_string())?;
        let versioned = inputs::version_dylibs(snapshot, &deps_dir)
            .map_err(|e| format!("cannot prepare dynamic dependency: {e}"))?;
        let snapshot = versioned.as_ref();
        let mut extra_paths = vec![deps_dir.clone()];
        if let Some(rustc_bin_dir) = rustc.parent()
            && let Some(sysroot_dir) = rustc_bin_dir.parent()
        {
            extra_paths.push(
                sysroot_dir.join("lib").join("rustlib").join(&snapshot.target_triple).join("lib"),
            );
        }

        let primary = select_primary_hot_crate(snapshot)
            .ok_or_else(|| "no hot crate found in workspace snapshot".to_string())?;
        let crate_ident = if primary.crate_name.is_empty() {
            primary.name.replace('-', "_")
        } else {
            primary.crate_name.clone()
        };
        let work_cwd = if !snapshot.cwd.as_os_str().is_empty() && snapshot.cwd.exists() {
            &snapshot.cwd
        } else {
            &snapshot.workspace_root
        };
        let compile_cwd = if !snapshot.workspace_root.as_os_str().is_empty()
            && snapshot.workspace_root.exists()
        {
            &snapshot.workspace_root
        } else {
            work_cwd
        };
        let exec_cwd = if is_test
            && !primary.source_root.as_os_str().is_empty()
            && primary.source_root.exists()
        {
            &primary.source_root
        } else {
            work_cwd
        };
        let hot_crates_csv: String = snapshot
            .hot_crates
            .iter()
            .filter(|c| c.crate_type != "proc-macro")
            .map(|c| {
                if c.crate_name.is_empty() {
                    c.name.replace('-', "_")
                } else {
                    c.crate_name.clone()
                }
            })
            .collect::<Vec<_>>()
            .join(",");

        let sysroot_args: Vec<String> = rustc
            .parent()
            .and_then(|p| p.parent())
            .map(|s| vec!["--sysroot".into(), s.to_string_lossy().into_owned()])
            .unwrap_or_default();

        // Build ONE unified cold dependency dylib set across all hot crates so they never
        // load split-brain copies of static globals (e.g. tokio/rayon/once_cell/tracing).
        let hot_lib_idents: std::collections::HashSet<String> = snapshot
            .hot_crates
            .iter()
            .filter(|c| matches!(c.crate_type.as_str(), "lib" | "rlib"))
            .map(|c| {
                if c.crate_name.is_empty() {
                    c.name.replace('-', "_")
                } else {
                    c.crate_name.clone()
                }
            })
            .collect();
        let mut all_l_flags = Vec::new();
        let mut all_link_flags = Vec::new();
        let mut all_cold_rlibs = Vec::new();
        let mut captured_target_triple = None;
        for krate in &snapshot.hot_crates {
            if krate.rustc_args.is_empty() {
                continue;
            }
            let parsed = parse_captured_deps(&krate.rustc_args);
            for d in parsed.native_dirs {
                if !extra_paths.contains(&d) {
                    extra_paths.push(d);
                }
            }
            all_l_flags.extend(parsed.l_flags);
            all_link_flags.extend(parsed.link_flags);
            if captured_target_triple.is_none() {
                captured_target_triple = parsed.target_triple;
            }
            for (n, p) in parsed.rlib_externs {
                if !hot_lib_idents.contains(&n.replace('-', "_")) {
                    all_cold_rlibs.push((n, p));
                }
            }
        }
        let use_graph = self.scheduler.lock().unwrap().graph;
        #[cfg(target_os = "linux")]
        let scratch = use_graph.then(scratch::directory).flatten();
        #[cfg(not(target_os = "linux"))]
        let scratch: Option<&Path> = None;
        let persist = persist_queries();
        let checkpoint = if persist { "1" } else { "0" };
        let graph_incr = scratch
            .filter(|_| !persist)
            .map(|d| d.join(format!("incr-{:016x}", fingerprint(&incr_dir))));
        let mut products = dag::Products::default();
        let mut graph_search = Vec::new();
        let mut finishing = None;
        let validated = if use_graph {
            let mut sources = self.validate(snapshot)?;
            (products, finishing) = dag::Plan {
                compiler_id: driver.compiler_id,
                snap: snapshot,
                sources: &mut sources,
                rustc: &rustc,
                cwd: compile_cwd,
                store: bundle_dir,
                deps: scratch.unwrap_or(&deps_dir),
                incr: graph_incr.as_deref().unwrap_or(&incr_dir),
                sysroot: &sysroot_args,
                cold: &all_cold_rlibs,
                prepare,
                state: self,
            }
            .build()?;
            if (driver.bundle_state.is_none()
                || !compile_cwd.is_absolute()
                || !bundle_dir.is_absolute())
                && let Some(work) = finishing.take()
            {
                work.finish(snapshot, compile_cwd, self, &sources, prepare)?;
            }
            for name in products.generations.keys() {
                let path = &products.archives[name];
                graph_search.push(format!("-Ldependency={}", path.parent().unwrap().display()));
                all_cold_rlibs.push((name.clone(), path.to_string_lossy().into_owned()));
            }
            all_l_flags.extend(graph_search.iter().cloned());
            Some(sources)
        } else {
            None
        };
        let hot_crates_csv = if use_graph { crate_ident.clone() } else { hot_crates_csv };
        // The worker touches only filesystem inputs. Join before the first
        // driver invocation, which can mutate process-global environment and cwd.
        let prepare_cold = || {
            bundle::prepare(bundle::Inputs {
                graph: &products,
                deferred: finishing.is_some(),
                signal: driver.bundle_state,
                rustc: &rustc,
                deps_dir: bundle_dir,
                l_flags: &all_l_flags,
                link_flags: &all_link_flags,
                rlib_externs: &all_cold_rlibs,
                sysroot_args: &sysroot_args,
                target_triple: captured_target_triple.as_deref(),
                workspace_root: &snapshot.workspace_root,
            })
        };
        let validation = Instant::now();
        let (mut sources, cold_result) = if let Some(sources) = validated {
            (sources, prepare_cold()?)
        } else if all_cold_rlibs.is_empty() {
            (self.validate(snapshot)?, prepare_cold()?)
        } else {
            std::thread::scope(|scope| {
                let scan = scope.spawn(|| self.validate(snapshot));
                let cold = prepare_cold();
                let inputs = scan.join().map_err(|_| "source scan panicked")??;
                Ok::<_, String>((inputs, cold?))
            })?
        };
        background::trace(
            snapshot,
            format_args!(
                "inputs_and_bundles setup_us={} validate_us={}",
                validation.duration_since(started).as_micros(),
                validation.elapsed().as_micros()
            ),
        );
        let context = CompileContext {
            driver,
            sources: &sources,
            extra_paths: &extra_paths,
            cwd: compile_cwd,
        };
        let mut pending = cold_result.pending;
        if pending.active() {
            background::trace(snapshot, format_args!("cold_link_async"));
        }
        let cold_bundles = cold_result.bundles;
        disk_lease.used(&cold_bundles, pending.active());
        let mega_cold_spec = cold_result.mega_spec;
        let cold_bundles_joined: String = cold_bundles
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join("\n");
        let cold_sig = format!(
            "{}|{}",
            cold_bundles_joined,
            mega_cold_spec.as_ref().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default()
        );
        let mut dep_hits = products.cached.len();
        if use_graph {
            let mut stats = self.scheduler.lock().unwrap();
            for name in products.cached.keys() {
                stats.observe(name, None);
            }
            stats.save();
        }
        let mut hot_rmetas = products.metadata;
        let mut any_upstream_recompiled = dep_hits != hot_rmetas.len();
        let mut generations = products.generations;
        let experimental_flags =
            snapshot_flag(&snapshot.env, "CARGO_JIT_EXPERIMENTAL_FLAGS") == Some("1");
        let async_borrowck = snapshot_flag(&snapshot.env, "CARGO_JIT_SYNC_BORROWCK") != Some("1");
        let debuginfo_flag = if snapshot_flag(&snapshot.env, "CARGO_JIT_DEBUGINFO") == Some("1") {
            "debuginfo=2"
        } else {
            "debuginfo=0"
        };
        let frontend_threads = default_frontend_threads_from_env(&snapshot.env);
        let threads_flag = format!("threads={frontend_threads}");
        let (rustc_opt_level, clif_opt_level) = match snapshot
            .jit_opt_level
            .as_deref()
            .or_else(|| snapshot_flag(&snapshot.env, "CARGO_JIT_OPT_LEVEL"))
        {
            Some("1" | "2" | "3" | "speed") => ("1", "speed"),
            Some("s" | "z" | "speed_and_size") => ("s", "speed_and_size"),
            _ => ("0", "none"),
        };

        let env_hash = fingerprint((&snapshot.env, &snapshot.target_triple, rustc_bin_hash));
        // 1. Compile upstream hot workspace library crates in topological order with Early Cutoff.
        for krate in &snapshot.hot_crates {
            if use_graph || std::ptr::eq(krate, primary) || krate.crate_type == "proc-macro" {
                continue;
            }
            if krate.rustc_args.is_empty() && krate.crate_type != "lib" {
                continue;
            }
            let dep_ident = if krate.crate_name.is_empty() {
                krate.name.replace('-', "_")
            } else {
                krate.crate_name.clone()
            };
            let dep_cfg_hash =
                fingerprint((&krate.rustc_args, &krate.env, &krate.edition, clif_opt_level));
            let dep_cache_key = format!("{dep_ident}_{dep_cfg_hash:016x}");
            // The driver owns one live module per crate name. Its dependents
            // contain addresses into that specific generation, even if a later
            // rebuild produces identical metadata (A -> B -> A, or failed build).
            let parents = krate
                .hot_deps
                .iter()
                .map(|name| {
                    generations.get(name).copied().ok_or_else(|| {
                        format!("missing or unordered hot dependency {name} for {dep_ident}")
                    })
                })
                .collect::<Result<Vec<usize>, _>>()?;
            let dep_hash = fingerprint((
                sources.hash(krate, None),
                dep_cfg_hash,
                &cold_sig,
                env_hash,
                &krate.crate_root,
                parents,
            ));
            let lib_out_dir = deps_dir.join(&dep_cache_key);
            let _ = std::fs::create_dir_all(&lib_out_dir);
            let lib_rmeta = lib_out_dir.join(format!("lib{dep_ident}.rmeta"));

            if let Ok(guard) = self.hot_lib_hashes.read()
                && let Some((prev_h, prev_path, generation)) = guard.get(&dep_ident)
                && *prev_h == dep_hash
                && *prev_path == lib_rmeta
                && prev_path.exists()
            {
                dep_hits += 1;
                self.scheduler.lock().unwrap().observe(&dep_ident, None);
                generations.insert(dep_ident.clone(), *generation);
                hot_rmetas.insert(dep_ident, prev_path.clone());
                continue;
            }

            if let Some(job) = prepare {
                job.checkpoint()?;
            }
            let dep_start = Instant::now();
            self.hot_lib_hashes.write().unwrap().remove(&dep_ident);
            let mut dep_env = snapshot.env.clone();
            dep_env.extend(krate.env.clone());
            dep_env.insert("CARGO_JIT_EMIT_LIB".into(), "1".into());
            dep_env.insert("CARGO_JIT_PERSIST_QUERIES".into(), checkpoint.into());
            dep_env.insert("CARGO_JIT_HOT_CRATES".into(), hot_crates_csv.clone());
            dep_env.insert("CARGO_JIT_OPT_LEVEL".into(), clif_opt_level.into());
            if let Some(first_bundle) = cold_bundles.first() {
                dep_env.insert(
                    "CARGO_JIT_COLD_BUNDLE".into(),
                    first_bundle.to_string_lossy().into_owned(),
                );
                dep_env.insert("CARGO_JIT_COLD_BUNDLES".into(), cold_bundles_joined.clone());
            }
            if let Some(ref spec) = mega_cold_spec {
                dep_env
                    .insert("CARGO_JIT_MEGA_COLD_SPEC".into(), spec.to_string_lossy().into_owned());
            }

            let mut dep_args = if krate.rustc_args.is_empty() {
                let edition = if krate.edition.is_empty() { "2024" } else { &krate.edition };
                let mut base = vec![
                    krate.crate_root.to_string_lossy().into_owned(),
                    "--crate-name".into(),
                    dep_ident.clone(),
                    "--edition".into(),
                    edition.to_string(),
                ];
                base.extend(sysroot_args.clone());
                base
            } else {
                let mut s = sanitize_captured_rustc_args(&krate.rustc_args);
                s = rewrite_extern_args_for_hot(s, &hot_rmetas);
                s.extend(sysroot_args.clone());
                s
            };
            let dep_incr = incr_dir.join(&dep_cache_key);
            let _ = std::fs::create_dir_all(&dep_incr);
            self.pins.hold(&dep_incr).map_err(|e| e.to_string())?;
            dep_args.extend([
                "--crate-type".into(),
                "rlib".into(),
                "--emit".into(),
                "metadata,link".into(),
                "-L".into(),
                format!("dependency={}", deps_dir.display()),
                "-Z".into(),
                threads_flag.clone(),
                "-Z".into(),
                "codegen-backend=cranelift".into(),
                "-Z".into(),
                "jit-mem-rmeta".into(),
                "-Z".into(),
                "jit-lazy-debuginfo".into(),
                "-C".into(),
                format!("opt-level={rustc_opt_level}"),
                "-C".into(),
                debuginfo_flag.into(),
                "-C".into(),
                format!("incremental={}", dep_incr.display()),
                "-C".into(),
                "llvm-args=jit-mode".into(),
                "--out-dir".into(),
                lib_out_dir.to_string_lossy().into_owned(),
            ]);
            if async_borrowck {
                dep_args.push("-Z".into());
                dep_args.push("jit-async-borrowck".into());
            }
            if experimental_flags {
                dep_args.extend([
                    "-Z".into(),
                    "jit-canonical-layout".into(),
                    "-Z".into(),
                    "jit-polymorphic".into(),
                    "-Z".into(),
                    "jit-proc-macro-cache".into(),
                ]);
            }

            let invocation = self.invoke_tracked(
                &context,
                krate,
                &mut dep_args,
                &dep_env,
                &lib_out_dir.join("inputs.d"),
                None,
            );
            pending.finish()?;
            let (_out, err, code) = invocation?;
            if code != 0 || !driver.last_compile_succeeded() {
                return Err(err);
            }
            any_upstream_recompiled = true;
            if let Ok(mut guard) = self.hot_lib_hashes.write() {
                let generation = self.generation.fetch_add(1, Ordering::Relaxed);
                generations.insert(dep_ident.clone(), generation);
                guard.insert(dep_ident.clone(), (dep_hash, lib_rmeta.clone(), generation));
            }
            self.scheduler.lock().unwrap().observe(&dep_ident, Some(dep_start.elapsed()));
            hot_rmetas.insert(dep_ident, lib_rmeta);
        }
        if !use_graph {
            self.scheduler.lock().unwrap().save();
        }

        // 2. Single-package bin+lib fast path when `primary.rustc_args` is empty.
        let pkg_root = &primary.source_root;
        let lib_rs = pkg_root.join("src").join("lib.rs");
        let main_rs = if !primary.crate_root.as_os_str().is_empty() && primary.crate_root.exists() {
            primary.crate_root.clone()
        } else {
            pkg_root.join("src").join("main.rs")
        };
        let edition =
            if primary.edition.is_empty() { "2024".to_string() } else { primary.edition.clone() };
        let mut extra_extern: Option<(String, PathBuf)> = None;

        if !is_test
            && primary.rustc_args.is_empty()
            && lib_rs.exists()
            && main_rs.exists()
            && main_rs != lib_rs
        {
            let lib_hash = fingerprint((
                sources.hash(primary, Some(&main_rs)),
                env_hash,
                clif_opt_level,
                &cold_sig,
                &edition,
            ));
            let lib_rmeta = deps_dir.join(format!("lib{crate_ident}.rmeta"));
            let hit = self.hot_lib_hashes.read().unwrap().get(&crate_ident).is_some_and(
                |(hash, path, _)| *hash == lib_hash && *path == lib_rmeta && path.exists(),
            );
            if hit {
                dep_hits += 1;
            } else {
                let mut args = vec![
                    lib_rs.to_string_lossy().into_owned(),
                    "--crate-name".into(),
                    crate_ident.clone(),
                    "--crate-type".into(),
                    "rlib".into(),
                    "--emit".into(),
                    "metadata,link".into(),
                    "--edition".into(),
                    edition.clone(),
                    "-Z".into(),
                    threads_flag.clone(),
                    "-Z".into(),
                    "codegen-backend=cranelift".into(),
                    "-Z".into(),
                    "jit-mem-rmeta".into(),
                    "-Z".into(),
                    "jit-lazy-debuginfo".into(),
                    "-C".into(),
                    format!("opt-level={rustc_opt_level}"),
                    "-C".into(),
                    debuginfo_flag.into(),
                    "-C".into(),
                    "llvm-args=jit-mode".into(),
                    "-C".into(),
                    format!("incremental={}", incr_dir.display()),
                    "--out-dir".into(),
                    deps_dir.to_string_lossy().into_owned(),
                ];
                args.extend(sysroot_args.clone());
                if async_borrowck {
                    args.push("-Z".into());
                    args.push("jit-async-borrowck".into());
                }
                if experimental_flags {
                    args.extend([
                        "-Z".into(),
                        "jit-canonical-layout".into(),
                        "-Z".into(),
                        "jit-polymorphic".into(),
                        "-Z".into(),
                        "jit-proc-macro-cache".into(),
                    ]);
                }
                self.hot_lib_hashes.write().unwrap().remove(&crate_ident);
                let mut lib_env = snapshot.env.clone();
                lib_env.insert("CARGO_JIT_EMIT_LIB".into(), "1".into());
                lib_env.insert("CARGO_JIT_PERSIST_QUERIES".into(), checkpoint.into());
                lib_env.insert("CARGO_JIT_HOT_CRATES".into(), hot_crates_csv.clone());
                let invocation =
                    driver.invoke_captured(&args, &extra_paths, &lib_env, work_cwd, None);
                pending.finish()?;
                let (_out, err, code) = invocation?;
                if code != 0 || !driver.last_compile_succeeded() {
                    return Err(err);
                }
                any_upstream_recompiled = true;
                self.hot_lib_hashes.write().unwrap().insert(
                    crate_ident.clone(),
                    (lib_hash, lib_rmeta.clone(), self.generation.fetch_add(1, Ordering::Relaxed)),
                );
            }
            let generation = self.hot_lib_hashes.read().unwrap()[&crate_ident].2;
            generations.insert(crate_ident.clone(), generation);
            extra_extern = Some((crate_ident.clone(), lib_rmeta));
        }

        // 3. Target binary / test crate: check 0ms ResidentExecEntry cache first!

        let include_ignored = snapshot
            .test_args
            .iter()
            .any(|a| matches!(a.as_str(), "--ignored" | "--include-ignored" | "--list"));
        let run_ignored_only = snapshot.test_args.iter().any(|a| a == "--ignored");
        let meta_hash = fingerprint((
            &generations,
            &cold_sig,
            exec_cwd,
            &primary.env,
            &primary.rustc_args,
            &primary.edition,
            &snapshot.features_key,
            &snapshot.target_kind,
            clif_opt_level,
            include_ignored,
            run_ignored_only,
        ));
        let test_args_joined = snapshot.test_args.join("\n");
        let run_args_joined = snapshot.args.join("\n");

        let cold_sig_hash = fnv1a_64(cold_sig.as_bytes());
        let base_cache_key = format!(
            "{}::{}::{}::{}::{}::{}::{}::{}::{}::{}::{:016x}",
            snapshot.workspace_root.display(),
            primary.crate_root.display(),
            crate_ident,
            snapshot.target_kind.as_deref().unwrap_or(""),
            is_test,
            snapshot.features_key,
            snapshot.target_triple,
            clif_opt_level,
            include_ignored,
            run_ignored_only,
            cold_sig_hash,
        );
        let suite_config = fingerprint((&base_cache_key, meta_hash, env_hash));
        if self.inputs.lock().unwrap().restore(primary, &mut sources, suite_config) {
            background::trace(snapshot, format_args!("revision_restore"));
        }
        let context = CompileContext {
            driver,
            sources: &sources,
            extra_paths: &extra_paths,
            cwd: compile_cwd,
        };
        let target_source_hash = sources.hash(primary, None);
        let combined_target_hash = fingerprint((target_source_hash, meta_hash, env_hash));
        let base_cache_key = format!("{base_cache_key}::{combined_target_hash:016x}");
        let mut session_key = format!(
            "{}::{}::{}::{}::{}::{}::{}::{}::{:016x}",
            snapshot.workspace_root.display(),
            primary.crate_root.display(),
            crate_ident,
            snapshot.target_kind.as_deref().unwrap_or(""),
            is_test,
            snapshot.features_key,
            snapshot.target_triple,
            clif_opt_level,
            combined_target_hash,
        );
        let cache_key = if snapshot.test_filter.is_none() {
            base_cache_key.clone()
        } else {
            format!(
                "{base_cache_key}::{}::{}",
                snapshot.test_filter.as_deref().unwrap_or(""),
                test_args_joined
            )
        };
        let (prev_base_same, prev_exact_same) =
            if !any_upstream_recompiled && let Ok(g) = self.executables.lock() {
                (g.contains(&base_cache_key), cache_key != base_cache_key && g.contains(&cache_key))
            } else {
                (false, false)
            };
        let prev_target_same = prev_base_same || prev_exact_same;

        let mut run_env = snapshot.env.clone();
        run_env.extend(primary.env.clone());
        run_env.insert("CARGO_JIT_PERSIST_QUERIES".into(), checkpoint.into());
        run_env.insert("CARGO_JIT_HOT_CRATES".into(), hot_crates_csv);
        run_env.insert("CARGO_JIT_CACHE_KEY".into(), cache_key.clone());
        // The execution policy belongs to the parked TyCtxt. A foreground
        // cache miss must never re-enter a prepare-only compiler session.
        if prepare.is_some() {
            session_key.push_str("::prepare");
        }
        // A parked TyCtxt postpones serialization and the session rename
        // until another invocation, possibly forever. The executable cache
        // still handles unchanged runs after the context has been dropped.
        if persist {
            session_key.clear();
        }
        run_env.insert("CARGO_JIT_SESSION_KEY".into(), session_key);
        run_env.insert("CARGO_JIT_OPT_LEVEL".into(), clif_opt_level.into());
        run_env.insert("CARGO_JIT_EXEC_CWD".into(), exec_cwd.to_string_lossy().into_owned());
        if any_upstream_recompiled {
            run_env.insert("CARGO_JIT_UPSTREAM_DIRTY".into(), "1".into());
        }
        if let Some(first_bundle) = cold_bundles.first() {
            run_env.insert(
                "CARGO_JIT_COLD_BUNDLE".into(),
                first_bundle.to_string_lossy().into_owned(),
            );
            run_env.insert("CARGO_JIT_COLD_BUNDLES".into(), cold_bundles_joined.clone());
        }
        if let Some(ref spec) = mega_cold_spec {
            run_env.insert("CARGO_JIT_MEGA_COLD_SPEC".into(), spec.to_string_lossy().into_owned());
        }

        let full_suite = prepare.is_none()
            && is_test
            && snapshot.test_filter.is_none()
            && snapshot.test_args.is_empty();

        let baseline = if is_test {
            self.suite.lock().unwrap().take().filter(|previous| {
                full_suite && !any_upstream_recompiled && previous.config == suite_config
            })
        } else {
            None
        };
        let precision = snapshot.precision_depgraph && baseline.is_some();

        if prev_target_same {
            pending.finish()?;
        }
        if prev_target_same && prepare.is_some() {
            return Ok(ResidentRunResult {
                exec_ms: 0,
                stdout: String::new(),
                exit_code: 0,
                dep_hits: dep_hits + 1,
                poly_cnt: 0,
                fallback_cnt: 0,
                skipped_clean: 0,
                rss_bytes: self.last_rss_bytes.load(Ordering::Relaxed),
                invalidated: false,
            });
        }
        if prev_target_same {
            if precision
                && let Some(previous) = baseline
                && previous.sources == target_source_hash
            {
                *self.suite.lock().unwrap() = Some(previous);
                return Ok(ResidentRunResult {
                    exec_ms: 0,
                    stdout: String::new(),
                    exit_code: 0,
                    dep_hits: dep_hits + 1,
                    poly_cnt: 0,
                    fallback_cnt: 0,
                    skipped_clean: previous.total,
                    rss_bytes: self.last_rss_bytes.load(Ordering::Relaxed),
                    invalidated: false,
                });
            }

            let exec_res = if prev_base_same {
                driver.exec_cached_captured(
                    &base_cache_key,
                    is_test,
                    snapshot.test_filter.as_deref().unwrap_or(""),
                    &test_args_joined,
                    &run_args_joined,
                    &run_env,
                    exec_cwd,
                    tx.clone(),
                )
            } else {
                None
            }
            .or_else(|| {
                if prev_exact_same {
                    driver.exec_cached_captured(
                        &cache_key,
                        is_test,
                        snapshot.test_filter.as_deref().unwrap_or(""),
                        &test_args_joined,
                        &run_args_joined,
                        &run_env,
                        exec_cwd,
                        tx.clone(),
                    )
                } else {
                    None
                }
            });
            if let Some((stdout, _, exit_code)) = exec_res {
                if full_suite
                    && exit_code == 0
                    && *self.graph_head.lock().unwrap() == Some(combined_target_hash)
                {
                    *self.suite.lock().unwrap() = Some(Suite {
                        config: suite_config,
                        sources: target_source_hash,
                        total: parse_libtest_counts(&stdout, true).0,
                    });
                }
                return Ok(ResidentRunResult {
                    exec_ms: driver.execution_ms.map_or(0, |f| f()),
                    stdout,
                    exit_code,
                    dep_hits: dep_hits + 1,
                    poly_cnt: 0,
                    fallback_cnt: 0,
                    skipped_clean: 0,
                    rss_bytes: self.last_rss_bytes.load(Ordering::Relaxed),
                    invalidated: false,
                });
            }
        }

        // 4. Compile & execute target crate in-process.
        let entry_rs = if is_test && snapshot.target_kind.is_none() && lib_rs.exists() {
            lib_rs
        } else if main_rs.exists() {
            main_rs
        } else if lib_rs.exists() {
            lib_rs
        } else {
            return Err(format!(
                "neither src/main.rs nor src/lib.rs found under {}",
                pkg_root.display()
            ));
        };

        let mut args = if primary.rustc_args.is_empty() {
            let mut base = vec![
                entry_rs.to_string_lossy().into_owned(),
                "--crate-name".into(),
                if is_test { crate_ident.clone() } else { format!("{crate_ident}_jit") },
                "--crate-type".into(),
                if is_test { "rlib".into() } else { "bin".into() },
                "--edition".into(),
                edition,
                "-L".into(),
                format!("dependency={}", deps_dir.display()),
            ];
            base.extend(sysroot_args);
            base
        } else {
            let mut sanitized = sanitize_captured_rustc_args(&primary.rustc_args);
            sanitized = rewrite_extern_args_for_hot(sanitized, &hot_rmetas);
            sanitized.push("--crate-type".into());
            sanitized.push(if is_test { "rlib".into() } else { "bin".into() });
            sanitized.extend(graph_search);
            sanitized.extend(sysroot_args);
            sanitized
        };

        let mut target_cfg_hash: u64 = 0xcbf29ce484222325;
        for part in [
            snapshot.target_triple.as_str(),
            snapshot.features_key.as_str(),
            snapshot.target_kind.as_deref().unwrap_or(""),
            clif_opt_level,
        ] {
            target_cfg_hash ^= fnv1a_64(part.as_bytes());
            target_cfg_hash = target_cfg_hash.wrapping_mul(0x100000001b3);
        }
        let target_incr_dir = incr_dir.join(format!(
            "{crate_ident}_{}_{target_cfg_hash:016x}",
            if is_test { "test" } else { "bin" }
        ));
        let _ = std::fs::create_dir_all(&target_incr_dir);
        self.pins.hold(&target_incr_dir).map_err(|e| e.to_string())?;

        args.extend([
            "-L".into(),
            format!("dependency={}", deps_dir.display()),
            "-Z".into(),
            threads_flag,
            "-Z".into(),
            "codegen-backend=cranelift".into(),
            "-Z".into(),
            "jit-mem-rmeta".into(),
            "-Z".into(),
            "jit-lazy-debuginfo".into(),
            "-C".into(),
            "prefer-dynamic".into(),
            "-C".into(),
            format!("opt-level={rustc_opt_level}"),
            "-C".into(),
            debuginfo_flag.into(),
            "-C".into(),
            format!("incremental={}", target_incr_dir.display()),
            "-C".into(),
            "llvm-args=jit-mode".into(),
        ]);
        if async_borrowck {
            args.push("-Z".into());
            args.push("jit-async-borrowck".into());
        }
        if experimental_flags {
            args.extend([
                "-Z".into(),
                "jit-canonical-layout".into(),
                "-Z".into(),
                "jit-polymorphic".into(),
                "-Z".into(),
                "jit-proc-macro-cache".into(),
            ]);
        }

        if is_test {
            args.push("--cfg".into());
            args.push("test".into());
            args.push("-Z".into());
            args.push("metadata-crate-hash=no".into());
            run_env.insert("CARGO_JIT_TEST_MODE".into(), "1".into());
            run_env.insert(
                "CARGO_JIT_PRECISION_DEPGRAPH".into(),
                if precision { "1" } else { "0" }.into(),
            );
            if let Some(ref f) = snapshot.test_filter {
                run_env.insert("CARGO_JIT_TEST_FILTER".into(), f.clone());
            }
            if !test_args_joined.is_empty() {
                run_env.insert("CARGO_JIT_TEST_ARGS".into(), test_args_joined.clone());
            }
            if snapshot
                .test_args
                .iter()
                .any(|a| matches!(a.as_str(), "--ignored" | "--include-ignored" | "--list"))
            {
                run_env.insert("CARGO_JIT_INCLUDE_IGNORED".into(), "1".into());
            }
        } else if !snapshot.args.is_empty() {
            run_env.insert("CARGO_JIT_RUN_ARGS".into(), run_args_joined.clone());
            run_env.insert("CG_CLIF_JIT_ARGS".into(), snapshot.args.join(" "));
        }
        // A primary that does not link its namesake lib evicts that module in CLIF.
        if !hot_rmetas.contains_key(&crate_ident) && extra_extern.is_none() {
            self.hot_lib_hashes.write().unwrap().remove(&crate_ident);
        }
        if let Some((name, path)) = extra_extern {
            args.push("--extern".into());
            args.push(format!("{name}={}", path.display()));
        }

        if let Some(job) = prepare {
            job.checkpoint()?;
            args.push("-Zjit-prepare-only".into());
        }
        *self.graph_head.lock().unwrap() = None;
        let invoke = || {
            self.invoke_tracked(
                &context,
                primary,
                &mut args,
                &run_env,
                &deps_dir.join("target-inputs.d"),
                Some(tx),
            )
        };
        let run = || match (prepare, driver.cancel) {
            (Some(job), Some(cancel)) => job.interruptible(cancel, invoke),
            _ => invoke(),
        };
        let invocation = if let Some(work) = finishing {
            let release = pending.release.take().ok_or("missing archive barrier")?;
            background::trace(snapshot, format_args!("dag_primary_start"));
            std::thread::scope(|scope| {
                let sources = &sources;
                let producer = scope.spawn(move || {
                    let stamps = work.finish(snapshot, compile_cwd, self, sources, prepare)?;
                    release.send(stamps).map_err(|_| "link waiter stopped".to_owned())
                });
                let result = run();
                producer.join().map_err(|_| "archive producer panicked")??;
                Ok::<_, String>(result)
            })?
        } else {
            run()
        };
        pending.finish()?;
        let (stdout, _, code) = invocation?;

        let compile_ok = driver.last_compile_succeeded();
        let (poly_cnt, fallback_cnt, invalidated, skipped_clean, _, rss_bytes) =
            read_driver_telemetry(driver);
        let mut reset = false;
        if rss_bytes > 0 {
            self.last_rss_bytes.store(rss_bytes, Ordering::Relaxed);
            let max_rss_bytes = std::env::var("CARGO_JIT_ARENA_RESET_MB")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .map(|mb| mb.saturating_mul(1024 * 1024))
                .unwrap_or(12 * 1024 * 1024 * 1024);
            if rss_bytes >= max_rss_bytes {
                driver.clear_caches();
                if let Ok(mut g) = self.hot_lib_hashes.write() {
                    g.clear();
                }
                if let Ok(mut g) = self.executables.lock() {
                    g.clear();
                }
                *self.suite.lock().unwrap() = None;
                reset = true;
                self.cache.clear_all();
            }
        }

        let obsolete = prepare.is_some_and(|job| job.superseded());
        let captured = !self.inputs.lock().unwrap().capture_failed;
        if compile_ok && captured && !invalidated && !reset && !obsolete {
            if let Ok(mut guard) = self.executables.lock() {
                guard.retain(|key| key != &cache_key);
                guard.push_front(cache_key.clone());
                guard.truncate(64);
                self.inputs.lock().unwrap().remember(primary, &sources, suite_config);
                *self.graph_head.lock().unwrap() = Some(combined_target_hash);
            }
        } else {
            if let Ok(mut guard) = self.executables.lock() {
                guard.retain(|key| key != &cache_key && key != &base_cache_key);
            }
        }

        if obsolete {
            return Err("inputs changed during background compilation".into());
        }
        // Diagnostics have already been streamed. A compiler failure is not
        // a test result and must never be treated as a successful execution.
        if !compile_ok {
            return Err(format!("could not compile `{crate_ident}` for resident execution"));
        }
        if full_suite && captured && code == 0 && !invalidated && !reset {
            *self.suite.lock().unwrap() = Some(Suite {
                config: suite_config,
                sources: target_source_hash,
                total: parse_libtest_counts(&stdout, true).0 + skipped_clean,
            });
        }

        Ok(ResidentRunResult {
            exec_ms: driver.execution_ms.map_or(0, |f| f()),
            stdout,
            exit_code: code,
            dep_hits,
            poly_cnt: poly_cnt as usize,
            fallback_cnt: fallback_cnt as usize,
            skipped_clean,
            rss_bytes,
            invalidated,
        })
    }
}

fn run_cranelift_jit_mode(
    snapshot: &WorkspaceSnapshot,
    is_test: bool,
    cache: &JitCache,
    sources: &inputs::Sources,
) -> Result<(String, String, i32, usize), String> {
    let rustc = if snapshot.rustc_path.as_os_str().is_empty() {
        PathBuf::from(if cfg!(windows) { "rustc.exe" } else { "rustc" })
    } else {
        snapshot.rustc_path.clone()
    };

    let base_out = if snapshot.target_dir.as_os_str().is_empty() {
        snapshot.workspace_root.join("target").join("jit-daemon")
    } else {
        snapshot.target_dir.join("jit-daemon")
    };
    let deps_dir = base_out.join("clif-deps");
    let incr_dir = base_out.join("clif-incr");
    let _ = std::fs::create_dir_all(&deps_dir);
    let _ = std::fs::create_dir_all(&incr_dir);

    let primary = select_primary_hot_crate(snapshot)
        .ok_or_else(|| "no hot crate found in workspace snapshot".to_string())?;
    let crate_ident = primary.name.replace('-', "_");
    let pkg_root = &primary.source_root;
    let lib_rs = pkg_root.join("src").join("lib.rs");
    let main_rs = if !primary.crate_root.as_os_str().is_empty() && primary.crate_root.exists() {
        primary.crate_root.clone()
    } else {
        pkg_root.join("src").join("main.rs")
    };

    let mut dep_hits = 0usize;
    let mut extra_extern: Option<(String, PathBuf)> = None;
    let dylib_ext = if cfg!(windows) {
        "dll"
    } else if cfg!(target_os = "macos") {
        "dylib"
    } else {
        "so"
    };

    if !is_test && lib_rs.exists() && main_rs.exists() && main_rs != lib_rs {
        let lib_dll = deps_dir
            .join(format!("{}{crate_ident}.{dylib_ext}", if cfg!(windows) { "" } else { "lib" }));
        let lib_hash = fingerprint((
            sources.hash(primary, Some(&main_rs)),
            &snapshot.env,
            &rustc,
            &primary.edition,
        ));
        let lib_key = format!("clif_lib::{}", lib_dll.display());
        if cache.lookup_symbol(&lib_key) == Some(lib_hash as usize) && lib_dll.exists() {
            dep_hits += 1;
        } else {
            let mut cmd = Command::new(&rustc);
            cmd.env("RUSTC_BOOTSTRAP", "1")
                .arg(&lib_rs)
                .arg("--crate-name")
                .arg(&crate_ident)
                .arg("--crate-type")
                .arg("dylib")
                .arg("--edition")
                .arg(if primary.edition.is_empty() { "2024" } else { &primary.edition })
                .arg("-Z")
                .arg("codegen-backend=cranelift")
                .arg("-C")
                .arg("prefer-dynamic")
                .arg("-C")
                .arg(format!("incremental={}", incr_dir.display()))
                .arg("-o")
                .arg(&lib_dll);
            let out =
                cmd.output().map_err(|e| format!("failed to spawn {}: {e}", rustc.display()))?;
            if !out.status.success() {
                return Err(String::from_utf8_lossy(&out.stderr).into_owned());
            }
            cache.register_symbol(lib_key, lib_hash as usize);
        }
        extra_extern = Some((crate_ident.clone(), lib_dll));
    }

    let entry_rs = if is_test && !main_rs.exists() && lib_rs.exists() {
        lib_rs
    } else if main_rs.exists() {
        main_rs
    } else if lib_rs.exists() {
        lib_rs
    } else {
        return Err(format!(
            "neither src/main.rs nor src/lib.rs found under {}",
            pkg_root.display()
        ));
    };

    let mut cmd = Command::new(&rustc);
    cmd.current_dir(&snapshot.workspace_root)
        .env("RUSTC_BOOTSTRAP", "1")
        .env("CARGO_JIT_QUIET", "1");

    // Prepend deps_dir and rustc sysroot target lib dir so dynamic std + hot dylibs load cleanly.
    if let Some(rustc_bin_dir) = rustc.parent()
        && let Some(sysroot_dir) = rustc_bin_dir.parent()
    {
        let rustlib_target_lib =
            sysroot_dir.join("lib").join("rustlib").join(&snapshot.target_triple).join("lib");
        let existing_path = std::env::var_os("PATH").unwrap_or_default();
        let mut paths = vec![deps_dir.clone(), rustlib_target_lib];
        paths.extend(std::env::split_paths(&existing_path));
        if let Ok(joined) = std::env::join_paths(paths) {
            cmd.env("PATH", joined);
        }
    }

    for (k, v) in &snapshot.env {
        cmd.env(k, v);
    }
    for (k, v) in &primary.env {
        cmd.env(k, v);
    }
    let debuginfo_flag = if snapshot_flag(&snapshot.env, "CARGO_JIT_DEBUGINFO") == Some("1") {
        "debuginfo=2"
    } else {
        "debuginfo=0"
    };
    let (rustc_opt_level, clif_opt_level) = match snapshot
        .jit_opt_level
        .as_deref()
        .or_else(|| snapshot_flag(&snapshot.env, "CARGO_JIT_OPT_LEVEL"))
    {
        Some("1" | "2" | "3" | "speed") => ("1", "speed"),
        Some("s" | "z" | "speed_and_size") => ("s", "speed_and_size"),
        _ => ("0", "none"),
    };
    cmd.env("CARGO_JIT_OPT_LEVEL", clif_opt_level);

    if primary.rustc_args.is_empty() {
        cmd.arg(&entry_rs)
            .arg("--crate-name")
            .arg(format!("{crate_ident}_jit"))
            .arg("--crate-type")
            .arg("bin")
            .arg("--edition")
            .arg(if primary.edition.is_empty() { "2024" } else { &primary.edition });
    } else {
        for arg in sanitize_captured_rustc_args(&primary.rustc_args) {
            cmd.arg(arg);
        }
    }
    cmd.arg("-Z")
        .arg(format!("threads={}", default_frontend_threads_from_env(&snapshot.env)))
        .arg("-Z")
        .arg("codegen-backend=cranelift")
        .arg("-Z")
        .arg("jit-mem-rmeta")
        .arg("-Z")
        .arg("jit-lazy-debuginfo")
        .arg("-Z")
        .arg("jit-async-borrowck")
        .arg("-C")
        .arg(format!("opt-level={rustc_opt_level}"))
        .arg("-C")
        .arg(debuginfo_flag)
        .arg("-C")
        .arg("prefer-dynamic")
        .arg("-C")
        .arg("llvm-args=jit-mode")
        .arg("-L")
        .arg(format!("dependency={}", deps_dir.display()));

    if is_test {
        cmd.arg("--test");
    }
    if let Some((name, path)) = extra_extern {
        cmd.arg("--extern").arg(format!("{name}={}", path.display()));
    }

    let output = cmd.output().map_err(|e| format!("failed to spawn {}: {e}", rustc.display()))?;
    let stdout_str = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr_str = String::from_utf8_lossy(&output.stderr).into_owned();
    let exit_code = output.status.code().unwrap_or(1);
    Ok((stdout_str, stderr_str, exit_code, dep_hits))
}

fn captured_codegen_option<'a>(args: &'a [String], key: &str) -> Option<&'a str> {
    let mut args = args.iter();
    let mut value = None;
    while let Some(arg) = args.next() {
        let spec =
            if arg == "-C" { args.next().map(String::as_str) } else { arg.strip_prefix("-C") };
        if let Some((name, v)) = spec.and_then(|s| s.split_once('='))
            && name == key
        {
            value = Some(v);
        }
    }
    value
}

fn compile_hot_workspace(
    snapshot: &WorkspaceSnapshot,
    is_test: bool,
    key: &str,
) -> Result<(PathBuf, Option<inputs::Dependencies>), String> {
    let started = std::time::SystemTime::now();
    let mut reports = Vec::new();
    let rustc = if snapshot.rustc_path.as_os_str().is_empty() {
        PathBuf::from(if cfg!(windows) { "rustc.exe" } else { "rustc" })
    } else {
        snapshot.rustc_path.clone()
    };

    let base_out = if snapshot.target_dir.as_os_str().is_empty() {
        snapshot.workspace_root.join("target").join("jit-daemon")
    } else {
        snapshot.target_dir.join("jit-daemon")
    };
    let base_out = base_out.join(key);
    let deps_dir = base_out.join("deps");
    let incr_dir = base_out.join("incremental");
    let _ = std::fs::create_dir_all(&deps_dir);
    let _ = std::fs::create_dir_all(&incr_dir);

    let primary = select_primary_hot_crate(snapshot)
        .ok_or_else(|| "no hot crate found in workspace snapshot".to_string())?;
    let crate_ident = primary.name.replace('-', "_");
    let pkg_root = &primary.source_root;
    let lib_rs = pkg_root.join("src").join("lib.rs");
    let main_rs = if !primary.crate_root.as_os_str().is_empty() && primary.crate_root.exists() {
        primary.crate_root.clone()
    } else {
        pkg_root.join("src").join("main.rs")
    };

    let exe_suffix = if cfg!(windows) { ".exe" } else { "" };
    let out_name = if is_test {
        format!("{crate_ident}_test{exe_suffix}")
    } else {
        format!("{crate_ident}{exe_suffix}")
    };
    let out_exe = base_out.join(out_name);

    let use_cranelift =
        snapshot.use_cranelift || std::env::var("CARGO_JIT_CRANELIFT").as_deref() == Ok("1");
    let opt_level = match snapshot
        .jit_opt_level
        .as_deref()
        .or_else(|| snapshot_flag(&snapshot.env, "CARGO_JIT_OPT_LEVEL"))
    {
        Some("speed") => "2",
        Some("speed_and_size") => "s",
        Some("none") => "0",
        Some(level) => level,
        None => captured_codegen_option(&primary.rustc_args, "opt-level").unwrap_or("0"),
    };
    let debuginfo = match snapshot_flag(&snapshot.env, "CARGO_JIT_DEBUGINFO") {
        Some("1") => "2",
        Some(_) => "0",
        None => captured_codegen_option(&primary.rustc_args, "debuginfo").unwrap_or("0"),
    };
    let threads = default_frontend_threads_from_env(&snapshot.env);

    // If both `src/lib.rs` and `src/main.rs` exist and we are running binary mode,
    // compile `lib.rs` as an rlib first so `main.rs` can link it with `--extern`.
    let mut extra_extern: Option<(String, PathBuf)> = None;
    if !is_test
        && primary.rustc_args.is_empty()
        && lib_rs.exists()
        && main_rs.exists()
        && main_rs != lib_rs
    {
        let lib_rlib = deps_dir.join(format!("lib{crate_ident}.rlib"));
        reports.push(lib_rlib.with_extension("d"));
        run_rustc(
            &snapshot.workspace_root,
            &rustc,
            &lib_rs,
            &crate_ident,
            "rlib",
            &primary.edition,
            &lib_rlib,
            &deps_dir,
            &incr_dir,
            false,
            use_cranelift,
            opt_level,
            debuginfo,
            threads,
            &snapshot.env,
            &primary.env,
            None,
            &primary.rustc_args,
        )?;
        extra_extern = Some((crate_ident.clone(), lib_rlib));
    }

    let entry_rs = if is_test && !main_rs.exists() && lib_rs.exists() {
        lib_rs
    } else if main_rs.exists() {
        main_rs
    } else if lib_rs.exists() {
        lib_rs
    } else {
        return Err(format!(
            "neither src/main.rs nor src/lib.rs found under {}",
            pkg_root.display()
        ));
    };

    reports.push(out_exe.with_extension("d"));
    run_rustc(
        &snapshot.workspace_root,
        &rustc,
        &entry_rs,
        &crate_ident,
        "bin",
        &primary.edition,
        &out_exe,
        &deps_dir,
        &incr_dir,
        is_test,
        use_cranelift,
        opt_level,
        debuginfo,
        threads,
        &snapshot.env,
        &primary.env,
        extra_extern.as_ref(),
        &primary.rustc_args,
    )?;

    let inputs = inputs::Dependencies::capture(&snapshot.workspace_root, &reports, started)
        .and_then(|deps| deps.with_output(&out_exe))
        .ok();
    Ok((out_exe, inputs))
}

fn snapshot_flag<'a>(
    env: &'a std::collections::BTreeMap<String, String>,
    key: &str,
) -> Option<&'a str> {
    if let Some(v) = env.get(key) {
        return Some(v.as_str());
    }
    None
}

fn default_frontend_threads_from_env(env: &std::collections::BTreeMap<String, String>) -> usize {
    env.get("CARGO_JIT_THREADS")
        .and_then(|s| s.parse::<usize>().ok())
        .or_else(|| std::env::var("CARGO_JIT_THREADS").ok().and_then(|s| s.parse::<usize>().ok()))
        .filter(|&n| n >= 1)
        .unwrap_or_else(|| {
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(2, 16)
        })
}

fn default_frontend_threads() -> usize {
    std::env::var("CARGO_JIT_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or_else(|| {
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(2, 16)
        })
}

#[allow(clippy::too_many_arguments)]
fn run_rustc(
    workspace_root: &Path,
    rustc: &Path,
    src: &Path,
    crate_name: &str,
    crate_type: &str,
    edition: &str,
    out_file: &Path,
    deps_dir: &Path,
    incr_dir: &Path,
    is_test: bool,
    use_cranelift: bool,
    opt_level: &str,
    debuginfo: &str,
    threads: usize,
    snapshot_env: &std::collections::BTreeMap<String, String>,
    primary_env: &std::collections::BTreeMap<String, String>,
    extra_extern: Option<&(String, PathBuf)>,
    extra_args: &[String],
) -> Result<(), String> {
    let mut cmd = Command::new(rustc);
    cmd.current_dir(workspace_root);
    if !snapshot_env.is_empty() {
        cmd.env_clear();
    }
    for (k, v) in snapshot_env {
        cmd.env(k, v);
    }
    for (k, v) in primary_env {
        cmd.env(k, v);
    }
    if extra_args.is_empty() {
        cmd.arg(src)
            .arg("--crate-name")
            .arg(crate_name)
            .arg("--crate-type")
            .arg(crate_type)
            .arg("--edition")
            .arg(if edition.is_empty() { "2024" } else { edition });
    } else {
        for arg in sanitize_captured_rustc_args(extra_args) {
            cmd.arg(arg);
        }
    }
    cmd.arg("--emit=link")
        .arg(format!("--emit=dep-info={}", out_file.with_extension("d").display()))
        .arg("-C")
        .arg(format!("opt-level={opt_level}"))
        .arg("-C")
        .arg(format!("debuginfo={debuginfo}"))
        .env("RUSTC_BOOTSTRAP", "1")
        .arg("-Z")
        .arg(format!("threads={threads}"))
        .arg("-C")
        .arg(format!("incremental={}", incr_dir.display()))
        .arg("-L")
        .arg(format!("dependency={}", deps_dir.display()))
        .arg("-o")
        .arg(out_file);

    if is_test {
        cmd.arg("--test");
    }
    if use_cranelift {
        cmd.env("RUSTC_BOOTSTRAP", "1").arg("-Z").arg("codegen-backend=cranelift");
    }
    if let Some((name, path)) = extra_extern {
        cmd.arg("--extern").arg(format!("{name}={}", path.display()));
    }

    let output = cmd.output().map_err(|e| format!("failed to spawn {}: {e}", rustc.display()))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("rustc compilation failed:\n{stderr}"));
    }
    Ok(())
}

fn output_root(snapshot: &WorkspaceSnapshot) -> PathBuf {
    if snapshot.target_dir.as_os_str().is_empty() {
        snapshot.workspace_root.join("target").join("jit-daemon")
    } else {
        snapshot.target_dir.join("jit-daemon")
    }
}

fn worker_dir(base: PathBuf, index: usize) -> PathBuf {
    if index == 0 { base } else { base.join(format!("worker-{index}")).join("jit-daemon") }
}

fn select_primary_hot_crate(snapshot: &WorkspaceSnapshot) -> Option<&CrateUnit> {
    if let Some(found) = snapshot.hot_crates.iter().find(|c| c.is_primary) {
        return Some(found);
    }
    if let Some(ref target) = snapshot.binary_or_test_target
        && let Some(found) = snapshot.hot_crates.iter().find(|c| c.name == *target)
    {
        return Some(found);
    }
    snapshot.hot_crates.first()
}

fn parse_libtest_counts(stdout: &str, ok: bool) -> (usize, usize) {
    for line in stdout.lines().rev() {
        if line.starts_with("test result:") {
            let mut passed = 0usize;
            let mut failed = 0usize;
            for part in line.split(';') {
                let words: Vec<&str> = part.split_whitespace().collect();
                for w in words.windows(2) {
                    if w[1] == "passed"
                        && let Ok(n) = w[0].parse::<usize>()
                    {
                        passed = n;
                    } else if w[1] == "failed"
                        && let Ok(n) = w[0].parse::<usize>()
                    {
                        failed = n;
                    }
                }
            }
            return (passed, failed);
        }
    }
    // --list and custom test harnesses need not run any tests.
    if ok { (0, 0) } else { (0, 1) }
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn handle_client(state: &DaemonState, stream: platform::Client, endpoint: &str) -> io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut writer = BufWriter::new(stream);
    state.active_sessions.fetch_add(1, Ordering::Relaxed);
    let res = (|| -> io::Result<()> {
        while let Some(req) = read_frame::<_, ClientRequest>(&mut reader)? {
            match req {
                ClientRequest::Compile { rustc, cwd, args, env } => {
                    let _gate = state
                        .resident_driver
                        .read()
                        .map_err(|_| io::Error::other("driver poisoned"))?;
                    return state.archives.compile(rustc, cwd, args, env, &mut writer);
                }
                ClientRequest::Status => {
                    write_frame(&mut writer, &DaemonEvent::Status(state.status()))?;
                }
                ClientRequest::InvalidateCache { .. } => {
                    state.invalidate()?;
                    write_frame(
                        &mut writer,
                        &DaemonEvent::ExitCode { code: 0, invalidated_by_borrowck: false },
                    )?;
                }
                ClientRequest::Shutdown => {
                    // Release idle workers (and their mapped DLLs) before
                    // acknowledging shutdown to a client cleaning its target.
                    if let Some(pool) = &state.workers {
                        pool.invalidate();
                    }
                    state.archives.clear();
                    state.shutdown.store(true, Ordering::Release);
                    write_frame(
                        &mut writer,
                        &DaemonEvent::ExitCode { code: 0, invalidated_by_borrowck: false },
                    )?;
                    wake_accept_loop(endpoint);
                    break;
                }
                ClientRequest::Run { snapshot } => {
                    state.handle_snapshot(&snapshot, false, &mut writer)?;
                }
                ClientRequest::Test { snapshot } => {
                    state.handle_snapshot(&snapshot, true, &mut writer)?;
                }
            }
        }
        Ok(())
    })();
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawHandle;

        use windows_sys::Win32::Storage::FileSystem::FlushFileBuffers;
        use windows_sys::Win32::System::Pipes::DisconnectNamedPipe;
        let _ = writer.flush();
        let handle = writer.get_ref().as_raw_handle();
        // Drain the response before disconnecting this pipe instance.
        unsafe {
            FlushFileBuffers(handle);
            DisconnectNamedPipe(handle);
        }
    }
    state.active_sessions.fetch_sub(1, Ordering::Relaxed);
    res
}

fn wake_accept_loop(endpoint: &str) {
    #[cfg(unix)]
    {
        let _ = std::os::unix::net::UnixStream::connect(endpoint);
    }
    #[cfg(windows)]
    {
        let _ = std::fs::OpenOptions::new().read(true).write(true).open(endpoint);
    }
}

fn persist_queries() -> bool {
    std::env::var("CARGO_JIT_PERSIST").as_deref() != Ok("0")
        && std::env::var("CARGO_JIT_PERSIST_QUERIES").as_deref() != Ok("0")
        && std::env::var("CARGO_JIT_DISK_MB").ok().and_then(|v| v.parse::<u64>().ok()) != Some(0)
}

fn main() {
    archive_worker::forward_assembler();
    let role = std::env::args_os().nth(1);
    #[cfg(windows)]
    if role.as_deref() == Some(std::ffi::OsStr::new("--deferred-link")) {
        std::process::exit(bundle::relay().unwrap_or_else(|e| {
            eprintln!("cold link: {e}");
            1
        }));
    }
    if matches!(role.as_ref().and_then(|v| v.to_str()), Some("--archive-worker" | "--cargo-worker"))
    {
        if let Err(err) = archive_worker::serve(role.unwrap() == "--cargo-worker") {
            eprintln!("archive worker error: {err}");
            std::process::exit(1)
        }
        return;
    }
    let mut endpoint: Option<String> = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--endpoint" {
            endpoint = args.next();
        }
    }
    let endpoint = endpoint.unwrap_or_else(|| {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        default_endpoint_for_workspace(&cwd)
    });

    let arena_mb: usize =
        std::env::var("CARGO_JIT_ARENA_MB").ok().and_then(|s| s.parse().ok()).unwrap_or(256);
    let mut state =
        DaemonState::new(arena_mb * 1024 * 1024).expect("failed to initialize jit-daemon state");
    if std::env::args().nth(1).as_deref() == Some("--resident-worker") {
        if let Err(e) = workers::serve(state) {
            eprintln!("resident worker failed: {e}");
            std::process::exit(1);
        }
        return;
    }
    let count = std::env::var("CARGO_JIT_WORKERS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(2)
        .clamp(1, 16);
    state.workers = Some(workers::Pool::new(count));
    let state = Arc::new(state);
    #[cfg(target_os = "linux")]
    let _ = std::thread::Builder::new().name("jit-reap".into()).spawn(scratch::reap);
    workers::maintain(&state);
    if let Err(err) = serve_ipc(state, &endpoint) {
        eprintln!("[jit-daemon] fatal IPC error on {endpoint}: {err}");
        std::process::exit(1);
    }
}

#[cfg(unix)]
fn serve_ipc(state: Arc<DaemonState>, endpoint: &str) -> io::Result<()> {
    use std::os::unix::net::{UnixListener, UnixStream};

    if UnixStream::connect(endpoint).is_ok() {
        return Err(io::Error::new(
            io::ErrorKind::AddrInUse,
            format!("jit-daemon already listening at {endpoint}"),
        ));
    }
    let _ = std::fs::remove_file(endpoint);
    if let Some(parent) = std::path::Path::new(endpoint).parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let listener = UnixListener::bind(endpoint)?;
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(endpoint, std::fs::Permissions::from_mode(0o600))?;
    while !state.shutdown.load(Ordering::Acquire) {
        match listener.accept() {
            Ok((stream, _)) => {
                if state.shutdown.load(Ordering::Acquire) {
                    break;
                }
                let st = Arc::clone(&state);
                let ep = endpoint.to_owned();
                std::thread::spawn(move || {
                    let _ = handle_client(&st, stream, &ep);
                });
            }
            Err(err) => return Err(err),
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Some(pool) = &state.workers {
            pool.invalidate();
        }
        scratch::reap();
    }
    let _ = std::fs::remove_file(endpoint);
    Ok(())
}

#[cfg(windows)]
fn serve_ipc(state: Arc<DaemonState>, endpoint: &str) -> io::Result<()> {
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::io::FromRawHandle;

    const PIPE_ACCESS_DUPLEX: u32 = 0x0000_0003;
    const PIPE_TYPE_BYTE: u32 = 0x0000_0000;
    const PIPE_READMODE_BYTE: u32 = 0x0000_0000;
    const PIPE_WAIT: u32 = 0x0000_0000;
    const PIPE_REJECT_REMOTE_CLIENTS: u32 = 8;
    const PIPE_UNLIMITED_INSTANCES: u32 = 255;
    const INVALID_HANDLE_VALUE: isize = -1;
    const ERROR_PIPE_CONNECTED: i32 = 535;

    unsafe extern "system" {
        fn CreateNamedPipeW(
            name: *const u16,
            open_mode: u32,
            pipe_mode: u32,
            max_instances: u32,
            out_buf_size: u32,
            in_buf_size: u32,
            default_timeout: u32,
            security: *mut c_void,
        ) -> *mut c_void;
        fn ConnectNamedPipe(pipe: *mut c_void, overlapped: *mut c_void) -> i32;
        fn CloseHandle(handle: *mut c_void) -> i32;
    }

    let wide: Vec<u16> =
        std::ffi::OsStr::new(endpoint).encode_wide().chain(std::iter::once(0)).collect();

    while !state.shutdown.load(Ordering::Acquire) {
        let handle = unsafe {
            CreateNamedPipeW(
                wide.as_ptr(),
                PIPE_ACCESS_DUPLEX,
                PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
                PIPE_UNLIMITED_INSTANCES,
                65536,
                65536,
                0,
                std::ptr::null_mut(),
            )
        };
        if (handle as isize) == INVALID_HANDLE_VALUE {
            return Err(io::Error::last_os_error());
        }
        let connected = unsafe { ConnectNamedPipe(handle, std::ptr::null_mut()) };
        if connected == 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() != Some(ERROR_PIPE_CONNECTED) {
                unsafe {
                    CloseHandle(handle);
                }
                // A probing client may close before ConnectNamedPipe runs.
                if err.raw_os_error() == Some(windows_sys::Win32::Foundation::ERROR_NO_DATA as i32)
                {
                    continue;
                }
                return Err(err);
            }
        }

        if state.shutdown.load(Ordering::Acquire) {
            unsafe {
                CloseHandle(handle);
            }
            break;
        }

        let file = unsafe { std::fs::File::from_raw_handle(handle) };
        let st = Arc::clone(&state);
        let ep = endpoint.to_owned();
        std::thread::spawn(move || {
            let _ = handle_client(&st, file, &ep);
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn daemon_compiles_and_executes_real_crate() {
        let tmp =
            std::env::temp_dir().join(format!("cargo_jit_daemon_test_{}", std::process::id()));
        let src_dir = tmp.join("src");
        std::fs::create_dir_all(&src_dir).unwrap();
        std::fs::write(
            tmp.join("Cargo.toml"),
            "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
        )
        .unwrap();
        std::fs::write(
            src_dir.join("main.rs"),
            "fn main() { println!(\"hello-from-jit-daemon\"); }\n#[test] fn it_works() { assert_eq!(2 + 2, 4); }\n",
        )
        .unwrap();

        let state = DaemonState::new(1024 * 1024).unwrap();
        let snap = WorkspaceSnapshot {
            workspace_root: tmp.clone(),
            cwd: tmp.clone(),
            target_dir: tmp.join("target"),
            rustc_path: PathBuf::from(if cfg!(windows) { "rustc.exe" } else { "rustc" }),
            target_triple: format!(
                "{}-{}",
                std::env::consts::ARCH,
                if cfg!(windows) {
                    "pc-windows-msvc"
                } else if cfg!(target_os = "macos") {
                    "apple-darwin"
                } else {
                    "unknown-linux-gnu"
                }
            ),
            hot_crates: vec![CrateUnit {
                name: "demo".into(),
                crate_name: "demo".into(),
                crate_type: "bin".into(),
                manifest_path: tmp.join("Cargo.toml"),
                source_root: tmp.clone(),
                crate_root: src_dir.join("main.rs"),
                is_hot: true,
                edition: "2024".into(),
                rmeta_path: None,
                dylib_path: None,
                rustc_args: vec![],
                env: Default::default(),
                hot_deps: vec![],
                is_primary: true,
            }],
            cold_crates: vec![],
            changed_files: vec![],
            binary_or_test_target: Some("demo".into()),
            target_kind: None,
            args: vec![],
            test_args: vec![],
            env: Default::default(),
            test_filter: None,
            precision_depgraph: true,
            use_cranelift: false,
            features_key: String::new(),
            jit_opt_level: None,
        };

        let mut buf = Vec::new();
        state.handle_snapshot(&snap, false, &mut buf).unwrap();
        let text = String::from_utf8_lossy(&buf);
        assert!(text.contains("hello-from-jit-daemon"), "stdout missing: {text}");

        // Second run should hit clean artifact cache (0ms compile).
        let mut buf2 = Vec::new();
        state.handle_snapshot(&snap, false, &mut buf2).unwrap();
        let text2 = String::from_utf8_lossy(&buf2);
        assert!(text2.contains("\"cache_hits\":1"));

        let mut buf_test = Vec::new();
        state.handle_snapshot(&snap, true, &mut buf_test).unwrap();
        let text_test = String::from_utf8_lossy(&buf_test);
        assert!(text_test.contains("TestSummary"), "test summary missing: {text_test}");

        let run = |snapshot: &WorkspaceSnapshot| {
            let mut events = Vec::new();
            state.handle_snapshot(snapshot, false, &mut events).unwrap();
            String::from_utf8_lossy(&events).into_owned()
        };
        let main = src_dir.join("main.rs");
        let asset = tmp.join("outside src.txt");
        std::fs::write(&asset, "first").unwrap();
        std::fs::write(
            &main,
            r#"fn main() {
            println!("{}:{}", env!("JIT_VALUE"), include_str!("../outside src.txt"));
        }"#,
        )
        .unwrap();
        let mut a = snap.clone();
        a.env = std::env::vars().collect();
        a.env.insert("JIT_VALUE".into(), "alpha".into());
        let mut b = a.clone();
        b.env.insert("JIT_VALUE".into(), "beta".into());
        assert!(run(&a).contains("alpha:first"));
        assert!(run(&b).contains("beta:first"));
        let again = run(&a);
        assert!(again.contains("alpha:first"));
        std::fs::write(src_dir.join("unrelated.rs"), "invalid unused file").unwrap();
        assert!(run(&a).contains(r#""cache_hits":1"#));
        let unit = &mut a.hot_crates[0].clone();
        unit.rustc_args.push("--test".into());
        let report = tmp.join("check.d");
        let nested = src_dir.join("nested");
        std::fs::create_dir_all(&nested).unwrap();
        std::fs::write(nested.join("mod.rs"), "").unwrap();
        std::fs::write(&report, "src/nested/mod.rs:\n").unwrap();
        let started = std::time::SystemTime::now();
        let capture =
            || inputs::Dependencies::capture(&tmp, std::slice::from_ref(&report), started);
        let before = capture().unwrap();
        let competing = std::fs::File::create(src_dir.join("nested.rs")).unwrap();
        competing.set_modified(started + std::time::Duration::from_secs(5)).unwrap();
        assert!(!before.unchanged());
        assert!(capture().is_err());
        drop(competing);
        std::fs::remove_file(src_dir.join("nested.rs")).unwrap();
        std::fs::write(&report, "target: outside\\ src.txt\n\noutside\\ src.txt:\n").unwrap();
        let mut index = inputs::Index::default();
        let validate =
            |index: &mut inputs::Index| index.validate(std::slice::from_ref(unit)).unwrap();
        let first = validate(&mut index);
        let deps =
            inputs::Dependencies::capture(&tmp, &[report], std::time::SystemTime::now()).unwrap();
        index.publish(unit, &first, deps);
        assert_eq!(first.hash(unit, None), validate(&mut index).hash(unit, None));
        #[cfg(unix)]
        let old_time = asset.metadata().unwrap().modified().unwrap();
        std::fs::write(&asset, "other").unwrap();
        #[cfg(unix)]
        std::fs::File::options().write(true).open(&asset).unwrap().set_modified(old_time).unwrap();
        let edited = validate(&mut index);
        assert_ne!(first.hash(unit, None), edited.hash(unit, None));
        // A failed compile never publishes the new generation.
        assert_ne!(edited.hash(unit, None), validate(&mut index).hash(unit, None));
        assert!(run(&a).contains("alpha:other"));
        std::fs::write(&main, "fn main() { syntax error }").unwrap();
        let failed = run(&a);
        assert!(failed.contains(r#""code":101"#) && !failed.contains("alpha:other"));
        std::fs::write(&main, r#"fn main() { println!("recovered"); }"#).unwrap();
        assert!(run(&a).contains("recovered"));
        state.invalidate().unwrap();
        assert!(run(&a).contains(r#""cache_hits":0"#));

        let scan = || state.scan(&a).unwrap().hash(&a.hot_crates[0], None);
        let before = scan();
        let extra = src_dir.join("extra.rs");
        std::fs::write(&extra, "pub fn extra() {}").unwrap();
        assert_ne!(before, scan());
        std::fs::remove_file(extra).unwrap();
        assert_eq!(before, scan());
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&tmp, src_dir.join("cycle")).unwrap();
            assert_eq!(before, scan());
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
