//! Client library for connecting to `jit-daemon` over Unix Domain Socket
//! (Unix) or Named Pipe (Windows), auto-spawning the daemon if needed.

use std::io::{self, Read, Write};
#[cfg(unix)]
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use cargo_jit_proto::{
    ClientRequest, DaemonEvent, DaemonStatus, default_endpoint_for_workspace, read_frame,
    write_frame,
};

pub struct IpcStream {
    #[cfg(unix)]
    inner: UnixStream,
    #[cfg(windows)]
    inner: std::fs::File,
}

impl Read for IpcStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.inner.read(buf)
    }
}

impl Write for IpcStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.inner.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

pub struct DaemonClient {
    endpoint: String,
    stream: IpcStream,
}

impl DaemonClient {
    pub fn connect(endpoint: impl Into<String>) -> io::Result<Self> {
        let endpoint = endpoint.into();
        let stream = connect_raw(&endpoint)?;
        Ok(Self { endpoint, stream })
    }

    pub fn connect_or_spawn(workspace_root: &Path, daemon_bin: Option<&Path>) -> io::Result<Self> {
        let endpoint = default_endpoint_for_workspace(workspace_root);
        if let Ok(client) = Self::connect(&endpoint) {
            return Ok(client);
        }

        let bin = resolve_daemon_bin(daemon_bin);
        let mut cmd = Command::new(&bin);
        cmd.arg("--endpoint")
            .arg(&endpoint)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const DETACHED_PROCESS: u32 = 0x00000008;
            const CREATE_NEW_PROCESS_GROUP: u32 = 0x00000200;
            cmd.creation_flags(DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP);
        }

        cmd.spawn().map_err(|e| {
            io::Error::new(e.kind(), format!("failed to spawn jit-daemon ({}): {e}", bin.display()))
        })?;

        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if let Ok(client) = Self::connect(&endpoint) {
                return Ok(client);
            }
            if Instant::now() >= deadline {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    format!("timed out waiting for jit-daemon at {endpoint}"),
                ));
            }
            std::thread::sleep(Duration::from_millis(25));
        }
    }

    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    pub fn send(&mut self, req: &ClientRequest) -> io::Result<()> {
        write_frame(&mut self.stream, req)
    }

    pub fn recv(&mut self) -> io::Result<Option<DaemonEvent>> {
        read_frame(&mut self.stream)
    }

    pub fn query_status(&mut self) -> io::Result<DaemonStatus> {
        self.send(&ClientRequest::Status)?;
        match self.recv()? {
            Some(DaemonEvent::Status(s)) => Ok(s),
            Some(DaemonEvent::Error { message }) => Err(io::Error::other(message)),
            other => Err(io::Error::other(format!("unexpected status response: {other:?}"))),
        }
    }

    /// Streams execution events to the caller's stdout/stderr and returns the
    /// final process exit code (non-zero if async borrowck invalidated the run).
    pub fn stream_until_exit(&mut self, req: &ClientRequest) -> io::Result<i32> {
        self.send(req)?;
        let mut exit_code = 0;
        let mut invalidated = false;
        while let Some(ev) = self.recv()? {
            match ev {
                DaemonEvent::Stdout { data } => {
                    let mut out = io::stdout().lock();
                    let _ = out.write_all(data.as_bytes());
                    let _ = out.flush();
                }
                DaemonEvent::Stderr { data } => {
                    let mut err = io::stderr().lock();
                    let _ = err.write_all(data.as_bytes());
                    let _ = err.flush();
                }
                DaemonEvent::Diagnostic { message, is_error } => {
                    let prefix = if is_error { "error" } else { "warning" };
                    eprintln!("[cargo-jit {prefix}] {message}");
                }
                DaemonEvent::AsyncBorrowckWarning { diagnostics } => {
                    invalidated = true;
                    for d in diagnostics {
                        eprintln!("[cargo-jit async-borrowck] {d}");
                    }
                    eprintln!("[cargo-jit] run invalidated by background borrowck error");
                }
                DaemonEvent::TestSummary(summary) => {
                    println!(
                        "[cargo-jit] tests: {} passed, {} failed, {} skipped (clean) [isolation: {}]",
                        summary.passed,
                        summary.failed,
                        summary.skipped_clean,
                        summary.isolation_mode
                    );
                }
                DaemonEvent::CompileMetrics(m) => {
                    eprintln!(
                        "[cargo-jit] frontend={}ms jit={}ms exec={}ms tier0={} tier1={} poly={} mono_fallback={} cache_hits={}",
                        m.frontend_ms,
                        m.jit_ms,
                        m.exec_ms,
                        m.tier0_functions,
                        m.tier1_functions,
                        m.poly_functions,
                        m.mono_fallback_functions,
                        m.cache_hits
                    );
                }
                DaemonEvent::Status(s) => {
                    println!("{s:?}");
                }
                DaemonEvent::ExitCode { code, invalidated_by_borrowck } => {
                    exit_code = code;
                    invalidated |= invalidated_by_borrowck;
                    break;
                }
                DaemonEvent::Error { message } => {
                    eprintln!("[cargo-jit error] {message}");
                    exit_code = 1;
                    break;
                }
            }
        }
        if invalidated && exit_code == 0 {
            exit_code = 101;
        }
        Ok(exit_code)
    }
}

fn resolve_daemon_bin(explicit: Option<&Path>) -> PathBuf {
    if let Some(p) = explicit {
        return p.to_path_buf();
    }
    if let Ok(env_bin) = std::env::var("CARGO_JIT_DAEMON") {
        return PathBuf::from(env_bin);
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let exe_name = if cfg!(windows) { "jit-daemon.exe" } else { "jit-daemon" };
        let sibling = dir.join(exe_name);
        if sibling.exists() {
            return sibling;
        }
    }
    PathBuf::from(if cfg!(windows) { "jit-daemon.exe" } else { "jit-daemon" })
}

#[cfg(unix)]
fn connect_raw(endpoint: &str) -> io::Result<IpcStream> {
    let inner = UnixStream::connect(endpoint)?;
    Ok(IpcStream { inner })
}

#[cfg(windows)]
fn connect_raw(endpoint: &str) -> io::Result<IpcStream> {
    use std::fs::OpenOptions;
    use std::os::windows::ffi::OsStrExt;

    const ERROR_PIPE_BUSY: i32 = 231;
    unsafe extern "system" {
        fn WaitNamedPipeW(name: *const u16, timeout_ms: u32) -> i32;
    }

    for attempt in 0..8 {
        match OpenOptions::new().read(true).write(true).open(endpoint) {
            Ok(inner) => return Ok(IpcStream { inner }),
            Err(err) if err.raw_os_error() == Some(ERROR_PIPE_BUSY) && attempt < 7 => {
                let wide: Vec<u16> = std::ffi::OsStr::new(endpoint)
                    .encode_wide()
                    .chain(std::iter::once(0))
                    .collect();
                unsafe {
                    WaitNamedPipeW(wide.as_ptr(), 250);
                }
            }
            Err(err) => return Err(err),
        }
    }
    let inner = OpenOptions::new().read(true).write(true).open(endpoint)?;
    Ok(IpcStream { inner })
}
