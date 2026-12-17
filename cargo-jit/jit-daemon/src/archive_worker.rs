//! One rustc driver per process. Keep process globals fixed for its lifetime.
//! A lease is recyclable only after the terminal frame and the entire read set
//! have been consumed. Cancellation kills the process, never replays a job.
use std::ffi::{CString, OsString};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use cargo_jit_proto::{DaemonEvent, read_frame, write_frame};

use super::{ResidentDriver, output, platform, redirect_stdio_pipes, workers};

pub fn serve(native: bool) -> io::Result<()> {
    #[cfg(target_os = "linux")]
    if !native {
        rustix::process::set_parent_process_death_signal(Some(rustix::process::Signal::Kill))?;
    }
    let (mut input, mut out) = workers::channels()?;
    let rustc = std::env::args_os().nth(2).ok_or_else(|| io::Error::other("missing rustc"))?;
    let saved = ["CARGO_JIT_QUIET", "CARGO_JIT_RESIDENT", "RUST_MIN_STACK", "RUSTC_BOOTSTRAP"]
        .map(|k| (k, std::env::var_os(k)));
    let driver = ResidentDriver::load_for_rustc(Path::new(&rustc)).map_err(io::Error::other)?;
    // SAFETY: single-threaded startup. Archive compilation must link its
    // output, so it cannot inherit the primary driver's resident-only flags.
    unsafe {
        if native {
            let enable = driver
                ._lib
                .get::<extern "C" fn()>(b"rustc_jit_enable_cargo_mode\0")
                .map_err(io::Error::other)?;
            enable();
        } else {
            std::env::set_var("CARGO_JIT_ARCHIVE_RUSTC", &rustc);
        }
        for (k, v) in saved {
            if let Some(v) = v { std::env::set_var(k, v) } else { std::env::remove_var(k) }
        }
        if let Some(original) = std::env::args_os().nth(3) {
            std::env::set_var("GLIBC_TUNABLES", original)
        } else {
            std::env::remove_var("GLIBC_TUNABLES")
        }
    }
    if native {
        // Linux PDEATHSIG follows the spawning thread, which exits at the
        // end of each Cargo connection. Watch the coordinator pipe instead.
        #[cfg(target_os = "linux")]
        {
            use rustix::event::{PollFd, PollFlags, poll};
            let owner = input.try_clone()?;
            std::thread::spawn(move || {
                let mut fds = [PollFd::new(&owner, PollFlags::empty())];
                while poll(&mut fds, -1) == Err(rustix::io::Errno::INTR) {}
                std::process::exit(1);
            });
        }
        write_frame(&mut out, &true)?;
    }
    while let Some(args) = read_frame::<_, Vec<String>>(&mut input)? {
        let cstrings = args.into_iter().map(CString::new).collect::<Result<Vec<_>, _>>()?;
        let ptrs: Vec<_> = cstrings.iter().map(|s| s.as_ptr()).collect();
        let (_, _, code) = output::forward(&mut out, |tx| {
            // SAFETY: this process runs one compiler at a time. The argv
            // pointers are backed by cstrings until the synchronous return.
            redirect_stdio_pipes(Some(tx), || unsafe { (driver.invoke)(ptrs.len(), ptrs.as_ptr()) })
        })?;
        write_frame(&mut out, &DaemonEvent::ExitCode { code, invalidated_by_borrowck: false })?;
        if code != 0 {
            break;
        }
    }
    Ok(())
}

#[derive(PartialEq)]
struct Key {
    rustc: PathBuf,
    cwd: PathBuf,
    env: Vec<(OsString, OsString)>,
    archive: Option<String>,
    config: u64,
}

struct Compiler {
    child: Child,
    key: Option<Key>,
    idle_since: Instant,
}

impl Drop for Compiler {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[derive(Default, Clone)]
pub struct Pool(Arc<Mutex<Vec<Compiler>>>);

impl Pool {
    pub fn clear(&self) {
        let retired = std::mem::take(&mut *self.0.lock().unwrap());
        drop(retired);
    }

    pub fn trim(&self, budget: Option<usize>, timeout: Option<Duration>) {
        loop {
            let over = budget.is_some_and(|bytes| self.rss() > bytes);
            let mut idle = self.0.lock().unwrap();
            if !idle.first().is_some_and(|worker| {
                over || timeout.is_some_and(|age| worker.idle_since.elapsed() >= age)
            }) {
                break;
            }
            let retired = idle.remove(0);
            drop(idle);
            drop(retired);
        }
    }
    pub fn rss(&self) -> usize {
        self.0.lock().unwrap().iter().filter_map(|c| platform::rss(c.child.id())).sum()
    }

    pub fn start(
        &self,
        cmd: Command,
        name: &str,
        config: u64,
        limit: usize,
        active: usize,
    ) -> io::Result<(Lease, Stream, bool)> {
        self.acquire(cmd, Some(name), config, limit, active, || Ok(()))
    }

    fn acquire(
        &self,
        cmd: Command,
        archive: Option<&str>,
        config: u64,
        limit: usize,
        active: usize,
        ready: impl FnOnce() -> io::Result<()>,
    ) -> io::Result<(Lease, Stream, bool)> {
        let plain = |mut cmd: Command| -> io::Result<_> {
            if archive.is_none() {
                return Err(io::ErrorKind::Unsupported.into());
            }
            let mut child =
                cmd.stdin(Stdio::null()).stderr(Stdio::piped()).stdout(Stdio::null()).spawn()?;
            let stream = Stream::Single(child.stderr.take().unwrap());
            Ok((
                Lease {
                    compiler: Compiler { child, key: None, idle_since: Instant::now() },
                    pool: self.clone(),
                    limit: 0,
                },
                stream,
                false,
            ))
        };
        let rustc = PathBuf::from(cmd.get_program());
        let mut magic = [0; 4];
        if limit == 0
            || !rustc.is_absolute()
            || cmd.get_args().any(|a| a.to_str().is_none())
            || std::fs::File::open(&rustc).and_then(|mut f| f.read_exact(&mut magic)).is_err()
            || !platform::native_binary(magic)
        {
            return plain(cmd);
        }
        let key = Key {
            rustc,
            cwd: cmd.get_current_dir().unwrap().to_owned(),
            archive: archive.map(str::to_owned),
            config,
            env: cmd.get_envs().filter_map(|(k, v)| Some((k.to_owned(), v?.to_owned()))).collect(),
        };
        let mut idle = self.0.lock().unwrap();
        let cached = idle.iter().position(|c| c.key.as_ref() == Some(&key)).map(|i| idle.remove(i));
        let cached = if let Some(mut c) = cached
            && c.child.try_wait()?.is_none()
        {
            Some(c)
        } else {
            None
        };
        let reused = cached.is_some();
        let mut compiler = if let Some(c) = cached {
            drop(idle);
            c
        } else {
            let retired =
                (!idle.is_empty() && idle.len() + active >= limit).then(|| idle.remove(0));
            drop(idle);
            drop(retired);
            let child = Command::new(platform::daemon_image()?)
                .arg(if archive.is_some() { "--archive-worker" } else { "--cargo-worker" })
                .arg(&key.rustc)
                .args(
                    cmd.get_envs()
                        .filter_map(|(k, v)| (k == "GLIBC_TUNABLES").then_some(v).flatten()),
                )
                .current_dir(&key.cwd)
                .env_clear()
                .envs(key.env.iter().map(|(k, v)| (k, v)))
                // Keep the bootstrap driver's static TLS allowance from Cargo.
                .envs(std::env::var_os("GLIBC_TUNABLES").map(|v| ("GLIBC_TUNABLES", v)))
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()?;
            Compiler { child, key: Some(key), idle_since: Instant::now() }
        };
        if archive.is_none()
            && !reused
            && read_frame::<_, bool>(compiler.child.stdout.as_mut().unwrap())? != Some(true)
        {
            return Err(io::ErrorKind::Unsupported.into());
        }
        let args = std::iter::once("rustc")
            .chain(cmd.get_args().map(|s| s.to_str().unwrap()))
            .collect::<Vec<_>>();
        ready()?;
        write_frame(compiler.child.stdin.as_mut().unwrap(), &args)?;
        let stream =
            Stream::Persistent(compiler.child.stdout.take().unwrap(), io::Cursor::default(), None);
        Ok((Lease { compiler, pool: self.clone(), limit }, stream, reused))
    }
}

pub struct Lease {
    compiler: Compiler,
    pool: Pool,
    limit: usize,
}
impl Lease {
    pub fn id(&self) -> u32 {
        self.compiler.child.id()
    }
    pub fn kill(&mut self) {
        let _ = self.compiler.child.kill();
    }
    pub fn check(&mut self, stream: Stream, diagnostics: &str) -> Result<(), String> {
        match stream {
            Stream::Single(_) => {
                let status = self.compiler.child.wait().map_err(|e| e.to_string())?;
                if !status.success() {
                    return Err(format!("hot compiler exited with {status}: {diagnostics}"));
                }
            }
            Stream::Persistent(pipe, _, Some(0)) => {
                self.compiler.child.stdout = Some(pipe);
            }
            Stream::Persistent(_, _, code) => {
                return Err(format!("hot compiler failed ({code:?}): {diagnostics}"));
            }
        }
        Ok(())
    }
    pub fn recycle(mut self) {
        if self.compiler.key.is_none() {
            return;
        }
        let mut idle = self.pool.0.lock().unwrap();
        let retired = (idle.len() >= self.limit).then(|| idle.remove(0));
        self.compiler.idle_since = Instant::now();
        idle.push(self.compiler);
        drop(idle);
        drop(retired);
    }
}

pub enum Stream {
    Single(std::process::ChildStderr),
    Persistent(ChildStdout, io::Cursor<Vec<u8>>, Option<i32>),
}
impl Read for Stream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let Self::Persistent(pipe, pending, code) = self else {
            let Self::Single(stderr) = self else { unreachable!() };
            return stderr.read(buf);
        };
        loop {
            let n = pending.read(buf)?;
            if n > 0 || code.is_some() || buf.is_empty() {
                return Ok(n);
            }
            match read_frame(pipe)? {
                Some(DaemonEvent::Stderr { data }) => *pending = io::Cursor::new(data.into_bytes()),
                Some(DaemonEvent::Stdout { .. }) => {}
                Some(DaemonEvent::ExitCode { code: c, .. }) => *code = Some(c),
                _ => return Err(io::Error::other("archive worker disconnected before completion")),
            }
        }
    }
}

// Cranelift invokes current_exe as rustc to assemble global assembly. In a
// resident process that points at the daemon. Only forward this private
// invocation, with its original stdin, stderr and exit status.
pub fn forward_assembler() {
    #[cfg(unix)]
    use std::os::unix::process::CommandExt;
    let Some(rustc) = std::env::var_os("CARGO_JIT_ARCHIVE_RUSTC") else { return };
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() == 12
        && args[0] == "--target"
        && args[2] == "--crate-type"
        && args[3] == "staticlib"
        && args[4] == "--emit"
        && args[5] == "obj"
        && args[6] == "-o"
        && args[8] == "-"
        && args[9] == "-Abad_asm_style"
        && args[10] == "-Zcodegen-backend=llvm"
        && args[11] == "-Zunstable-options"
    {
        let mut cmd = Command::new(rustc);
        cmd.args(args).env_remove("CARGO_JIT_ARCHIVE_RUSTC");
        #[cfg(unix)]
        let err = cmd.exec();
        #[cfg(windows)]
        let err = match cmd.status() {
            Ok(status) => std::process::exit(status.code().unwrap_or(1)),
            Err(err) => err,
        };
        eprintln!("archive assembler: {err}");
        std::process::exit(1)
    }
}

impl Pool {
    /// Cargo supplies jobserver admission. Cap only the idle processes, and
    /// discard a lease if either end disconnects before the terminal frame.
    pub fn compile(
        &self,
        rustc: PathBuf,
        cwd: PathBuf,
        args: Vec<String>,
        env: std::collections::BTreeMap<String, String>,
        writer: &mut io::BufWriter<platform::Client>,
    ) -> io::Result<()> {
        let Ok(driver) = ResidentDriver::driver_path(&rustc) else {
            return write_frame(writer, &false);
        };
        let Some(root) = rustc.parent().and_then(Path::parent) else {
            return write_frame(writer, &false);
        };
        let config = super::fingerprint((
            super::inputs::artifact(&rustc)?,
            super::inputs::compiler_id(&driver),
            &args,
        ));
        let mut cmd = Command::new(&rustc);
        cmd.current_dir(cwd).env_clear().envs(&env).args(args).arg("--sysroot").arg(root);
        let limit = std::thread::available_parallelism().map_or(2, |n| n.get().min(4));
        let mut accepted = false;
        let result = self.acquire(cmd, None, config, limit, 0, || {
            // Commit before sending argv. A broken pipe after this point
            // cannot be treated as permission to run the same job twice.
            accepted = true;
            write_frame(writer, &true)
        });
        if !accepted {
            return write_frame(writer, &false);
        }
        let (mut lease, Stream::Persistent(mut pipe, _, _), reused) = result? else {
            return Err(io::ErrorKind::InvalidData.into());
        };
        super::background::trace_env(
            &env,
            format_args!("native pid={} reused={reused}", lease.id()),
        );
        let mut frame = cargo_jit_proto::Frame::default();
        loop {
            platform::wait_output(&pipe, writer.get_ref())?;
            if !frame.receive(&mut pipe)? {
                return Err(io::ErrorKind::UnexpectedEof.into());
            }
            frame.send(writer)?;
            if let Some(DaemonEvent::ExitCode { code, .. }) = frame.control()? {
                if code == 0 {
                    lease.compiler.child.stdout = Some(pipe);
                    lease.recycle();
                }
                return Ok(());
            }
        }
    }
}
