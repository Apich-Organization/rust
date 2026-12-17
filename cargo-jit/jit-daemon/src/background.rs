//! Opt-in preparation in a resident process. Only the owner thread invokes
//! rustc. The mailbox reader never consults cwd or the environment.
use std::io::{self, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use cargo_jit_proto::WorkspaceSnapshot;

use super::{DaemonState, inputs, output};

pub fn trace(snap: &WorkspaceSnapshot, message: std::fmt::Arguments<'_>) {
    trace_env(&snap.env, message)
}

pub fn trace_env(
    env: &std::collections::BTreeMap<String, String>,
    message: std::fmt::Arguments<'_>,
) {
    if let Some(path) = env.get("CARGO_JIT_TRACE")
        && let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path)
    {
        let _ = f.write_all(format!("daemon pid={} {message}\n", std::process::id()).as_bytes());
    }
}

#[derive(Default)]
pub struct Watch {
    paths: Vec<PathBuf>,
    seen: u64,
    pending: Option<Instant>,
    #[cfg(any(target_os = "linux", target_os = "macos", windows))]
    wake: super::wake::Wake,
}

pub struct Preparation<'a> {
    watch: &'a Watch,
    queued: &'a (dyn Fn() -> bool + Sync),
}

impl Preparation<'_> {
    pub fn superseded(&self) -> bool {
        self.watch.seen != self.watch.revision()
    }

    // The driver owns process-wide cwd and env. The monitor only stats
    // absolute watch paths, and is always joined before releasing the driver.
    pub fn interruptible<T>(&self, cancel: extern "C" fn(u8), invoke: impl FnOnce() -> T) -> T {
        struct Reset(extern "C" fn(u8));
        impl Drop for Reset {
            fn drop(&mut self) {
                (self.0)(0);
            }
        }
        let _reset = Reset(cancel);
        let paths = &self.watch.paths;
        let seen = self.watch.seen;
        std::thread::scope(|scope| {
            let (done, rx) = std::sync::mpsc::channel::<()>();
            scope.spawn(move || {
                while let Err(std::sync::mpsc::RecvTimeoutError::Timeout) =
                    rx.recv_timeout(Duration::from_millis(40))
                {
                    if Watch::digest(paths) != seen {
                        cancel(1);
                        break;
                    }
                }
            });
            let value = invoke();
            drop(done);
            value
        })
    }

    pub fn checkpoint(&self) -> Result<(), String> {
        if (self.queued)() || self.superseded() {
            Err("background request superseded".into())
        } else {
            Ok(())
        }
    }
}

impl Watch {
    pub fn reset(&mut self, state: &DaemonState, snap: &WorkspaceSnapshot, foreground: bool) {
        self.paths = state.inputs.lock().unwrap().watch_paths(&snap.hot_crates, &self.paths);
        #[cfg(any(target_os = "linux", target_os = "macos", windows))]
        self.wake.arm(&self.paths);
        self.seen = self.revision();
        let index = state.inputs.lock().unwrap();
        // Retry an unrecorded foreground build once. Permanently unreadable
        // dep-info must not put an idle worker in a compilation loop.
        self.pending = ((foreground && index.capture_failed)
            || index.changed_since_capture(&snap.hot_crates))
        .then(Instant::now);
    }

    #[cfg(windows)]
    pub fn wait(&mut self, mailbox: &super::wake::Mailbox) -> io::Result<bool> {
        self.wake.wait(mailbox, self.delay())
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    pub fn wait(&mut self, input: &io::BufReader<std::fs::File>) -> io::Result<bool> {
        self.wake.wait(input, self.delay(), &self.paths)
    }

    pub fn delay(&self) -> Option<Duration> {
        self.pending.map(|at| Duration::from_millis(50).saturating_sub(at.elapsed()))
    }

    fn revision(&self) -> u64 {
        Self::digest(&self.paths)
    }

    fn digest(paths: &[PathBuf]) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::hash::DefaultHasher::new();
        for path in paths {
            inputs::artifact(path).ok().hash(&mut h);
        }
        h.finish()
    }

    // Require two consecutive observations of a revision. A failed build
    // stays quiet until another edit. Never infer freshness from this hint.
    pub fn poll(
        &mut self,
        state: &DaemonState,
        snap: &WorkspaceSnapshot,
        test: bool,
        queued: &(dyn Fn() -> bool + Sync),
    ) {
        let now = self.revision();
        if self.seen != now {
            self.pending = Some(Instant::now());
            self.seen = now;
            return;
        }
        if !self.delay().is_some_and(|delay| delay.is_zero()) || queued() {
            return;
        }
        self.pending = None;
        let start = Instant::now();
        trace(snap, format_args!("prepare_start"));
        let job = Preparation { watch: self, queued };
        let result = output::forward(&mut io::sink(), |tx| {
            state.run_cranelift_resident(snap, test, tx, Some(&job))
        });
        let success = matches!(result, Ok(Ok(ref r)) if r.exit_code == 0 && !r.invalidated);
        let superseded = job.superseded();
        if success && !superseded {
            self.reset(state, snap, false);
        }
        trace(
            snap,
            format_args!(
                "prepare_done success={success} superseded={superseded} ms={}",
                start.elapsed().as_millis()
            ),
        );
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU8, Ordering};

    use super::*;

    #[test]
    fn cancellation_is_scoped_to_the_superseded_build() {
        static CANCEL: AtomicU8 = AtomicU8::new(0);
        extern "C" fn signal(value: u8) {
            CANCEL.store(value, Ordering::Release);
        }
        let path = std::env::temp_dir().join(format!("jit-cancel-{}", std::process::id()));
        std::fs::write(&path, "first").unwrap();
        let mut watch = Watch { paths: vec![path.clone()], ..Watch::default() };
        watch.seen = watch.revision();
        let job = Preparation { watch: &watch, queued: &|| false };
        job.interruptible(signal, || {
            assert_eq!(CANCEL.load(Ordering::Acquire), 0);
            std::fs::write(&path, "new revision").unwrap();
            let start = Instant::now();
            while CANCEL.load(Ordering::Acquire) == 0 {
                assert!(start.elapsed() < Duration::from_secs(5));
                std::thread::sleep(Duration::from_millis(5));
            }
        });
        assert!(job.superseded());
        assert_eq!(CANCEL.load(Ordering::Acquire), 0);
        std::fs::remove_file(path).unwrap();
    }
}
