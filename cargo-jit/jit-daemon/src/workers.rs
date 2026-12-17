//! Each compiler owns its process globals and a private incremental directory.
//! Only the coordinator accepts connections. Never replay a request after a
//! worker dies: the program might already have performed external side effects.
use std::io::{self, BufReader, Write};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use cargo_jit_proto::{DaemonEvent, Frame, WorkspaceSnapshot, read_frame, write_frame};

use super::{DaemonState, background, fingerprint, inputs, scheduler, select_primary_hot_crate};

struct Worker {
    child: Child,
    events: BufReader<ChildStdout>,
    compiler: u64,
    affinity: u64,
    graph: bool,
    previous: Option<Box<WorkspaceSnapshot>>,
    idle_since: Instant,
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        #[cfg(target_os = "linux")]
        let _ = std::thread::Builder::new().name("jit-reap".into()).spawn(super::scratch::reap);
    }
}

impl Worker {
    fn start(compiler: u64, affinity: u64, graph: bool) -> io::Result<Self> {
        // On Linux current_exe() resolves to a path ending in " (deleted)"
        // after a rebuild. Exec the live image to keep both ends of the
        // private protocol on the same version throughout the pool lifetime.
        let image = super::platform::daemon_image()?;
        let mut child = Command::new(image)
            .arg("--resident-worker")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let events = BufReader::new(child.stdout.take().unwrap());
        Ok(Self {
            child,
            events,
            compiler,
            affinity,
            graph,
            previous: None,
            idle_since: Instant::now(),
        })
    }
}

struct Slot {
    index: usize,
    affinity: Option<u64>,
    ticket: usize,
    worker: Option<Worker>,
}

pub struct Pool {
    idle: Mutex<Vec<Slot>>,
    ready: Condvar,
    sequence: AtomicUsize,
    rss: Vec<AtomicUsize>,
}

struct Lease<'a> {
    pool: &'a Pool,
    slot: Option<Slot>,
    consecutive: bool,
}

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        let slot = self.slot.take().unwrap();
        if slot.worker.is_none() {
            self.pool.rss[slot.index].store(0, Ordering::Relaxed);
        }
        // An older request may finish *after* a newer revision has run.
        // Preserve admission order so that the next request stays warm.
        let mut idle = self.pool.idle.lock().unwrap();
        let pos = idle.partition_point(|s| s.ticket <= slot.ticket);
        idle.insert(pos, slot);
        self.pool.ready.notify_one();
    }
}

impl Pool {
    pub fn new(count: usize) -> Self {
        let slots = (0..count)
            .map(|index| Slot { index, affinity: None, ticket: 0, worker: None })
            .collect();
        Self {
            idle: Mutex::new(slots),
            ready: Condvar::new(),
            sequence: AtomicUsize::new(0),
            rss: (0..count).map(|_| AtomicUsize::new(0)).collect(),
        }
    }

    pub fn rss(&self) -> usize {
        self.rss.iter().map(|n| n.load(Ordering::Relaxed)).sum()
    }

    // The coordinator holds its exclusive invalidation gate. All leases have
    // returned, including those whose clients disconnected during execution.
    pub fn invalidate(&self) {
        let mut slots = self.idle.lock().unwrap();
        for slot in slots.iter_mut() {
            slot.worker = None;
            slot.affinity = None;
            self.rss[slot.index].store(0, Ordering::Relaxed);
        }
    }

    fn acquire(&self, affinity: u64) -> Lease<'_> {
        let mut idle = self.ready.wait_while(self.idle.lock().unwrap(), |v| v.is_empty()).unwrap();
        // Prefer a warm compiler, then an unused slot, then the least recently
        // used compiler. A busy target can spill over to another process.
        let position = idle
            .iter()
            .rposition(|s| s.affinity == Some(affinity))
            .or_else(|| idle.iter().position(|s| s.worker.is_none()))
            .unwrap_or(0);
        let mut slot = idle.remove(position);
        let previous = self.sequence.fetch_add(1, Ordering::Relaxed);
        // Only consecutive requests to this compiler may consume its proof
        // of a passing suite. Another worker may since have observed failures.
        let consecutive = slot.ticket == previous && slot.affinity == Some(affinity);
        slot.affinity = Some(affinity);
        slot.ticket = previous + 1;
        Lease { pool: self, slot: Some(slot), consecutive }
    }

    pub fn dispatch(
        &self,
        snap: &WorkspaceSnapshot,
        test: bool,
        out: &mut impl Write,
    ) -> io::Result<()> {
        let target = select_primary_hot_crate(snap).map(|u| &u.crate_root);
        let affinity = fingerprint((
            target,
            test,
            &snap.target_dir,
            &snap.features_key,
            &snap.target_triple,
            &snap.env,
            &snap.jit_opt_level,
            snap.hot_crates
                .iter()
                .map(|u| {
                    (
                        &u.crate_root,
                        &u.rustc_args,
                        &u.env,
                        &u.hot_deps,
                        u.is_primary,
                        &u.crate_type,
                        &u.crate_name,
                    )
                })
                .collect::<Vec<_>>(),
        ));
        let start = Instant::now();
        let mut lease = self.acquire(affinity);
        let queue_us = start.elapsed().as_micros();
        let slot = lease.slot.as_mut().unwrap();
        // The launcher often stays unchanged when the driver or Cranelift
        // is rebuilt. Loaded libraries cannot be safely replaced in place.
        let driver = super::ResidentDriver::driver_path(&snap.rustc_path).ok();
        let compiler = fingerprint((
            &snap.rustc_path,
            inputs::artifact(&snap.rustc_path).ok(),
            driver.as_deref().map(inputs::compiler_id),
        ));
        if let Some(worker) = &mut slot.worker
            && (worker.compiler != compiler || worker.child.try_wait()?.is_some())
        {
            slot.worker = None;
        }
        // A loaded module can hold raw addresses into its dependencies.
        // Re-evaluate on affinity changes and isolate a strategy change in a
        // new process, before sending any request to the old one.
        let plan = slot
            .worker
            .as_ref()
            .is_none_or(|w| w.affinity != affinity)
            .then(|| scheduler::Scheduler::plan(snap, slot.index));
        if let Some((graph, _)) = &plan
            && slot.worker.as_ref().is_some_and(|w| w.graph != *graph)
        {
            slot.worker = None;
        }
        let mut worker = match slot.worker.take() {
            Some(worker) => worker,
            None => Worker::start(compiler, affinity, plan.as_ref().unwrap().0)?,
        };
        // Both sides retain the previous full snapshot for the lifetime of
        // this pipe. Equality is exact, including compiler args and environment.
        worker.affinity = affinity;
        let same = worker.previous.as_deref() == Some(snap);
        write_frame(
            worker.child.stdin.as_mut().unwrap(),
            &(slot.index, test, lease.consecutive, plan, (!same).then_some(snap)),
        )?;
        if !same {
            worker.previous = Some(Box::new(snap.clone()));
        }
        background::trace(
            snap,
            format_args!(
                "dispatch slot={} queue_us={queue_us} snapshot_reused={same} dispatch_us={}",
                slot.index,
                start.elapsed().as_micros()
            ),
        );
        let mut output = Ok(());
        let mut frame = Frame::default();
        loop {
            if !frame.receive(&mut worker.events)? {
                return Err(io::Error::other("resident compiler exited without a result"));
            }
            let event = frame.control()?;
            if let Some(DaemonEvent::CompileMetrics(metrics)) = &event {
                self.rss[slot.index].store(metrics.hot_arena_bytes, Ordering::Relaxed);
            }
            // Drain through the terminal event even when the caller goes away.
            if matches!(&event, Some(DaemonEvent::ExitCode { .. })) {
                // A client may immediately submit another request on completion.
                worker.idle_since = Instant::now();
                slot.worker = Some(worker);
                drop(lease);
                output?;
                return frame.send(out);
            }
            if output.is_ok() {
                output = frame.send(out);
            }
        }
    }
}

// Detach the protocol pipes from standard I/O before loading any compiler
// plugin. User programs must neither consume requests nor corrupt framing.
#[cfg(unix)]
pub(super) fn channels() -> io::Result<(std::fs::File, std::fs::File)> {
    use std::os::fd::{AsFd, AsRawFd};
    let input = io::stdin().as_fd().try_clone_to_owned()?;
    let output = io::stdout().as_fd().try_clone_to_owned()?;
    let null = std::fs::File::options().read(true).write(true).open("/dev/null")?;
    unsafe extern "C" {
        fn dup2(from: i32, to: i32) -> i32;
    }
    for fd in [0, 1] {
        // SAFETY: single-threaded startup, owned protocol descriptors above.
        if unsafe { dup2(null.as_raw_fd(), fd) } < 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok((input.into(), output.into()))
}

#[cfg(windows)]
pub(super) fn channels() -> io::Result<(std::fs::File, std::fs::File)> {
    use std::os::windows::io::{AsHandle, IntoRawHandle};
    let input = io::stdin().as_handle().try_clone_to_owned()?;
    let output = io::stdout().as_handle().try_clone_to_owned()?;
    unsafe extern "system" {
        fn SetStdHandle(id: u32, handle: *mut std::ffi::c_void) -> i32;
    }
    for id in [-10i32, -11] {
        let null = std::fs::File::options().read(true).write(true).open("NUL")?;
        // SAFETY: transfer ownership to the process for the worker lifetime.
        if unsafe { SetStdHandle(id as u32, null.into_raw_handle()) } == 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok((input.into(), output.into()))
}

type Request = (usize, bool, bool, Option<(bool, scheduler::Samples)>, Option<WorkspaceSnapshot>);

pub fn serve(mut state: DaemonState) -> io::Result<()> {
    let (input, mut output) = channels()?;
    let mut input = BufReader::new(input);
    let watching = std::env::var("CARGO_JIT_WATCH").as_deref() == Ok("1");
    let mut watch = background::Watch::default();
    let mut previous: Option<WorkspaceSnapshot> = None;
    let mut last_test = false;
    #[cfg(windows)]
    let mailbox = Arc::new(super::wake::Mailbox::new()?);
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    let (rx, queued) = {
        let queued = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let reader = Arc::clone(&queued);
        #[cfg(windows)]
        let event = Arc::clone(&mailbox);
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        std::thread::spawn(move || {
            while let Ok(Some(message)) = read_frame::<_, Request>(&mut input) {
                reader.store(true, Ordering::Release);
                if tx.send(message).is_err() {
                    break;
                }
                #[cfg(windows)]
                event.notify();
            }
            reader.store(true, Ordering::Release);
            drop(tx);
            #[cfg(windows)]
            event.notify();
        });
        (rx, queued)
    };
    loop {
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        let request = {
            if watching
                && let Some(snap) = &previous
                && !watch.wait(&input)?
            {
                watch.poll(&state, snap, last_test, &|| super::wake::Wake::request(&input));
                continue;
            }
            let Some(request) = read_frame::<_, Request>(&mut input)? else { return Ok(()) };
            request
        };
        #[cfg(windows)]
        let request = {
            if watching && !watch.wait(&mailbox)? {
                if let Some(snap) = &previous {
                    watch.poll(&state, snap, last_test, &|| queued.load(Ordering::Acquire));
                }
                continue;
            }
            let Ok(request) = rx.recv() else { return Ok(()) };
            queued.store(false, Ordering::Release);
            request
        };
        #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
        let request = {
            use std::sync::mpsc::RecvTimeoutError;
            let request = if watching && let Some(snap) = &previous {
                match rx.recv_timeout(watch.delay().unwrap_or(Duration::from_millis(250))) {
                    Ok(request) => request,
                    Err(RecvTimeoutError::Disconnected) => return Ok(()),
                    Err(RecvTimeoutError::Timeout) => {
                        watch.poll(&state, snap, last_test, &|| queued.load(Ordering::Acquire));
                        continue;
                    }
                }
            } else {
                let Ok(request) = rx.recv() else { return Ok(()) };
                request
            };
            queued.store(false, Ordering::Release);
            request
        };
        let (index, test, consecutive, plan, update) = request;
        if let Some(mut snapshot) = update {
            state.worker_index = index;
            snapshot.use_cranelift = true;
            watch = background::Watch::default();
            previous = Some(snapshot);
        }
        let snapshot =
            previous.as_mut().ok_or_else(|| io::Error::other("missing initial snapshot"))?;
        if let Some((graph, samples)) = plan {
            state.scheduler.lock().unwrap().install(snapshot, index, graph, samples);
        }
        let precision = snapshot.precision_depgraph;
        snapshot.precision_depgraph &= consecutive;
        state.handle_snapshot(snapshot, test, &mut output)?;
        snapshot.precision_depgraph = precision;
        if watching {
            last_test = test;
            watch.reset(&state, snapshot, true);
        }
    }
}

// Evict only idle compilers. Detach first so a potentially slow kill/wait
// never holds the scheduling mutex or races reuse of the private directory.
pub fn maintain(state: &Arc<DaemonState>) {
    let setting =
        |key| std::env::var(key).ok().and_then(|s| s.parse::<usize>().ok()).filter(|&n| n > 0);
    let limit = setting("CARGO_JIT_POOL_MB").map(|n| n.saturating_mul(1024 * 1024));
    let timeout = setting("CARGO_JIT_IDLE_SECS").map(|n| Duration::from_secs(n as u64));
    if limit.is_none() && timeout.is_none() {
        return;
    }
    let weak = Arc::downgrade(state);
    std::thread::spawn(move || {
        loop {
            std::thread::sleep(Duration::from_secs(1));
            let Some(state) = weak.upgrade() else { break };
            let Ok(_gate) = state.resident_driver.try_read() else { continue };
            let pool = state.workers.as_ref().unwrap();
            state.archives.trim(limit.map(|bytes| bytes.saturating_sub(pool.rss())), timeout);
            loop {
                let mut idle = pool.idle.lock().unwrap();
                let over = limit.is_some_and(|budget| pool.rss() > budget);
                let Some(pos) = idle.iter().position(|s| {
                    s.worker.as_ref().is_some_and(|w| {
                        over || timeout.is_some_and(|d| w.idle_since.elapsed() >= d)
                    })
                }) else {
                    break;
                };
                let slot = idle.remove(pos);
                drop(idle);
                let mut lease = Lease { pool, slot: Some(slot), consecutive: false };
                let slot = lease.slot.as_mut().unwrap();
                slot.worker = None;
                slot.affinity = None;
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn late_completion_does_not_displace_a_newer_revision() {
        let pool = Pool::new(2);
        let old = pool.acquire(1);
        let new = pool.acquire(1);
        assert!(!new.consecutive);
        let index = new.slot.as_ref().unwrap().index;
        drop(new);
        drop(old);
        let hit = pool.acquire(1);
        assert!(hit.consecutive);
        assert_eq!(hit.slot.as_ref().unwrap().index, index);
        drop(hit);
        pool.invalidate();
        assert!(pool.idle.lock().unwrap().iter().all(|slot| slot.affinity.is_none()));
    }
}
