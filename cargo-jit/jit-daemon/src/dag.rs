//! Isolated hot library compilation. Publish metadata to consumers as soon as
//! rustc reports it, but commit read sets only after the entire graph succeeds.
//! The resident driver receives ordinary Rust archives in one unified bundle.
use std::collections::{BTreeMap, BinaryHeap, HashMap};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::mpsc;
use std::time::{Duration, Instant, SystemTime};

use super::{
    CrateUnit, WorkspaceSnapshot, archive_worker, background, checkpoint, fingerprint, inputs,
    rewrite_extern_args_for_hot, sanitize_captured_rustc_args,
};

#[derive(Default)]
pub struct Products {
    pub archives: HashMap<String, PathBuf>,
    pub metadata: HashMap<String, PathBuf>,
    pub generations: BTreeMap<String, usize>,
    pub cached: HashMap<String, u64>,
    pub persistent: HashMap<String, u64>,
}

struct Job<'a> {
    unit: &'a CrateUnit,
    key: u64,
    config: u64,
    recipe: u64,
    meta: PathBuf,
    archive: PathBuf,
    generation: usize,
    elapsed: Duration,
    checkpoint: Option<checkpoint::Entry>,
    token: u64,
    command: Option<Command>,
    output: Option<Output>,
}

enum Event {
    Metadata(usize),
    Done(usize, std::io::Result<String>),
}

// The scheduler owns child lifetimes. Reader threads only drain diagnostics,
// so a failed producer or superseding save can cancel every remaining child.
struct Running {
    child: Option<archive_worker::Lease>,
    started: SystemTime,
    timer: Instant,
    threads: usize,
    reader: Option<std::thread::JoinHandle<archive_worker::Stream>>,
}

impl Drop for Running {
    fn drop(&mut self) {
        if let Some(child) = self.child.as_mut() {
            child.kill()
        }
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
    }
}

fn read_output(
    stderr: &mut archive_worker::Stream,
    id: usize,
    meta: &Path,
    tx: &mpsc::Sender<Event>,
) -> std::io::Result<String> {
    let mut diagnostics = String::new();
    for line in BufReader::new(stderr).lines() {
        let line = line?;
        let msg = serde_json::from_str::<serde_json::Value>(&line).unwrap_or_default();
        if msg["$message_type"] == "artifact" {
            if msg["emit"] == "metadata" && msg["artifact"].as_str().map(Path::new) == Some(meta) {
                let _ = tx.send(Event::Metadata(id));
            }
        } else {
            diagnostics.push_str(msg["rendered"].as_str().unwrap_or(&line));
            diagnostics.push('\n');
        }
    }
    Ok(diagnostics)
}

// A fresh directory belongs to a single compiler invocation. Transfer
// ownership to the archive cache only after the whole graph validates.
struct Output {
    archive: PathBuf,
    report: PathBuf,
}

impl Drop for Output {
    fn drop(&mut self) {
        for ext in ["rlib", "rmeta"] {
            let _ = std::fs::remove_file(self.archive.with_extension(ext));
        }
        let _ = std::fs::remove_file(&self.report);
        if let Some(dir) = self.archive.parent() {
            let _ = std::fs::remove_dir(dir);
        }
    }
}

struct Archive {
    deps: inputs::Dependencies,
    token: u64,
    output: Output,
    generation: usize,
    stamp: u64,
    revision: u64,
}

#[derive(Default)]
pub struct Cache(HashMap<u64, Archive>);

pub struct Plan<'s, 'a> {
    pub snap: &'s WorkspaceSnapshot,
    pub sources: &'a mut inputs::Sources,
    pub rustc: &'a Path,
    pub compiler_id: u64,
    pub cwd: &'a Path,
    pub deps: &'a Path,
    pub store: &'a Path,
    pub incr: &'a Path,
    pub sysroot: &'a [String],
    pub cold: &'a [(String, String)],
    pub prepare: Option<&'a background::Preparation<'a>>,
    pub state: &'a super::DaemonState,
}

impl<'s, 'a> Plan<'s, 'a> {
    pub fn build(self) -> Result<(Products, Option<Finishing<'s>>), String> {
        let Self {
            snap,
            sources,
            rustc,
            compiler_id,
            cwd,
            deps,
            store,
            incr,
            sysroot,
            cold,
            prepare,
            state,
        } = self;
        let cache = state.dag.lock().unwrap();
        let stamps = cold
            .iter()
            .map(|(_, p)| inputs::artifact(&cwd.join(p)))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?;
        let tool = inputs::artifact(rustc).ok();
        let config = fingerprint((
            "archive-v2",
            compiler_id,
            rustc,
            tool,
            cwd,
            sysroot,
            &snap.env,
            &snap.target_triple,
            &snap.jit_opt_level,
            cold,
            &stamps,
        ));
        let persist = store.is_absolute()
            && tool.is_some()
            && std::env::var("CARGO_JIT_PERSIST").as_deref() != Ok("0")
            && std::env::var("CARGO_JIT_DISK_MB").ok().and_then(|v| v.parse::<u64>().ok())
                != Some(0);
        let mut tokens = HashMap::<String, u64>::new();
        let mut completed = Vec::new();
        let threads = super::default_frontend_threads_from_env(&snap.env);

        let mut products = Products::default();
        let mut jobs = Vec::new();
        let metadata = &mut products.metadata;
        let mut search = Vec::new();
        for unit in snap.hot_crates.iter().filter(|u| !u.is_primary && u.crate_type != "proc-macro")
        {
            let name = &unit.crate_name;
            if name.is_empty() || metadata.contains_key(name) {
                return Err(format!("ambiguous hot library {name}"));
            }
            let parents = unit
                .hot_deps
                .iter()
                .map(|p| {
                    products
                        .generations
                        .get(p)
                        .copied()
                        .ok_or_else(|| format!("unknown hot parent {p} for {name}"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let recipe = fingerprint((config, &unit.crate_root, name, &unit.rustc_args, &unit.env));
            let disk_key = fingerprint((
                recipe,
                unit.hot_deps.iter().map(|p| (p, tokens[p])).collect::<Vec<_>>(),
            ));
            let config = fingerprint((recipe, parents));
            let mut checkpoint = None;
            let restored = state.inputs.lock().unwrap().restore(unit, sources, config);
            let key = fingerprint((config, sources.hash(unit, None)));
            let (archive, generation, mut command, mut token) = if let Some(old) = cache.0.get(&key)
                && inputs::artifact(&old.output.archive).is_ok_and(|(_, id)| id == old.stamp)
            {
                if restored {
                    if persist {
                        checkpoint::Entry {
                            path: store.join(format!("archive_{disk_key:016x}.jit")),
                            token: old.token,
                        }
                        .save(&old.output.archive, old.stamp, &old.deps);
                    }
                    background::trace(snap, format_args!("dag_restore crate={name}"));
                }
                products.cached.insert(name.clone(), old.stamp);
                (old.output.archive.clone(), old.generation, None, old.token)
            } else {
                let generation =
                    state.generation.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let dir = deps.join(format!(
                    "graph-{}-{generation}-{}",
                    std::process::id(),
                    SystemTime::now()
                        .duration_since(SystemTime::UNIX_EPOCH)
                        .unwrap_or_default()
                        .as_nanos()
                ));
                std::fs::create_dir(&dir).map_err(|e| e.to_string())?;
                let archive = dir.join(format!("lib{name}.rlib"));
                let unit_incr = incr.join(format!("graph-{name}"));
                std::fs::create_dir_all(&unit_incr).map_err(|e| e.to_string())?;
                if !cfg!(target_os = "linux") || !incr.starts_with("/dev/shm") {
                    state.pins.hold(&unit_incr).map_err(|e| e.to_string())?;
                }
                let mut cmd = Command::new(rustc);
                let args = rewrite_extern_args_for_hot(
                    sanitize_captured_rustc_args(&unit.rustc_args),
                    metadata,
                );
                if snap.env.get("CARGO_JIT_SYNC_BORROWCK").map(String::as_str) != Some("1") {
                    cmd.arg("-Zjit-async-borrowck");
                }
                // Do not inherit a variable unset since the daemon was started.
                cmd.current_dir(cwd)
                    .env_clear()
                    .envs(&snap.env)
                    .envs(&unit.env)
                    .env(
                        "CARGO_JIT_PERSIST_QUERIES",
                        if super::persist_queries() { "1" } else { "0" },
                    )
                    .env_remove("CARGO_JIT_RESIDENT")
                    .env("RUSTC_BOOTSTRAP", "1")
                    .args(args)
                    .args(sysroot)
                    .args(&search)
                    .args([
                        "--crate-type=rlib",
                        "--error-format=json",
                        "--json=artifacts",
                        "-Cprefer-dynamic",
                        "-Cdebuginfo=0",
                        "-Cembed-bitcode=no",
                    ]);
                // cranelift-object 0.135.0 lacks AArch64 COFF relocations (e.g. Aarch64AdrGotPage21).
                if !(snap.target_triple.starts_with("aarch64-")
                    && snap.target_triple.contains("windows"))
                {
                    cmd.arg("-Zcodegen-backend=cranelift");
                }
                cmd.arg(format!("-Cincremental={}", unit_incr.display()))
                    // Explicit --emit paths participate in rustc's dep-tracking
                    // hash. --out-dir isolates generations without discarding it.
                    .arg("--emit=metadata,link,dep-info")
                    .arg("--out-dir")
                    .arg(&dir);
                (archive, generation, Some(cmd), fingerprint(&dir))
            };
            let output = command.as_ref().map(|_| Output {
                archive: archive.clone(),
                report: archive.with_file_name(format!("{name}.d")),
            });
            if persist && command.is_some() {
                let mut entry = checkpoint::Entry {
                    path: store.join(format!("archive_{disk_key:016x}.jit")),
                    token,
                };
                if cache.0.is_empty()
                    && let Some(deps) = entry.restore(&archive)
                {
                    products.cached.insert(
                        name.clone(),
                        inputs::artifact(&archive).map_err(|e| e.to_string())?.1,
                    );
                    completed.push((jobs.len(), deps));
                    command = None;
                    token = entry.token;
                    background::trace(snap, format_args!("dag_checkpoint_hit crate={name}"));
                } else {
                    checkpoint = Some(entry);
                }
            }
            if persist {
                products.persistent.insert(name.clone(), token);
            }
            tokens.insert(name.clone(), token);
            let meta =
                if command.is_some() { archive.with_extension("rmeta") } else { archive.clone() };
            search.push(format!("-Ldependency={}", archive.parent().unwrap().display()));
            metadata.insert(name.clone(), meta.clone());
            products.generations.insert(name.clone(), generation);
            products.archives.insert(name.clone(), archive.clone());
            jobs.push(Job {
                checkpoint,
                token,
                elapsed: Duration::ZERO,
                unit,
                key,
                config,
                recipe,
                meta,
                archive,
                generation,
                command,
                output,
            });
        }
        drop(cache);
        let mut work = Finishing { jobs, running: HashMap::new(), completed, rx: None };
        if products.cached.len() == work.jobs.len() {
            if !work.completed.is_empty() {
                work.finish(snap, cwd, state, sources, prepare)?;
            }
            return Ok((products, None));
        }
        work.schedule(snap, cwd, threads, prepare, state)?;
        Ok((products, Some(work)))
    }
}

/// All child processes are started on the owner thread. Once the final
/// metadata arrives, remaining work uses only pipes and absolute paths.
pub struct Finishing<'a> {
    running: HashMap<usize, Running>,
    jobs: Vec<Job<'a>>,
    completed: Vec<(usize, inputs::Dependencies)>,
    rx: Option<mpsc::Receiver<Event>>,
}

impl Finishing<'_> {
    fn event(
        &mut self,
        snap: &WorkspaceSnapshot,
        cwd: &Path,
        event: Event,
    ) -> Result<usize, String> {
        let i = match event {
            Event::Metadata(i) => {
                background::trace(
                    snap,
                    format_args!("dag_metadata crate={}", self.jobs[i].unit.crate_name),
                );
                i
            }
            Event::Done(i, result) => {
                let diagnostics = result.map_err(|e| e.to_string())?;
                let mut process = self.running.remove(&i).unwrap();
                let stream =
                    process.reader.take().unwrap().join().map_err(|_| "archive reader panicked")?;
                let mut child = process.child.take().unwrap();
                child.check(stream, &diagnostics)?;
                self.jobs[i].elapsed = process.timer.elapsed();
                let deps = inputs::Dependencies::capture(
                    cwd,
                    std::slice::from_ref(&self.jobs[i].output.as_ref().unwrap().report),
                    process.started,
                )
                .map_err(|e| format!("hot input capture: {e}"))?;
                child.recycle();
                self.completed.push((i, deps));
                background::trace(
                    snap,
                    format_args!("dag_done crate={}", self.jobs[i].unit.crate_name),
                );
                i
            }
        };
        Ok(i)
    }

    pub fn finish(
        mut self,
        snap: &WorkspaceSnapshot,
        cwd: &Path,
        state: &super::DaemonState,
        sources: &inputs::Sources,
        prepare: Option<&background::Preparation<'_>>,
    ) -> Result<Vec<(PathBuf, u64)>, String> {
        let rx = self.rx.take();
        while !self.running.is_empty() {
            let event = receive(rx.as_ref().unwrap(), prepare)?;
            self.event(snap, cwd, event)?;
        }
        let mut cache = state.dag.lock().unwrap();
        let jobs = &mut self.jobs;
        let completed = self.completed;
        let mut stamps = Vec::new();
        let mut verified = Vec::new();
        for (i, deps) in completed {
            let job = &jobs[i];
            if !deps.unchanged() {
                return Err(format!("{} changed during compilation", job.unit.crate_name));
            }
            let stamp = inputs::artifact(&job.archive)
                .map_err(|e| format!("missing archive {}: {e}", job.archive.display()))?
                .1;
            stamps.push((job.archive.clone(), stamp));
            verified.push((i, deps, stamp));
        }
        let mut index = state.inputs.lock().unwrap();
        let mut stats = state.scheduler.lock().unwrap();
        for (i, deps, stamp) in verified {
            let job = &mut jobs[i];
            if !job.elapsed.is_zero() {
                stats.observe(&job.unit.crate_name, Some(job.elapsed));
                if let Some(entry) = &job.checkpoint {
                    entry.save(&job.archive, stamp, &deps);
                }
            }
            index.publish(job.unit, sources, deps.clone());
            index.remember(job.unit, sources, job.config);
            cache.0.insert(
                job.key,
                Archive {
                    deps,
                    token: job.token,
                    revision: sources.hash(job.unit, None),
                    output: job.output.take().unwrap(),
                    generation: job.generation,
                    stamp,
                },
            );
        }
        if cache.0.len() > jobs.len() + 16 {
            let live = index.live_revisions();
            cache.0.retain(|_, entry| live.contains(&entry.revision));
        }
        stats.save();
        Ok(stamps)
    }

    fn schedule(
        &mut self,
        snap: &WorkspaceSnapshot,
        cwd: &Path,
        threads: usize,
        prepare: Option<&background::Preparation<'_>>,
        state: &super::DaemonState,
    ) -> Result<(), String> {
        let jobs = &self.jobs;
        // Build the reverse edges once. The capture is topologically ordered.
        // Cached parents are ready immediately. Drain each edge exactly once,
        // whether rustc announces metadata separately or only reports success.
        let mut producers: HashMap<&str, usize> = HashMap::new();
        let mut waiting = vec![0usize; jobs.len()];
        let mut consumers = vec![Vec::new(); jobs.len()];
        let mut ready = BinaryHeap::new();
        let mut depth = vec![0usize; jobs.len()];
        let mut widths = vec![0usize; jobs.len()];
        for (i, job) in jobs.iter().enumerate() {
            if job.command.is_none() {
                continue;
            }
            for parent in &job.unit.hot_deps {
                if let Some(&j) = producers.get(parent.as_str()) {
                    depth[i] = depth[i].max(depth[j] + 1);
                    consumers[j].push(i);
                    waiting[i] += 1;
                }
            }
            widths[depth[i]] += 1;
            producers.insert(job.unit.crate_name.as_str(), i);
        }
        // Longest remaining path first. A cached node contributes no work.
        let stats = state.scheduler.lock().unwrap();
        let mut priority = vec![0u64; jobs.len()];
        for (i, job) in jobs.iter().enumerate().rev() {
            if job.command.is_none() {
                continue;
            }
            priority[i] = stats.cost(&job.unit.crate_name)
                + consumers[i].iter().map(|&child| priority[child]).max().unwrap_or(0);
            if waiting[i] == 0 {
                ready.push((priority[i], std::cmp::Reverse(i)));
            }
        }
        drop(stats);
        let count = producers.len();
        // A chain can pipeline a producer with its consumer. Reserve extra
        // lanes only for actual fan-out or independently ready roots.
        let width = widths.into_iter().max().unwrap_or(0);
        let lanes = threads.clamp(1, 4).min(count).min(width.max(2));
        let limit = std::env::var("CARGO_JIT_DAG_WORKERS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(4)
            .min(16);
        let lanes = if limit == 0 { lanes } else { lanes.min(limit) };
        let mut announced = vec![false; jobs.len()];
        let mut remaining = count;
        let (tx, rx) = mpsc::channel();
        while remaining > 0 {
            if let Some(job) = prepare {
                job.checkpoint()?;
            }
            while self.running.len() < lanes {
                let Some((_, std::cmp::Reverse(i))) = ready.pop() else { break };
                let mut cmd = self.jobs[i].command.take().unwrap();
                // Spend spare threads on the critical path. Keep a slot for
                // every potential concurrent producer until the final wave.
                let used: usize = self.running.values().map(|p| p.threads).sum();
                let slots = (lanes - self.running.len()).min(remaining);
                let budget = (threads - used).div_ceil(slots);
                cmd.arg(format!("-Zthreads={budget}"));
                let meta = self.jobs[i].meta.clone();
                let tx = tx.clone();
                let started = SystemTime::now();
                let (child, mut stderr, reused) = state
                    .archives
                    .start(
                        cmd,
                        &self.jobs[i].unit.crate_name,
                        self.jobs[i].recipe,
                        limit,
                        self.running.len(),
                    )
                    .map_err(|e| e.to_string())?;
                let pid = child.id();
                let mut process = Running {
                    child: Some(child),
                    started,
                    threads: budget,
                    timer: Instant::now(),
                    reader: None,
                };

                background::trace(
                    snap,
                    format_args!(
                        "dag_start crate={} active={} worker={pid} reused={reused} threads={budget} path_ms={}",
                        self.jobs[i].unit.crate_name,
                        self.running.len() + 1,
                        priority[i]
                    ),
                );
                process.reader = Some(
                    std::thread::Builder::new()
                        .spawn(move || {
                            let result =
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    read_output(&mut stderr, i, &meta, &tx)
                                }))
                                .unwrap_or_else(|_| {
                                    Err(std::io::Error::other("hot compiler reader panicked"))
                                });
                            let _ = tx.send(Event::Done(i, result));
                            stderr
                        })
                        .map_err(|e| e.to_string())?,
                );
                self.running.insert(i, process);
            }
            if self.running.is_empty() {
                return Err("cyclic hot dependencies".to_string());
            }
            let event = receive(&rx, prepare)?;
            let i = self.event(snap, cwd, event)?;
            if std::mem::replace(&mut announced[i], true) {
                continue;
            }
            remaining -= 1;
            for child in consumers[i].drain(..) {
                waiting[child] -= 1;
                if waiting[child] == 0 {
                    ready.push((priority[child], std::cmp::Reverse(child)));
                }
            }
        }
        self.rx = Some(rx);
        Ok(())
    }
}

// Only speculative requests need to check for edits while waiting. Foreground
// builds sleep on the channel without polling, even during long codegen jobs.
fn receive(
    rx: &mpsc::Receiver<Event>,
    prepare: Option<&background::Preparation<'_>>,
) -> Result<Event, String> {
    let Some(job) = prepare else {
        return rx.recv().map_err(|e| e.to_string());
    };
    loop {
        if job.superseded() {
            return Err("background request superseded".into());
        }
        match rx.recv_timeout(Duration::from_millis(40)) {
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            result => return result.map_err(|e| e.to_string()),
        }
    }
}
