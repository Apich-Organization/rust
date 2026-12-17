//! Cold linking can run during expansion, analysis and mono collection.
//! Spawn rustc before the in-process driver changes cwd or environment. After
//! that point the waiter only uses absolute paths and the inherited child pipes.
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::thread::JoinHandle;

use super::{default_frontend_threads, fingerprint, inputs};

pub type Signal = extern "C" fn(u8);
const READY: u8 = 0;
const BUILDING: u8 = 1;
const FAILED: u8 = 2;

type Stamps = Vec<(PathBuf, u64)>;
pub type Release = std::sync::mpsc::Sender<Stamps>;

pub struct Build {
    persistent: bool,
    response: Option<String>,
    pub temporary: PathBuf,
    pub destination: PathBuf,
    pub inputs: Vec<(PathBuf, u64)>,
}

fn validate(inputs: &[(PathBuf, u64)]) -> Result<(), String> {
    for (path, expected) in inputs {
        if inputs::artifact(path).map(|(_, id)| id).ok() != Some(*expected) {
            return Err(format!("cold dependency changed during preparation: {}", path.display()));
        }
    }
    Ok(())
}

impl Build {
    fn publish(&self, output: std::process::Output) -> Result<(), String> {
        if !output.status.success() {
            return Err(format!(
                "cold_bundle dylib build failed:\n{}",
                String::from_utf8_lossy(&output.stderr)
            ));
        }
        if !self.temporary.metadata().is_ok_and(|m| m.len() > 0) {
            return Err("cold_bundle dylib build produced an empty file".into());
        }
        validate(&self.inputs)?;
        fs::rename(&self.temporary, &self.destination)
            .map_err(|e| format!("failed to finalize {}: {e}", self.destination.display()))?;
        if self.persistent
            && let Ok((_, stamp)) = inputs::artifact(&self.destination)
        {
            // Missing or incomplete sidecars simply turn a restart into a miss.
            let _ = fs::write(self.destination.with_extension("id"), stamp.to_le_bytes());
        }
        Ok(())
    }

    pub fn start(
        mut self,
        cmd: &mut Command,
        lock: &File,
        signal: Option<Signal>,
    ) -> Result<Pending, String> {
        let signal = signal.filter(|_| {
            self.destination.is_absolute() && self.inputs.iter().all(|(path, _)| path.is_absolute())
        });
        // Start rustc before the resident environment changes. Its response
        // file is a pipe, opened only after the parent sees validated archives.
        let deferred = self.response.is_some();
        let (release, wait) = std::sync::mpsc::channel::<Stamps>();
        let mut launch = || {
            cmd.stdin(if deferred { Stdio::piped() } else { Stdio::null() })
                .stdout(Stdio::null())
                .stderr(Stdio::piped())
                .spawn()
                .map_err(|e| format!("failed to start cold link: {e}"))
        };
        let mut finish = move |mut child: std::process::Child| {
            if let Some(response) = self.response.take() {
                let ready = wait
                    .recv()
                    .map_err(|_| "hot archive producer stopped".to_string())
                    .and_then(|stamps| {
                        self.inputs.extend(stamps);
                        child
                            .stdin
                            .take()
                            .unwrap()
                            .write_all(response.as_bytes())
                            .map_err(|e| e.to_string())
                    });
                if let Err(error) = ready {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = fs::remove_file(&self.temporary);
                    return Err(error);
                }
            }
            let result = child
                .wait_with_output()
                .map_err(|e| e.to_string())
                .and_then(|output| self.publish(output));
            if result.is_err() {
                let _ = fs::remove_file(&self.temporary);
            }
            result
        };
        let Some(signal) = signal else {
            if deferred {
                return Err("deferred linking requires the resident bundle barrier".into());
            }
            finish(launch()?)?;
            return Ok(Pending::default());
        };
        // Start the waiter first. If thread creation fails there is no
        // orphan process. A failed spawn closes the channel before joining.
        let producer = lock.try_clone().map_err(|e| e.to_string())?;
        let (tx, rx) = std::sync::mpsc::channel();
        let handle = std::thread::Builder::new()
            .name("jit-cold-link".into())
            .spawn(move || {
                // Linux flock follows the open file description. This duplicate
                // holds the lock through validation and atomic rename.
                let _producer = producer;
                let Ok(child) = rx.recv() else { return Ok(()) };
                let result = std::panic::catch_unwind(move || finish(child))
                    .unwrap_or_else(|_| Err("cold link waiter panicked".into()));
                signal(if result.is_ok() { READY } else { FAILED });
                result
            })
            .map_err(|e| e.to_string())?;
        let pending =
            Pending { release: deferred.then_some(release), worker: Some((handle, signal)) };
        let sender = tx;
        let child = launch()?;
        signal(BUILDING);
        if let Err(mut error) = sender.send(child) {
            let _ = error.0.kill();
            let _ = error.0.wait();
            return Err("cold link waiter stopped".into());
        }
        Ok(pending)
    }
}

#[derive(Default)]
pub struct Pending {
    pub release: Option<Release>,
    worker: Option<(JoinHandle<Result<(), String>>, Signal)>,
}

impl Pending {
    // MSVC may need to construct the final DLL from the symbols discovered
    // by the backend. Even without a link child it must wait for the DAG.
    fn archives(signal: Signal) -> Result<Self, String> {
        let (release, rx) = std::sync::mpsc::channel::<Stamps>();
        let worker = std::thread::Builder::new()
            .name("jit-archives".into())
            .spawn(move || {
                let result = rx
                    .recv()
                    .map_err(|_| "archive producer stopped".to_string())
                    .and_then(|stamps| validate(&stamps));
                signal(if result.is_ok() { READY } else { FAILED });
                result
            })
            .map_err(|e| e.to_string())?;
        signal(BUILDING);
        Ok(Self { release: Some(release), worker: Some((worker, signal)) })
    }

    pub fn active(&self) -> bool {
        self.worker.is_some()
    }

    pub fn finish(&mut self) -> Result<(), String> {
        drop(self.release.take());
        if let Some((worker, signal)) = self.worker.take() {
            let result = worker.join();
            signal(READY);
            result.map_err(|_| "cold link waiter panicked")??;
        }
        Ok(())
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        // Even a frontend error or cancellation must drain the child and
        // clear the barrier before another invocation can enter this driver.
        let _ = self.finish();
    }
}

pub struct ColdBundleResult {
    pub pending: Pending,
    pub bundles: Vec<PathBuf>,
    pub mega_spec: Option<PathBuf>,
}

pub struct Inputs<'a> {
    pub graph: &'a super::dag::Products,
    pub deferred: bool,
    pub signal: Option<Signal>,
    pub rustc: &'a Path,
    pub deps_dir: &'a Path,
    pub l_flags: &'a [String],
    pub link_flags: &'a [String],
    pub rlib_externs: &'a [(String, String)],
    pub sysroot_args: &'a [String],
    pub target_triple: Option<&'a str>,
    pub workspace_root: &'a Path,
}

// Hash slices of the original arguments. Keep flag/argument pairs together
// and preserve first-use order without allocating keys for duplicates.
fn distinct_flags(mut args: &[String], paired: &[&str]) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut flags = Vec::new();
    while let Some(first) = args.first() {
        let n = if args.len() > 1 && paired.contains(&first.as_str()) { 2 } else { 1 };
        let (flag, rest) = args.split_at(n);
        if seen.insert(flag) {
            flags.extend_from_slice(flag);
        }
        args = rest;
    }
    flags
}

pub fn prepare(inputs: Inputs<'_>) -> Result<ColdBundleResult, String> {
    let Inputs {
        graph,
        deferred,
        signal,
        rustc,
        deps_dir,
        l_flags,
        link_flags,
        rlib_externs,
        sysroot_args,
        target_triple,
        workspace_root,
    } = inputs;
    let dedup_l_flags = distinct_flags(l_flags, &["-L"]);
    let dedup_link_flags_vec = distinct_flags(link_flags, &["-l", "-C"]);
    let mut path_seen = std::collections::HashSet::new();
    let mut sorted_externs: Vec<(String, String)> = Vec::new();
    for (name, path) in rlib_externs {
        let bare = name.split_once(':').map(|(_, r)| r).unwrap_or(name.as_str());
        if path_seen.insert((bare, path)) {
            sorted_externs.push((bare.to_string(), path.clone()));
        }
    }
    sorted_externs.sort();
    if sorted_externs.is_empty() {
        return Ok(ColdBundleResult {
            pending: Default::default(),
            bundles: Vec::new(),
            mega_spec: None,
        });
    }

    // Disambiguate multi-version crates sharing the same ident by aliasing 2nd+ paths.
    let mut ident_counts: HashMap<String, usize> = HashMap::new();
    let mut aliased_externs: Vec<(String, String, String)> =
        Vec::with_capacity(sorted_externs.len());
    for (name, path) in sorted_externs {
        let base_ident = name.replace('-', "_");
        let cnt = ident_counts.entry(base_ident.clone()).or_insert(0);
        let alias = if *cnt == 0 { base_ident } else { format!("{base_ident}__v{}", *cnt) };
        *cnt += 1;
        aliased_externs.push((alias, name, path));
    }

    // Hash the arguments actually emitted, including their boundaries.
    // Artifact identity must survive preserved mtimes and same-size rebuilds.
    let mut max_rlib_bytes: u64 = 0;
    let mut total_rlib_bytes: u64 = 0;
    let persistent = !graph.persistent.is_empty();
    let mut artifacts = Vec::with_capacity(aliased_externs.len());
    let mut stamps = Vec::with_capacity(aliased_externs.len());
    for (_, name, path) in &aliased_externs {
        // The archive path uniquely identifies this DAG generation, even
        // before codegen finishes. Keep the bundle key stable on warm hits.
        if graph.archives.get(name).is_some_and(|p| p == Path::new(path)) {
            artifacts
                .push(graph.persistent.get(name).copied().unwrap_or_else(|| fingerprint(path)));
            if let Some(&id) = graph.cached.get(name) {
                stamps.push((workspace_root.join(path), id));
            } else if !deferred {
                let input = workspace_root.join(path);
                let (_, id) = inputs::artifact(&input).map_err(|e| e.to_string())?;
                stamps.push((input, id));
            }
            continue;
        }
        let (len, id) = inputs::artifact(&workspace_root.join(path))
            .map_err(|e| format!("cannot inspect cold dependency {path}: {e}"))?;
        max_rlib_bytes = max_rlib_bytes.max(len);
        total_rlib_bytes = total_rlib_bytes.saturating_add(len);
        artifacts.push(id);
        stamps.push((workspace_root.join(path), id));
    }
    // A verified checkpoint preserves its original generation token even
    // when restored to a new private tmpfs directory. Normalize only the
    // generated paths, keeping cold arguments and their order intact.
    let mut keys;
    let mut flags;
    let (extern_keys, flag_keys) = if persistent {
        keys = aliased_externs.clone();
        flags = dedup_l_flags.clone();
        let mut search = HashMap::new();
        for (_, name, path) in &mut keys {
            if let Some(archive) = graph.archives.get(name)
                && archive == Path::new(path)
            {
                let token = graph.persistent[name];
                search.insert(
                    format!("-Ldependency={}", archive.parent().unwrap().display()),
                    format!("dag-dir:{token:016x}"),
                );
                *path = format!("dag-archive:{token:016x}");
            }
        }
        for flag in &mut flags {
            if let Some(normalized) = search.get(flag) {
                flag.clone_from(normalized);
            }
        }
        (&keys, &flags)
    } else {
        (&aliased_externs, &dedup_l_flags)
    };
    let hash = fingerprint((
        flag_keys,
        &dedup_link_flags_vec,
        target_triple,
        extern_keys,
        &artifacts,
        workspace_root,
        rustc,
        inputs::artifact(rustc).ok(),
        sysroot_args,
    ));
    let ready = |path: &Path| {
        if deferred {
            return false;
        }
        if persistent {
            return inputs::artifact(path).is_ok_and(|(len, stamp)| {
                len > 0
                    && fs::read(path.with_extension("id"))
                        .is_ok_and(|bytes| bytes == stamp.to_le_bytes())
            });
        }
        path.metadata().is_ok_and(|m| m.len() > 0)
    };

    let check_inputs = || validate(&stamps);
    // Unix never shards. A nonempty output at the final path is published
    // by atomic rename. Readers need no producer lock on a warm hit.
    if cfg!(unix) {
        let path =
            deps_dir.join(format!("cold_bundle_{hash:016x}{}", std::env::consts::DLL_SUFFIX));
        if ready(&path) {
            check_inputs()?;
            return Ok(ColdBundleResult {
                pending: Pending::default(),
                bundles: vec![path],
                mega_spec: None,
            });
        }
    }

    // A worker may spill into another process for the same target. Serialize
    // only producers of the identical bundle. Recheck inputs after waiting.
    std::fs::create_dir_all(deps_dir).map_err(|e| e.to_string())?;
    let lock = std::fs::File::options()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(deps_dir.join(format!("cold_bundle_{hash:016x}.lock")))
        .map_err(|e| e.to_string())?;
    lock.lock().map_err(|e| e.to_string())?;
    // DAG bundle keys contain process-specific generation paths. Once
    // this worker exits no future producer can use this particular key.
    if !persistent && !graph.archives.is_empty() {
        let _ = writeln!(&lock, "dag {}", std::process::id());
    }
    check_inputs()?;
    let write_mega_spec = || -> Result<ColdBundleResult, String> {
        let rs_path = deps_dir.join(format!("cold_mega_{hash:016x}.rs"));
        let mut src = String::from("#![allow(unused_extern_crates)]\n");
        for (alias, _, _) in &aliased_externs {
            src.push_str(&format!("extern crate r#{alias};\n"));
        }
        if std::fs::read_to_string(&rs_path).ok().as_deref() != Some(src.as_str()) {
            std::fs::write(&rs_path, &src)
                .map_err(|e| format!("failed to write {}: {e}", rs_path.display()))?;
        }

        let mut base_args: Vec<String> = vec![
            "--crate-name".into(),
            "cargo_jit_mega_cold".into(),
            "--crate-type".into(),
            "cdylib".into(),
            "--edition".into(),
            "2021".into(),
            "-C".into(),
            "prefer-dynamic".into(),
            "-C".into(),
            "opt-level=0".into(),
            "-C".into(),
            "debuginfo=0".into(),
            "-Z".into(),
            format!("threads={}", default_frontend_threads()),
        ];
        if target_triple.map_or(cfg!(target_env = "msvc"), |t| t.contains("msvc")) {
            base_args.push("-C".into());
            base_args.push("link-arg=/DEBUG:NONE".into());
        } else if cfg!(unix) {
            base_args.push("-C".into());
            base_args.push(format!("link-arg=-Wl,-rpath,{}", deps_dir.display()));
        }
        base_args.extend(sysroot_args.iter().cloned());
        base_args.extend(dedup_l_flags.iter().cloned());
        base_args.extend(dedup_link_flags_vec.iter().cloned());
        if let Some(t) = target_triple {
            base_args.push("--target".into());
            base_args.push(t.to_string());
        }
        for (alias, _orig, path) in &aliased_externs {
            base_args.push("--extern".into());
            base_args.push(format!("{alias}={path}"));
        }

        let spec_path = deps_dir.join(format!("cold_mega_{hash:016x}.spec"));
        let mut spec_body = String::new();
        spec_body.push_str(&format!("rustc={}\n", rustc.display()));
        spec_body.push_str(&format!("cwd={}\n", workspace_root.display()));
        spec_body.push_str(&format!("deps_dir={}\n", deps_dir.display()));
        spec_body.push_str(&format!("hash={hash:016x}\n"));
        spec_body.push_str(&format!("rs_path={}\n", rs_path.display()));
        for a in &base_args {
            spec_body.push_str("arg=");
            spec_body.push_str(a);
            spec_body.push('\n');
        }
        if std::fs::read_to_string(&spec_path).ok().as_deref() != Some(spec_body.as_str()) {
            std::fs::write(&spec_path, &spec_body)
                .map_err(|e| format!("failed to write {}: {e}", spec_path.display()))?;
        }

        let cur_file = deps_dir.join(format!("cold_mega_{hash:016x}.current"));
        let mut bundles = Vec::new();
        if let Ok(cur_str) = std::fs::read_to_string(&cur_file) {
            let cur_path = PathBuf::from(cur_str.trim());
            if cur_path.metadata().map(|m| m.len() > 0).unwrap_or(false) {
                bundles.push(cur_path);
            }
        }
        let pending = if deferred {
            Pending::archives(signal.ok_or("driver does not support archive barriers")?)?
        } else {
            Pending::default()
        };
        Ok(ColdBundleResult { pending, bundles, mega_spec: Some(spec_path) })
    };

    if cfg!(windows)
        && (max_rlib_bytes >= 32 * 1024 * 1024
            || total_rlib_bytes >= 96 * 1024 * 1024
            || aliased_externs.len() >= 40)
    {
        return write_mega_spec();
    }

    let manifest_path = deps_dir.join(format!("cold_bundle_{hash:016x}.shards"));
    if cfg!(windows)
        && !deferred
        && let Ok(manifest) = std::fs::read_to_string(&manifest_path)
    {
        let paths: Vec<PathBuf> =
            manifest.lines().filter(|l| !l.is_empty()).map(PathBuf::from).collect();
        if !paths.is_empty() && paths.iter().all(|p| ready(p)) {
            return Ok(ColdBundleResult {
                pending: Default::default(),
                bundles: paths,
                mega_spec: None,
            });
        }
    }

    let ext = if cfg!(windows) {
        "dll"
    } else if cfg!(target_os = "macos") {
        "dylib"
    } else {
        "so"
    };
    let pending = Mutex::new(Pending::default());
    type Extern = (String, String, String);
    let build_one = |suffix: &str, chunk: &[Extern]| -> Result<PathBuf, String> {
        let bundle_path = deps_dir.join(format!("cold_bundle_{hash:016x}{suffix}.{ext}"));
        if ready(&bundle_path) {
            return Ok(bundle_path);
        }
        let _ = std::fs::remove_file(&bundle_path);
        let tmp_bundle_path = deps_dir
            .join(format!("cold_bundle_{hash:016x}{suffix}.tmp.{}.{ext}", std::process::id()));
        let rs_path = deps_dir.join(format!("cold_bundle_{hash:016x}{suffix}.rs"));
        let mut src = String::from("#![allow(unused_extern_crates)]\n");
        for (alias, _, _) in chunk {
            src.push_str(&format!("extern crate r#{alias};\n"));
        }
        std::fs::write(&rs_path, src)
            .map_err(|e| format!("failed to write {}: {e}", rs_path.display()))?;

        let mut rsp_args = Vec::new();
        rsp_args.push(rs_path.to_string_lossy().into_owned());
        rsp_args.push("--crate-name".into());
        rsp_args.push(format!("cargo_jit_cold_bundle{suffix}"));
        rsp_args.push("--crate-type".into());
        rsp_args.push("dylib".into());
        rsp_args.push("--edition".into());
        rsp_args.push("2021".into());
        rsp_args.push("-C".into());
        rsp_args.push("prefer-dynamic".into());
        rsp_args.push("-C".into());
        rsp_args.push("opt-level=0".into());
        rsp_args.push("-C".into());
        rsp_args.push("debuginfo=0".into());
        rsp_args.push("-Z".into());
        rsp_args.push(format!("threads={}", default_frontend_threads()));
        if target_triple.map_or(cfg!(target_env = "msvc"), |t| t.contains("msvc")) {
            rsp_args.push("-C".into());
            rsp_args.push("link-arg=/DEBUG:NONE".into());
        } else if cfg!(unix) {
            rsp_args.push("-C".into());
            rsp_args.push(format!("link-arg=-Wl,-rpath,{}", deps_dir.display()));
        }
        rsp_args.extend(sysroot_args.iter().cloned());
        rsp_args.extend(dedup_l_flags.iter().cloned());
        rsp_args.extend(dedup_link_flags_vec.iter().cloned());
        if let Some(t) = target_triple {
            rsp_args.push("--target".into());
            rsp_args.push(t.to_string());
        }
        for (alias, _orig, path) in &aliased_externs {
            rsp_args.push("--extern".into());
            rsp_args.push(format!("{alias}={path}"));
        }
        rsp_args.push("-o".into());
        rsp_args.push(tmp_bundle_path.to_string_lossy().into_owned());

        let rsp_path = deps_dir.join(format!("cold_bundle_{hash:016x}{suffix}.rsp"));
        let rsp_body = rsp_args.join("\n");
        let response = if deferred {
            Some(rsp_body)
        } else {
            std::fs::write(&rsp_path, rsp_body)
                .map_err(|e| format!("failed to write {}: {e}", rsp_path.display()))?;
            None
        };

        // Windows rustc has no /dev/stdin. Launch a relay now to freeze
        // cwd and environment, then stream the response file after release.
        let mut cmd = if cfg!(windows) && deferred {
            let mut relay =
                Command::new(super::platform::daemon_image().map_err(|e| e.to_string())?);
            relay.arg("--deferred-link").arg(rustc).arg(&rsp_path);
            relay
        } else {
            let mut cmd = Command::new(rustc);
            cmd.arg(if deferred {
                "@/dev/stdin".into()
            } else {
                format!("@{}", rsp_path.display())
            });
            cmd
        };
        cmd.env("RUSTC_BOOTSTRAP", "1")
            .env_remove("CARGO_JIT_RESIDENT")
            .env_remove("CARGO_JIT_TEST_MODE")
            .env_remove("CARGO_JIT_PRECISION_DEPGRAPH")
            .env_remove("CARGO_JIT_COLD_BUNDLE")
            .env_remove("CARGO_JIT_COLD_BUNDLES")
            .env_remove("CARGO_JIT_MEGA_COLD_SPEC")
            .current_dir(workspace_root);
        let build = Build {
            persistent,
            response,
            temporary: tmp_bundle_path,
            destination: bundle_path.clone(),
            inputs: stamps.clone(),
        };
        let link = build.start(&mut cmd, &lock, signal)?;
        if link.active() {
            *pending.lock().unwrap() = link;
        }
        Ok(bundle_path)
    };

    fn compile_sharded(
        build_one: &(impl Fn(&str, &[Extern]) -> Result<PathBuf, String> + Sync),
        chunk: &[Extern],
        tag: &str,
    ) -> Result<Vec<PathBuf>, String> {
        match build_one(tag, chunk) {
            Ok(p) => Ok(vec![p]),
            Err(e)
                if cfg!(windows)
                    && (e.contains("LNK1189") || e.contains("65535"))
                    && chunk.len() > 1 =>
            {
                let mid = chunk.len() / 2;
                let (left, right) = chunk.split_at(mid);
                let tag_a = format!("{tag}_a");
                let tag_b = format!("{tag}_b");
                let (ra, rb) = std::thread::scope(|s| {
                    let ha = s.spawn(|| compile_sharded(build_one, left, &tag_a));
                    let right = compile_sharded(build_one, right, &tag_b);
                    (ha.join().unwrap_or_else(|_| Err("shard thread panicked".into())), right)
                });
                let mut out = ra?;
                out.extend(rb?);
                Ok(out)
            }
            Err(e) => Err(e),
        }
    }

    let bundles = match compile_sharded(&build_one, &aliased_externs, "") {
        Ok(b) => b,
        Err(e) if cfg!(windows) && (e.contains("LNK1189") || e.contains("65535")) => {
            return write_mega_spec();
        }
        Err(e) => return Err(e),
    };
    let pending = pending.into_inner().unwrap();
    // Only Windows can produce multiple shards. The single-file path is
    // deterministic and atomic, so other platforms need no manifest.
    if cfg!(windows) && !pending.active() {
        let manifest_body =
            bundles.iter().map(|p| p.to_string_lossy()).collect::<Vec<_>>().join("\n");
        let _ = std::fs::write(&manifest_path, manifest_body);
    }
    Ok(ColdBundleResult { pending, bundles, mega_spec: None })
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU8, Ordering};

    use super::*;
    static STATE: AtomicU8 = AtomicU8::new(READY);

    extern "C" fn signal(value: u8) {
        STATE.store(value, Ordering::SeqCst);
    }

    #[test]
    fn keeps_flag_arguments_and_first_use_order() {
        let flags = ["-l", "a", "-C", "a", "-l", "a", "-lb", "-lb", "-l"].map(String::from);
        assert_eq!(distinct_flags(&flags, &["-l", "-C"]), ["-l", "a", "-C", "a", "-lb", "-l"]);
    }

    #[test]
    fn rejects_racing_input_and_drains_failed_spawn() {
        let root = std::env::temp_dir().join(format!("bundle-test-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let input = root.join("input");
        fs::write(&input, "first").unwrap();
        let id = inputs::artifact(&input).unwrap().1;
        let lock = File::create(root.join("lock")).unwrap();
        lock.lock().unwrap();
        let build = || Build {
            persistent: false,
            response: None,
            temporary: root.join("tmp"),
            destination: root.join("final"),
            inputs: vec![(input.clone(), id)],
        };
        // An invalid argv must fail before spawning. A missing executable
        // may instead produce an asynchronous exit status under emulation.
        let mut command = Command::new(if cfg!(windows) { "cmd.exe" } else { "true" });
        command.arg("invalid\0argument");
        assert!(build().start(&mut command, &lock, Some(signal)).is_err());
        assert_eq!(STATE.load(Ordering::SeqCst), READY);
        fs::write(&input, "second").unwrap();
        fs::write(root.join("tmp"), "output").unwrap();
        #[cfg(windows)]
        let mut command = {
            let mut cmd = Command::new("cmd.exe");
            cmd.args(["/d", "/c", "exit", "0"]);
            cmd
        };
        #[cfg(not(windows))]
        let mut command = Command::new("true");
        let mut pending = build().start(&mut command, &lock, Some(signal)).unwrap();
        assert!(pending.active());
        assert!(pending.finish().unwrap_err().contains("changed during preparation"));
        assert_eq!(STATE.load(Ordering::SeqCst), READY);
        assert!(!root.join("final").exists() && !root.join("tmp").exists());
        drop(lock);
        fs::remove_dir_all(root).unwrap();
    }
}

#[cfg(windows)]
pub fn relay() -> std::io::Result<i32> {
    use std::io::Read;
    let mut args = std::env::args_os().skip(2);
    let compiler = args.next().ok_or(std::io::ErrorKind::InvalidInput)?;
    let path = PathBuf::from(args.next().ok_or(std::io::ErrorKind::InvalidInput)?);
    let mut response = Vec::new();
    std::io::stdin().read_to_end(&mut response)?;
    if response.is_empty() {
        return Err(std::io::ErrorKind::UnexpectedEof.into());
    }
    fs::write(&path, response)?;
    let status = Command::new(compiler).arg(format!("@{}", path.display())).status()?;
    Ok(status.code().unwrap_or(1))
}
