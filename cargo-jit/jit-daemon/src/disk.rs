//! Workers share immutable bundles across processes. A request takes
//! a shared lease through execution, including speculative work. Reclaimers
//! scan without the lease and only try the exclusive lock for deletion.
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io;
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::{OnceLock, mpsc};
use std::time::{Duration, SystemTime};

const DAY: Duration = Duration::from_secs(86400);

// A worker can keep mmaps into its incremental epoch between requests.
// Protect the directory inode through worker teardown. Activation happens
// under the shared request lease, so a collector cannot rename it meanwhile.
#[derive(Default)]
pub struct Pins(std::sync::Mutex<BTreeMap<PathBuf, File>>);
impl Drop for Pins {
    fn drop(&mut self) {
        // A concurrent fork may still have duplicate descriptors until exec.
        // Explicit unlock releases the open file description immediately.
        if let Ok(pins) = self.0.get_mut() {
            for file in pins.values() {
                let _ = file.unlock();
            }
        }
    }
}

impl Pins {
    pub fn hold(&self, path: &Path) -> io::Result<()> {
        let mut pins = self.0.lock().unwrap();
        if let Some(old) = pins.get(path)
            && same_dir(old, path)
        {
            return Ok(());
        }
        let dir = pin_file(path)?;
        dir.lock_shared()?;
        pins.insert(path.to_owned(), dir);
        Ok(())
    }
}

#[cfg(unix)]
fn pin_file(path: &Path) -> io::Result<File> {
    File::open(path)
}

#[cfg(windows)]
fn pin_file(path: &Path) -> io::Result<File> {
    // LockFileEx needs an ordinary file. Keep the pin inside the epoch
    // so it follows the directory when the collector retires it.
    use std::os::windows::fs::OpenOptionsExt;

    use windows_sys::Win32::Storage::FileSystem::FILE_FLAG_OPEN_REPARSE_POINT;
    let file = File::options()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path.join(".jit-pin.lock"))?;
    if !file.metadata()?.is_file() {
        return Err(io::ErrorKind::InvalidData.into());
    }
    Ok(file)
}

#[cfg(windows)]
fn same_dir(file: &File, path: &Path) -> bool {
    use super::platform::file_id;
    path.symlink_metadata().is_ok_and(|m| m.is_dir())
        && matches!((file_id(file), pin_file(path).and_then(|f| file_id(&f))), (Ok(a), Ok(b)) if a == b)
}

#[cfg(unix)]
fn same_dir(file: &File, path: &Path) -> bool {
    matches!((file.metadata(),path.symlink_metadata()),(Ok(a),Ok(b)) if b.is_dir() && a.ino()==b.ino() && a.dev()==b.dev())
}

pub struct Lease {
    lock: File,
    dir: PathBuf,
    deps: PathBuf,
    produced: bool,
}

impl Lease {
    pub fn enter(dir: &Path, deps: &Path) -> io::Result<Self> {
        fs::create_dir_all(dir)?;
        let lock = File::options()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(dir.join(".gc.lock"))?;
        lock.lock_shared()?;
        Ok(Self {
            lock,
            dir: dir.canonicalize()?,
            deps: std::path::absolute(deps)?,
            produced: false,
        })
    }

    pub fn used(&mut self, bundles: &[PathBuf], produced: bool) {
        self.produced = produced;
        for path in bundles {
            // Touch the sidecar, never the artifact used for validation.
            let marker = path.with_extension("lock");
            if age(&marker) > Duration::from_secs(60)
                && let Ok(f) = File::options().write(true).open(marker)
            {
                let _ = f.set_modified(SystemTime::now());
            }
        }
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let _ = self.lock.unlock();
        static QUEUE: OnceLock<mpsc::SyncSender<Work>> = OnceLock::new();
        let queue = QUEUE.get_or_init(|| {
            let (tx, rx) = mpsc::sync_channel::<Work>(2);
            let budget = std::env::var("CARGO_JIT_DISK_MB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(512)
                .saturating_mul(1024 * 1024);
            let _ = std::thread::Builder::new().name("jit-gc".into()).spawn(move || {
                let mut last = None;
                for work in rx {
                    if !work.produced
                        && last.as_ref().is_some_and(|(path, t): &(PathBuf, std::time::Instant)| {
                            path == &work.deps && t.elapsed() < Duration::from_secs(60)
                        })
                    {
                        continue;
                    }
                    if collect(&work, budget).is_ok() {
                        last = Some((work.deps, std::time::Instant::now()));
                    }
                }
            });
            tx
        });
        let _ = queue.try_send(Work {
            dir: self.dir.clone(),
            deps: self.deps.clone(),
            produced: self.produced,
        });
    }
}

struct Work {
    dir: PathBuf,
    deps: PathBuf,
    produced: bool,
}

fn age(path: &Path) -> Duration {
    path.symlink_metadata()
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.elapsed().ok())
        .unwrap_or_default()
}

fn bundle(name: &str) -> Option<&str> {
    let (base, ext) = name.split_once('.')?;
    if let Some(hash) = base.strip_prefix("archive_") {
        return (ext == "jit" && hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit()))
            .then_some(base);
    }
    if let Some(key) = base.strip_prefix("cold_mega_") {
        let (hash, generation) = key.split_once('_').unwrap_or((key, ""));
        return (hex_key(hash)
            && (generation.is_empty() || hex_key(generation))
            && matches!(ext, "dll" | "current" | "syms" | "spec" | "rs" | "dll.lib" | "dll.exp"))
        .then(|| &base[..26]);
    }
    let key = base.strip_prefix("cold_bundle_")?;
    let mut segments = key.split('_');
    let hash = segments.next()?;
    if !hex_key(hash) || !segments.all(|s| matches!(s, "a" | "b")) {
        return None;
    }
    let base = &base[..("cold_bundle_".len() + hash.len())];
    if matches!(
        ext,
        "rs" | "rsp" | "so" | "dll" | "dylib" | "shards" | "dll.lib" | "dll.exp" | "lock" | "id"
    ) {
        return Some(base);
    }
    let (pid, suffix) = ext.strip_prefix("tmp.")?.split_once('.')?;
    let temporary = matches!(suffix, "so" | "dll" | "dylib" | "dll.lib" | "dll.exp").then_some(pid);
    temporary.and_then(|pid| pid.parse::<u32>().ok()).map(|_| base)
}

#[derive(Default)]
struct Group {
    bytes: u64,
    files: Vec<PathBuf>,
    age: Option<Duration>,
    orphan: bool,
    epoch: Option<(PathBuf, File)>,
}

// Fail closed for legacy directories containing unknown files or links.
// Rustc owns the sessions inside each epoch, so evict only complete epochs.
fn measure(path: &Path, depth: u8, g: &mut Group) -> Option<()> {
    for entry in fs::read_dir(path).ok()? {
        let entry = entry.ok()?;
        let kind = entry.file_type().ok()?;
        let p = entry.path();
        if kind.is_dir() && depth > 0 {
            measure(&p, depth - 1, g)?;
        } else if kind.is_file()
            && (p.file_name()? == "jit-session-v1.blake3"
                || matches!(
                    p.extension()?.to_str()?,
                    "bin" | "obj" | "o" | "rmeta" | "lock" | "bc" | "dwo"
                )
                || p.file_name()?
                    .to_str()?
                    .strip_prefix("cargo_jit_asm_v2_")
                    .and_then(|s| s.strip_suffix(std::env::consts::DLL_SUFFIX))
                    .is_some_and(hex_key))
        {
            g.bytes = g.bytes.saturating_add(entry.metadata().ok()?.len());
            g.age = Some(g.age?.min(age(&p)));
        } else {
            return None;
        }
    }
    Some(())
}

fn hex_key(s: &str) -> bool {
    s.len() == 16 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn config(name: &str) -> bool {
    let ident = |s: &str| !s.is_empty() && s.chars().all(|c| c == '_' || c.is_alphanumeric());
    name.strip_prefix("graph-").is_some_and(ident)
        || name.rsplit_once('_').is_some_and(|(prefix, key)| ident(prefix) && hex_key(key))
}

fn epochs(root: &Path, groups: &mut Vec<Group>, nested: bool) {
    let Ok(entries) = fs::read_dir(root) else { return };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if !entry.file_type().is_ok_and(|t| t.is_dir()) {
            continue;
        }
        let owned = if nested {
            config(name)
        } else {
            name.strip_prefix("clif-incr-").is_some_and(hex_key)
        };
        if !owned {
            continue;
        }
        let path = entry.path();
        let Ok(file) = pin_file(&path) else { continue };
        if file.try_lock().is_err() {
            // A live toolchain may still contain configurations abandoned
            // by previous workers. Each live configuration is pinned too.
            if !nested {
                epochs(&path, groups, true);
            }
            continue;
        }
        // Release before walking. Never wait for a worker or block its startup.
        if file.unlock().is_err() {
            continue;
        }
        let mut g = Group { age: Some(age(&path)), ..Group::default() };
        if measure(&path, 6, &mut g).is_some() {
            g.epoch = Some((path, file));
            groups.push(g);
        }
    }
}

fn collect(work: &Work, budget: u64) -> io::Result<()> {
    let mut groups = BTreeMap::<String, Group>::new();
    for entry in fs::read_dir(&work.dir)?.flatten() {
        let name = entry.file_name();
        if let Some((hash, pid)) = name
            .to_str()
            .and_then(|s| s.strip_prefix("archive_"))
            .and_then(|s| s.strip_suffix(".partial"))
            .and_then(|s| s.split_once('.'))
            && hash.len() == 16
            && hash.bytes().all(|b| b.is_ascii_hexdigit())
            && exited(pid)
            && entry.file_type()?.is_file()
        {
            let _ = fs::remove_file(entry.path());
            continue;
        }
        let Some(key) = name.to_str().and_then(bundle) else { continue };
        if !entry.file_type()?.is_file() {
            continue;
        }
        let g = groups.entry(key.into()).or_default();
        let path = entry.path();
        if path.extension().is_some_and(|e| e == "lock")
            && entry.metadata()?.len() <= 32
            && let Ok(owner) = fs::read_to_string(&path)
            && let Some(pid) = owner.trim().strip_prefix("dag ")
        {
            g.orphan = exited(pid);
        }
        let a = age(&path);
        g.age = Some(g.age.unwrap_or(a).min(a));
        g.bytes = g.bytes.saturating_add(entry.metadata()?.len());
        g.files.push(path);
    }
    let mut groups: Vec<_> = groups.into_values().collect();
    if work.dir.ends_with("clif-deps")
        && let Some(root) = work.dir.parent()
    {
        epochs(root, &mut groups, false);
    }
    if let Some(root) = work.dir.parent()
        && work.dir.ends_with("cold-bundles")
    {
        epochs(root, &mut groups, false);
        for slot in 1..16 {
            let worker = root.join(format!("worker-{slot}"));
            let base = worker.join("jit-daemon");
            if worker.symlink_metadata().is_ok_and(|m| m.is_dir())
                && base.symlink_metadata().is_ok_and(|m| m.is_dir())
            {
                epochs(&base, &mut groups, false);
                reap_archives(&base.join("clif-deps"));
            }
        }
        reap_archives(&root.join("clif-deps"));
    }
    groups.sort_by_key(|g| (g.orphan, g.age));
    let mut bytes = 0u64;
    let lock = File::open(work.dir.join(".gc.lock"))?;
    for (i, g) in groups.into_iter().enumerate() {
        if !g.orphan {
            bytes = bytes.saturating_add(g.bytes);
        }
        let old = g.age.unwrap_or_default();
        if !g.orphan && i < 64 && bytes <= budget && old < DAY * 7 {
            continue;
        }
        if lock.try_lock().is_err() {
            return Err(io::ErrorKind::WouldBlock.into());
        }
        if let Some((path, file)) = g.epoch {
            let retired = path.with_extension(format!("retired-{}", std::process::id()));
            let movable = file.try_lock().is_ok()
                && same_dir(&file, &path)
                && age(&path) >= old
                && !retired.exists();
            // The exclusive GC lease prevents a new pin during the rename.
            #[cfg(windows)]
            drop(file);
            let moved = movable && fs::rename(&path, &retired).is_ok();
            lock.unlock()?;
            if moved {
                let _ = fs::remove_dir_all(retired);
            }
            continue;
        }
        // A producer or warm hit may have refreshed the group since the scan.
        if g.files.iter().all(|p| age(p) >= old) {
            for path in g.files {
                let _ = fs::remove_file(path);
            }
        }
        lock.unlock()?;
    }
    if !work.dir.ends_with("cold-bundles") {
        reap_archives(&work.deps);
    }
    Ok(())
}

fn exited(pid: &str) -> bool {
    pid.parse::<u32>().is_ok_and(|n| n > 0 && n.to_string() == pid && super::platform::exited(n))
}

fn reap_archives(deps: &Path) {
    if !deps.symlink_metadata().is_ok_and(|m| m.is_dir()) {
        return;
    }
    let Ok(entries) = fs::read_dir(deps) else { return };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(rest) = name.to_str().and_then(|s| s.strip_prefix("graph-")) else { continue };
        let parts: Vec<_> = rest.split('-').collect();
        if !(2..=3).contains(&parts.len())
            || parts.iter().any(|s| s.parse::<u64>().is_err())
            || !entry.file_type().is_ok_and(|t| t.is_dir())
            || !exited(parts[0])
        {
            continue;
        }
        // Never recursively delete a directory or traverse a symlink.
        if let Ok(files) = fs::read_dir(entry.path()) {
            for file in files.flatten() {
                let path = file.path();
                if file.file_type().is_ok_and(|t| t.is_file())
                    && matches!(
                        path.extension().and_then(|s| s.to_str()),
                        Some("rlib" | "rmeta" | "d")
                    )
                {
                    let _ = fs::remove_file(path);
                }
            }
            let _ = fs::remove_dir(entry.path());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reclaims_only_unpinned_configurations_and_epochs() {
        let dir = std::env::temp_dir().join(format!(
            "jit-epoch-{}-{}",
            std::process::id(),
            SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap().as_nanos()
        ));
        fs::create_dir(&dir).unwrap();
        let work =
            Work { dir: dir.join("cold-bundles"), deps: dir.join("clif-deps"), produced: true };
        fs::create_dir(&work.dir).unwrap();
        File::create(work.dir.join(".gc.lock")).unwrap();
        let live = dir.join("clif-incr-0000000000000001");
        let retired = dir.join("clif-incr-0000000000000002");
        let foreign = dir.join("clif-incr-0000000000000003");
        let cfg = live.join("graph-used");
        let obsolete = live.join("old_test_fedcba9876543210");
        for p in [&live, &retired, &foreign, &cfg, &obsolete] {
            fs::create_dir(p).unwrap();
        }
        fs::write(foreign.join("notes.txt"), "foreign").unwrap();
        fs::write(
            retired
                .join(format!("cargo_jit_asm_v2_fe8908b7e98c913e{}", std::env::consts::DLL_SUFFIX)),
            "asm",
        )
        .unwrap();
        fs::write(retired.join("jit-session-v1.blake3"), [0; 96]).unwrap();
        for p in [&cfg, &obsolete] {
            fs::write(p.join("dep-graph.bin"), "graph").unwrap();
        }
        let pins = Pins::default();
        pins.hold(&live).unwrap();
        pins.hold(&cfg).unwrap();
        collect(&work, 0).unwrap();
        assert!(cfg.exists() && foreign.exists() && !retired.exists() && !obsolete.exists());
        drop(pins);
        collect(&work, 0).unwrap();
        assert!(!live.exists() && foreign.exists());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn groups_msvc_shards_with_their_manifest() {
        let group = bundle("cold_bundle_0000000000000000.shards");
        assert!(group.is_some());
        assert_eq!(bundle("cold_bundle_0000000000000000_a_b.dll.lib"), group);
        assert_eq!(bundle("cold_bundle_0000000000000000_b.tmp.42.dll.exp"), group);
        assert_eq!(bundle("cold_bundle_0000000000000000_backup.dll"), None);
    }

    #[test]
    fn protects_readers_and_collects_only_owned_outputs() {
        let dir = std::env::temp_dir().join(format!(
            "jit-gc-{}-{}",
            std::process::id(),
            SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap().as_nanos()
        ));
        fs::create_dir(&dir).unwrap();
        let work = Work { deps: dir.clone(), dir: dir.clone(), produced: true };
        let guard = File::create(dir.join(".gc.lock")).unwrap();
        guard.lock_shared().unwrap();
        let old = dir.join("cold_bundle_0000000000000000.so");
        let new = dir.join("cold_bundle_0000000000000001.so");
        let other = dir.join("cold_bundle_0000000000000000.data");
        for path in [&old, &new, &other] {
            fs::write(path, "abc").unwrap();
        }
        File::options()
            .write(true)
            .open(&old)
            .unwrap()
            .set_modified(SystemTime::now() - DAY)
            .unwrap();
        assert_eq!(collect(&work, 3).unwrap_err().kind(), io::ErrorKind::WouldBlock);
        assert!(old.exists());
        guard.unlock().unwrap();
        let live = dir.join(format!("graph-{}-0-1", std::process::id()));
        let dead = dir.join("graph-2147483647-0-1");
        for path in [&live, &dead] {
            fs::create_dir(path).unwrap();
            fs::write(path.join("liba.rlib"), "x").unwrap();
        }
        collect(&work, 3).unwrap();
        assert!(!dead.exists() && live.join("liba.rlib").exists());
        assert!(!old.exists() && new.exists() && other.exists());
        let marker = new.with_extension("lock");
        fs::write(&marker, "dag 2147483647\n").unwrap();
        collect(&work, 100).unwrap();
        assert!(!new.exists() && !marker.exists() && other.exists());
        fs::remove_dir_all(dir).unwrap();
    }
}
