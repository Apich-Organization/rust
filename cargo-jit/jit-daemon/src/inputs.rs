//! Track rustc read sets by invocation. Only legacy snapshots scan the package tree.
//! Directory stamps cover membership only. Always re-stat files for in-place edits.
use std::collections::{HashMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;
use std::{fs, io};

use cargo_jit_proto::CrateUnit;

pub fn fingerprint(value: impl Hash) -> u64 {
    let mut h = DefaultHasher::new();
    value.hash(&mut h);
    h.finish()
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
struct Stamp {
    modified: SystemTime,
    len: u64,
    #[cfg(unix)]
    identity: (u64, u64, i64, i64),
    #[cfg(windows)]
    identity: (u32, u64, i64),
}

impl Stamp {
    fn read(path: &Path) -> io::Result<Self> {
        #[cfg(windows)]
        {
            let file = super::platform::attributes(path)?;
            let m = file.metadata()?;
            Ok(Self {
                modified: m.modified()?,
                len: m.len(),
                identity: super::platform::file_id(&file)?,
            })
        }
        #[cfg(unix)]
        Self::from_metadata(&path.metadata()?)
    }

    fn changed_since(&self, started: SystemTime) -> bool {
        #[cfg(unix)]
        if let Ok(start) = started.duration_since(SystemTime::UNIX_EPOCH)
            && (self.identity.2, self.identity.3)
                >= (start.as_secs() as i64, start.subsec_nanos() as i64)
        {
            return true;
        }
        #[cfg(windows)]
        if let Ok(start) = started.duration_since(SystemTime::UNIX_EPOCH)
            && i128::from(self.identity.2) - 116_444_736_000_000_000
                >= (start.as_nanos() / 100) as i128
        {
            return true;
        }
        self.modified >= started
    }

    #[cfg(unix)]
    fn from_metadata(m: &fs::Metadata) -> io::Result<Self> {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;
        Ok(Self {
            modified: m.modified()?,
            len: m.len(),
            #[cfg(unix)]
            identity: (m.dev(), m.ino(), m.ctime(), m.ctime_nsec()),
        })
    }
}

struct ReadRevision {
    revision: u64,
    deps: Dependencies,
    config: Option<u64>,
}

#[derive(Default)]
pub struct Index {
    // Successful compilation without a usable read set can mean that an
    // editor saved before watches were installed. Never publish that result.
    pub capture_failed: bool,
    tracked: HashMap<u64, ReadRevision>,
    revision: u64,
    // Only successful compilations are eligible for edit/undo.
    history: std::collections::VecDeque<(u64, ReadRevision)>,
    files: HashMap<PathBuf, (Stamp, u64)>,
    dirs: HashMap<PathBuf, (Stamp, Arc<[PathBuf]>)>,
}

#[derive(Default)]
pub struct Sources {
    packages: HashMap<PathBuf, Vec<(PathBuf, u64)>>,
    revisions: HashMap<u64, u64>,
}

fn unit_id(unit: &CrateUnit) -> u64 {
    fingerprint((
        &unit.crate_root,
        &unit.crate_name,
        &unit.crate_type,
        &unit.rustc_args,
        &unit.env,
        unit.is_primary,
    ))
}

impl Sources {
    pub fn hash(&self, unit: &CrateUnit, exclude: Option<&Path>) -> u64 {
        if let Some(revision) = self.revisions.get(&unit_id(unit)) {
            return *revision;
        }
        let mut h = DefaultHasher::new();
        for (path, digest) in &self.packages[&unit.source_root] {
            if Some(path.as_path()) != exclude {
                (path, digest).hash(&mut h);
            }
        }
        h.finish()
    }
}

impl Index {
    /// Cargo captures have rustc dep-info. A generation describes a successful
    /// compiler read set, never a guess based on a package-wide directory walk.
    /// Legacy snapshots lack a one-to-one mapping between units and invocations.
    pub fn validate(&mut self, units: &[CrateUnit]) -> io::Result<Sources> {
        self.capture_failed = false;
        if units.iter().any(|unit| unit.rustc_args.is_empty()) {
            return self.scan(units);
        }
        // A read set owns its own lock. Validate independent upstream units
        // concurrently, then allocate generations in stable input order.
        let mut checks: Vec<_> = units.iter().map(|unit| (unit_id(unit), None)).collect();
        let validate = |batch: &mut [(u64, Option<u64>)]| {
            for (id, result) in batch {
                if let Some(record) = self.tracked.get(id)
                    && record.deps.unchanged()
                {
                    *result = Some(record.revision);
                }
            }
        };
        // Most requests have just one to three hot units. Avoid thread
        // setup for those and for cold starts with no records to check.
        if checks.len() >= 4 && self.tracked.len() >= 4 {
            let lanes = std::thread::available_parallelism().map_or(1, |n| n.get()).min(4);
            let chunk = checks.len().div_ceil(lanes);
            std::thread::scope(|scope| {
                let mut batches = checks.chunks_mut(chunk);
                let first = batches.next().unwrap();
                for batch in batches {
                    scope.spawn(move || validate(batch));
                }
                validate(first);
            });
        } else {
            validate(&mut checks);
        }
        let mut sources = Sources::default();
        for (id, previous) in checks {
            let revision = previous.unwrap_or_else(|| {
                self.retire(id);
                self.revision += 1;
                self.revision
            });
            sources.revisions.insert(id, revision);
        }
        Ok(sources)
    }

    pub fn live_revisions(&self) -> HashSet<u64> {
        self.tracked
            .values()
            .chain(self.history.iter().map(|(_, r)| r))
            .map(|r| r.revision)
            .collect()
    }

    fn retire(&mut self, id: u64) {
        if let Some(record) = self.tracked.remove(&id)
            && record.config.is_some()
        {
            self.history.push_front((id, record));
            self.history.truncate(16);
        }
    }

    pub fn remember(&mut self, unit: &CrateUnit, sources: &Sources, config: u64) {
        let id = unit_id(unit);
        if let Some(record) = self.tracked.get_mut(&id)
            && sources.revisions.get(&id) == Some(&record.revision)
        {
            record.config = Some(config);
        }
    }

    /// The active read set may belong to a different configuration. Restore
    /// only a complete read set for this exact parent generation and environment.
    pub fn restore(&mut self, unit: &CrateUnit, sources: &mut Sources, config: u64) -> bool {
        let id = unit_id(unit);
        let Some(current) = sources.revisions.get_mut(&id) else { return false };
        if let Some(active) = self.tracked.get(&id) {
            if active.config == Some(config) && active.revision == *current {
                return false;
            }
            self.retire(id);
            self.revision += 1;
            *current = self.revision;
        }
        let Some(pos) = self.history.iter().position(|(key, record)| {
            *key == id && record.config == Some(config) && record.deps.unchanged()
        }) else {
            return false;
        };
        let (_, record) = self.history.remove(pos).unwrap();
        *current = record.revision;
        self.tracked.insert(id, record);
        true
    }

    // A save between compilation and installing notifications must wake us
    // even if the kernel could not have reported it yet.
    pub fn changed_since_capture(&self, units: &[CrateUnit]) -> bool {
        units.iter().any(|u| self.tracked.get(&unit_id(u)).is_some_and(|r| !r.deps.unchanged()))
    }

    pub fn watch_paths(&self, units: &[CrateUnit], previous: &[PathBuf]) -> Vec<PathBuf> {
        let mut missing: HashSet<_> = units.iter().map(|u| u.crate_root.as_path()).collect();
        let mut paths: HashSet<_> = missing.iter().map(|p| p.to_path_buf()).collect();
        for record in self.tracked.values() {
            let set = record.deps.0.lock().unwrap();
            if set.files.iter().any(|(path, _, _)| units.iter().any(|u| u.crate_root == *path)) {
                for (path, _, _) in &set.files {
                    missing.remove(path.as_path());
                }
                paths.extend(set.files.iter().map(|(path, _, _)| path.clone()));
                paths.extend(set.absent.iter().cloned());
            }
        }
        // An unsuccessful edit removes its read set from the freshness index.
        // Keep watching the old paths for repairs, without trusting their contents.
        if !missing.is_empty() {
            paths.extend(previous.iter().cloned());
        }
        paths.into_iter().collect()
    }

    pub fn publish(&mut self, unit: &CrateUnit, sources: &Sources, deps: Dependencies) {
        let id = unit_id(unit);
        if let Some(&revision) = sources.revisions.get(&id) {
            if self.tracked.len() >= 4096 {
                self.tracked.clear();
            }
            self.tracked.insert(id, ReadRevision { revision, deps, config: None });
        }
    }

    fn digest(&mut self, path: &Path, stamp: Stamp) -> io::Result<u64> {
        if let Some((old, digest)) = self.files.get(path)
            && *old == stamp
        {
            return Ok(*digest);
        }
        let digest = fingerprint(fs::read(path)?);
        if Stamp::read(path)? != stamp {
            return Err(io::Error::other(format!("{} changed during scan", path.display())));
        }
        self.files.insert(path.to_owned(), (stamp, digest));
        Ok(digest)
    }

    fn walk(
        &mut self,
        src: &Path,
        dir: &Path,
        seen: &mut HashSet<PathBuf>,
        files: &mut Vec<(PathBuf, u64)>,
    ) -> io::Result<()> {
        if !seen.insert(dir.canonicalize()?) {
            return Ok(());
        }
        let stamp = Stamp::read(dir)?;
        // Re-read recently modified directories so rapid edits within one
        // filesystem timestamp tick never serve a stale directory listing.
        let racily_recent = SystemTime::now()
            .checked_sub(std::time::Duration::from_secs(2))
            .is_some_and(|cutoff| stamp.changed_since(cutoff));
        if racily_recent || self.dirs.get(dir).is_none_or(|(old, _)| *old != stamp) {
            let entries =
                fs::read_dir(dir)?.map(|e| e.map(|e| e.path())).collect::<io::Result<Vec<_>>>()?;
            self.dirs.insert(dir.to_owned(), (stamp, entries.into()));
        }
        let entries = Arc::clone(&self.dirs[dir].1);
        for path in entries.iter() {
            let name = path.file_name().unwrap_or_default();
            if name == "target" || name.as_encoded_bytes().starts_with(b".") {
                continue;
            }
            let meta = path.metadata()?;
            if meta.is_dir() {
                self.walk(src, path, seen, files)?;
            } else if meta.is_file()
                && (path.extension().is_some_and(|e| e == "rs") || path.starts_with(src))
            {
                #[cfg(unix)]
                let stamp = Stamp::from_metadata(&meta)?;
                #[cfg(windows)]
                let stamp = Stamp::read(path)?;
                files.push((path.clone(), self.digest(path, stamp)?));
            }
        }
        Ok(())
    }

    pub fn scan(&mut self, units: &[CrateUnit]) -> io::Result<Sources> {
        if self.files.len() + self.dirs.len() > 100_000 {
            self.files.clear();
            self.dirs.clear();
        }
        let mut roots = HashMap::<_, Vec<_>>::new();
        for unit in units {
            let paths = roots.entry(unit.source_root.clone()).or_default();
            paths.push(unit.manifest_path.clone());
            if !unit.crate_root.as_os_str().is_empty() {
                paths.push(unit.crate_root.clone());
            }
        }
        let mut sources = Sources::default();
        for (root, paths) in roots {
            let mut files = Vec::new();
            self.walk(&root.join("src"), &root, &mut HashSet::new(), &mut files)?;
            for path in paths {
                let digest = self.digest(&path, Stamp::read(&path)?)?;
                files.push((path, digest));
            }
            files.sort_unstable();
            files.dedup();
            sources.packages.insert(root, files);
        }
        Ok(sources)
    }
}

// A Cargo rebuild can replace an rlib in place without changing --extern.
pub fn linked_inputs(snapshot: &cargo_jit_proto::WorkspaceSnapshot) -> io::Result<u64> {
    let mut h = DefaultHasher::new();
    for unit in &snapshot.hot_crates {
        let mut args = unit.rustc_args.iter();
        while let Some(arg) = args.next() {
            let spec = if arg == "--extern" {
                args.next().map(String::as_str)
            } else {
                arg.strip_prefix("--extern=")
            };
            if let Some((_, path)) = spec.and_then(|s| s.split_once('=')) {
                Stamp::read(&snapshot.workspace_root.join(path))?.hash(&mut h);
            }
        }
    }
    if snapshot.rustc_path.is_absolute() {
        Stamp::read(&snapshot.rustc_path)?.hash(&mut h);
    }
    Ok(h.finish())
}

/// Captured after a successful compilation only. Rustc writes one empty make
/// rule per input (including include_bytes!, #[path] and tracked macro files).
/// Reading those rules avoids splitting paths at drive letters or escaped spaces.
#[derive(Clone, Debug)]
pub struct Dependencies(Arc<Mutex<ReadSet>>);

#[derive(Debug, Default)]
struct ReadSet {
    files: Vec<(PathBuf, Stamp, Option<Vec<u8>>)>,
    absent: Vec<PathBuf>,
}

// Dep-info lists files rustc opened. It omits the other legal spelling of
// each external module. Creating that file must expose E0761 on a warm run.
fn alternative_module(path: &Path) -> Option<PathBuf> {
    if path.extension()? != "rs" {
        return None;
    }
    if path.file_stem()? == "mod" {
        let parent = path.parent()?;
        let mut name = parent.file_name()?.to_owned();
        name.push(".rs");
        Some(parent.with_file_name(name))
    } else {
        Some(path.with_extension("").join("mod.rs"))
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Manifest {
    files: Vec<(PathBuf, Stamp, Option<[u8; 32]>)>,
    absent: Vec<PathBuf>,
}

impl Dependencies {
    pub fn manifest(&self) -> Manifest {
        let set = self.0.lock().unwrap();
        Manifest {
            files: set
                .files
                .iter()
                .map(|(p, s, b)| {
                    (p.clone(), s.clone(), b.as_ref().map(|data| *blake3::hash(data).as_bytes()))
                })
                .collect(),
            absent: set.absent.clone(),
        }
    }

    pub fn restore(m: Manifest) -> Option<Self> {
        let mut files = Vec::with_capacity(m.files.len());
        let mut remaining = 512 * 1024;
        for (path, stamp, digest) in m.files {
            let bytes = if let Some(expected) = digest {
                remaining = usize::checked_sub(remaining, usize::try_from(stamp.len).ok()?)?;
                let now = Stamp::read(&path).ok()?;
                if now.len != stamp.len || !path.is_file() {
                    return None;
                }
                let bytes = fs::read(&path).ok()?;
                if blake3::hash(&bytes).as_bytes() != &expected || now != Stamp::read(&path).ok()? {
                    return None;
                }
                Some(bytes)
            } else {
                None
            };
            files.push((path, stamp, bytes));
        }
        let set = ReadSet { files, absent: m.absent };
        let deps = Self(Arc::new(Mutex::new(set)));
        deps.unchanged().then_some(deps)
    }

    pub fn capture(cwd: &Path, reports: &[PathBuf], started: SystemTime) -> io::Result<Self> {
        let mut set = ReadSet::default();
        // Keep a bounded byte snapshot for exact verification after a touch,
        // checkout or editor save. Large inputs still invalidate on any change.
        let mut remaining = 512 * 1024;
        for path in reports {
            let report = fs::read_to_string(path)?;
            let before = set.files.len();
            for line in report.lines() {
                if line.starts_with("# env-dep:") || line.starts_with("# checksum:") {
                    break;
                }
                if let Some(input) = line.strip_suffix(':') {
                    let input = cwd.join(input.replace("\\ ", " "));
                    let stamp = Stamp::read(&input)?;
                    // If the editor raced the compiler, the file now on disk
                    // might not be the one rustc read. Don't cache the output.
                    if stamp.changed_since(started) {
                        return Err(io::Error::other("input changed during compilation"));
                    }
                    if let Some(other) = alternative_module(&input) {
                        match Stamp::read(&other) {
                            Err(e) if e.kind() == io::ErrorKind::NotFound => set.absent.push(other),
                            Err(e) => return Err(e),
                            // A new alternative may have appeared after rustc
                            // resolved the module but before dep-info was read.
                            Ok(s) if s.changed_since(started) => {
                                return Err(io::Error::other("module changed during compilation"));
                            }
                            Ok(_) => {}
                        }
                    }
                    let bytes = if stamp.len <= remaining && input.is_file() {
                        let bytes = fs::read(&input)?;
                        if Stamp::read(&input)? != stamp || bytes.len() as u64 != stamp.len {
                            return Err(io::Error::other("input changed during capture"));
                        }
                        remaining -= stamp.len;
                        Some(bytes)
                    } else {
                        None
                    };
                    set.files.push((input, stamp, bytes));
                }
            }
            if set.files.len() == before {
                return Err(io::Error::other("missing rustc dependency rules"));
            }
        }
        Ok(Self(Arc::new(Mutex::new(set))))
    }

    pub fn with_output(self, path: &Path) -> io::Result<Self> {
        self.0.lock().unwrap().files.push((path.to_owned(), Stamp::read(path)?, None));
        Ok(self)
    }

    pub fn unchanged(&self) -> bool {
        let mut set = self.0.lock().unwrap();
        if set.files.is_empty() || set.absent.iter().any(|p| p.try_exists().unwrap_or(true)) {
            return false;
        }
        for (path, old, bytes) in &mut set.files {
            let Ok(now) = Stamp::read(path) else { return false };
            if *old == now {
                continue;
            }
            let Some(expected) = bytes else { return false };
            if now.len != old.len
                || !path.is_file()
                || !fs::read(&*path).is_ok_and(|data| data == *expected)
                || !Stamp::read(path).is_ok_and(|after| after == now)
            {
                return false;
            }
            *old = now;
        }
        true
    }
}

// A bootstrap rebuild may replace a shared compiler or backend without
// touching the small rustc launcher. Sample once when loading the driver.
pub fn compiler_id(driver: &Path) -> u64 {
    let mut files = vec![(driver.to_owned(), artifact(driver).ok())];
    // PE drivers live in bin, but codegen backends always live under lib.
    let lib = driver
        .parent()
        .map(|dir| if dir.ends_with("bin") { dir.with_file_name("lib") } else { dir.to_owned() });
    if let Some(dir) = lib
        && let Ok(hosts) = fs::read_dir(dir.join("rustlib"))
    {
        for host in hosts.flatten() {
            if let Ok(backends) = fs::read_dir(host.path().join("codegen-backends")) {
                for backend in backends.flatten() {
                    let path = backend.path();
                    files.push((path.clone(), artifact(&path).ok()));
                }
            }
        }
    }
    files.sort_unstable();
    fingerprint(files)
}

pub fn artifact(path: &Path) -> io::Result<(u64, u64)> {
    let stamp = Stamp::read(path)?;
    Ok((stamp.len, fingerprint(stamp)))
}

/// rustc keeps proc macro libraries loaded indefinitely. dlopen can return
/// the old handle if Cargo relinks a library at the same path. Give each
/// generation a distinct path, and use that path in the compilation key.
pub fn version_dylibs<'a>(
    snapshot: &'a cargo_jit_proto::WorkspaceSnapshot,
    dir: &Path,
) -> io::Result<std::borrow::Cow<'a, cargo_jit_proto::WorkspaceSnapshot>> {
    let mut result = std::borrow::Cow::Borrowed(snapshot);
    for (unit_index, unit) in snapshot.hot_crates.iter().enumerate() {
        let mut args = unit.rustc_args.iter().enumerate();
        while let Some((index, arg)) = args.next() {
            let (index, prefix, spec) = if arg == "--extern" {
                let Some((i, spec)) = args.next() else { break };
                (i, "", spec.as_str())
            } else if let Some(spec) = arg.strip_prefix("--extern=") {
                (index, "--extern=", spec)
            } else {
                continue;
            };
            let Some((name, path)) = spec.split_once('=') else { continue };
            if !path.ends_with(std::env::consts::DLL_SUFFIX) {
                continue;
            }
            let source = snapshot.workspace_root.join(path);
            let stamp = Stamp::read(&source)?;
            let id = fingerprint((&source, &stamp));
            let folder = dir.join(format!("dylib-{id:016x}"));
            let version = folder.join(source.file_name().unwrap());
            if !version.is_file() {
                fs::create_dir_all(&folder)?;
                let temp = folder.join(format!("copy-{}", std::process::id()));
                fs::copy(&source, &temp)?;
                if Stamp::read(&source)? != stamp {
                    let _ = fs::remove_file(temp);
                    return Err(io::Error::other("dynamic dependency changed while copying"));
                }
                fs::rename(temp, &version)?;
            }
            result.to_mut().hot_crates[unit_index].rustc_args[index] =
                format!("{prefix}{name}={}", version.display());
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_replacement_invalidates_both_sysroot_layouts() {
        let root = std::env::temp_dir().join(format!("jit-compiler-{}", std::process::id()));
        let backends = root.join("lib/rustlib/host/codegen-backends");
        fs::create_dir_all(&backends).unwrap();
        fs::create_dir_all(root.join("bin")).unwrap();
        let drivers = [root.join("bin/driver.dll"), root.join("lib/driver.so")];
        for driver in &drivers {
            fs::write(driver, "driver").unwrap();
        }
        let backend = backends.join("cranelift");
        fs::write(&backend, "old").unwrap();
        let before = drivers.each_ref().map(|driver| compiler_id(driver));
        fs::write(&backend, "new backend").unwrap();
        for (driver, id) in drivers.iter().zip(before) {
            assert_ne!(id, compiler_id(driver));
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn only_edited_upstream_loses_its_generation() {
        let root = std::env::temp_dir().join(format!("jit-validate-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        let units: Vec<_> = (0..8)
            .map(|i| {
                let name = format!("dep{i}");
                let path = root.join(format!("{name}.rs"));
                fs::write(&path, "pub fn f() {}").unwrap();
                CrateUnit {
                    name: name.clone(),
                    crate_name: name,
                    crate_type: "lib".into(),
                    crate_root: path,
                    manifest_path: root.join("Cargo.toml"),
                    source_root: root.clone(),
                    is_hot: true,
                    edition: "2024".into(),
                    rmeta_path: None,
                    dylib_path: None,
                    rustc_args: vec!["--crate-type=lib".into()],
                    env: Default::default(),
                    hot_deps: vec![],
                    is_primary: false,
                }
            })
            .collect();
        let mut index = Index::default();
        let initial = index.validate(&units).unwrap();
        for unit in &units {
            let path = &unit.crate_root;
            let deps = Dependencies(Arc::new(Mutex::new(ReadSet {
                files: vec![(
                    path.clone(),
                    Stamp::read(path).unwrap(),
                    Some(fs::read(path).unwrap()),
                )],
                absent: vec![],
            })));
            index.publish(unit, &initial, deps);
            index.remember(unit, &initial, 10);
        }
        fs::write(&units[5].crate_root, "pub fn renamed() {}").unwrap();
        let next = index.validate(&units).unwrap();
        for (i, unit) in units.iter().enumerate() {
            assert_eq!(initial.hash(unit, None) == next.hash(unit, None), i != 5);
        }
        let unit = &units[5];
        fs::write(&unit.crate_root, "pub fn f() {}").unwrap();
        let mut undo = index.validate(&units).unwrap();
        assert!(!index.restore(unit, &mut undo, 11));
        assert!(index.restore(unit, &mut undo, 10));
        assert_eq!(initial.hash(unit, None), undo.hash(unit, None));
        // Identical bytes under a different parent or environment cannot
        // inherit an executable or read set from the previous compilation.
        assert!(!index.restore(unit, &mut undo, 11));
        assert_ne!(initial.hash(unit, None), undo.hash(unit, None));
        for unit in &units {
            fs::remove_file(&unit.crate_root).unwrap();
        }
        fs::remove_dir(root).unwrap();
    }
}
