//! Restart cache for immutable upstream archives. A single atomic file binds
//! the read set, parent identities and payload. The archive is materialized in
//! a fresh generation before rustc sees it. Never trust a partial publication.
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{OnceLock, mpsc};

use super::inputs::{self, Dependencies};

const MAX_HEADER: usize = 4 * 1024 * 1024;
const MAX_ARCHIVE: u64 = 512 * 1024 * 1024;

#[derive(Clone)]
pub struct Entry {
    pub path: PathBuf,
    pub token: u64,
}

struct Save {
    entry: Entry,
    source: PathBuf,
    stamp: u64,
    deps: Dependencies,
}

impl Entry {
    pub fn restore(&mut self, archive: &Path) -> Option<Dependencies> {
        if !self.path.symlink_metadata().ok()?.is_file() {
            return None;
        }
        let mut f = File::open(&self.path).ok()?;
        if !f.metadata().ok()?.is_file() {
            return None;
        }
        let mut size = [0; 4];
        f.read_exact(&mut size).ok()?;
        let size = u32::from_le_bytes(size) as usize;
        if size > MAX_HEADER {
            return None;
        }
        let mut header_hash = [0; 32];
        f.read_exact(&mut header_hash).ok()?;
        let mut header = vec![0; size];
        f.read_exact(&mut header).ok()?;
        if blake3::hash(&header).as_bytes() != &header_hash {
            return None;
        }
        let (key, token, set): (String, u64, inputs::Manifest) =
            serde_json::from_slice(&header).ok()?;
        if self.path.file_name()? != key.as_str() {
            return None;
        }

        let mut checksum = [0; 32];
        f.read_exact(&mut checksum).ok()?;
        let len = f.metadata().ok()?.len().checked_sub((size + 68) as u64)?;
        if len == 0 || len > MAX_ARCHIVE {
            return None;
        }
        let mut hasher = blake3::Hasher::new();
        hasher.update(&header);
        let mut dest = File::create_new(archive).ok()?;
        // Validate the captured inputs alongside large archive transfers.
        // Both must finish before this generation can be scheduled.
        let mut copy =
            || transfer(&mut (&mut f).take(len + 1), &mut dest, &mut hasher).ok() == Some(len);
        let deps = if len >= 1024 * 1024 {
            std::thread::scope(|scope| {
                let check = std::thread::Builder::new()
                    .spawn_scoped(scope, move || Dependencies::restore(set))
                    .ok()?;
                let copied = copy();
                check.join().ok()?.filter(|_| copied)
            })
        } else {
            Dependencies::restore(set).filter(|_| copy())
        };
        drop(dest);
        let Some(deps) = deps.filter(|_| hasher.finalize().as_bytes() == &checksum) else {
            let _ = fs::remove_file(archive);
            return None;
        };
        if f.metadata()
            .ok()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.elapsed().ok())
            .is_some_and(|age| age.as_secs() > 60)
        {
            let _ = f.set_modified(std::time::SystemTime::now());
        }
        self.token = token;
        Some(deps)
    }

    pub fn save(&self, source: &Path, stamp: u64, deps: &Dependencies) {
        static QUEUE: OnceLock<mpsc::SyncSender<Save>> = OnceLock::new();
        let queue = QUEUE.get_or_init(|| {
            let (tx, rx) = mpsc::sync_channel::<Save>(8);
            let _ = std::thread::Builder::new().name("jit-checkpoint".into()).spawn(move || {
                for job in rx {
                    let tmp =
                        job.entry.path.with_extension(format!("{}.partial", std::process::id()));
                    if let Ok(mut f) = File::create_new(&tmp)
                        && job
                            .publish(&mut f)
                            .and_then(|_| fs::rename(&tmp, &job.entry.path))
                            .is_err()
                    {
                        let _ = fs::remove_file(&tmp);
                    }
                }
            });
            tx
        });
        let _ = queue.try_send(Save {
            entry: self.clone(),
            source: source.into(),
            stamp,
            deps: deps.clone(),
        });
    }
}

fn transfer(r: &mut impl Read, w: &mut impl Write, h: &mut blake3::Hasher) -> io::Result<u64> {
    let mut buf = vec![0; 128 * 1024];
    let mut total = 0;
    loop {
        let n = r.read(&mut buf)?;
        if n == 0 {
            return Ok(total);
        }
        h.update(&buf[..n]);
        w.write_all(&buf[..n])?;
        total += n as u64;
    }
}

impl Save {
    fn publish(&self, f: &mut File) -> io::Result<()> {
        use std::io::{Seek, SeekFrom};
        let (len, id) = inputs::artifact(&self.source)?;
        if id != self.stamp || len == 0 || len > MAX_ARCHIVE {
            return Err(io::Error::other("archive changed"));
        }
        let key = self.entry.path.file_name().unwrap().to_str().unwrap();
        let header = serde_json::to_vec(&(key, self.entry.token, self.deps.manifest()))?;
        if header.len() > MAX_HEADER {
            return Err(io::Error::other("read set too large"));
        }
        f.write_all(&(header.len() as u32).to_le_bytes())?;
        f.write_all(blake3::hash(&header).as_bytes())?;
        f.write_all(&header)?;
        f.write_all(&[0; 32])?;
        let mut h = blake3::Hasher::new();
        h.update(&header);
        if transfer(&mut File::open(&self.source)?.take(len + 1), f, &mut h)? != len
            || inputs::artifact(&self.source)?.1 != id
            || !self.deps.unchanged()
        {
            return Err(io::Error::other("checkpoint input changed"));
        }
        f.seek(SeekFrom::Start(36 + header.len() as u64))?;
        f.write_all(h.finalize().as_bytes())
    }
}
