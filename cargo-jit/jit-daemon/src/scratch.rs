//! Private tmpfs workspace shared by one driver and its archive processes.
//! The parent can reap it even when the resident process is killed.
use std::fs;
use std::os::unix::fs::{DirBuilderExt, MetadataExt};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

const ROOT: &str = "/dev/shm";
const PREFIX: &str = "cargo-jit-v1-";

fn space() -> bool {
    rustix::fs::statvfs(ROOT)
        .is_ok_and(|s| s.f_bavail.saturating_mul(s.f_frsize) > 256 * 1024 * 1024)
}

pub fn directory() -> Option<&'static Path> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    let dir = DIR.get_or_init(|| {
        if std::env::var("CARGO_JIT_SHM").as_deref() == Ok("0") || !space() {
            return None;
        }
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH).ok()?.as_nanos();
        let path = Path::new(ROOT).join(format!("{PREFIX}{}-{nonce}", std::process::id()));
        fs::DirBuilder::new().mode(0o700).create(&path).ok()?;
        let owner = path.join(".owner");
        if fs::File::create_new(&owner).is_err() {
            let _ = fs::remove_dir(&path);
            return None;
        }
        Some(path)
    });
    dir.as_deref().filter(|_| space())
}

pub fn reap() {
    let Ok(owner) = fs::metadata("/proc/self") else { return };
    let Ok(entries) = fs::read_dir(ROOT) else { return };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some((pid, nonce)) =
            name.to_str().and_then(|s| s.strip_prefix(PREFIX)).and_then(|s| s.split_once('-'))
        else {
            continue;
        };
        if pid.parse::<u32>().is_err()
            || nonce.parse::<u128>().is_err()
            || !matches!(Path::new("/proc").join(pid).try_exists(), Ok(false))
            || !entry
                .metadata()
                .is_ok_and(|m| m.is_dir() && m.uid() == owner.uid() && m.mode() & 0o777 == 0o700)
            || !entry
                .path()
                .join(".owner")
                .symlink_metadata()
                .is_ok_and(|m| m.is_file() && m.len() == 0)
        {
            continue;
        }
        let _ = fs::remove_dir_all(entry.path());
    }
}
