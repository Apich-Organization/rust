//! Multi-level high-speed concurrent cache for `jit-daemon`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

#[derive(Clone, Debug)]
pub struct CachedColdCrate {
    pub name: String,
    pub rmeta_bytes: Arc<[u8]>,
    pub dylib_path: Option<PathBuf>,
    pub content_hash: u64,
}

pub struct JitCache {
    cold_crates: RwLock<HashMap<String, Arc<CachedColdCrate>>>,
    rmeta_vfs: RwLock<HashMap<String, Arc<[u8]>>>,
    symbols: RwLock<HashMap<String, usize>>,
    file_hashes: RwLock<HashMap<PathBuf, u64>>,
    hits: AtomicUsize,
    misses: AtomicUsize,
}

impl JitCache {
    pub fn new() -> Self {
        Self {
            cold_crates: RwLock::new(HashMap::new()),
            rmeta_vfs: RwLock::new(HashMap::new()),
            symbols: RwLock::new(HashMap::new()),
            file_hashes: RwLock::new(HashMap::new()),
            hits: AtomicUsize::new(0),
            misses: AtomicUsize::new(0),
        }
    }

    pub fn insert_cold_crate(&self, entry: CachedColdCrate) {
        if let Ok(mut g) = self.cold_crates.write() {
            g.insert(entry.name.clone(), Arc::new(entry));
        }
    }

    pub fn get_cold_crate(&self, name: &str) -> Option<Arc<CachedColdCrate>> {
        let res = self.cold_crates.read().ok().and_then(|g| g.get(name).cloned());
        if res.is_some() {
            self.hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
        }
        res
    }

    pub fn store_rmeta(&self, key: impl Into<String>, bytes: Arc<[u8]>) {
        if let Ok(mut g) = self.rmeta_vfs.write() {
            g.insert(key.into(), bytes);
        }
    }

    pub fn load_rmeta(&self, key: &str) -> Option<Arc<[u8]>> {
        let res = self.rmeta_vfs.read().ok().and_then(|g| g.get(key).cloned());
        if res.is_some() {
            self.hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
        }
        res
    }

    pub fn register_symbol(&self, name: impl Into<String>, addr: usize) {
        if let Ok(mut g) = self.symbols.write() {
            g.insert(name.into(), addr);
        }
    }

    pub fn lookup_symbol(&self, name: &str) -> Option<usize> {
        let res = self.symbols.read().ok().and_then(|g| g.get(name).copied());
        if res.is_some() {
            self.hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
        }
        res
    }

    pub fn get_or_update_file_hash(&self, path: &Path, new_hash: u64) -> bool {
        if let Ok(g) = self.file_hashes.read()
            && g.get(path).copied() == Some(new_hash)
        {
            self.hits.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut g) = self.file_hashes.write() {
            let changed = g.get(path).copied() != Some(new_hash);
            g.insert(path.to_path_buf(), new_hash);
            changed
        } else {
            true
        }
    }

    pub fn invalidate_hot(&self) {
        if let Ok(mut g) = self.symbols.write() {
            g.clear();
        }
    }

    pub fn clear_all(&self) {
        if let Ok(mut g) = self.cold_crates.write() {
            g.clear();
        }
        if let Ok(mut g) = self.rmeta_vfs.write() {
            g.clear();
        }
        if let Ok(mut g) = self.symbols.write() {
            g.clear();
        }
        if let Ok(mut g) = self.file_hashes.write() {
            g.clear();
        }
    }

    pub fn counts(&self) -> (usize, usize, usize, usize) {
        let cold = self.cold_crates.read().map(|g| g.len()).unwrap_or(0);
        let rmeta = self.rmeta_vfs.read().map(|g| g.len()).unwrap_or(0);
        let misses = self.misses.load(Ordering::Relaxed);
        let hits = self.hits.load(Ordering::Relaxed);
        (cold, rmeta, misses, hits)
    }
}

impl Default for JitCache {
    fn default() -> Self {
        Self::new()
    }
}
