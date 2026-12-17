//! Minimal, zero-dependency hook registry for `cargo-jit`.
//!
//! This crate sits below all `rustc_*` compiler crates so existing compiler
//! components can call into `cargo-jit` capabilities without introducing
//! dependency cycles or large-scale invasive edits.

// `rustc_jit_hooks` intentionally has zero `rustc_*` dependencies (including `rustc_data_structures`),
// so it uses `std::collections::HashMap` rather than `FxHashMap`.
#![allow(rustc::default_hash_types, rustc::potential_query_instability)]

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

// ---------------------------------------------------------------------------
// 0. Hot workspace crate registry (for cross-crate canonical layout & hooks)
// ---------------------------------------------------------------------------

/// Only the exclusive resident driver can arm this for a prepare-only job.
static PREPARE_CANCELLED: AtomicBool = AtomicBool::new(false);

pub fn cancel_preparation(cancel: bool) {
    PREPARE_CANCELLED.store(cancel, Ordering::Release);
}

pub fn preparation_cancelled() -> bool {
    PREPARE_CANCELLED.load(Ordering::Acquire)
}

/// One resident invocation owns the compiler at a time. Measure around
/// execution in the parent so forked children need no telemetry channel.
static EXEC_MS: AtomicU64 = AtomicU64::new(0);

pub fn record_execution(duration: std::time::Duration) {
    EXEC_MS.store(duration.as_millis() as u64, Ordering::Release);
}

pub fn take_execution_ms() -> u64 {
    EXEC_MS.swap(0, Ordering::AcqRel)
}

// The resident worker serializes driver invocations. Its linker thread
// publishes a result before the backend can load any cold symbols.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum BundleState {
    Ready,
    Building,
    Failed,
}

static BUNDLE: std::sync::Mutex<BundleState> = std::sync::Mutex::new(BundleState::Ready);
static LINKED: std::sync::Condvar = std::sync::Condvar::new();

pub fn set_bundle_state(state: BundleState) {
    *BUNDLE.lock().unwrap() = state;
    LINKED.notify_all();
}

pub fn wait_for_bundle() -> bool {
    let state = LINKED.wait_while(BUNDLE.lock().unwrap(), |s| *s == BundleState::Building).unwrap();
    *state == BundleState::Ready
}

pub struct HotCrateRegistry {
    crates: RwLock<HashSet<String>>,
}

impl HotCrateRegistry {
    fn new() -> Self {
        Self { crates: RwLock::new(HashSet::new()) }
    }

    pub fn set_hot_crates<I, S>(&self, names: I)
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        if let Ok(mut guard) = self.crates.write() {
            guard.clear();
            for n in names {
                let s: String = n.into();
                if !s.is_empty() {
                    guard.insert(s.replace('-', "_"));
                }
            }
        }
    }

    pub fn refresh_from_env(&self) {
        if let Ok(val) = std::env::var("CARGO_JIT_HOT_CRATES") {
            self.set_hot_crates(val.split(',').map(str::trim).filter(|s| !s.is_empty()));
        } else if let Ok(mut guard) = self.crates.write() {
            guard.clear();
        }
    }

    pub fn is_hot_crate(&self, name: &str) -> bool {
        let norm = name.replace('-', "_");
        self.crates.read().map(|g| g.contains(&norm)).unwrap_or(false)
    }
}

pub fn hot_crates() -> &'static HotCrateRegistry {
    static REG: OnceLock<HotCrateRegistry> = OnceLock::new();
    REG.get_or_init(HotCrateRegistry::new)
}

// ---------------------------------------------------------------------------
// 1. In-memory `.rmeta` virtual file system
// ---------------------------------------------------------------------------

/// Thread-safe in-memory store for `.rmeta` blobs, eliminating disk I/O
/// between workspace crates compiled in the same daemon process.
pub struct MemRmetaStore {
    enabled: AtomicBool,
    last_rmeta_changed: AtomicBool,
    last_compile_succeeded: AtomicBool,
    entries: RwLock<HashMap<String, Arc<[u8]>>>,
    total_bytes_val: AtomicUsize,
    hashes: RwLock<HashMap<String, u64>>,
}

impl MemRmetaStore {
    const MAX_TOTAL_BYTES: usize = 512 * 1024 * 1024;

    fn new() -> Self {
        Self {
            enabled: AtomicBool::new(false),
            last_rmeta_changed: AtomicBool::new(true),
            last_compile_succeeded: AtomicBool::new(false),
            entries: RwLock::new(HashMap::new()),
            total_bytes_val: AtomicUsize::new(0),
            hashes: RwLock::new(HashMap::new()),
        }
    }

    pub fn set_compile_succeeded(&self, ok: bool) {
        self.last_compile_succeeded.store(ok, Ordering::Release);
    }

    pub fn last_compile_succeeded(&self) -> bool {
        self.last_compile_succeeded.load(Ordering::Acquire)
    }

    pub fn set_enabled(&self, enabled: bool) {
        self.enabled.store(enabled, Ordering::Release);
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Acquire)
    }

    pub fn contains(&self, key: &str) -> bool {
        let norm = normalize_rmeta_key(key);
        self.entries.read().map(|g| g.contains_key(&norm)).unwrap_or(false)
    }

    pub fn matching_rmeta_keys(&self, prefix: &str, suffix: &str) -> Vec<String> {
        let Ok(guard) = self.entries.read() else {
            return Vec::new();
        };
        let p_norm = if cfg!(windows) { prefix.to_ascii_lowercase() } else { prefix.to_owned() };
        let s_norm = if cfg!(windows) { suffix.to_ascii_lowercase() } else { suffix.to_owned() };
        guard
            .keys()
            .filter(|k| {
                if k.starts_with("blob::") {
                    return false;
                }
                let fname = k.rsplit('/').next().unwrap_or(k.as_str());
                fname.starts_with(&p_norm) && fname.ends_with(&s_norm)
            })
            .cloned()
            .collect()
    }

    pub fn store(&self, key: &str, bytes: Arc<[u8]>) {
        let _ = self.store_and_check_changed(key, bytes);
    }

    pub fn store_blob_unhashed(&self, key: &str, bytes: Arc<[u8]>) {
        let norm = normalize_rmeta_key(key);
        let new_len = bytes.len();
        if let Ok(mut guard) = self.entries.write() {
            let mut total = self.total_bytes_val.load(Ordering::Relaxed);
            if total.saturating_add(new_len) > Self::MAX_TOTAL_BYTES {
                guard.retain(|k, _| !k.starts_with("blob::"));
                total = guard.values().map(|v| v.len()).sum();
            }
            if let Some(prev) = guard.insert(norm, bytes) {
                total = total.saturating_sub(prev.len());
            }
            total = total.saturating_add(new_len);
            self.total_bytes_val.store(total, Ordering::Relaxed);
        }
    }

    /// Stores `bytes` under `key` and returns `true` if the content hash changed
    /// relative to the previous entry for `key`.
    pub fn store_and_check_changed(&self, key: &str, bytes: Arc<[u8]>) -> bool {
        let norm = normalize_rmeta_key(key);
        let new_hash = fnv1a_64(&bytes);
        let new_len = bytes.len();
        let changed = self
            .hashes
            .read()
            .ok()
            .and_then(|g| g.get(&norm).copied())
            .is_none_or(|prev| prev != new_hash);

        if let Ok(mut guard) = self.entries.write() {
            let mut total = self.total_bytes_val.load(Ordering::Relaxed);
            if total.saturating_add(new_len) > Self::MAX_TOTAL_BYTES {
                guard.retain(|k, _| !k.starts_with("blob::"));
                if let Ok(mut hguard) = self.hashes.write() {
                    hguard.retain(|k, _| !k.starts_with("blob::"));
                }
                total = guard.values().map(|v| v.len()).sum();
            }
            if let Some(prev) = guard.insert(norm.clone(), bytes) {
                total = total.saturating_sub(prev.len());
            }
            total = total.saturating_add(new_len);
            self.total_bytes_val.store(total, Ordering::Relaxed);
        }
        if let Ok(mut hguard) = self.hashes.write() {
            hguard.insert(norm, new_hash);
        }
        if changed {
            self.last_rmeta_changed.store(true, Ordering::Release);
        }
        changed
    }

    pub fn set_last_rmeta_changed(&self, changed: bool) {
        self.last_rmeta_changed.store(changed, Ordering::Release);
    }

    pub fn take_last_rmeta_changed(&self) -> bool {
        self.last_rmeta_changed.swap(false, Ordering::AcqRel)
    }

    pub fn load(&self, key: &str) -> Option<Arc<[u8]>> {
        let norm = normalize_rmeta_key(key);
        self.entries.read().ok().and_then(|g| g.get(&norm).cloned())
    }

    pub fn remove(&self, key: &str) -> Option<Arc<[u8]>> {
        let norm = normalize_rmeta_key(key);
        if let Ok(mut hguard) = self.hashes.write() {
            hguard.remove(&norm);
        }
        let Ok(mut guard) = self.entries.write() else {
            return None;
        };
        let prev = guard.remove(&norm);
        if let Some(ref p) = prev {
            let cur = self.total_bytes_val.load(Ordering::Relaxed);
            self.total_bytes_val.store(cur.saturating_sub(p.len()), Ordering::Relaxed);
        }
        prev
    }

    pub fn clear(&self) {
        if let Ok(mut guard) = self.entries.write() {
            guard.clear();
        }
        if let Ok(mut hguard) = self.hashes.write() {
            hguard.clear();
        }
        self.total_bytes_val.store(0, Ordering::Relaxed);
    }

    pub fn len(&self) -> usize {
        self.entries.read().map(|g| g.len()).unwrap_or(0)
    }

    pub fn total_bytes(&self) -> usize {
        self.total_bytes_val.load(Ordering::Relaxed)
    }
}

pub fn normalize_rmeta_key(path: &str) -> String {
    let trimmed = path.strip_prefix(r"\\?\").unwrap_or(path);
    let slash = trimmed.replace('\\', "/");
    if cfg!(windows) { slash.to_ascii_lowercase() } else { slash }
}

pub fn mem_rmeta() -> &'static MemRmetaStore {
    static STORE: OnceLock<MemRmetaStore> = OnceLock::new();
    STORE.get_or_init(MemRmetaStore::new)
}

// ---------------------------------------------------------------------------
// 2. Proc-macro in-process memoization cache
// ---------------------------------------------------------------------------

/// Memoization cache for `(macro_key, meta_hash, token_stream_hash) -> expanded_tokens`.
pub struct ProcMacroCache {
    entries: RwLock<HashMap<(u64, u64, u64), Arc<[u8]>>>,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl ProcMacroCache {
    fn new() -> Self {
        Self {
            entries: RwLock::new(HashMap::new()),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }

    pub fn get(&self, macro_key: u64, meta_hash: u64, token_hash: u64) -> Option<Arc<[u8]>> {
        let hit = self
            .entries
            .read()
            .ok()
            .and_then(|g| g.get(&(macro_key, meta_hash, token_hash)).cloned());
        if hit.is_some() {
            self.hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
        }
        hit
    }

    pub fn insert(&self, macro_key: u64, meta_hash: u64, token_hash: u64, expanded: Arc<[u8]>) {
        const MAX_ENTRIES: usize = 16_384;
        if let Ok(mut guard) = self.entries.write() {
            if guard.len() >= MAX_ENTRIES {
                guard.clear();
            }
            guard.insert((macro_key, meta_hash, token_hash), expanded);
        }
    }

    pub fn clear(&self) {
        if let Ok(mut guard) = self.entries.write() {
            guard.clear();
        }
    }

    pub fn stats(&self) -> (u64, u64) {
        (self.hits.load(Ordering::Relaxed), self.misses.load(Ordering::Relaxed))
    }
}

pub fn proc_macro_cache() -> &'static ProcMacroCache {
    static CACHE: OnceLock<ProcMacroCache> = OnceLock::new();
    CACHE.get_or_init(ProcMacroCache::new)
}

/// FNV-1a 64-bit hash helper for proc-macro cache keys without extra crates.
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

// ---------------------------------------------------------------------------
// 3. Async Borrowck registry & invalidation flag
// ---------------------------------------------------------------------------

pub type AsyncBorrowckTask = Box<dyn FnOnce() + Send + 'static>;
type AsyncBorrowckDispatcher = Box<dyn Fn(AsyncBorrowckTask) + Send + Sync + 'static>;

pub struct AsyncBorrowckRegistry {
    invalidated: AtomicBool,
    diagnostics: RwLock<Vec<String>>,
    dispatcher: RwLock<Option<AsyncBorrowckDispatcher>>,
}

impl AsyncBorrowckRegistry {
    fn new() -> Self {
        Self {
            invalidated: AtomicBool::new(false),
            diagnostics: RwLock::new(Vec::new()),
            dispatcher: RwLock::new(None),
        }
    }

    pub fn set_dispatcher<F>(&self, dispatcher: F)
    where
        F: Fn(AsyncBorrowckTask) + Send + Sync + 'static,
    {
        if let Ok(mut guard) = self.dispatcher.write() {
            *guard = Some(Box::new(dispatcher));
        }
    }

    pub fn dispatch(&self, task: AsyncBorrowckTask) {
        if let Ok(guard) = self.dispatcher.read()
            && let Some(ref disp) = *guard
        {
            disp(task);
            return;
        }
        // Fallback when no daemon thread pool is registered: run on a detached OS thread.
        std::thread::spawn(task);
    }

    pub fn mark_borrowck_failed(&self, diagnostic: impl Into<String>) {
        self.invalidated.store(true, Ordering::Release);
        if let Ok(mut guard) = self.diagnostics.write() {
            guard.push(diagnostic.into());
        }
    }

    pub fn is_run_invalidated(&self) -> bool {
        self.invalidated.load(Ordering::Acquire)
    }

    pub fn take_diagnostics(&self) -> Vec<String> {
        self.diagnostics.write().map(|mut g| std::mem::take(&mut *g)).unwrap_or_default()
    }

    pub fn reset_invalidation(&self) {
        self.invalidated.store(false, Ordering::Release);
        if let Ok(mut guard) = self.diagnostics.write() {
            guard.clear();
        }
    }
}

pub fn async_borrowck() -> &'static AsyncBorrowckRegistry {
    static REG: OnceLock<AsyncBorrowckRegistry> = OnceLock::new();
    REG.get_or_init(AsyncBorrowckRegistry::new)
}

// ---------------------------------------------------------------------------
// 4. Polymorphic MIR interception registry
// ---------------------------------------------------------------------------

pub struct PolyMirRegistry {
    intercepted_items: AtomicU64,
    fallback_items: AtomicU64,
    intercept_handler: RwLock<Option<Box<dyn Fn(&str) -> bool + Send + Sync + 'static>>>,
}

impl PolyMirRegistry {
    fn new() -> Self {
        Self {
            intercepted_items: AtomicU64::new(0),
            fallback_items: AtomicU64::new(0),
            intercept_handler: RwLock::new(None),
        }
    }

    pub fn set_handler<F>(&self, handler: F)
    where
        F: Fn(&str) -> bool + Send + Sync + 'static,
    {
        if let Ok(mut guard) = self.intercept_handler.write() {
            *guard = Some(Box::new(handler));
        }
    }

    /// Returns `true` if a registered polymorphic pipeline claimed the crate/item.
    pub fn notify_collect(&self, crate_name: &str) -> bool {
        if let Ok(guard) = self.intercept_handler.read()
            && let Some(ref handler) = *guard
        {
            return handler(crate_name);
        }
        false
    }

    pub fn record_intercepted(&self) {
        self.intercepted_items.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_fallback(&self) {
        self.fallback_items.fetch_add(1, Ordering::Relaxed);
    }

    pub fn stats(&self) -> (u64, u64) {
        (
            self.intercepted_items.load(Ordering::Relaxed),
            self.fallback_items.load(Ordering::Relaxed),
        )
    }

    pub fn reset_stats(&self) {
        self.intercepted_items.store(0, Ordering::Relaxed);
        self.fallback_items.store(0, Ordering::Relaxed);
    }
}

pub fn poly_mir() -> &'static PolyMirRegistry {
    static REG: OnceLock<PolyMirRegistry> = OnceLock::new();
    REG.get_or_init(PolyMirRegistry::new)
}

// ---------------------------------------------------------------------------
// 5. Lazy Debuginfo (PC -> MIR Span table)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PcSpanEntry {
    pub func_symbol: String,
    pub offset: u32,
    pub file: String,
    pub line: u32,
    pub col: u32,
}

pub struct LazyDebugInfoTable {
    by_symbol: RwLock<HashMap<String, Vec<PcSpanEntry>>>,
    pc_ranges: RwLock<Vec<(usize, usize, PcSpanEntry)>>,
}

impl LazyDebugInfoTable {
    fn new() -> Self {
        Self { by_symbol: RwLock::new(HashMap::new()), pc_ranges: RwLock::new(Vec::new()) }
    }

    pub fn record_span(&self, entry: PcSpanEntry) {
        if let Ok(mut guard) = self.by_symbol.write() {
            let list = guard.entry(entry.func_symbol.clone()).or_default();
            list.push(entry);
        }
    }

    pub fn record_pc_range(&self, start: usize, end: usize, entry: PcSpanEntry) {
        if end <= start {
            return;
        }
        if let Ok(mut guard) = self.pc_ranges.write() {
            guard.push((start, end, entry));
        }
    }

    pub fn finalize_pc_ranges(&self) {
        if let Ok(mut guard) = self.pc_ranges.write() {
            guard.sort_unstable_by_key(|(s, _, _)| *s);
        }
        if let Ok(mut guard) = self.by_symbol.write() {
            for list in guard.values_mut() {
                list.sort_unstable_by_key(|e| e.offset);
            }
        }
    }

    pub fn lookup_pc(&self, pc: usize) -> Option<PcSpanEntry> {
        let guard = self.pc_ranges.read().ok()?;
        let idx = guard.partition_point(|(s, _, _)| *s <= pc);
        let i = idx.checked_sub(1)?;
        let (start, end, ref entry) = guard[i];
        if pc >= start && pc < end { Some(entry.clone()) } else { None }
    }

    pub fn clear_pc_ranges(&self) {
        if let Ok(mut guard) = self.pc_ranges.write() {
            guard.clear();
        }
    }

    pub fn lookup(&self, func_symbol: &str, offset: u32) -> Option<PcSpanEntry> {
        let guard = self.by_symbol.read().ok()?;
        let list = guard.get(func_symbol)?;
        let idx = list.partition_point(|e| e.offset <= offset);
        idx.checked_sub(1).and_then(|i| list.get(i).cloned())
    }

    pub fn snapshot(&self) -> Vec<PcSpanEntry> {
        self.by_symbol
            .read()
            .map(|g| g.values().flat_map(|v| v.iter().cloned()).collect())
            .unwrap_or_default()
    }

    pub fn clear(&self) {
        if let Ok(mut guard) = self.by_symbol.write() {
            guard.clear();
        }
        self.clear_pc_ranges();
    }
}

pub fn lazy_debuginfo() -> &'static LazyDebugInfoTable {
    static TABLE: OnceLock<LazyDebugInfoTable> = OnceLock::new();
    TABLE.get_or_init(LazyDebugInfoTable::new)
}

// ---------------------------------------------------------------------------
// 6. DepGraph precision test registry & call-graph cache
// ---------------------------------------------------------------------------

pub struct FunctionCallGraphCache {
    crates: RwLock<HashMap<String, (HashMap<String, Vec<String>>, bool)>>,
}

impl FunctionCallGraphCache {
    fn new() -> Self {
        Self { crates: RwLock::new(HashMap::new()) }
    }

    pub fn get_crate_callees(&self, crate_key: &str) -> (HashMap<String, Vec<String>>, bool) {
        self.crates.read().ok().and_then(|g| g.get(crate_key).cloned()).unwrap_or_default()
    }

    pub fn update_crate_callees(
        &self,
        crate_key: &str,
        map: HashMap<String, Vec<String>>,
        has_unsize: bool,
    ) {
        if let Ok(mut guard) = self.crates.write() {
            guard.insert(crate_key.to_owned(), (map, has_unsize));
        }
    }

    pub fn with_crate_callees_mut<R>(
        &self,
        crate_key: &str,
        f: impl FnOnce(&mut HashMap<String, Vec<String>>, &mut bool) -> R,
    ) -> R {
        let mut guard = self.crates.write().unwrap();
        let entry = guard.entry(crate_key.to_owned()).or_default();
        f(&mut entry.0, &mut entry.1)
    }

    pub fn clear(&self) {
        if let Ok(mut guard) = self.crates.write() {
            guard.clear();
        }
    }
}

pub fn call_graph() -> &'static FunctionCallGraphCache {
    static CACHE: OnceLock<FunctionCallGraphCache> = OnceLock::new();
    CACHE.get_or_init(FunctionCallGraphCache::new)
}

pub struct DepGraphTestRegistry {
    dirty_tests: RwLock<Option<Vec<String>>>,
    total_tests: AtomicUsize,
    skipped_clean: AtomicUsize,
}

impl DepGraphTestRegistry {
    fn new() -> Self {
        Self {
            dirty_tests: RwLock::new(None),
            total_tests: AtomicUsize::new(0),
            skipped_clean: AtomicUsize::new(0),
        }
    }

    pub fn set_dirty_tests(&self, tests: Option<Vec<String>>) {
        if let Ok(mut guard) = self.dirty_tests.write() {
            *guard = tests;
        }
    }

    pub fn set_counts(&self, total: usize, skipped_clean: usize) {
        self.total_tests.store(total, Ordering::Release);
        self.skipped_clean.store(skipped_clean, Ordering::Release);
    }

    pub fn total_test_count(&self) -> usize {
        self.total_tests.load(Ordering::Acquire)
    }

    pub fn skipped_clean_count(&self) -> usize {
        self.skipped_clean.load(Ordering::Acquire)
    }

    pub fn get_dirty_tests(&self) -> Option<Vec<String>> {
        self.dirty_tests.read().ok().and_then(|g| g.clone())
    }

    pub fn take_dirty_tests(&self) -> Option<Vec<String>> {
        self.dirty_tests.write().ok().and_then(|mut g| g.take())
    }
}

pub fn dep_tests() -> &'static DepGraphTestRegistry {
    static REG: OnceLock<DepGraphTestRegistry> = OnceLock::new();
    REG.get_or_init(DepGraphTestRegistry::new)
}

static RESIDENT_EXIT_CODE: AtomicI32 = AtomicI32::new(i32::MIN);

pub fn set_resident_exit_code(code: i32) {
    RESIDENT_EXIT_CODE.store(code, Ordering::Release);
}

pub fn take_resident_exit_code() -> Option<i32> {
    let val = RESIDENT_EXIT_CODE.swap(i32::MIN, Ordering::AcqRel);
    if val == i32::MIN { None } else { Some(val) }
}

// ---------------------------------------------------------------------------
// 7. Arena telemetry for hot TyCtxt reset threshold (default 2 GiB)
// ---------------------------------------------------------------------------

pub struct ArenaTelemetry {
    hot_arena_bytes: AtomicUsize,
    reset_threshold_bytes: AtomicUsize,
}

impl ArenaTelemetry {
    const DEFAULT_THRESHOLD: usize = 2 * 1024 * 1024 * 1024;

    fn new() -> Self {
        Self {
            hot_arena_bytes: AtomicUsize::new(0),
            reset_threshold_bytes: AtomicUsize::new(Self::DEFAULT_THRESHOLD),
        }
    }

    pub fn record_alloc(&self, bytes: usize) {
        self.hot_arena_bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    pub fn set_current_bytes(&self, bytes: usize) {
        self.hot_arena_bytes.store(bytes, Ordering::Relaxed);
    }

    pub fn current_bytes(&self) -> usize {
        self.hot_arena_bytes.load(Ordering::Relaxed)
    }

    pub fn set_threshold_bytes(&self, bytes: usize) {
        self.reset_threshold_bytes.store(bytes, Ordering::Relaxed);
    }

    pub fn threshold_bytes(&self) -> usize {
        self.reset_threshold_bytes.load(Ordering::Relaxed)
    }

    pub fn needs_reset(&self) -> bool {
        self.current_bytes() >= self.threshold_bytes()
    }

    pub fn reset(&self) {
        self.hot_arena_bytes.store(0, Ordering::Release);
    }
}

pub fn arena_telemetry() -> &'static ArenaTelemetry {
    static TELEMETRY: OnceLock<ArenaTelemetry> = OnceLock::new();
    TELEMETRY.get_or_init(ArenaTelemetry::new)
}

// ---------------------------------------------------------------------------
// 8. Cross-dylib cached execution & backend cache reset bridge
// ---------------------------------------------------------------------------

type CachedExecHandler = Box<dyn Fn(&str, bool, &str, &str, &str) -> Option<i32> + Send + Sync>;
type ClearBackendHandler = Box<dyn Fn() + Send + Sync>;

pub struct CachedExecRegistry {
    exec_handler: RwLock<Option<CachedExecHandler>>,
    clear_handler: RwLock<Option<ClearBackendHandler>>,
}

impl CachedExecRegistry {
    fn new() -> Self {
        Self { exec_handler: RwLock::new(None), clear_handler: RwLock::new(None) }
    }

    pub fn set_exec_handler<F>(&self, handler: F)
    where
        F: Fn(&str, bool, &str, &str, &str) -> Option<i32> + Send + Sync + 'static,
    {
        if let Ok(mut guard) = self.exec_handler.write() {
            *guard = Some(Box::new(handler));
        }
    }

    pub fn try_exec_cached(
        &self,
        cache_key: &str,
        is_test: bool,
        test_filter: &str,
        test_args: &str,
        run_args: &str,
    ) -> Option<i32> {
        let guard = self.exec_handler.read().ok()?;
        let handler = guard.as_ref()?;
        handler(cache_key, is_test, test_filter, test_args, run_args)
    }

    pub fn set_clear_handler<F>(&self, handler: F)
    where
        F: Fn() + Send + Sync + 'static,
    {
        if let Ok(mut guard) = self.clear_handler.write() {
            *guard = Some(Box::new(handler));
        }
    }

    pub fn clear_backend_caches(&self) {
        if let Ok(guard) = self.clear_handler.read()
            && let Some(ref handler) = *guard
        {
            handler();
        }
    }
}

pub fn cached_exec() -> &'static CachedExecRegistry {
    static REG: OnceLock<CachedExecRegistry> = OnceLock::new();
    REG.get_or_init(CachedExecRegistry::new)
}

// ---------------------------------------------------------------------------
// 7. In-memory incremental compilation store (dep-graph & query cache)
// ---------------------------------------------------------------------------

fn normalize_incr_key(path: &std::path::Path) -> String {
    let raw = path.to_string_lossy().replace('\\', "/");
    let stripped = raw.strip_prefix("//?/").unwrap_or(&raw);
    if cfg!(windows) { stripped.to_ascii_lowercase() } else { stripped.to_owned() }
}

pub struct MemIncrStore {
    enabled: AtomicBool,
    entries: RwLock<HashMap<String, Arc<[u8]>>>,
    total_bytes: AtomicUsize,
}

impl MemIncrStore {
    const MAX_TOTAL_BYTES: usize = 1024 * 1024 * 1024;

    fn new() -> Self {
        Self {
            enabled: AtomicBool::new(false),
            entries: RwLock::new(HashMap::new()),
            total_bytes: AtomicUsize::new(0),
        }
    }

    pub fn set_enabled(&self, enabled: bool) {
        self.enabled.store(enabled, Ordering::Release);
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Acquire)
    }

    const MANIFEST: &str = "jit-session-v1.blake3";

    /// A green graph can demand a cached query unconditionally. Select one
    /// complete generation under the session lock before loading any member.
    pub fn can_restore(&self, dir: &std::path::Path, files: [&str; 3]) -> bool {
        if !self.is_enabled() || files.iter().all(|file| self.get(&dir.join(file)).is_some()) {
            return true;
        }
        self.remove_prefix(dir);
        std::env::var("CARGO_JIT_PERSIST_QUERIES").as_deref() == Ok("1")
            && Self::verify_session(dir, files).is_ok()
    }

    fn verify_session(dir: &std::path::Path, files: [&str; 3]) -> std::io::Result<()> {
        use std::io::Read;
        let mut manifest = std::fs::File::open(dir.join(Self::MANIFEST))?;
        for file in files {
            let mut expected = [0; blake3::OUT_LEN];
            manifest.read_exact(&mut expected)?;
            let mut hash = blake3::Hasher::new();
            hash.update_reader(std::fs::File::open(dir.join(file))?)?;
            if hash.finalize() != expected {
                return Err(std::io::ErrorKind::InvalidData.into());
            }
        }
        Ok(())
    }

    /// Called under rustc's session lock, before the working directory is
    /// published. Use immutable snapshots and never truncate hard links.
    /// Rustc publishes the entire directory only after all writes finish.
    pub fn checkpoint(&self, dir: &std::path::Path, files: [&str; 3]) {
        if !self.is_enabled() || std::env::var("CARGO_JIT_PERSIST_QUERIES").as_deref() != Ok("1") {
            return;
        }
        let _ = self.write_session(dir, files);
    }

    fn write_session(&self, dir: &std::path::Path, files: [&str; 3]) -> std::io::Result<()> {
        use std::io::Write;
        let paths = files.map(|name| dir.join(name));
        let [Some(query), Some(products), Some(graph)] = paths.each_ref().map(|p| self.get(p))
        else {
            return Err(std::io::ErrorKind::NotFound.into());
        };
        let paths = [&paths[0], &paths[1], &paths[2], &dir.join(Self::MANIFEST)];
        let mut created = 0;
        let result = (|| {
            let mut open = |path| {
                let file = std::fs::File::create_new(path)?;
                created += 1;
                Ok::<_, std::io::Error>(file)
            };
            let queries = open(paths[0])?;
            let index = open(paths[1])?;
            let deps = open(paths[2])?;
            let mut manifest = open(paths[3])?;
            let write = |mut file: std::fs::File, data: &[u8]| {
                file.write_all(data)?;
                Ok::<_, std::io::Error>(blake3::hash(data))
            };
            let index_hash = write(index, &products)?;
            let (query_hash, graph_hash) = if query.len().min(graph.len()) < 1024 * 1024 {
                (write(queries, &query)?, write(deps, &graph)?)
            } else {
                std::thread::scope(|scope| {
                    let writer = std::thread::Builder::new()
                        .spawn_scoped(scope, || write(queries, &query))?;
                    let graph_hash = write(deps, &graph);
                    let query_hash = writer
                        .join()
                        .map_err(|_| std::io::Error::other("query writer panicked"))??;
                    Ok::<_, std::io::Error>((query_hash, graph_hash?))
                })?
            };
            for hash in [query_hash, index_hash, graph_hash] {
                manifest.write_all(hash.as_bytes())?;
            }
            Ok(())
        })();
        if result.is_err() {
            for path in &paths[..created] {
                let _ = std::fs::remove_file(path);
            }
        }
        result
    }

    pub fn trace_query_cache(&self, path: &std::path::Path) {
        use std::io::Write;
        if self.is_enabled()
            && let Some(trace) = std::env::var_os("CARGO_JIT_TRACE")
            && let Ok(mut log) = std::fs::OpenOptions::new().create(true).append(true).open(trace)
        {
            let source = if self.get(path).is_some() { "memory" } else { "disk" };
            let _ = writeln!(log, "rustc pid={} query_cache={source}", std::process::id());
        }
    }

    pub fn get(&self, path: &std::path::Path) -> Option<Arc<[u8]>> {
        let key = normalize_incr_key(path);
        self.entries.read().ok().and_then(|g| g.get(&key).cloned())
    }

    pub fn insert(&self, path: &std::path::Path, data: Arc<[u8]>) {
        let key = normalize_incr_key(path);
        let new_len = data.len();
        if let Ok(mut guard) = self.entries.write() {
            if let Some(old) = guard.remove(&key) {
                let cur = self.total_bytes.load(Ordering::Relaxed);
                self.total_bytes.store(cur.saturating_sub(old.len()), Ordering::Relaxed);
            }
            if self.total_bytes.load(Ordering::Relaxed).saturating_add(new_len)
                > Self::MAX_TOTAL_BYTES
            {
                let parent_prefix =
                    key.rsplit_once('/').map(|(p, _)| format!("{p}/")).unwrap_or_default();
                let mut cur_total = self.total_bytes.load(Ordering::Relaxed);
                let other_keys: Vec<String> = guard
                    .keys()
                    .filter(|k| parent_prefix.is_empty() || !k.starts_with(&parent_prefix))
                    .cloned()
                    .collect();
                for k in other_keys {
                    if cur_total.saturating_add(new_len) <= Self::MAX_TOTAL_BYTES {
                        break;
                    }
                    if let Some(evicted) = guard.remove(&k) {
                        cur_total = cur_total.saturating_sub(evicted.len());
                    }
                }
                if cur_total.saturating_add(new_len) > Self::MAX_TOTAL_BYTES {
                    guard.clear();
                    cur_total = 0;
                }
                self.total_bytes.store(cur_total, Ordering::Relaxed);
            }
            self.total_bytes.fetch_add(new_len, Ordering::Relaxed);
            guard.insert(key, data);
        }
    }

    pub fn rename(&self, from: &std::path::Path, to: &std::path::Path) -> bool {
        let from_key = normalize_incr_key(from);
        let to_key = normalize_incr_key(to);
        if let Ok(mut guard) = self.entries.write()
            && let Some(data) = guard.remove(&from_key)
        {
            if let Some(old) = guard.insert(to_key, data) {
                self.total_bytes.fetch_sub(old.len(), Ordering::Relaxed);
            }
            return true;
        }
        false
    }

    pub fn remove(&self, path: &std::path::Path) {
        let key = normalize_incr_key(path);
        if let Ok(mut guard) = self.entries.write()
            && let Some(old) = guard.remove(&key)
        {
            let cur = self.total_bytes.load(Ordering::Relaxed);
            self.total_bytes.store(cur.saturating_sub(old.len()), Ordering::Relaxed);
        }
    }

    pub fn remove_prefix(&self, dir: &std::path::Path) {
        let base = normalize_incr_key(dir);
        let prefix = format!("{}/", base.trim_end_matches('/'));
        if let Ok(mut guard) = self.entries.write() {
            let mut cur = self.total_bytes.load(Ordering::Relaxed);
            guard.retain(|k, v| {
                if k == &base || k.starts_with(&prefix) {
                    cur = cur.saturating_sub(v.len());
                    false
                } else {
                    true
                }
            });
            self.total_bytes.store(cur, Ordering::Relaxed);
        }
    }

    pub fn clear(&self) {
        if let Ok(mut guard) = self.entries.write() {
            guard.clear();
            self.total_bytes.store(0, Ordering::Relaxed);
        }
    }
}

pub fn mem_incr() -> &'static MemIncrStore {
    static STORE: OnceLock<MemIncrStore> = OnceLock::new();
    STORE.get_or_init(MemIncrStore::new)
}

// ---------------------------------------------------------------------------
// 8. Resident TyCtxt session coordinator (live TyCtxt reuse across filters)
// ---------------------------------------------------------------------------

struct ResidentSessionState {
    active_key: Option<String>,
    active_reply_tx: Option<std::sync::mpsc::Sender<i32>>,
    next_job: Option<(Vec<String>, String, std::sync::mpsc::Sender<i32>)>,
    pending_for_outer: Option<(Vec<String>, std::sync::mpsc::Sender<i32>)>,
    shutdown_active: bool,
}

pub struct ResidentSessionCoordinator {
    state: std::sync::Mutex<ResidentSessionState>,
    cv: std::sync::Condvar,
}

impl ResidentSessionCoordinator {
    fn new() -> Self {
        Self {
            state: std::sync::Mutex::new(ResidentSessionState {
                active_key: None,
                active_reply_tx: None,
                next_job: None,
                pending_for_outer: None,
                shutdown_active: false,
            }),
            cv: std::sync::Condvar::new(),
        }
    }

    pub fn set_active_reply_tx(&self, tx: std::sync::mpsc::Sender<i32>) {
        if let Ok(mut st) = self.state.lock() {
            st.active_reply_tx = Some(tx);
        }
    }

    pub fn take_active_reply_tx(&self) -> Option<std::sync::mpsc::Sender<i32>> {
        self.state.lock().ok().and_then(|mut st| st.active_reply_tx.take())
    }

    pub fn submit_job(
        &self,
        args: Vec<String>,
        session_key: String,
        reply_tx: std::sync::mpsc::Sender<i32>,
    ) -> bool {
        let Ok(mut st) = self.state.lock() else {
            return false;
        };
        if st.active_key.is_some() && !st.shutdown_active && st.next_job.is_none() {
            st.next_job = Some((args, session_key, reply_tx));
            self.cv.notify_all();
            true
        } else {
            false
        }
    }

    pub fn wait_for_reuse(
        &self,
        current_key: &str,
        exit_code: i32,
        max_rss_bytes: usize,
        cur_rss_bytes: usize,
    ) -> bool {
        let Ok(mut st) = self.state.lock() else {
            return false;
        };
        if current_key.is_empty() || cur_rss_bytes >= max_rss_bytes {
            // The outer worker must finish linking and committing incremental
            // state before the client can clear caches or change the environment.
            set_resident_exit_code(exit_code);
            return false;
        }
        st.active_key = Some(current_key.to_owned());
        if let Some(tx) = st.active_reply_tx.take() {
            let _ = tx.send(exit_code);
        }
        while st.next_job.is_none() && !st.shutdown_active {
            st = match self.cv.wait(st) {
                Ok(g) => g,
                Err(_) => return false,
            };
        }
        if st.shutdown_active {
            // Keep shutdown_active set until the worker has dropped the TyCtxt.
            st.active_key = None;
            if let Some((args, _key, tx)) = st.next_job.take() {
                st.pending_for_outer = Some((args, tx));
            }
            return false;
        }
        st.active_key = None;
        if let Some((args, key, tx)) = st.next_job.take() {
            if key == current_key {
                st.active_reply_tx = Some(tx);
                return true;
            }
            st.pending_for_outer = Some((args, tx));
        }
        false
    }

    pub fn take_pending_outer(&self) -> Option<(Vec<String>, std::sync::mpsc::Sender<i32>)> {
        self.state.lock().ok().and_then(|mut st| st.pending_for_outer.take())
    }

    pub fn invalidate_active(&self) {
        if let Ok(mut st) = self.state.lock() {
            if st.active_key.is_some() {
                st.shutdown_active = true;
                self.cv.notify_all();
            }
            // The daemon serializes invocations. The only possible outstanding
            // worker here is parked or finishing the previous parked session.
            while st.shutdown_active {
                let Ok(next) = self.cv.wait(st) else { return };
                st = next;
            }
        }
    }

    pub fn clear_active_key(&self) {
        if let Ok(mut st) = self.state.lock() {
            st.active_key = None;
            st.shutdown_active = false;
            self.cv.notify_all();
        }
    }
}

pub fn resident_session() -> &'static ResidentSessionCoordinator {
    static COORD: OnceLock<ResidentSessionCoordinator> = OnceLock::new();
    COORD.get_or_init(ResidentSessionCoordinator::new)
}

pub fn current_process_rss_bytes() -> usize {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct ProcessMemoryCounters {
            cb: u32,
            page_fault_count: u32,
            peak_working_set_size: usize,
            working_set_size: usize,
            quota_peak_paged_pool_usage: usize,
            quota_paged_pool_usage: usize,
            quota_peak_non_paged_pool_usage: usize,
            quota_non_paged_pool_usage: usize,
            pagefile_usage: usize,
            peak_pagefile_usage: usize,
        }
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
            fn K32GetProcessMemoryInfo(
                process: *mut std::ffi::c_void,
                ppsmem_counters: *mut ProcessMemoryCounters,
                cb: u32,
            ) -> i32;
        }
        let mut pmc = std::mem::MaybeUninit::<ProcessMemoryCounters>::zeroed();
        let cb = std::mem::size_of::<ProcessMemoryCounters>() as u32;
        unsafe {
            if K32GetProcessMemoryInfo(GetCurrentProcess(), pmc.as_mut_ptr(), cb) != 0 {
                return pmc.assume_init().working_set_size;
            }
        }
        0
    }

    #[cfg(target_os = "linux")]
    {
        if let Ok(statm) = std::fs::read_to_string("/proc/self/statm") {
            let mut parts = statm.split_whitespace();
            let _total = parts.next();
            if let Some(resident_pages) = parts.next().and_then(|s| s.parse::<usize>().ok()) {
                // Linux ARM64 also supports 16 KiB and 64 KiB base pages.
                unsafe extern "C" {
                    fn getpagesize() -> i32;
                }
                // SAFETY: getpagesize takes no arguments and returns a positive size.
                return resident_pages.saturating_mul(unsafe { getpagesize() } as usize);
            }
        }
        0
    }

    #[cfg(target_os = "macos")]
    {
        #[repr(C)]
        struct MachTaskBasicInfo {
            virtual_size: u64,
            resident_size: u64,
            resident_size_max: u64,
            user_time: [u32; 2],
            system_time: [u32; 2],
            policy: i32,
            suspend_count: i32,
        }
        const MACH_TASK_BASIC_INFO: u32 = 20;
        const MACH_TASK_BASIC_INFO_COUNT: u32 =
            (std::mem::size_of::<MachTaskBasicInfo>() / std::mem::size_of::<u32>()) as u32;
        unsafe extern "C" {
            static mach_task_self_: u32;
            fn task_info(
                target_task: u32,
                flavor: u32,
                task_info_out: *mut MachTaskBasicInfo,
                task_info_count: *mut u32,
            ) -> i32;
        }
        let mut info = std::mem::MaybeUninit::<MachTaskBasicInfo>::zeroed();
        let mut count = MACH_TASK_BASIC_INFO_COUNT;
        unsafe {
            if task_info(mach_task_self_, MACH_TASK_BASIC_INFO, info.as_mut_ptr(), &mut count) == 0
            {
                return info.assume_init().resident_size as usize;
            }
        }
        0
    }

    #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
    {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_rolls_back_without_truncating_existing_files() {
        let dir = std::env::temp_dir().join(format!("jit-session-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let store = MemIncrStore::new();
        let files = ["query", "products", "graph"];
        for file in files {
            store.insert(&dir.join(file), Arc::from(file.as_bytes()));
        }
        std::fs::write(dir.join("graph"), b"old").unwrap();
        assert!(store.write_session(&dir, files).is_err());
        assert!(!dir.join("query").exists() && !dir.join("products").exists());
        assert_eq!(std::fs::read(dir.join("graph")).unwrap(), b"old");
        std::fs::remove_file(dir.join("graph")).unwrap();
        store.write_session(&dir, files).unwrap();
        for file in files {
            assert_eq!(std::fs::read(dir.join(file)).unwrap(), file.as_bytes());
        }
        MemIncrStore::verify_session(&dir, files).unwrap();
        std::fs::write(dir.join("query"), b"XXXXX").unwrap();
        assert!(MemIncrStore::verify_session(&dir, files).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn invalidation_joins_parked_worker() {
        let session = ResidentSessionCoordinator::new();
        let (tx, rx) = std::sync::mpsc::channel();
        session.set_active_reply_tx(tx);
        std::thread::scope(|scope| {
            let worker = scope.spawn(|| {
                assert!(!session.wait_for_reuse("a", 7, 100, 0));
                session.clear_active_key();
            });
            assert_eq!(rx.recv().unwrap(), 7);
            session.invalidate_active();
            let state = session.state.lock().unwrap();
            assert!(state.active_key.is_none() && !state.shutdown_active);
            drop(state);
            worker.join().unwrap();
        });
    }

    #[test]
    fn reset_defers_reply_until_after_teardown() {
        let session = ResidentSessionCoordinator::new();
        let (tx, rx) = std::sync::mpsc::channel();
        session.set_active_reply_tx(tx);
        assert!(!session.wait_for_reuse("a", 9, 100, 100));
        assert!(rx.try_recv().is_err());
        session.take_active_reply_tx().unwrap().send(take_resident_exit_code().unwrap()).unwrap();
        assert_eq!(rx.recv().unwrap(), 9);
    }

    #[test]
    fn mem_rmeta_round_trip() {
        let store = mem_rmeta();
        store.clear();
        store.set_enabled(true);
        let data: Arc<[u8]> = Arc::from(&b"rmeta-test-payload"[..]);
        store.store("libfoo.rmeta", Arc::clone(&data));
        assert_eq!(store.load("libfoo.rmeta").as_deref(), Some(&b"rmeta-test-payload"[..]));
        assert_eq!(store.len(), 1);
        store.remove("libfoo.rmeta");
        assert!(store.load("libfoo.rmeta").is_none());
    }

    #[test]
    fn proc_macro_cache_hits_and_misses() {
        let cache = proc_macro_cache();
        cache.clear();
        let key = fnv1a_64(b"derive_debug");
        let meta = fnv1a_64(b"2024");
        let tok = fnv1a_64(b"struct Foo;");
        assert!(cache.get(key, meta, tok).is_none());
        cache.insert(key, meta, tok, Arc::from(&b"impl Debug for Foo {}"[..]));
        assert_eq!(cache.get(key, meta, tok).as_deref(), Some(&b"impl Debug for Foo {}"[..]));
        let (hits, misses) = cache.stats();
        assert!(hits >= 1 && misses >= 1);
    }

    #[test]
    fn arena_threshold_triggers_reset() {
        let telemetry = ArenaTelemetry::new();
        telemetry.set_threshold_bytes(1024);
        telemetry.record_alloc(512);
        assert!(!telemetry.needs_reset());
        telemetry.record_alloc(600);
        assert!(telemetry.needs_reset());
        telemetry.reset();
        assert!(!telemetry.needs_reset());
    }
}
