//! Helper routines for `cargo-jit` resident Cranelift execution:
//! - Contiguous `ArenaJitMemoryProvider` with batched RW->RX + writable-data snapshot/rollback
//! - `ResidentFnCache` with CLIF structural fingerprinting & polymorphic shape deduplication
//! - Cross-dylib `rustc_jit_exec_cached` / `clear_backend_caches` hooks
//! - Full test runner (`#[should_panic(expected = "...")]`, `--ignored`, `--exact`, `--nocapture`)
//! - Unix `fork()` execution isolation & emulated TLS cleanup
//! - Global `asm!` compilation & caching

use std::ffi::CString;
use std::io::{self, Write};
use std::os::raw::c_char;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use cranelift_codegen::binemit::Reloc;
use cranelift_codegen::isa::unwind::UnwindInfo;
use cranelift_jit::{BranchProtection, JITMemoryKind, JITMemoryProvider, JITModule};
use cranelift_module::{
    DataId, FuncId, Linkage as ClifLinkage, ModuleDeclarations, ModuleError, ModuleReloc,
    ModuleRelocTarget, ModuleResult,
};
use rustc_data_structures::fx::{FxHashMap, FxHashSet};
use rustc_data_structures::sync::IntoDynSyncSend;

use super::jit::constants::Constants;
use crate::debuginfo::UnwindRegistration;
use crate::prelude::*;

pub(crate) fn env_flag_enabled(name: &str) -> bool {
    std::env::var(name).as_deref() == Ok("1")
}

pub(crate) fn env_nonempty_path(name: &str) -> Option<PathBuf> {
    std::env::var_os(name).filter(|s| !s.is_empty()).map(PathBuf::from)
}

pub(crate) fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

const fn align_up(val: usize, align: usize) -> usize {
    (val + align - 1) & !(align - 1)
}

// ---------------------------------------------------------------------------
// 1. Contiguous ArenaJitMemoryProvider + Writable Data Snapshot/Rollback
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub(crate) struct WritableDataSnapshot {
    pub(crate) slabs: Vec<(usize, Vec<u8>)>,
}

impl WritableDataSnapshot {
    pub(crate) fn restore(&self) {
        for (addr, bytes) in &self.slabs {
            if *addr != 0 && !bytes.is_empty() {
                unsafe {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), *addr as *mut u8, bytes.len());
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct SubArena {
    base_offset: usize,
    capacity: usize,
    committed_end: usize,
    cursor: usize,
    finalized_end: usize,
}

impl SubArena {
    fn new(base_offset: usize, capacity: usize) -> Self {
        Self { base_offset, capacity, committed_end: 0, cursor: 0, finalized_end: 0 }
    }

    fn alloc(
        &mut self,
        arena_base: *mut u8,
        size: usize,
        align: usize,
        page_size: usize,
    ) -> io::Result<*mut u8> {
        // The mapping itself need only be page aligned. Honor larger Rust
        // alignments against the absolute address, including sub-arena offsets.
        let base = arena_base.addr() + self.base_offset;
        let start = (base + self.cursor.max(self.finalized_end))
            .checked_next_multiple_of(align)
            .ok_or_else(|| io::Error::other("JIT alignment overflow"))?
            - base;
        let end = start
            .checked_add(size)
            .ok_or_else(|| io::Error::other("ArenaJitMemoryProvider overflow"))?;
        if end > self.capacity {
            return Err(io::Error::new(
                io::ErrorKind::OutOfMemory,
                "ArenaJitMemoryProvider exhausted sub-arena address space",
            ));
        }
        if end > self.committed_end {
            let chunk = 256 * 1024;
            let want = align_up(end - self.committed_end, chunk.max(page_size))
                .min(self.capacity - self.committed_end);
            let commit_ptr = unsafe { arena_base.add(self.base_offset + self.committed_end) };
            os_mem::commit_rw(commit_ptr, want)?;
            self.committed_end += want;
        }
        self.cursor = end;
        Ok(unsafe { arena_base.add(self.base_offset + start) })
    }
}

pub(crate) struct ArenaSlabState {
    base: *mut u8,
    reserved: usize,
    page_size: usize,
    exec: SubArena,
    ro: SubArena,
    rw: SubArena,
    data_base: *mut u8,
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    macos_wx_writable: bool,
}

unsafe impl Send for ArenaSlabState {}
unsafe impl Sync for ArenaSlabState {}

impl ArenaSlabState {
    pub(crate) fn new(reserve_bytes: usize) -> io::Result<Self> {
        let page_size = os_mem::page_size().max(4096);
        let capped = reserve_bytes.clamp(16 * 1024 * 1024, 2048 * 1024 * 1024);
        let aligned = align_up(capped, page_size);
        let exec_cap = align_up(aligned / 2, page_size);
        let ro_cap = align_up((aligned / 100) * 35, page_size);
        let rw_cap = aligned.saturating_sub(exec_cap + ro_cap);
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        let (base, reserved, data_base, data_offset) = {
            let base = os_mem::reserve(aligned)?;
            (base, aligned, base, exec_cap)
        };
        // MAP_JIT protections are thread-local. Keep all data outside that
        // mapping, but share one demand-paged allocation across constants and
        // statics instead of mapping a whole 16 KiB page for every value.
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let (base, reserved, data_base, data_offset) = {
            let base = os_mem::reserve(exec_cap)?;
            let data = os_mem::alloc_macos_data(ro_cap + rw_cap).inspect_err(|_| {
                os_mem::release(base, exec_cap);
            })?;
            (base, exec_cap, data, 0)
        };
        Ok(Self {
            base,
            reserved,
            data_base,
            page_size,
            exec: SubArena::new(0, exec_cap),
            ro: SubArena::new(data_offset, ro_cap),
            rw: SubArena::new(data_offset + ro_cap, rw_cap),
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            macos_wx_writable: false,
        })
    }

    pub(crate) fn allocate(
        &mut self,
        size: usize,
        align: u64,
        kind: JITMemoryKind,
    ) -> io::Result<*mut u8> {
        let size = size.max(1);
        let align = (align as usize)
            .max(16)
            .checked_next_power_of_two()
            .ok_or_else(|| io::Error::other("invalid JIT alignment"))?;

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if matches!(kind, JITMemoryKind::Executable) && !self.macos_wx_writable {
            unsafe extern "C" {
                fn pthread_jit_write_protect_np(enabled: i32);
            }
            unsafe { pthread_jit_write_protect_np(0) };
            self.macos_wx_writable = true;
        }

        match kind {
            JITMemoryKind::Executable => self.exec.alloc(self.base, size, align, self.page_size),
            JITMemoryKind::ReadOnly => self.ro.alloc(self.data_base, size, align, self.page_size),
            JITMemoryKind::Writable => self.rw.alloc(self.data_base, size, align, self.page_size),
        }
    }

    // Windows unwind tables use 32-bit RVAs relative to the code arena.
    #[cfg(windows)]
    pub(crate) fn base_addr(&self) -> usize {
        self.base as usize
    }

    #[cfg(windows)]
    pub(crate) fn reserved_bytes(&self) -> usize {
        self.reserved
    }

    #[cfg(windows)]
    pub(crate) fn alloc_ro_bytes(&mut self, bytes: &[u8], align: u64) -> io::Result<*mut u8> {
        let ptr = self.allocate(bytes.len(), align, JITMemoryKind::ReadOnly)?;
        // SAFETY: this is a fresh, writable allocation until protect_ro_tail.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len()) };
        Ok(ptr)
    }

    pub(crate) fn protect_ro_tail(&mut self) -> ModuleResult<()> {
        if self.ro.cursor > self.ro.finalized_end {
            let end = align_up(self.ro.cursor, self.page_size).min(self.ro.committed_end);
            let len = end.saturating_sub(self.ro.finalized_end);
            if len > 0 {
                let ptr =
                    unsafe { self.data_base.add(self.ro.base_offset + self.ro.finalized_end) };
                os_mem::protect_ro(ptr, len).map_err(|e| {
                    ModuleError::Compilation(cranelift_codegen::CodegenError::Unsupported(
                        e.to_string(),
                    ))
                })?;
                self.ro.finalized_end = end;
                self.ro.cursor = self.ro.cursor.max(end);
            }
        }
        Ok(())
    }

    pub(crate) fn finalize(&mut self, branch_protection: BranchProtection) -> ModuleResult<()> {
        if self.exec.cursor > self.exec.finalized_end {
            let end = align_up(self.exec.cursor, self.page_size).min(self.exec.committed_end);
            let len = end.saturating_sub(self.exec.finalized_end);
            if len > 0 {
                let ptr = unsafe { self.base.add(self.exec.base_offset + self.exec.finalized_end) };
                os_mem::protect_rx(ptr, len, branch_protection).map_err(|e| {
                    ModuleError::Compilation(cranelift_codegen::CodegenError::Unsupported(
                        e.to_string(),
                    ))
                })?;
                os_mem::flush_icache(ptr, len);
                self.exec.finalized_end = end;
                self.exec.cursor = self.exec.cursor.max(end);
                #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                {
                    self.macos_wx_writable = false;
                }
            }
        } else {
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            {
                let _ = os_mem::protect_rx(std::ptr::null_mut(), 0, branch_protection);
                self.macos_wx_writable = false;
            }
        }
        self.protect_ro_tail()?;
        Ok(())
    }

    pub(crate) fn snapshot_writable_data(&self) -> WritableDataSnapshot {
        let slabs = if self.rw.cursor > 0 {
            let addr = unsafe { self.data_base.add(self.rw.base_offset) } as usize;
            let mut copy = vec![0u8; self.rw.cursor];
            unsafe {
                std::ptr::copy_nonoverlapping(addr as *const u8, copy.as_mut_ptr(), self.rw.cursor);
            }
            vec![(addr, copy)]
        } else {
            Vec::new()
        };
        WritableDataSnapshot { slabs }
    }
}

impl Drop for ArenaSlabState {
    fn drop(&mut self) {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if self.macos_wx_writable {
            unsafe extern "C" {
                fn pthread_jit_write_protect_np(enabled: i32);
            }
            unsafe { pthread_jit_write_protect_np(1) };
            self.macos_wx_writable = false;
        }
        if !self.base.is_null() {
            os_mem::release(self.base, self.reserved);
            self.base = std::ptr::null_mut();
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        os_mem::release(self.data_base, self.ro.capacity + self.rw.capacity);
    }
}

pub(crate) struct ArenaJitMemoryProvider {
    pub(crate) state: Arc<Mutex<ArenaSlabState>>,
}

impl ArenaJitMemoryProvider {
    pub(crate) fn new(reserve_bytes: usize) -> io::Result<Self> {
        let state = match ArenaSlabState::new(reserve_bytes) {
            Ok(s) => s,
            Err(_) => ArenaSlabState::new(64 * 1024 * 1024)?,
        };
        Ok(Self { state: Arc::new(Mutex::new(state)) })
    }
}

impl JITMemoryProvider for ArenaJitMemoryProvider {
    fn allocate(&mut self, size: usize, align: u64, kind: JITMemoryKind) -> io::Result<*mut u8> {
        let mut guard = self.state.lock().map_err(|_| io::Error::other("arena mutex poisoned"))?;
        guard.allocate(size, align, kind)
    }

    unsafe fn free_memory(&mut self) {
        // Memory is owned by `Arc<Mutex<ArenaSlabState>>` and freed on Drop.
    }

    fn finalize(&mut self, branch_protection: BranchProtection) -> ModuleResult<()> {
        let mut guard = self.state.lock().map_err(|_| {
            ModuleError::Compilation(cranelift_codegen::CodegenError::Unsupported(
                "arena mutex poisoned".to_owned(),
            ))
        })?;
        guard.finalize(branch_protection)
    }
}

#[cfg(windows)]
mod os_mem {
    use std::ffi::c_void;
    use std::io;

    const MEM_COMMIT: u32 = 0x1000;
    const MEM_RESERVE: u32 = 0x2000;
    const MEM_RELEASE: u32 = 0x8000;
    const PAGE_NOACCESS: u32 = 0x01;
    const PAGE_READONLY: u32 = 0x02;
    const PAGE_READWRITE: u32 = 0x04;
    const PAGE_EXECUTE_READ: u32 = 0x20;

    #[repr(C)]
    struct SystemInfo {
        oem_id: u32,
        page_size: u32,
        min_addr: *mut c_void,
        max_addr: *mut c_void,
        active_proc_mask: usize,
        num_procs: u32,
        proc_type: u32,
        alloc_granularity: u32,
        proc_level: u16,
        proc_revision: u16,
    }

    unsafe extern "system" {
        fn GetSystemInfo(info: *mut SystemInfo);
        fn VirtualAlloc(
            addr: *mut c_void,
            size: usize,
            alloc_type: u32,
            protect: u32,
        ) -> *mut c_void;
        fn VirtualFree(addr: *mut c_void, size: usize, free_type: u32) -> i32;
        fn VirtualProtect(
            addr: *mut c_void,
            size: usize,
            new_protect: u32,
            old_protect: *mut u32,
        ) -> i32;
        fn FlushInstructionCache(process: *mut c_void, base: *const c_void, size: usize) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
    }

    pub(super) fn page_size() -> usize {
        let mut info = std::mem::MaybeUninit::<SystemInfo>::zeroed();
        unsafe {
            GetSystemInfo(info.as_mut_ptr());
            info.assume_init().page_size as usize
        }
    }

    pub(super) fn reserve(size: usize) -> io::Result<*mut u8> {
        let ptr = unsafe { VirtualAlloc(std::ptr::null_mut(), size, MEM_RESERVE, PAGE_NOACCESS) };
        if ptr.is_null() { Err(io::Error::last_os_error()) } else { Ok(ptr.cast::<u8>()) }
    }

    pub(super) fn commit_rw(ptr: *mut u8, size: usize) -> io::Result<()> {
        let res = unsafe { VirtualAlloc(ptr.cast::<c_void>(), size, MEM_COMMIT, PAGE_READWRITE) };
        if res.is_null() { Err(io::Error::last_os_error()) } else { Ok(()) }
    }

    pub(super) fn protect_rx(
        ptr: *mut u8,
        size: usize,
        _branch_protection: cranelift_jit::BranchProtection,
    ) -> io::Result<()> {
        let mut old = 0u32;
        let ok = unsafe { VirtualProtect(ptr.cast::<c_void>(), size, PAGE_EXECUTE_READ, &mut old) };
        if ok == 0 { Err(io::Error::last_os_error()) } else { Ok(()) }
    }

    pub(super) fn protect_ro(ptr: *mut u8, size: usize) -> io::Result<()> {
        let mut old = 0u32;
        let ok = unsafe { VirtualProtect(ptr.cast::<c_void>(), size, PAGE_READONLY, &mut old) };
        if ok == 0 { Err(io::Error::last_os_error()) } else { Ok(()) }
    }

    pub(super) fn flush_icache(ptr: *const u8, size: usize) {
        unsafe {
            let _ = FlushInstructionCache(GetCurrentProcess(), ptr.cast::<c_void>(), size);
        }
    }

    pub(super) fn release(ptr: *mut u8, _size: usize) {
        unsafe {
            let _ = VirtualFree(ptr.cast::<c_void>(), 0, MEM_RELEASE);
        }
    }
}

#[cfg(unix)]
mod os_mem {
    use std::ffi::c_void;
    use std::io;

    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    const PROT_NONE: i32 = 0x0;
    const PROT_READ: i32 = 0x1;
    const PROT_WRITE: i32 = 0x2;
    const PROT_EXEC: i32 = 0x4;
    const MAP_PRIVATE: i32 = 0x02;
    #[cfg(any(target_os = "macos", target_os = "freebsd"))]
    const MAP_ANON: i32 = 0x1000;
    #[cfg(not(any(target_os = "macos", target_os = "freebsd")))]
    const MAP_ANON: i32 = 0x20;
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    const MAP_JIT: i32 = 0x0800;
    const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

    unsafe extern "C" {
        fn sysconf(name: i32) -> isize;
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            off: isize,
        ) -> *mut c_void;
        fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
    }

    pub(super) fn page_size() -> usize {
        #[cfg(target_os = "macos")]
        const SC_PAGESIZE: i32 = 29;
        #[cfg(not(target_os = "macos"))]
        const SC_PAGESIZE: i32 = 30;
        let sz = unsafe { sysconf(SC_PAGESIZE) };
        if sz > 0 { sz as usize } else { 4096 }
    }

    pub(super) fn reserve(size: usize) -> io::Result<*mut u8> {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                size,
                PROT_READ | PROT_WRITE | PROT_EXEC,
                MAP_PRIVATE | MAP_ANON | MAP_JIT,
                -1,
                0,
            )
        };
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        let ptr =
            unsafe { mmap(std::ptr::null_mut(), size, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0) };
        if ptr == MAP_FAILED { Err(io::Error::last_os_error()) } else { Ok(ptr.cast::<u8>()) }
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub(super) fn alloc_macos_data(size: usize) -> io::Result<*mut u8> {
        let ptr = unsafe {
            mmap(std::ptr::null_mut(), size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0)
        };
        if ptr == MAP_FAILED { Err(io::Error::last_os_error()) } else { Ok(ptr.cast::<u8>()) }
    }

    pub(super) fn commit_rw(ptr: *mut u8, size: usize) -> io::Result<()> {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            // Anonymous data is already writable. Executable writes are
            // enabled by ArenaSlabState::allocate on the compiling thread.
            let _ = (ptr, size);
            Ok(())
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            let rc = unsafe { mprotect(ptr.cast::<c_void>(), size, PROT_READ | PROT_WRITE) };
            if rc != 0 { Err(io::Error::last_os_error()) } else { Ok(()) }
        }
    }

    pub(super) fn protect_rx(
        ptr: *mut u8,
        size: usize,
        branch_protection: cranelift_jit::BranchProtection,
    ) -> io::Result<()> {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            unsafe extern "C" {
                fn pthread_jit_write_protect_np(enabled: i32);
            }
            unsafe { pthread_jit_write_protect_np(1) };
            let _ = (ptr, size, branch_protection);
            Ok(())
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
            let prot = if matches!(branch_protection, cranelift_jit::BranchProtection::BTI) {
                const PROT_BTI: i32 = 0x10;
                PROT_READ | PROT_EXEC | PROT_BTI
            } else {
                PROT_READ | PROT_EXEC
            };
            #[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
            let prot = {
                let _ = branch_protection;
                PROT_READ | PROT_EXEC
            };
            let rc = unsafe { mprotect(ptr.cast::<c_void>(), size, prot) };
            if rc != 0 { Err(io::Error::last_os_error()) } else { Ok(()) }
        }
    }

    pub(super) fn protect_ro(ptr: *mut u8, size: usize) -> io::Result<()> {
        let rc = unsafe { mprotect(ptr.cast::<c_void>(), size, PROT_READ) };
        if rc != 0 { Err(io::Error::last_os_error()) } else { Ok(()) }
    }

    pub(super) fn flush_icache(ptr: *const u8, size: usize) {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            unsafe extern "C" {
                fn sys_icache_invalidate(start: *const c_void, len: usize);
            }
            unsafe { sys_icache_invalidate(ptr.cast::<c_void>(), size) };
        }
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        {
            unsafe extern "C" {
                fn __clear_cache(beg: *mut c_void, end: *mut c_void);
            }
            unsafe { __clear_cache(ptr as *mut c_void, ptr.add(size) as *mut c_void) };
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let _ = (ptr, size);
        }
    }

    pub(super) fn release(ptr: *mut u8, size: usize) {
        unsafe {
            let _ = munmap(ptr.cast::<c_void>(), size);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. ResidentFnCache (CLIF structural hash + Polymorphic Shape Deduplication)
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub(crate) enum CachedRelocTarget {
    // Relative to the current function, never an ID in a previous module.
    AnonymousData(usize),
    LocalOffset(u32),
    Func { name: String, import: Option<Box<Signature>> },
    Data { name: String, writable: bool, tls: bool },
    LibCall(cranelift_codegen::ir::LibCall),
    KnownSymbol(cranelift_codegen::ir::KnownSymbol),
}

#[derive(Clone)]
pub(crate) struct CachedReloc {
    pub(crate) offset: u32,
    pub(crate) kind: Reloc,
    pub(crate) target: CachedRelocTarget,
    pub(crate) addend: i64,
}

#[derive(Clone)]
pub(crate) struct CachedCompiledFn {
    pub(crate) isa_key: u128,
    pub(crate) alignment: u64,
    pub(crate) code: Arc<[u8]>,
    pub(crate) relocs: Vec<CachedReloc>,
    pub(crate) unwind_info: Option<UnwindInfo>,
    pub(crate) call_sites: Vec<crate::debuginfo::OwnedCallSite>,
}

#[derive(Default)]
pub(crate) struct ResidentFnCache {
    // Named calls and data bindings are already part of the CLIF key.
    // The value never depends on which symbol supplied a matching stencil.
    code: FxHashMap<u128, Arc<CachedCompiledFn>>,
    pub(crate) constants: FxHashMap<u128, Arc<Constants>>,
    total_bytes: usize,
}

impl ResidentFnCache {
    const MAX_CACHE_BYTES: usize = 256 * 1024 * 1024;

    pub(crate) fn get(&self, clif_hash: u128) -> Option<Arc<CachedCompiledFn>> {
        self.code.get(&clif_hash).cloned()
    }

    pub(crate) fn insert(&mut self, clif_hash: u128, entry: Arc<CachedCompiledFn>) {
        if self.code.contains_key(&clif_hash) {
            return;
        }
        let bytes = entry.code.len() + entry.relocs.len() * size_of::<CachedReloc>();
        if bytes > Self::MAX_CACHE_BYTES {
            return;
        }
        if self.total_bytes + bytes > Self::MAX_CACHE_BYTES {
            self.clear();
        }
        self.total_bytes += bytes;
        self.code.insert(clif_hash, entry);
    }

    pub(crate) fn insert_constants(&mut self, key: u128, graph: Arc<Constants>) {
        if let std::collections::hash_map::Entry::Vacant(slot) = self.constants.entry(key) {
            let bytes = graph.size();
            if self.total_bytes + bytes <= Self::MAX_CACHE_BYTES {
                self.total_bytes += bytes;
                slot.insert(graph);
            }
        }
    }

    pub(crate) fn clear(&mut self) {
        self.constants.clear();
        self.code.clear();
        self.total_bytes = 0;
    }
}

pub(crate) fn fingerprint_isa(module: &dyn Module) -> u128 {
    use std::hash::Hash;
    let mut h = rustc_data_structures::stable_hash::StableHasher::new();
    module.isa().triple().to_string().hash(&mut h);
    module.isa().flags().to_string().hash(&mut h);
    module.isa().isa_flags_hash_key().hash(&mut h);
    // Hot/cold boundaries affect TLS and symbol resolution outside rustc's
    // query graph. Never substitute code from a different boundary.
    std::env::var_os("CARGO_JIT_HOT_CRATES").hash(&mut h);
    std::env::var_os("CARGO_JIT_EMIT_LIB").hash(&mut h);
    u128::from_le_bytes(h.finish::<rustc_data_structures::fingerprint::Fingerprint>().to_le_bytes())
}

pub(crate) fn fingerprint_clif_fn(
    func: &Function,
    module: &dyn Module,
    isa_key: u128,
) -> (u128, Vec<DataId>) {
    let mut anonymous = Vec::new();
    use std::hash::Hash;
    let mut h = rustc_data_structures::stable_hash::StableHasher::new();
    isa_key.hash(&mut h);
    // Include all codegen inputs, including fields added by future CLIF releases.
    func.stencil.hash(&mut h);

    let decls = module.declarations();
    for uname in func.params.user_named_funcs().values() {
        let reloc_name = ModuleRelocTarget::User { namespace: uname.namespace, index: uname.index };
        if ModuleDeclarations::is_function(&reloc_name) {
            0u8.hash(&mut h);
            let fid = FuncId::from_name(&reloc_name);
            let decl = decls.get_function_decl(fid);
            let import = decl.linkage == ClifLinkage::Import;
            import.hash(&mut h);
            if import {
                decl.signature.hash(&mut h);
            }
            if let Some(ref sym) = decl.name {
                sym.hash(&mut h);
            } else {
                uname.index.hash(&mut h);
            }
        } else {
            1u8.hash(&mut h);
            let did = DataId::from_name(&reloc_name);
            let decl = decls.get_data_decl(did);
            decl.writable.hash(&mut h);
            decl.tls.hash(&mut h);
            // The stencil refers to function-local parameter slots. Anonymous
            // data IDs are module-local and may change with declaration order.
            // Keep their current bindings separately from the machine-code key.
            decl.name.hash(&mut h);
            if decl.name.is_none() {
                anonymous.push(did);
            }
        }
    }
    (
        u128::from_le_bytes(
            h.finish::<rustc_data_structures::fingerprint::Fingerprint>().to_le_bytes(),
        ),
        anonymous,
    )
}

pub(crate) struct CompiledParallelItem {
    pub(crate) index: usize,
    pub(crate) alignment: u64,
    pub(crate) code: Arc<[u8]>,
    pub(crate) relocs: Vec<ModuleReloc>,
    pub(crate) unwind_info: Option<UnwindInfo>,
    pub(crate) call_sites: Vec<crate::debuginfo::OwnedCallSite>,
}

/// Use rustc's scoped workers so -Zthreads applies to codegen too. The ISA and
/// each disjoint chunk remain borrowed until all tasks have joined, even on panic.
pub(crate) fn compile_batch(
    isa: &dyn cranelift_codegen::isa::TargetIsa,
    items: &mut [(usize, Function, FuncId)],
) -> Result<Vec<CompiledParallelItem>, (usize, String)> {
    // Amortize Context setup on cold builds while keeping small edits parallel.
    let chunk_size = items.len().div_ceil(128).clamp(1, 32);
    let shared_isa = IntoDynSyncSend(isa);
    let groups: Vec<Result<Vec<_>, _>> = rustc_data_structures::sync::par_map(
        items.chunks_mut(chunk_size).map(IntoDynSyncSend),
        |IntoDynSyncSend(chunk)| {
            let isa = *shared_isa;
            compile_chunk(isa, chunk)
        },
    );
    let mut results = Vec::with_capacity(items.len());
    for group in groups {
        results.extend(group?);
    }
    Ok(results)
}

pub(super) fn compile_chunk(
    isa: &dyn cranelift_codegen::isa::TargetIsa,
    chunk: &mut [(usize, Function, FuncId)],
) -> Result<Vec<CompiledParallelItem>, (usize, String)> {
    let mut ctx = cranelift_codegen::Context::new();
    let mut ctrl = cranelift_codegen::control::ControlPlane::default();
    let mut out = Vec::with_capacity(chunk.len());
    for (idx, func, func_id) in chunk {
        ctx.clear();
        ctx.func = std::mem::replace(func, Function::new());
        let compiled = ctx.compile(isa, &mut ctrl).map_err(|e| (*idx, format!("{e:?}")))?;
        let alignment = (compiled.buffer.alignment as u64)
            .max(isa.function_alignment().minimum as u64)
            .max(isa.symbol_alignment());
        let compiled = ctx.compiled_code().unwrap();
        let relocs = compiled
            .buffer
            .relocs()
            .iter()
            .map(|r| ModuleReloc::from_mach_reloc(r, &ctx.func, *func_id))
            .collect();
        out.push(CompiledParallelItem {
            index: *idx,
            alignment,
            code: Arc::from(compiled.code_buffer()),
            relocs,
            unwind_info: compiled.create_unwind_info(isa).ok().flatten(),
            call_sites: crate::debuginfo::extract_owned_call_sites(compiled),
        });
    }
    Ok(out)
}

pub(crate) fn try_convert_relocs(
    relocs: &[ModuleReloc],
    module: &dyn Module,
    owner: FuncId,
    anonymous: &[DataId],
) -> Option<Vec<CachedReloc>> {
    let decls = module.declarations();
    let mut out = Vec::with_capacity(relocs.len());
    for r in relocs {
        let target = match &r.name {
            ModuleRelocTarget::User { .. } => {
                if ModuleDeclarations::is_function(&r.name) {
                    let fid = FuncId::from_name(&r.name);
                    let decl = decls.get_function_decl(fid);
                    let name = decl.name.as_ref()?.clone();
                    CachedRelocTarget::Func {
                        name,
                        import: (decl.linkage == ClifLinkage::Import)
                            .then(|| Box::new(decl.signature.clone())),
                    }
                } else {
                    let did = DataId::from_name(&r.name);
                    let decl = decls.get_data_decl(did);
                    if let Some(name) = &decl.name {
                        CachedRelocTarget::Data {
                            name: name.clone(),
                            writable: decl.writable,
                            tls: decl.tls,
                        }
                    } else {
                        CachedRelocTarget::AnonymousData(
                            anonymous.iter().position(|&id| id == did)?,
                        )
                    }
                }
            }
            ModuleRelocTarget::LibCall(lc) => CachedRelocTarget::LibCall(*lc),
            ModuleRelocTarget::KnownSymbol(ks) => CachedRelocTarget::KnownSymbol(*ks),
            ModuleRelocTarget::FunctionOffset(id, offset) if *id == owner => {
                CachedRelocTarget::LocalOffset(*offset)
            }
            ModuleRelocTarget::FunctionOffset(_, _) => return None,
        };
        out.push(CachedReloc { offset: r.offset, kind: r.kind, target, addend: r.addend });
    }
    Some(out)
}

pub(crate) fn resolve_cached_relocs(
    relocs: &[CachedReloc],
    module: &mut dyn Module,
    owner: FuncId,
    anonymous: &[DataId],
) -> Vec<ModuleReloc> {
    let mut out = Vec::with_capacity(relocs.len());
    for r in relocs {
        let target = match &r.target {
            CachedRelocTarget::LocalOffset(offset) => {
                ModuleRelocTarget::FunctionOffset(owner, *offset)
            }
            CachedRelocTarget::AnonymousData(index) => {
                ModuleRelocTarget::User { namespace: 1, index: anonymous[*index].as_u32() }
            }
            CachedRelocTarget::Func { name, import } => {
                let fid = match module.get_name(name) {
                    Some(cranelift_module::FuncOrDataId::Func(id)) => id,
                    _ => module
                        .declare_function(
                            name,
                            ClifLinkage::Import,
                            import.as_deref().expect("missing local JIT declaration"),
                        )
                        .unwrap(),
                };
                ModuleRelocTarget::User { namespace: 0, index: fid.as_u32() }
            }
            CachedRelocTarget::Data { name, writable, tls } => {
                let did = match module.get_name(name) {
                    Some(cranelift_module::FuncOrDataId::Data(id)) => id,
                    _ => module.declare_data(name, ClifLinkage::Import, *writable, *tls).unwrap(),
                };
                ModuleRelocTarget::User { namespace: 1, index: did.as_u32() }
            }
            CachedRelocTarget::LibCall(lc) => ModuleRelocTarget::LibCall(*lc),
            CachedRelocTarget::KnownSymbol(ks) => ModuleRelocTarget::KnownSymbol(*ks),
        };
        out.push(ModuleReloc { offset: r.offset, kind: r.kind, name: target, addend: r.addend });
    }
    out
}

// ---------------------------------------------------------------------------
// 3. Resident Modules, Cached Execution & Cross-Dylib Hooks
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub(crate) struct ResidentTestEntry {
    pub(crate) path: String,
    pub(crate) def_path: String,
    pub(crate) ptr: usize,
    pub(crate) should_panic: bool,
    pub(crate) expected_panic: Option<String>,
    pub(crate) ignored: bool,
}

pub(crate) struct ResidentLibModule {
    pub(crate) _unwind: UnwindRegistration,
    pub(crate) _module: JITModule,
    pub(crate) _arena: Option<Arc<Mutex<ArenaSlabState>>>,
    pub(crate) symbols: Vec<String>,
}

pub(crate) struct ResidentExecEntry {
    pub(crate) _unwind: UnwindRegistration,
    pub(crate) _module: Mutex<JITModule>,
    pub(crate) _arena: Option<Arc<Mutex<ArenaSlabState>>>,
    pub(crate) writable_snapshot: WritableDataSnapshot,
    pub(crate) crate_name: String,
    pub(crate) entry_main: Option<usize>,
    pub(crate) test_entries: Vec<ResidentTestEntry>,
    pub(crate) ignored_count: usize,
}

unsafe impl Sync for ResidentExecEntry {}

// A short history keeps edit/undo cheap without flushing unrelated targets.
#[derive(Default)]
pub(super) struct Executables(std::collections::VecDeque<(String, Arc<ResidentExecEntry>)>);

impl Executables {
    pub(super) fn clear(&mut self) {
        self.0.clear();
    }
    pub(super) fn remove(&mut self, key: &str) {
        self.0.retain(|(k, _)| k != key);
    }
    pub(super) fn insert(&mut self, key: String, entry: Arc<ResidentExecEntry>) {
        self.remove(&key);
        self.0.push_front((key, entry));
        self.0.truncate(16);
    }
    fn get(&mut self, key: &str) -> Option<Arc<ResidentExecEntry>> {
        let index = self.0.iter().position(|(k, _)| k == key)?;
        let hit = self.0.remove(index)?;
        self.0.push_front(hit);
        Some(self.0[0].1.clone())
    }
}

#[derive(Default)]
pub(crate) struct ResidentDylibCache {
    pub(crate) sysroot_libs: FxHashMap<PathBuf, Arc<libloading::Library>>,
    pub(crate) sysroot_symbols: FxHashMap<String, usize>,
    pub(crate) pinned_cold_libs: FxHashMap<PathBuf, Arc<libloading::Library>>,
    pub(crate) active_mega_libs: FxHashMap<String, Arc<libloading::Library>>,
    pub(crate) retired_libs: Vec<Arc<libloading::Library>>,
    pub(crate) resident_jit_crates: FxHashSet<String>,
    pub(crate) resident_jit_symbols: FxHashMap<String, usize>,
    pub(crate) resident_lib_modules: FxHashMap<String, ResidentLibModule>,
    pub(super) resident_exec_cache: Executables,
    pub(crate) fn_cache: ResidentFnCache,
}

pub(crate) fn resident_dylib_cache() -> &'static Mutex<ResidentDylibCache> {
    static CACHE: OnceLock<Mutex<ResidentDylibCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(ResidentDylibCache::default()))
}

pub(crate) fn register_cranelift_hooks() {
    static HOOKED: OnceLock<()> = OnceLock::new();
    HOOKED.get_or_init(|| {
        rustc_jit_hooks::cached_exec().set_exec_handler(
            |cache_key, is_test, test_filter, test_args, run_args| {
                let entry = resident_dylib_cache()
                    .lock()
                    .ok()
                    .and_then(|mut c| c.resident_exec_cache.get(cache_key))?;
                entry.writable_snapshot.restore();
                if is_test {
                    let parsed_args: Vec<String> = test_args
                        .split('\n')
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned)
                        .collect();
                    let filter_opt =
                        if test_filter.is_empty() { None } else { Some(test_filter.to_owned()) };
                    let code = execute_test_suite(
                        &entry.test_entries,
                        entry.ignored_count,
                        filter_opt.as_deref(),
                        &parsed_args,
                        None,
                    );
                    Some(code)
                } else {
                    let main_ptr = entry.entry_main?;
                    let parsed_args: Vec<String> =
                        run_args.split('\n').filter(|s| !s.is_empty()).map(str::to_owned).collect();
                    let code = execute_main(main_ptr as *const u8, &entry.crate_name, &parsed_args);
                    Some(code)
                }
            },
        );
        rustc_jit_hooks::cached_exec().set_clear_handler(|| {
            clear_jit_tls_slots();
            if let Ok(mut cache) = resident_dylib_cache().lock() {
                cache.sysroot_symbols.clear();
                cache.active_mega_libs.clear();
                cache.resident_exec_cache.clear();
                cache.resident_jit_crates.clear();
                cache.resident_jit_symbols.clear();
                cache.resident_lib_modules.clear();
                cache.fn_cache.clear();
            }
        });
    });
}

pub(crate) fn is_sysroot_lib(path: &Path) -> bool {
    path.components().any(|c| c.as_os_str() == "rustlib")
}

/// Returns `true` only if `inst` and all type/const arguments in `inst.args`
/// originate from external crates (no local ADTs, closures, or functions).
pub(crate) fn is_purely_external_instance<'tcx>(inst: ty::Instance<'tcx>) -> bool {
    if inst.def_id().is_local() {
        return false;
    }
    for arg in inst.args.iter() {
        if let Some(ty) = arg.as_type() {
            for inner in ty.walk() {
                let Some(inner_ty) = inner.as_type() else {
                    continue;
                };
                match *inner_ty.kind() {
                    ty::Adt(adt, _) if adt.did().is_local() => return false,
                    ty::FnDef(did, _)
                    | ty::Closure(did, _)
                    | ty::Coroutine(did, _)
                    | ty::CoroutineWitness(did, _)
                    | ty::CoroutineClosure(did, _)
                        if did.is_local() =>
                    {
                        return false;
                    }
                    ty::Dynamic(preds, _) => {
                        for pred in preds.iter() {
                            if pred.def_id().is_local() {
                                return false;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    true
}

// ---------------------------------------------------------------------------
// 4. Test Suite & Main Execution (with Unix fork() isolation & TLS cleanup)
// ---------------------------------------------------------------------------

fn panic_payload_message(payload: &(dyn std::any::Any + Send)) -> Option<String> {
    if let Some(s) = payload.downcast_ref::<&str>() {
        Some((*s).to_owned())
    } else if let Some(s) = payload.downcast_ref::<String>() {
        Some(s.clone())
    } else {
        None
    }
}

#[cfg(unix)]
fn default_unix_fork_isolation() -> bool {
    match std::env::var("CARGO_JIT_FORK_ISOLATION").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        // macOS libSystem traps with SIGILL if a multithreaded process forks
        // without exec and then spawns threads or touches system locks.
        _ => !cfg!(target_os = "macos"),
    }
}

#[cfg(unix)]
fn run_with_unix_fork_isolation<F: FnOnce() -> i32>(allow_fork: bool, f: F) -> i32 {
    use std::io::Write;
    if !allow_fork {
        return f();
    }
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    unsafe extern "C" {
        fn fork() -> i32;
        fn _exit(status: i32) -> !;
        fn waitpid(pid: i32, status: *mut i32, options: i32) -> i32;
    }
    let pid = unsafe { fork() };
    if pid < 0 {
        return f();
    }
    if pid == 0 {
        let code = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or(101);
        let _ = std::io::stdout().flush();
        let _ = std::io::stderr().flush();
        unsafe { _exit(code) };
    }
    let mut status = 0i32;
    loop {
        let rc = unsafe { waitpid(pid, &mut status, 0) };
        if rc < 0 && io::Error::last_os_error().kind() == io::ErrorKind::Interrupted {
            continue;
        }
        break;
    }
    if (status & 0x7f) == 0 { (status >> 8) & 0xff } else { 128 + (status & 0x7f) }
}

fn lookup_stage1_catch_unwind()
-> Option<unsafe extern "C" fn(*const u8, *mut u8, usize, *mut usize) -> u8> {
    let mut cache = resident_dylib_cache().lock().ok()?;
    if let Some(&addr) = cache.sysroot_symbols.get("__cargo_jit_catch_unwind") {
        if addr != 0 {
            return Some(unsafe { std::mem::transmute(addr) });
        }
        return None;
    }
    for lib in cache.sysroot_libs.values() {
        if let Ok(sym) = unsafe { lib.get::<*const u8>(b"__cargo_jit_catch_unwind\0") } {
            let addr = *sym as usize;
            cache.sysroot_symbols.insert("__cargo_jit_catch_unwind".to_owned(), addr);
            return Some(unsafe { std::mem::transmute(addr) });
        }
    }
    None
}

struct JitExecScopeGuard {
    started: Instant,
    prev_cwd: Option<PathBuf>,
    saved_env: Vec<(&'static str, Option<std::ffi::OsString>)>,
}

impl JitExecScopeGuard {
    const INTERNAL_VARS: &'static [&'static str] = &[
        "CARGO_JIT_RESIDENT",
        "CARGO_JIT_TEST_MODE",
        "CARGO_JIT_PRECISION_DEPGRAPH",
        "CARGO_JIT_EMIT_LIB",
        "CARGO_JIT_HOT_CRATES",
        "CARGO_JIT_COLD_BUNDLE",
        "CARGO_JIT_COLD_BUNDLES",
        "CARGO_JIT_MEGA_COLD_SPEC",
        "CARGO_JIT_CACHE_KEY",
        "CARGO_JIT_EXEC_CWD",
        "CARGO_JIT_UPSTREAM_DIRTY",
        "CARGO_JIT_TEST_FILTER",
        "CARGO_JIT_TEST_ARGS",
        "CARGO_JIT_INCLUDE_IGNORED",
        "CARGO_JIT_RUN_ARGS",
        "CG_CLIF_JIT_ARGS",
        "CARGO_JIT_QUIET",
        "CARGO_JIT_FORK_ISOLATION",
        "CARGO_JIT_ARENA_MB",
        "CARGO_JIT_RUSTC",
        "CARGO_JIT_TRACE",
        "CARGO_JIT_SESSION_KEY",
        "CARGO_JIT_OPT_LEVEL",
    ];

    fn enter() -> Self {
        let prev_cwd = std::env::current_dir().ok();
        if let Some(exec_cwd) = env_nonempty_path("CARGO_JIT_EXEC_CWD") {
            let _ = std::env::set_current_dir(exec_cwd);
        }
        let mut saved_env = Vec::with_capacity(Self::INTERNAL_VARS.len());
        for &k in Self::INTERNAL_VARS {
            saved_env.push((k, std::env::var_os(k)));
            unsafe { std::env::remove_var(k) };
        }
        Self { started: Instant::now(), prev_cwd, saved_env }
    }
}

impl Drop for JitExecScopeGuard {
    fn drop(&mut self) {
        rustc_jit_hooks::record_execution(self.started.elapsed());
        unsafe {
            for (k, v) in self.saved_env.drain(..).rev() {
                match v {
                    Some(val) => std::env::set_var(k, val),
                    None => std::env::remove_var(k),
                }
            }
        }
        if let Some(ref d) = self.prev_cwd {
            let _ = std::env::set_current_dir(d);
        }
    }
}

pub(crate) fn jit_trace(path: Option<&Path>, msg: &str) {
    if let Some(p) = path
        && let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(p)
    {
        use std::io::Write;
        let _ = f.write_all(format!("{msg}\n").as_bytes());
    }
}

pub(crate) fn execute_test_suite(
    entries: &[ResidentTestEntry],
    base_ignored_count: usize,
    filter: Option<&str>,
    test_args: &[String],
    dirty_set: Option<&FxHashSet<String>>,
) -> i32 {
    let t_start = Instant::now();
    let trace_path = env_nonempty_path("CARGO_JIT_TRACE");
    let run_ignored_only = test_args.iter().any(|a| a == "--ignored");
    let list = test_args.iter().any(|a| a == "--list");
    let include_ignored = list || test_args.iter().any(|a| a == "--include-ignored");
    let mut skipped = Vec::new();
    let mut args = test_args.iter();
    while let Some(arg) = args.next() {
        if arg == "--skip" {
            let Some(name) = args.next() else {
                eprintln!("--skip requires a test name");
                return 101;
            };
            skipped.push(name.as_str());
        } else if let Some(name) = arg.strip_prefix("--skip=") {
            skipped.push(name);
        }
    }
    let exact = test_args.iter().any(|a| a == "--exact");

    let mut selected = Vec::new();
    let mut ignored_count = base_ignored_count;
    let mut filtered_out = 0usize;

    for t in entries {
        if let Some(f) = filter {
            let matches = if exact { t.path == f } else { t.path.contains(f) };
            if !matches {
                filtered_out += 1;
                continue;
            }
        }
        if skipped.iter().any(|&name| if exact { t.path == name } else { t.path.contains(name) }) {
            filtered_out += 1;
            continue;
        }
        if let Some(dirty) = dirty_set
            && !dirty.contains(&t.def_path)
        {
            continue;
        }
        if t.ignored && !run_ignored_only && !include_ignored {
            ignored_count += 1;
            continue;
        }
        if run_ignored_only && !t.ignored {
            filtered_out += 1;
            continue;
        }
        selected.push(t.clone());
    }

    if list {
        for test in &selected {
            println!("{}: test", test.path);
        }
        println!("\n{} tests, 0 benchmarks", selected.len());
        return 0;
    }

    let stage1_catch = lookup_stage1_catch_unwind();
    let stack_size = std::env::var("RUST_MIN_STACK")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(64 * 1024 * 1024)
        .max(64 * 1024 * 1024);
    #[cfg(unix)]
    let allow_fork = default_unix_fork_isolation();
    let _exec_guard = JitExecScopeGuard::enter();

    let run_inner = move || -> i32 {
        println!("\nrunning {} tests", selected.len());
        let mut passed = 0usize;
        let mut failed = 0usize;
        for t in &selected {
            jit_trace(trace_path.as_deref(), &format!("test_start {}", t.path));
            let test_fn: extern "Rust" fn() = unsafe { std::mem::transmute(t.ptr as *const u8) };
            let res: Result<(), (u8, Option<String>)> = if let Some(catch_fn) = stage1_catch {
                let mut msg_buf = [0u8; 4096];
                let mut msg_len = 0usize;
                let panicked = unsafe {
                    catch_fn(t.ptr as *const u8, msg_buf.as_mut_ptr(), msg_buf.len(), &mut msg_len)
                };
                if panicked == 0 {
                    Ok(())
                } else {
                    let msg = String::from_utf8_lossy(&msg_buf[..msg_len.min(msg_buf.len())])
                        .into_owned();
                    Err((panicked, Some(msg)))
                }
            } else {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| test_fn()))
                    .map_err(|p| (1, panic_payload_message(&*p)))
            };
            let ok = match (t.should_panic, res) {
                (false, Ok(())) => true,
                (false, Err(_)) => false,
                (true, Ok(())) => false,
                (true, Err((kind, msg_opt))) => {
                    if let Some(ref expected) = t.expected_panic {
                        kind == 1 && msg_opt.is_some_and(|msg| msg.contains(expected.as_str()))
                    } else {
                        true
                    }
                }
            };
            jit_trace(trace_path.as_deref(), &format!("test_done {} ok={ok}", t.path));
            if ok {
                println!("test {} ... ok", t.path);
                passed += 1;
            } else {
                println!("test {} ... FAILED", t.path);
                failed += 1;
            }
        }
        let elapsed = t_start.elapsed().as_secs_f64();
        let status_word = if failed == 0 { "ok" } else { "FAILED" };
        println!(
            "\ntest result: {status_word}. {passed} passed; {failed} failed; {ignored_count} ignored; 0 measured; {filtered_out} filtered out; finished in {elapsed:.2}s\n"
        );
        let _ = io::stdout().flush();
        let _ = io::stderr().flush();
        if failed == 0 { 0 } else { 101 }
    };

    #[cfg(unix)]
    let code = run_with_unix_fork_isolation(allow_fork, || {
        std::thread::Builder::new()
            .stack_size(stack_size)
            .spawn(run_inner)
            .and_then(|h| h.join().map_err(|_| io::Error::other("test thread panicked")))
            .unwrap_or(101)
    });
    #[cfg(not(unix))]
    let code = std::thread::Builder::new()
        .stack_size(stack_size)
        .spawn(run_inner)
        .and_then(|h| h.join().map_err(|_| io::Error::other("test thread panicked")))
        .unwrap_or(101);

    clear_jit_tls_slots();
    code
}

fn lookup_stage1_set_args() -> Option<unsafe extern "C" fn(usize, *const *const c_char)> {
    let mut cache = resident_dylib_cache().lock().ok()?;
    if let Some(&addr) = cache.sysroot_symbols.get("__cargo_jit_set_args") {
        if addr != 0 {
            return Some(unsafe { std::mem::transmute(addr) });
        }
        return None;
    }
    for lib in cache.sysroot_libs.values() {
        if let Ok(sym) = unsafe { lib.get::<*const u8>(b"__cargo_jit_set_args\0") } {
            let addr = *sym as usize;
            cache.sysroot_symbols.insert("__cargo_jit_set_args".to_owned(), addr);
            return Some(unsafe { std::mem::transmute(addr) });
        }
    }
    None
}

pub(crate) fn execute_main(
    finalized_start: *const u8,
    crate_name: &str,
    jit_args: &[String],
) -> i32 {
    let args = std::iter::once(crate_name)
        .chain(jit_args.iter().map(String::as_str))
        .map(|arg| CString::new(arg.replace('\0', "")).unwrap())
        .collect::<Vec<_>>();
    let mut argv = args.iter().map(|arg| arg.as_ptr()).collect::<Vec<_>>();
    argv.push(std::ptr::null());

    let f: extern "C" fn(isize, *const *const c_char) -> isize =
        unsafe { std::mem::transmute(finalized_start) };
    let stack_size = std::env::var("RUST_MIN_STACK")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(64 * 1024 * 1024)
        .max(64 * 1024 * 1024);
    #[cfg(unix)]
    let allow_fork = default_unix_fork_isolation();
    let _exec_guard = JitExecScopeGuard::enter();
    struct JitArgsGuard(Option<unsafe extern "C" fn(usize, *const *const c_char)>);
    impl Drop for JitArgsGuard {
        fn drop(&mut self) {
            if let Some(set_fn) = self.0 {
                unsafe { set_fn(0, std::ptr::null()) };
            }
        }
    }
    let set_args_fn = lookup_stage1_set_args();
    if let Some(set_fn) = set_args_fn {
        unsafe { set_fn(args.len(), argv.as_ptr()) };
    }
    let _args_guard = JitArgsGuard(set_args_fn);
    let stage1_catch = lookup_stage1_catch_unwind();

    std::thread_local! {
        static MAIN_SLOT: std::cell::Cell<(usize, isize, usize, i32)> =
            const { std::cell::Cell::new((0, 0, 0, 101)) };
    }
    extern "Rust" fn jit_main_trampoline() {
        MAIN_SLOT.with(|c| {
            let (fn_addr, argc, argv_addr, _) = c.get();
            let f: extern "C" fn(isize, *const *const c_char) -> isize =
                unsafe { std::mem::transmute(fn_addr as *const u8) };
            let ret = f(argc, argv_addr as *const *const c_char) as i32;
            c.set((fn_addr, argc, argv_addr, ret));
        });
    }

    let fn_addr = f as usize;
    let argc = args.len() as isize;
    let argv_addr = argv.as_ptr() as usize;
    let run_fn = move || -> i32 {
        MAIN_SLOT.with(|c| c.set((fn_addr, argc, argv_addr, 101)));
        let code = if let Some(catch_fn) = stage1_catch {
            let mut msg_buf = [0u8; 1024];
            let mut msg_len = 0usize;
            let panicked = unsafe {
                catch_fn(
                    jit_main_trampoline as *const u8,
                    msg_buf.as_mut_ptr(),
                    msg_buf.len(),
                    &mut msg_len,
                )
            };
            if panicked == 0 { MAIN_SLOT.with(|c| c.get().3) } else { 101 }
        } else {
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                jit_main_trampoline();
                MAIN_SLOT.with(|c| c.get().3)
            })) {
                Ok(c) => c,
                Err(_) => 101,
            }
        };
        let _ = io::stdout().flush();
        let _ = io::stderr().flush();
        code
    };

    #[cfg(unix)]
    let ret = run_with_unix_fork_isolation(allow_fork, || {
        std::thread::Builder::new()
            .stack_size(stack_size)
            .spawn(run_fn)
            .and_then(|h| h.join().map_err(|_| io::Error::other("main thread panicked")))
            .unwrap_or(101)
    });
    #[cfg(not(unix))]
    let ret = std::thread::Builder::new()
        .stack_size(stack_size)
        .spawn(run_fn)
        .and_then(|h| h.join().map_err(|_| io::Error::other("main thread panicked")))
        .unwrap_or(101);

    clear_jit_tls_slots();
    ret
}

// ---------------------------------------------------------------------------
// 5. Emulated TLS Slots + Global Asm Loader
// ---------------------------------------------------------------------------

/// A native TLS address returned by the loader belongs to the calling thread.
/// Retain the library and name, never the compiler thread's address. Interning
/// gives repeated lowerings the same key without embedding a host pointer.
#[cfg(unix)]
type NativeTls = (Arc<libloading::Library>, std::ffi::CString);
#[cfg(unix)]
static NATIVE_TLS: std::sync::RwLock<Vec<NativeTls>> = std::sync::RwLock::new(Vec::new());

#[cfg(unix)]
pub(crate) fn native_tls_key(name: &str) -> Option<usize> {
    let name = std::ffi::CString::new(name).ok()?;
    let cache = resident_dylib_cache().lock().ok()?;
    let bundles = std::env::var("CARGO_JIT_COLD_BUNDLES").unwrap_or_default();
    let mut libs = cache
        .sysroot_libs
        .values()
        .chain(bundles.lines().filter_map(|path| cache.pinned_cold_libs.get(Path::new(path))));
    let lib = libs.find(|lib| unsafe { lib.get::<*mut u8>(name.as_bytes_with_nul()).is_ok() })?;
    let mut keys = NATIVE_TLS.write().ok()?;
    if let Some(key) = keys.iter().position(|(l, n)| Arc::ptr_eq(l, lib) && n == &name) {
        return Some(key);
    }
    let key = keys.len();
    keys.push((Arc::clone(lib), name));
    Some(key)
}

#[cfg(unix)]
pub(crate) extern "C" fn native_tls_get(key: usize) -> *mut u8 {
    let keys = NATIVE_TLS.read().unwrap();
    let (lib, name) = &keys[key];
    // SAFETY: the JIT passed a key for a TLS static verified during lowering.
    // The library stays pinned and the address is resolved anew on this thread.
    unsafe { *lib.get::<*mut u8>(name.as_bytes_with_nul()).unwrap() }
}

struct JitTlsSlots(FxHashMap<usize, (*mut u8, std::alloc::Layout)>);

impl Drop for JitTlsSlots {
    fn drop(&mut self) {
        for (_, (ptr, layout)) in self.0.drain() {
            unsafe { std::alloc::dealloc(ptr, layout) };
        }
    }
}

std::thread_local! {
    static JIT_TLS_SLOTS: std::cell::RefCell<JitTlsSlots> =
        std::cell::RefCell::new(JitTlsSlots(FxHashMap::default()));
}

pub(crate) extern "C" fn __cargo_jit_tls_get(
    init_ptr: *const u8,
    size: usize,
    align: usize,
) -> *mut u8 {
    let key = init_ptr as usize;
    let existing = JIT_TLS_SLOTS.with(|cell| cell.borrow().0.get(&key).map(|&(ptr, _)| ptr));
    if let Some(ptr) = existing {
        return ptr;
    }
    let alloc_size = size.max(1);
    let alloc_align = align.max(1).next_power_of_two();
    let layout = std::alloc::Layout::from_size_align(alloc_size, alloc_align).unwrap();
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    if ptr.is_null() {
        std::alloc::handle_alloc_error(layout);
    }
    if size > 0 && !init_ptr.is_null() {
        unsafe { std::ptr::copy_nonoverlapping(init_ptr, ptr, size) };
    }
    JIT_TLS_SLOTS.with(|cell| {
        cell.borrow_mut().0.insert(key, (ptr, layout));
    });
    ptr
}

/// Clears emulated TLS slots on the worker thread after execution,
/// preventing address-reuse UAF and per-run leaks.
pub(crate) fn clear_jit_tls_slots() {
    JIT_TLS_SLOTS.with(|cell| {
        if let Ok(mut map) = cell.try_borrow_mut() {
            for (_, (ptr, layout)) in map.0.drain() {
                unsafe { std::alloc::dealloc(ptr, layout) };
            }
        }
    });
}

pub(crate) fn compile_and_load_jit_global_asm(tcx: TyCtxt<'_>, asm_text: &str) {
    let target_tuple = tcx.sess.opts.target_triple.tuple();
    let hash = fnv1a_64(asm_text.as_bytes()) ^ fnv1a_64(target_tuple.as_bytes());
    let ext = if cfg!(windows) {
        "dll"
    } else if cfg!(target_os = "macos") {
        "dylib"
    } else {
        "so"
    };
    let asm_dir = tcx.sess.opts.incremental.clone().unwrap_or_else(std::env::temp_dir);
    let asm_path = asm_dir.join(format!("cargo_jit_asm_v2_{hash:016x}.{ext}"));

    let mut exports = Vec::new();
    for line in asm_text.lines() {
        let mut parts = line.split_whitespace();
        if let Some(dir) = parts.next()
            && (dir == ".globl" || dir == ".global")
        {
            for tok in parts {
                let sym = tok.trim_end_matches(',');
                let sym = if cfg!(target_os = "macos") {
                    sym.strip_prefix('_').unwrap_or(sym)
                } else {
                    sym
                };
                if !sym.is_empty() {
                    exports.push(sym.to_string());
                }
            }
        }
    }

    if !asm_path.exists() {
        let escaped = asm_text.replace('{', "{{").replace('}', "}}");
        let pid = std::process::id();
        let rs_path = asm_dir.join(format!("cargo_jit_asm_{hash:016x}_{pid}.rs"));
        let tmp_out = asm_dir.join(format!("cargo_jit_asm_{hash:016x}_{pid}.{ext}"));
        let rs_src =
            format!("#![allow(unused)]\ncore::arch::global_asm!(r#####\"{escaped}\"#####);\n");
        #[cfg(unix)]
        let mut rs_src = rs_src;
        // rustc restricts the cdylib export list to Rust-visible exports.
        // Keep the asm sections live and expose their addresses through
        // accessors, without having to duplicate their calling conventions.
        #[cfg(unix)]
        for (i, sym) in exports.iter().enumerate() {
            rs_src.push_str(&format!(
                r#"extern "C" {{ #[link_name = {sym:?}] static asm_{i}: u8; }}
                   #[no_mangle] pub extern "C" fn jit_asm_address_{i}() -> *const u8 {{
                       &raw const asm_{i}
                   }}
                "#,
            ));
        }
        if let Err(e) = std::fs::write(&rs_path, rs_src) {
            tcx.dcx().fatal(format!("failed to write JIT inline asm source: {e}"));
        }
        let rustc_bin = env_nonempty_path("CARGO_JIT_RUSTC").unwrap_or_else(|| {
            tcx.sess.opts.sysroot.default.join("bin").join(if cfg!(windows) {
                "rustc.exe"
            } else {
                "rustc"
            })
        });
        let mut cmd = std::process::Command::new(&rustc_bin);
        cmd.env_remove("CARGO_JIT_RESIDENT")
            .env_remove("CARGO_JIT_TEST_MODE")
            .env_remove("CARGO_JIT_PRECISION_DEPGRAPH")
            .env_remove("CARGO_JIT_COLD_BUNDLE")
            .arg(&rs_path)
            .arg("--crate-name")
            .arg("cargo_jit_asm")
            .arg("--crate-type")
            .arg("cdylib")
            .arg("--edition")
            .arg("2021")
            .arg("--target")
            .arg(target_tuple)
            .arg("--sysroot")
            .arg(&tcx.sess.opts.sysroot.default)
            .arg("-C")
            .arg("prefer-dynamic")
            .arg("-C")
            .arg("opt-level=0")
            .arg("-C")
            .arg("debuginfo=0");
        if cfg!(windows) {
            for sym in &exports {
                cmd.arg("-C").arg(format!("link-arg=/EXPORT:{sym}"));
            }
        }
        cmd.arg("-o").arg(&tmp_out);
        let res = cmd.output();
        let _ = std::fs::remove_file(&rs_path);
        match res {
            Ok(out) if out.status.success() => {
                if !asm_path.exists() {
                    if let Err(e) = std::fs::rename(&tmp_out, &asm_path) {
                        if let Err(e2) = std::fs::copy(&tmp_out, &asm_path) {
                            tcx.dcx().fatal(format!(
                                "failed to place JIT inline asm {}: rename={e}, copy={e2}",
                                asm_path.display()
                            ));
                        }
                    }
                }
                let _ = std::fs::remove_file(&tmp_out);
            }
            Ok(out) => {
                let _ = std::fs::remove_file(&tmp_out);
                tcx.dcx().fatal(format!(
                    "failed to assemble JIT inline asm:\n{}",
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
            Err(e) => {
                let _ = std::fs::remove_file(&tmp_out);
                tcx.dcx().fatal(format!("failed to spawn rustc for JIT inline asm: {e}"));
            }
        }
    }

    if let Ok(mut cache) = resident_dylib_cache().lock() {
        let lib = match cache.sysroot_libs.entry(asm_path.clone()) {
            std::collections::hash_map::Entry::Occupied(e) => e.get().clone(),
            std::collections::hash_map::Entry::Vacant(e) => {
                let loaded = unsafe { libloading::Library::new(&asm_path) }.unwrap_or_else(|err| {
                    tcx.dcx().fatal(format!(
                        "failed to load JIT inline asm library `{}`: {err}",
                        asm_path.display()
                    ))
                });
                e.insert(Arc::new(loaded)).clone()
            }
        };
        for (_i, sym) in exports.iter().enumerate() {
            #[cfg(unix)]
            let ptr = unsafe {
                let accessor = format!("jit_asm_address_{_i}");
                lib.get::<extern "C" fn() -> *const u8>(accessor.as_bytes()).map(|f| f())
            };
            #[cfg(not(unix))]
            let ptr = unsafe { lib.get::<*const u8>(sym.as_bytes()).map(|p| *p) };
            let ptr = ptr.unwrap_or_else(|e| {
                tcx.dcx().fatal(format!("failed to load JIT assembly symbol {sym}: {e}"))
            });
            cache.resident_jit_symbols.insert(sym.clone(), ptr as usize);
        }
    }
}

fn is_builtin_or_runtime_symbol(sym: &str) -> bool {
    if crate::compiler_builtins::is_registered_for_jit(sym)
        || matches!(
            sym,
            "main"
                | "__cargo_jit_tls_get"
                | "__cargo_jit_native_tls"
                | "__chkstk"
                | "___chkstk_ms"
                | "_fltused"
                | "memcpy"
                | "memmove"
                | "memset"
                | "memcmp"
                | "bcmp"
                | "strlen"
                | "fma"
                | "fmaf"
                | "fmod"
                | "fmodf"
                | "rust_eh_personality"
                | "__C_specific_handler"
                | "__CxxFrameHandler3"
                | "_Unwind_Resume"
                | "__rust_probestack"
                | "__divti3"
                | "__udivti3"
                | "__modti3"
                | "__umodti3"
                | "__divmodti4"
                | "__udivmodti4"
                | "__multi3"
                | "__muloti4"
                | "__floattisf"
                | "__floattidf"
                | "__floatuntisf"
                | "__floatuntidf"
                | "__fixsfti"
                | "__fixdfti"
                | "__fixunssfti"
                | "__fixunsdfti"
                | "__powisf2"
                | "__powidf2"
        )
        || sym.starts_with("__rust_")
        || sym.starts_with("__rg_")
        || sym.starts_with("_rg_")
        || sym.starts_with("__rdl_")
        || sym.starts_with("__rde_")
    {
        return true;
    }
    #[cfg(windows)]
    {
        unsafe extern "system" {
            fn GetModuleHandleW(lp_module_name: *const u16) -> *mut std::ffi::c_void;
            fn GetProcAddress(
                h_module: *mut std::ffi::c_void,
                lp_proc_name: *const i8,
            ) -> *mut std::ffi::c_void;
        }
        if let Ok(c_sym) = std::ffi::CString::new(sym) {
            let hmod = unsafe { GetModuleHandleW(std::ptr::null()) };
            if !hmod.is_null() && !unsafe { GetProcAddress(hmod, c_sym.as_ptr()) }.is_null() {
                return true;
            }
        }
    }
    false
}

pub(crate) fn ensure_mega_cold_bundle_symbols(
    spec_path: &Path,
    needed_syms: &[String],
    already_resolved: &dyn Fn(&str) -> bool,
) -> Result<bool, String> {
    let missing: Vec<String> = needed_syms
        .iter()
        .filter(|s| !is_builtin_or_runtime_symbol(s) && !already_resolved(s))
        .cloned()
        .collect();
    if missing.is_empty() {
        return Ok(false);
    }

    let spec_text = std::fs::read_to_string(spec_path)
        .map_err(|e| format!("failed to read {}: {e}", spec_path.display()))?;
    let mut rustc = PathBuf::new();
    let mut cwd = PathBuf::new();
    let mut deps_dir = PathBuf::new();
    let mut hash = String::new();
    let mut rs_path = PathBuf::new();
    let mut base_args: Vec<String> = Vec::new();
    for line in spec_text.lines() {
        if let Some(v) = line.strip_prefix("rustc=") {
            rustc = PathBuf::from(v);
        } else if let Some(v) = line.strip_prefix("cwd=") {
            cwd = PathBuf::from(v);
        } else if let Some(v) = line.strip_prefix("deps_dir=") {
            deps_dir = PathBuf::from(v);
        } else if let Some(v) = line.strip_prefix("hash=") {
            hash = v.to_string();
        } else if let Some(v) = line.strip_prefix("rs_path=") {
            rs_path = PathBuf::from(v);
        } else if let Some(v) = line.strip_prefix("arg=") {
            base_args.push(v.to_string());
        }
    }
    if rustc.as_os_str().is_empty() || deps_dir.as_os_str().is_empty() || hash.is_empty() {
        return Err(format!("invalid mega cold bundle spec: {}", spec_path.display()));
    }

    let syms_file = deps_dir.join(format!("cold_mega_{hash}.syms"));
    let cur_file = deps_dir.join(format!("cold_mega_{hash}.current"));
    let mut all_syms: std::collections::BTreeSet<String> = std::fs::read_to_string(&syms_file)
        .unwrap_or_default()
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(str::to_owned)
        .collect();

    if let Ok(cur_str) = std::fs::read_to_string(&cur_file) {
        let cur_dll = PathBuf::from(cur_str.trim());
        if cur_dll.metadata().map(|m| m.len() > 0).unwrap_or(false)
            && missing.iter().all(|s| all_syms.contains(s))
        {
            if let Ok(mut cache) = resident_dylib_cache().lock()
                && !cache.active_mega_libs.contains_key(&hash)
            {
                let lib = unsafe { libloading::Library::new(&cur_dll) }
                    .map_err(|e| format!("failed to load {}: {e}", cur_dll.display()))?;
                if let Some(old) = cache.active_mega_libs.insert(hash.clone(), Arc::new(lib)) {
                    cache.retired_libs.push(old);
                }
            }
            return Ok(true);
        }
    }

    for s in missing {
        all_syms.insert(s);
    }

    let ext = if cfg!(windows) {
        "dll"
    } else if cfg!(target_os = "macos") {
        "dylib"
    } else {
        "so"
    };

    for attempt in 0..2 {
        if all_syms.is_empty() {
            return Ok(false);
        }
        let mut sym_hash: u64 = 0xcbf29ce484222325;
        for s in &all_syms {
            for &b in s.as_bytes() {
                sym_hash ^= b as u64;
                sym_hash = sym_hash.wrapping_mul(0x100000001b3);
            }
            sym_hash ^= 0xff;
            sym_hash = sym_hash.wrapping_mul(0x100000001b3);
        }
        let dll_path = deps_dir.join(format!("cold_mega_{hash}_{sym_hash:016x}.{ext}"));
        if dll_path.metadata().map(|m| m.len() > 0).unwrap_or(false) {
            let syms_body: String = all_syms.iter().cloned().collect::<Vec<_>>().join("\n");
            let _ = std::fs::write(&syms_file, syms_body);
            let _ = std::fs::write(&cur_file, dll_path.to_string_lossy().as_bytes());
            if let Ok(mut cache) = resident_dylib_cache().lock() {
                let lib = unsafe { libloading::Library::new(&dll_path) }
                    .map_err(|e| format!("failed to load {}: {e}", dll_path.display()))?;
                if let Some(old) = cache.active_mega_libs.insert(hash.clone(), Arc::new(lib)) {
                    cache.retired_libs.push(old);
                }
            }
            return Ok(true);
        }

        let tmp_dll_path = deps_dir
            .join(format!("cold_mega_{hash}_{sym_hash:016x}.tmp.{}.{ext}", std::process::id()));

        let mut rsp_args = Vec::with_capacity(base_args.len() + all_syms.len() * 2 + 4);
        rsp_args.push(rs_path.to_string_lossy().into_owned());
        rsp_args.extend(base_args.iter().cloned());
        if cfg!(windows) {
            for s in &all_syms {
                rsp_args.push("-C".into());
                rsp_args.push(format!("link-arg=/EXPORT:{s}"));
            }
        } else if cfg!(target_os = "macos") {
            rsp_args.push("-C".into());
            rsp_args.push("link-arg=-Wl,-export_dynamic".into());
            for s in &all_syms {
                rsp_args.push("-C".into());
                rsp_args.push(format!("link-arg=-Wl,-u,_{s}"));
                rsp_args.push("-C".into());
                rsp_args.push(format!("link-arg=-Wl,-exported_symbol,_{s}"));
            }
        } else {
            rsp_args.push("-C".into());
            rsp_args.push("link-arg=-Wl,--export-dynamic".into());
            for s in &all_syms {
                rsp_args.push("-C".into());
                rsp_args.push(format!("link-arg=-Wl,-u,{s}"));
            }
        }
        rsp_args.push("-o".into());
        rsp_args.push(tmp_dll_path.to_string_lossy().into_owned());

        let rustc_rsp =
            deps_dir.join(format!("cold_mega_{hash}_{sym_hash:016x}.{}.rsp", std::process::id()));
        std::fs::write(&rustc_rsp, rsp_args.join("\n"))
            .map_err(|e| format!("failed to write {}: {e}", rustc_rsp.display()))?;

        let mut cmd = std::process::Command::new(&rustc);
        cmd.env_remove("CARGO_JIT_RESIDENT")
            .env_remove("CARGO_JIT_TEST_MODE")
            .env_remove("CARGO_JIT_PRECISION_DEPGRAPH")
            .env_remove("CARGO_JIT_COLD_BUNDLE")
            .env_remove("CARGO_JIT_COLD_BUNDLES")
            .env_remove("CARGO_JIT_MEGA_COLD_SPEC")
            .env_remove("CARGO_JIT_EMIT_LIB")
            .env_remove("CARGO_JIT_CACHE_KEY")
            .env_remove("CARGO_JIT_QUIET")
            .env_remove("CARGO_JIT_HOT_CRATES")
            .current_dir(&cwd)
            .arg(format!("@{}", rustc_rsp.display()));
        let output = cmd.output();
        let _ = std::fs::remove_file(&rustc_rsp);
        let output =
            output.map_err(|e| format!("failed to spawn rustc for mega cold bundle: {e}"))?;
        if output.status.success() && tmp_dll_path.metadata().map(|m| m.len() > 0).unwrap_or(false)
        {
            if std::fs::rename(&tmp_dll_path, &dll_path).is_err() {
                let _ = std::fs::remove_file(&dll_path);
                std::fs::rename(&tmp_dll_path, &dll_path)
                    .map_err(|e| format!("failed to place {}: {e}", dll_path.display()))?;
            }
            let syms_body: String = all_syms.iter().cloned().collect::<Vec<_>>().join("\n");
            let _ = std::fs::write(&syms_file, syms_body);
            let _ = std::fs::write(&cur_file, dll_path.to_string_lossy().as_bytes());
            if let Ok(mut cache) = resident_dylib_cache().lock() {
                let lib = unsafe { libloading::Library::new(&dll_path) }
                    .map_err(|e| format!("failed to load {}: {e}", dll_path.display()))?;
                if let Some(old) = cache.active_mega_libs.insert(hash.clone(), Arc::new(lib)) {
                    cache.retired_libs.push(old);
                }
            }
            return Ok(true);
        }

        let tmp_meta = tmp_dll_path.metadata().ok();
        let tmp_exists = tmp_meta.is_some();
        let tmp_len = tmp_meta.map(|m| m.len()).unwrap_or(0);
        let _ = std::fs::remove_file(&tmp_dll_path);
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let combined = format!("{stderr}\n{stdout}");
        if attempt == 0 {
            let mut removed_any = false;
            for line in combined.lines() {
                let sym = if let Some(pos) = line.find("unresolved external symbol ") {
                    line[pos + "unresolved external symbol ".len()..]
                        .split(|c: char| c.is_whitespace() || c == '"' || c == '\'')
                        .next()
                        .unwrap_or("")
                } else if let Some(pos) = line.find("undefined symbol: ") {
                    line[pos + "undefined symbol: ".len()..]
                        .split(|c: char| c.is_whitespace() || c == '"' || c == '\'')
                        .next()
                        .unwrap_or("")
                } else {
                    ""
                };
                if !sym.is_empty() && all_syms.remove(sym) {
                    removed_any = true;
                }
            }
            if removed_any && !all_syms.is_empty() {
                continue;
            }
        }
        return Err(format!(
            "mega cold bundle link failed (status={:?}, tmp_exists={}, tmp_len={}):\nstderr:\n{}\nstdout:\n{}",
            output.status.code(),
            tmp_exists,
            tmp_len,
            stderr,
            stdout
        ));
    }
    Ok(false)
}
