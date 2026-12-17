//! Contiguous virtual address space reservation (`CodeArena`) enabling
//! 32-bit PC-relative jumps across all JIT-compiled code and cold modules.

use std::io;
use std::ptr::NonNull;
use std::sync::Mutex;

const fn align_up_default(value: usize, align: usize) -> usize {
    (value + align - 1) & !(align - 1)
}

pub struct CodeArena {
    base: NonNull<u8>,
    reserved_bytes: usize,
    page_size: usize,
    inner: Mutex<ArenaAllocState>,
}

struct ArenaAllocState {
    used_bytes: usize,
    committed_bytes: usize,
}

unsafe impl Send for CodeArena {}
unsafe impl Sync for CodeArena {}

impl CodeArena {
    /// Reserves `reserved_bytes` of contiguous virtual address space.
    /// Typically 2 GiB–4 GiB in `jit-daemon`, or smaller in unit tests.
    pub fn reserve(reserved_bytes: usize) -> io::Result<Self> {
        let page_size = os_page_size().max(4096);
        let aligned = reserved_bytes
            .max(page_size)
            .checked_next_multiple_of(page_size)
            .filter(|&size| size <= isize::MAX as usize)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid CodeArena size"))?;
        let base = os_reserve(aligned)?;
        Ok(Self {
            base,
            reserved_bytes: aligned,
            page_size,
            inner: Mutex::new(ArenaAllocState { used_bytes: 0, committed_bytes: 0 }),
        })
    }

    pub fn reserved_bytes(&self) -> usize {
        self.reserved_bytes
    }

    pub fn used_bytes(&self) -> usize {
        self.inner.lock().map(|g| g.used_bytes).unwrap_or(0)
    }

    pub fn base_addr(&self) -> usize {
        self.base.as_ptr() as usize
    }

    /// Allocates `code.len()` bytes (16-byte aligned), commits pages if needed,
    /// writes `code` with RW permissions, and switches pages to RX.
    pub fn emit_executable(&self, code: &[u8]) -> io::Result<*mut u8> {
        let mut ptrs = self.emit_batch(&[code])?;
        Ok(ptrs.pop().expect("emit_batch returned empty"))
    }

    /// Emits multiple code blocks in a single RW->RX transition and icache flush,
    /// avoiding 2N `VirtualProtect`/`mprotect` syscalls per module.
    pub fn emit_batch(&self, items: &[&[u8]]) -> io::Result<Vec<*mut u8>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let mut guard =
            self.inner.lock().map_err(|_| io::Error::other("CodeArena mutex poisoned"))?;

        let start_offset = align_up_default(guard.used_bytes, 16);
        let mut cursor = start_offset;
        let mut ptrs = Vec::with_capacity(items.len());
        for code in items {
            cursor = align_up_default(cursor, 16);
            // Compute addresses without dereferencing until the whole batch fits.
            ptrs.push(self.base.as_ptr().wrapping_add(cursor));
            cursor = cursor
                .checked_add(code.len().max(16))
                .ok_or_else(|| io::Error::other("CodeArena overflow"))?;
        }
        if cursor > self.reserved_bytes {
            return Err(io::Error::new(
                io::ErrorKind::OutOfMemory,
                "CodeArena exhausted reserved virtual address space",
            ));
        }

        if cursor > guard.committed_bytes {
            let new_commit = align_up_default(cursor, self.page_size).min(self.reserved_bytes);
            let commit_ptr = unsafe { self.base.as_ptr().add(guard.committed_bytes) };
            let commit_len = new_commit - guard.committed_bytes;
            os_commit_rw(commit_ptr, commit_len)?;
            guard.committed_bytes = new_commit;
        }

        struct RxRestoreGuard(*mut u8, usize);
        impl Drop for RxRestoreGuard {
            fn drop(&mut self) {
                if self.1 != 0 {
                    let _ = os_protect_rx(self.0, self.1);
                }
            }
        }
        let region_start = unsafe { self.base.as_ptr().add(start_offset) };
        let page_start = (region_start as usize) & !(self.page_size - 1);
        let region_end = unsafe { self.base.as_ptr().add(cursor) } as usize;
        let page_end = align_up_default(region_end.max(page_start + 1), self.page_size);
        os_protect_rw(page_start as *mut u8, page_end - page_start)?;
        let mut rx_guard = RxRestoreGuard(page_start as *mut u8, page_end - page_start);

        for (&target_ptr, code) in ptrs.iter().zip(items) {
            unsafe {
                std::ptr::copy_nonoverlapping(code.as_ptr(), target_ptr, code.len());
            }
        }

        os_protect_rx(rx_guard.0, rx_guard.1)?;
        rx_guard.1 = 0;
        os_flush_icache(region_start, cursor - start_offset);
        guard.used_bytes = cursor;
        Ok(ptrs)
    }

    /// Callers must quiesce execution on affected pages across permission changes.
    pub fn patch_atomic_u64(&self, addr: *mut u8, val: u64) -> io::Result<()> {
        self.patch_masked_u64(addr, val, u64::MAX)
    }

    pub(crate) fn patch_masked_u64(&self, addr: *mut u8, value: u64, mask: u64) -> io::Result<()> {
        self.patch(addr, 8, |ptr| {
            // SAFETY: patch checked the aligned slot and made it writable.
            let slot = unsafe { &*ptr.cast::<std::sync::atomic::AtomicU64>() };
            let old =
                if mask == u64::MAX { 0 } else { slot.load(std::sync::atomic::Ordering::Relaxed) };
            slot.store((old & !mask) | (value & mask), std::sync::atomic::Ordering::Release);
        })
    }

    /// Callers must quiesce execution on affected pages across permission changes.
    pub fn patch_atomic_u32(&self, addr: *mut u8, val: u32) -> io::Result<()> {
        self.patch(addr, 4, |ptr| {
            // SAFETY: patch checked the aligned slot and made it writable.
            let slot = unsafe { &*ptr.cast::<std::sync::atomic::AtomicU32>() };
            slot.store(val, std::sync::atomic::Ordering::Release);
        })
    }

    fn patch(&self, addr: *mut u8, width: usize, write: impl FnOnce(*mut u8)) -> io::Result<()> {
        let guard = self.inner.lock().map_err(|_| io::Error::other("CodeArena mutex poisoned"))?;
        let offset = (addr as usize).wrapping_sub(self.base_addr());
        if !offset.is_multiple_of(width)
            || offset.checked_add(width).is_none_or(|end| end > guard.used_bytes)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "unaligned or unallocated patch slot",
            ));
        }
        // Derive both pointers from our allocation. An aligned 4- or 8-byte
        // slot cannot straddle a page. Keep read, write and flush serialized.
        let ptr = self.base.as_ptr().wrapping_add(offset);
        let page = self.base.as_ptr().wrapping_add(offset & !(self.page_size - 1));
        os_protect_rw(page, self.page_size)?;
        write(ptr);
        os_protect_rx(page, self.page_size)?;
        os_flush_icache(ptr, width);
        Ok(())
    }
}

impl Drop for CodeArena {
    fn drop(&mut self) {
        os_release(self.base.as_ptr(), self.reserved_bytes);
    }
}

#[cfg(windows)]
mod os {
    use std::ffi::c_void;
    use std::io;
    use std::ptr::NonNull;

    const MEM_COMMIT: u32 = 0x1000;
    const MEM_RESERVE: u32 = 0x2000;
    const MEM_RELEASE: u32 = 0x8000;
    const PAGE_NOACCESS: u32 = 0x01;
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

    pub fn os_page_size() -> usize {
        let mut info = std::mem::MaybeUninit::<SystemInfo>::zeroed();
        unsafe {
            GetSystemInfo(info.as_mut_ptr());
            info.assume_init().page_size as usize
        }
    }

    pub fn os_reserve(size: usize) -> io::Result<NonNull<u8>> {
        let ptr = unsafe { VirtualAlloc(std::ptr::null_mut(), size, MEM_RESERVE, PAGE_NOACCESS) };
        NonNull::new(ptr.cast::<u8>()).ok_or_else(io::Error::last_os_error)
    }

    pub fn os_commit_rw(ptr: *mut u8, size: usize) -> io::Result<()> {
        let res = unsafe { VirtualAlloc(ptr.cast::<c_void>(), size, MEM_COMMIT, PAGE_READWRITE) };
        if res.is_null() { Err(io::Error::last_os_error()) } else { Ok(()) }
    }

    pub fn os_protect_rw(ptr: *mut u8, size: usize) -> io::Result<()> {
        let mut old = 0u32;
        let ok = unsafe { VirtualProtect(ptr.cast::<c_void>(), size, PAGE_READWRITE, &mut old) };
        if ok == 0 { Err(io::Error::last_os_error()) } else { Ok(()) }
    }

    pub fn os_protect_rx(ptr: *mut u8, size: usize) -> io::Result<()> {
        let mut old = 0u32;
        let ok = unsafe { VirtualProtect(ptr.cast::<c_void>(), size, PAGE_EXECUTE_READ, &mut old) };
        if ok == 0 { Err(io::Error::last_os_error()) } else { Ok(()) }
    }

    pub fn os_flush_icache(ptr: *const u8, size: usize) {
        unsafe {
            let _ = FlushInstructionCache(GetCurrentProcess(), ptr.cast::<c_void>(), size);
        }
    }

    pub fn os_release(ptr: *mut u8, _size: usize) {
        unsafe {
            let _ = VirtualFree(ptr.cast::<c_void>(), 0, MEM_RELEASE);
        }
    }
}

#[cfg(unix)]
mod os {
    use std::ffi::c_void;
    use std::io;
    use std::ptr::NonNull;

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
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
    }

    pub fn os_page_size() -> usize {
        #[cfg(target_os = "macos")]
        const SC_PAGESIZE: i32 = 29;
        #[cfg(not(target_os = "macos"))]
        const SC_PAGESIZE: i32 = 30;
        let sz = unsafe { sysconf(SC_PAGESIZE) };
        if sz > 0 { sz as usize } else { 4096 }
    }

    pub fn os_reserve(size: usize) -> io::Result<NonNull<u8>> {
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
        if ptr == MAP_FAILED {
            Err(io::Error::last_os_error())
        } else {
            NonNull::new(ptr.cast::<u8>()).ok_or_else(io::Error::last_os_error)
        }
    }

    pub fn os_commit_rw(ptr: *mut u8, size: usize) -> io::Result<()> {
        os_protect_rw(ptr, size)
    }

    pub fn os_protect_rw(ptr: *mut u8, size: usize) -> io::Result<()> {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            unsafe extern "C" {
                fn pthread_jit_write_protect_np(enabled: i32);
            }
            unsafe { pthread_jit_write_protect_np(0) };
            let _ = (ptr, size);
            Ok(())
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            let rc = unsafe { mprotect(ptr.cast::<c_void>(), size, PROT_READ | PROT_WRITE) };
            if rc != 0 { Err(io::Error::last_os_error()) } else { Ok(()) }
        }
    }

    pub fn os_protect_rx(ptr: *mut u8, size: usize) -> io::Result<()> {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            unsafe extern "C" {
                fn pthread_jit_write_protect_np(enabled: i32);
            }
            unsafe { pthread_jit_write_protect_np(1) };
            let _ = (ptr, size);
            Ok(())
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            let rc = unsafe { mprotect(ptr.cast::<c_void>(), size, PROT_READ | PROT_EXEC) };
            if rc != 0 { Err(io::Error::last_os_error()) } else { Ok(()) }
        }
    }

    pub fn os_flush_icache(ptr: *const u8, size: usize) {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            unsafe extern "C" {
                fn sys_icache_invalidate(start: *const c_void, len: usize);
            }
            unsafe {
                sys_icache_invalidate(ptr.cast::<c_void>(), size);
            }
        }
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        {
            const CACHE_LINE: usize = 64;
            let start = (ptr as usize) & !(CACHE_LINE - 1);
            let end = (ptr as usize).saturating_add(size);
            let mut addr = start;
            unsafe {
                while addr < end {
                    std::arch::asm!("dc cvau, {0}", in(reg) addr, options(nostack, preserves_flags));
                    addr += CACHE_LINE;
                }
                std::arch::asm!("dsb ish", options(nostack, preserves_flags));
                addr = start;
                while addr < end {
                    std::arch::asm!("ic ivau, {0}", in(reg) addr, options(nostack, preserves_flags));
                    addr += CACHE_LINE;
                }
                std::arch::asm!("dsb ish", "isb", options(nostack, preserves_flags));
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let _ = (ptr, size);
        }
    }

    pub fn os_release(ptr: *mut u8, size: usize) {
        unsafe {
            let _ = munmap(ptr.cast::<c_void>(), size);
        }
    }
}

use os::{
    os_commit_rw, os_flush_icache, os_page_size, os_protect_rw, os_protect_rx, os_release,
    os_reserve,
};
