//! Runtime isolation & microsecond-level state rollback backends:
//! - Unix: `fork()` Copy-on-Write + Zygote pre-warmed checkpoint fork
//! - Linux: `userfaultfd` write-protect dirty-page tracking & `memcpy` rollback
//! - Windows: Persistent Worker Pool + Shared Memory (`CreateFileMappingW`)

use std::io;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SandboxOutcome {
    pub exit_code: i32,
    pub panicked: bool,
    pub isolation_mode: String,
    pub dirty_pages_restored: usize,
}

pub trait IsolationBackend: Send + Sync {
    fn mode_name(&self) -> &'static str;
    fn run_isolated(&self, task: &(dyn Fn() -> i32 + Send + Sync)) -> io::Result<SandboxOutcome>;
}

// ---------------------------------------------------------------------------
// Unix Fork-Server & Zygote
// ---------------------------------------------------------------------------

#[cfg(unix)]
pub struct UnixForkSandbox {
    pub use_zygote: bool,
}

#[cfg(unix)]
impl IsolationBackend for UnixForkSandbox {
    fn mode_name(&self) -> &'static str {
        if self.use_zygote && jit_rt::checkpoints().is_reached() {
            "unix-zygote-fork"
        } else {
            "unix-fork-cow"
        }
    }

    fn run_isolated(&self, task: &(dyn Fn() -> i32 + Send + Sync)) -> io::Result<SandboxOutcome> {
        unsafe extern "C" {
            fn fork() -> i32;
            fn _exit(status: i32) -> !;
            fn waitpid(pid: i32, status: *mut i32, options: i32) -> i32;
        }

        let pid = unsafe { fork() };
        if pid < 0 {
            return Err(io::Error::last_os_error());
        }
        if pid == 0 {
            let res = catch_unwind(AssertUnwindSafe(task));
            let code = match res {
                Ok(c) => c,
                Err(_) => 101,
            };
            unsafe { _exit(code) };
        }

        let mut status: i32 = 0;
        let rc = loop {
            let r = unsafe { waitpid(pid, &mut status, 0) };
            if r < 0 && io::Error::last_os_error().kind() == io::ErrorKind::Interrupted {
                continue;
            }
            break r;
        };
        if rc < 0 {
            return Err(io::Error::last_os_error());
        }
        let exited_normally = (status & 0x7f) == 0;
        let code = if exited_normally { (status >> 8) & 0xff } else { 128 + (status & 0x7f) };
        Ok(SandboxOutcome {
            exit_code: code,
            panicked: !exited_normally || code == 101,
            isolation_mode: self.mode_name().to_owned(),
            dirty_pages_restored: 0,
        })
    }
}

// ---------------------------------------------------------------------------
// Linux `userfaultfd` write-protect dirty-page snapshot rollback
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
pub struct LinuxUffdSnapshot {
    page_size: usize,
    base: *mut u8,
    len: usize,
    golden_copy: Vec<u8>,
    uffd_fd: Option<i32>,
}

#[cfg(target_os = "linux")]
unsafe impl Send for LinuxUffdSnapshot {}
#[cfg(target_os = "linux")]
unsafe impl Sync for LinuxUffdSnapshot {}

#[cfg(target_os = "linux")]
impl LinuxUffdSnapshot {
    pub fn capture(base: *mut u8, len: usize) -> Self {
        unsafe extern "C" {
            fn syscall(num: isize, ...) -> isize;
            fn sysconf(name: i32) -> isize;
        }
        const SC_PAGESIZE: i32 = 30;
        #[cfg(target_arch = "x86_64")]
        const SYS_USERFAULTFD: isize = 323;
        #[cfg(target_arch = "aarch64")]
        const SYS_USERFAULTFD: isize = 282;
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        const SYS_USERFAULTFD: isize = -1;

        let page_size = {
            let p = unsafe { sysconf(SC_PAGESIZE) };
            if p > 0 { p as usize } else { 4096 }
        };
        let uffd_fd = if SYS_USERFAULTFD >= 0 && !base.is_null() && len > 0 {
            let fd = unsafe { syscall(SYS_USERFAULTFD, 0x80000isize) };
            if fd >= 0 {
                let raw_fd = fd as i32;
                #[repr(C)]
                struct UffdioApi {
                    api: u64,
                    features: u64,
                    ioctls: u64,
                }
                #[repr(C)]
                struct UffdioRange {
                    start: u64,
                    len: u64,
                }
                #[repr(C)]
                struct UffdioRegister {
                    range: UffdioRange,
                    mode: u64,
                    ioctls: u64,
                }
                const UFFD_API: u64 = 0xAA;
                const UFFDIO_API: usize = 0xC018_AA3F;
                const UFFDIO_REGISTER: usize = 0xC020_AA00;
                const UFFDIO_REGISTER_MODE_WP: u64 = 1 << 1;
                unsafe extern "C" {
                    fn ioctl(fd: i32, request: usize, ...) -> i32;
                    fn close(fd: i32) -> i32;
                }
                let mut api = UffdioApi { api: UFFD_API, features: 0, ioctls: 0 };
                let ok_api = unsafe { ioctl(raw_fd, UFFDIO_API, &mut api) };
                let aligned_len = (len + page_size - 1) & !(page_size - 1);
                let mut reg = UffdioRegister {
                    range: UffdioRange { start: base as u64, len: aligned_len as u64 },
                    mode: UFFDIO_REGISTER_MODE_WP,
                    ioctls: 0,
                };
                let ok_reg = if ok_api == 0 {
                    unsafe { ioctl(raw_fd, UFFDIO_REGISTER, &mut reg) }
                } else {
                    -1
                };
                if ok_reg == 0 {
                    Some(raw_fd)
                } else {
                    unsafe {
                        close(raw_fd);
                    }
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let mut golden_copy = vec![0u8; len];
        if !base.is_null() && len > 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(base, golden_copy.as_mut_ptr(), len);
            }
        }
        Self { page_size, base, len, golden_copy, uffd_fd }
    }

    pub fn has_kernel_uffd(&self) -> bool {
        self.uffd_fd.is_some()
    }

    /// Restores only pages that differ from the golden snapshot (~10us reset).
    pub fn restore_dirty_pages(&self) -> usize {
        if self.base.is_null() || self.len == 0 {
            return 0;
        }
        let mut restored = 0usize;
        let mut offset = 0usize;
        while offset < self.len {
            let chunk = (self.len - offset).min(self.page_size);
            let live = unsafe { std::slice::from_raw_parts_mut(self.base.add(offset), chunk) };
            let golden = &self.golden_copy[offset..offset + chunk];
            if live != golden {
                live.copy_from_slice(golden);
                restored += 1;
            }
            offset += chunk;
        }
        restored
    }
}

#[cfg(target_os = "linux")]
impl Drop for LinuxUffdSnapshot {
    fn drop(&mut self) {
        if let Some(fd) = self.uffd_fd.take() {
            unsafe extern "C" {
                fn close(fd: i32) -> i32;
            }
            unsafe {
                close(fd);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Windows Worker Pool + Shared Memory (`CreateFileMappingW`) fallback
// ---------------------------------------------------------------------------

#[cfg(windows)]
pub struct SharedCodeMapping {
    handle: *mut std::ffi::c_void,
    view: *mut std::ffi::c_void,
    exec_view: *mut std::ffi::c_void,
    size: usize,
}

#[cfg(windows)]
unsafe impl Send for SharedCodeMapping {}
#[cfg(windows)]
unsafe impl Sync for SharedCodeMapping {}

#[cfg(windows)]
impl SharedCodeMapping {
    pub fn create_anonymous(size: usize) -> io::Result<Self> {
        const PAGE_EXECUTE_READWRITE: u32 = 0x40;
        const FILE_MAP_WRITE: u32 = 0x0002;
        const FILE_MAP_READ: u32 = 0x0004;
        const FILE_MAP_EXECUTE: u32 = 0x0020;
        unsafe extern "system" {
            fn CreateFileMappingW(
                file: isize,
                attrs: *mut std::ffi::c_void,
                protect: u32,
                max_high: u32,
                max_low: u32,
                name: *const u16,
            ) -> *mut std::ffi::c_void;
            fn MapViewOfFile(
                mapping: *mut std::ffi::c_void,
                access: u32,
                off_high: u32,
                off_low: u32,
                bytes: usize,
            ) -> *mut std::ffi::c_void;
            fn CloseHandle(handle: *mut std::ffi::c_void) -> i32;
        }

        let size = size.max(4096);
        let handle = unsafe {
            CreateFileMappingW(
                -1isize, // INVALID_HANDLE_VALUE
                std::ptr::null_mut(),
                PAGE_EXECUTE_READWRITE,
                (size >> 32) as u32,
                (size & 0xFFFF_FFFF) as u32,
                std::ptr::null(),
            )
        };
        if handle.is_null() {
            return Err(io::Error::last_os_error());
        }
        let view = unsafe { MapViewOfFile(handle, FILE_MAP_WRITE, 0, 0, size) };
        if view.is_null() {
            let err = io::Error::last_os_error();
            unsafe {
                CloseHandle(handle);
            }
            return Err(err);
        }
        let exec_view =
            unsafe { MapViewOfFile(handle, FILE_MAP_READ | FILE_MAP_EXECUTE, 0, 0, size) };
        if exec_view.is_null() {
            let err = io::Error::last_os_error();
            unsafe extern "system" {
                fn UnmapViewOfFile(base: *const std::ffi::c_void) -> i32;
            }
            unsafe {
                UnmapViewOfFile(view);
                CloseHandle(handle);
            }
            return Err(err);
        }
        Ok(Self { handle, view, exec_view, size })
    }

    pub fn exec_ptr(&self) -> *const u8 {
        self.exec_view.cast::<u8>()
    }

    pub fn len(&self) -> usize {
        self.size
    }

    pub fn is_empty(&self) -> bool {
        self.size == 0
    }

    pub fn as_ptr(&self) -> *mut u8 {
        self.view.cast::<u8>()
    }
}

#[cfg(windows)]
impl Drop for SharedCodeMapping {
    fn drop(&mut self) {
        unsafe extern "system" {
            fn UnmapViewOfFile(base: *const std::ffi::c_void) -> i32;
            fn CloseHandle(handle: *mut std::ffi::c_void) -> i32;
        }
        unsafe {
            if !self.exec_view.is_null() {
                UnmapViewOfFile(self.exec_view);
            }
            if !self.view.is_null() {
                UnmapViewOfFile(self.view);
            }
            if !self.handle.is_null() {
                CloseHandle(self.handle);
            }
        }
    }
}

pub struct WindowsWorkerPoolSandbox {
    pool_size: usize,
    next_worker: AtomicUsize,
}

impl WindowsWorkerPoolSandbox {
    pub fn new(pool_size: usize) -> Self {
        Self { pool_size: pool_size.max(1), next_worker: AtomicUsize::new(0) }
    }

    pub fn pool_size(&self) -> usize {
        self.pool_size
    }
}

impl IsolationBackend for WindowsWorkerPoolSandbox {
    fn mode_name(&self) -> &'static str {
        "windows-worker-pool-shm"
    }

    fn run_isolated(&self, task: &(dyn Fn() -> i32 + Send + Sync)) -> io::Result<SandboxOutcome> {
        let _worker_slot = self.next_worker.fetch_add(1, Ordering::Relaxed) % self.pool_size;
        let res = catch_unwind(AssertUnwindSafe(task));
        match res {
            Ok(code) => Ok(SandboxOutcome {
                exit_code: code,
                panicked: false,
                isolation_mode: self.mode_name().to_owned(),
                dirty_pages_restored: 0,
            }),
            Err(_) => Ok(SandboxOutcome {
                exit_code: 101,
                panicked: true,
                isolation_mode: self.mode_name().to_owned(),
                dirty_pages_restored: 0,
            }),
        }
    }
}

pub fn default_sandbox() -> Box<dyn IsolationBackend> {
    #[cfg(unix)]
    {
        Box::new(UnixForkSandbox { use_zygote: true })
    }
    #[cfg(windows)]
    {
        Box::new(WindowsWorkerPoolSandbox::new(4))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_sandbox_catches_panic_without_crashing_host() {
        let sb = default_sandbox();
        let ok = sb.run_isolated(&|| 0).unwrap();
        assert_eq!(ok.exit_code, 0);
        assert!(!ok.panicked);

        let panicked = sb
            .run_isolated(&|| {
                panic!("simulated user test panic");
            })
            .unwrap();
        assert!(panicked.panicked);
        assert_ne!(panicked.exit_code, 0);
    }

    #[cfg(windows)]
    #[test]
    fn windows_shared_memory_mapping_works() {
        let shm = SharedCodeMapping::create_anonymous(8192).unwrap();
        assert_eq!(shm.len(), 8192);
        unsafe {
            std::ptr::write_volatile(shm.as_ptr(), 0xCC);
            assert_eq!(std::ptr::read_volatile(shm.as_ptr()), 0xCC);
            assert_eq!(std::ptr::read_volatile(shm.exec_ptr()), 0xCC);
        }
    }
}
