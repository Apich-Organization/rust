//! Panic stack unwinding registration (`.eh_frame` on Unix, SEH on Windows).

#[derive(Debug)]
pub struct UnwindHandle {
    base_addr: usize,
    len: usize,
    registered: bool,
}

impl UnwindHandle {
    pub fn is_registered(&self) -> bool {
        self.registered
    }

    pub fn base_addr(&self) -> usize {
        self.base_addr
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for UnwindHandle {
    fn drop(&mut self) {
        if !self.registered || self.base_addr == 0 {
            return;
        }
        #[cfg(all(unix, not(target_os = "macos")))]
        {
            unsafe extern "C" {
                fn __deregister_frame(begin: *const u8);
            }
            unsafe {
                __deregister_frame(self.base_addr as *const u8);
            }
        }
        #[cfg(target_os = "macos")]
        {
            unsafe extern "C" {
                fn __deregister_frame(begin: *const u8);
            }
            unsafe {
                let start = self.base_addr as *const u8;
                let end = start.add(self.len);
                let mut current = start;
                while current.add(4) <= end {
                    let entry_len = std::ptr::read_unaligned(current as *const u32) as usize;
                    if entry_len == 0 || current.add(4 + entry_len) > end {
                        break;
                    }
                    if entry_len >= 4 {
                        let cie_id = std::ptr::read_unaligned(current.add(4) as *const u32);
                        if cie_id != 0 {
                            __deregister_frame(current);
                        }
                    }
                    current = current.add(entry_len + 4);
                }
            }
        }
        #[cfg(all(windows, any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            unsafe extern "system" {
                fn RtlDeleteFunctionTable(function_table: *const std::ffi::c_void) -> u8;
            }
            unsafe {
                RtlDeleteFunctionTable(self.base_addr as *const std::ffi::c_void);
            }
        }
    }
}

/// Registers a JIT `.eh_frame` (Unix/macOS) or `RUNTIME_FUNCTION` table (Windows x64/ARM64)
/// so `std::panic::catch_unwind` and `#[should_panic]` unwind through JIT frames.
pub fn register_eh_frame(eh_frame: &[u8]) -> UnwindHandle {
    register_eh_frame_with_base(eh_frame, eh_frame.as_ptr() as usize)
}

/// Registers a JIT `.eh_frame` or Windows `RUNTIME_FUNCTION` table using an explicit `code_base`
/// for RVA resolution on Windows x64/ARM64.
pub fn register_eh_frame_with_base(eh_frame: &[u8], code_base: usize) -> UnwindHandle {
    let _ = code_base;
    if eh_frame.is_empty() {
        return UnwindHandle { base_addr: 0, len: 0, registered: false };
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        unsafe extern "C" {
            fn __register_frame(begin: *const u8);
        }
        unsafe {
            __register_frame(eh_frame.as_ptr());
        }
        UnwindHandle {
            base_addr: eh_frame.as_ptr() as usize,
            len: eh_frame.len(),
            registered: true,
        }
    }

    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn __register_frame(begin: *const u8);
        }
        unsafe {
            let start = eh_frame.as_ptr();
            let end = start.add(eh_frame.len());
            let mut current = start;
            while current.add(4) <= end {
                let entry_len = std::ptr::read_unaligned(current as *const u32) as usize;
                if entry_len == 0 || current.add(4 + entry_len) > end {
                    break;
                }
                if entry_len >= 4 {
                    let cie_id = std::ptr::read_unaligned(current.add(4) as *const u32);
                    if cie_id != 0 {
                        __register_frame(current);
                    }
                }
                current = current.add(entry_len + 4);
            }
        }
        UnwindHandle {
            base_addr: eh_frame.as_ptr() as usize,
            len: eh_frame.len(),
            registered: true,
        }
    }

    #[cfg(all(windows, any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        // On Win64, each `RUNTIME_FUNCTION` entry is 12 bytes (3 x u32);
        // on Windows ARM64, each `IMAGE_ARM64_RUNTIME_FUNCTION_ENTRY` is 8 bytes (2 x u32).
        #[cfg(target_arch = "x86_64")]
        const RUNTIME_FUNCTION_SIZE: usize = 12;
        #[cfg(target_arch = "aarch64")]
        const RUNTIME_FUNCTION_SIZE: usize = 8;

        if eh_frame.len() >= RUNTIME_FUNCTION_SIZE
            && eh_frame.len().is_multiple_of(RUNTIME_FUNCTION_SIZE)
            && (eh_frame.as_ptr() as usize).is_multiple_of(4)
        {
            unsafe extern "system" {
                fn RtlAddFunctionTable(
                    function_table: *const std::ffi::c_void,
                    entry_count: u32,
                    base_address: u64,
                ) -> u8;
            }
            let count = (eh_frame.len() / RUNTIME_FUNCTION_SIZE) as u32;
            let ok = unsafe {
                RtlAddFunctionTable(
                    eh_frame.as_ptr().cast::<std::ffi::c_void>(),
                    count,
                    code_base as u64,
                )
            };
            return UnwindHandle {
                base_addr: eh_frame.as_ptr() as usize,
                len: eh_frame.len(),
                registered: ok != 0,
            };
        }
        UnwindHandle {
            base_addr: eh_frame.as_ptr() as usize,
            len: eh_frame.len(),
            registered: false,
        }
    }

    #[cfg(not(any(unix, all(windows, any(target_arch = "x86_64", target_arch = "aarch64")))))]
    {
        UnwindHandle {
            base_addr: eh_frame.as_ptr() as usize,
            len: eh_frame.len(),
            registered: false,
        }
    }
}
