//! Function-level hot-patching (`JMP rel32` on x86_64, `B imm26` on aarch64)
//! and on-demand Lazy Stub trampolines.

use std::collections::HashMap;
use std::io;
use std::sync::RwLock;

use crate::arena::CodeArena;

pub struct HotPatcher;

impl HotPatcher {
    /// Writes a 32-bit PC-relative jump at `old_entry` redirecting execution to `new_entry`.
    /// Quiesce execution on the patched page until its RX permissions are restored.
    pub fn patch_jump(
        arena: &CodeArena,
        old_entry: *mut u8,
        new_entry: *const u8,
    ) -> io::Result<()> {
        let old_addr = old_entry as usize as i128;
        let new_addr = new_entry as usize as i128;

        #[cfg(target_arch = "x86_64")]
        {
            let disp = new_addr - (old_addr + 5);
            let rel32 = i32::try_from(disp).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "hotpatch target out of 32-bit PC-relative range",
                )
            })?;
            // Preserve bytes 5..8 under the same arena lock as the write.
            let jump = 0xE9 | (u64::from(rel32 as u32) << 8);
            arena.patch_masked_u64(old_entry, jump, (1 << 40) - 1)
        }

        #[cfg(target_arch = "aarch64")]
        {
            let diff = new_addr - old_addr;
            let imm26 = diff >> 2;
            if diff % 4 != 0 || !(-0x0200_0000..=0x01FF_FFFF).contains(&imm26) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "misaligned or out-of-range AArch64 branch",
                ));
            }
            let insn: u32 = 0x1400_0000 | ((imm26 as u32) & 0x03FF_FFFF);
            arena.patch_atomic_u32(old_entry, insn)
        }

        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            let _ = (arena, old_addr, new_addr);
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "hotpatch not implemented on this architecture",
            ))
        }
    }
}

#[derive(Clone, Debug)]
pub struct LazyStubEntry {
    pub symbol: String,
    pub stub_addr: usize,
    pub compiled: bool,
    pub target_addr: Option<usize>,
}

/// Manages per-function lazy trampolines so uncalled functions skip compilation.
pub struct LazyStubTable {
    stubs: RwLock<HashMap<String, LazyStubEntry>>,
}

impl LazyStubTable {
    pub fn new() -> Self {
        Self { stubs: RwLock::new(HashMap::new()) }
    }

    pub fn register_stub(&self, arena: &CodeArena, symbol: impl Into<String>) -> io::Result<usize> {
        let symbol = symbol.into();
        // Emit a minimal 16-byte trampoline slot (ret/nop placeholder until patched).
        #[cfg(target_arch = "x86_64")]
        let placeholder = [0xC3u8; 16];
        #[cfg(target_arch = "aarch64")]
        let placeholder = [
            0xC0, 0x03, 0x5F, 0xD6, // RET
            0x1F, 0x20, 0x03, 0xD5, // NOP
            0x1F, 0x20, 0x03, 0xD5, 0x1F, 0x20, 0x03, 0xD5,
        ];
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let placeholder = [0u8; 16];

        let ptr = arena.emit_executable(&placeholder)?;
        let addr = ptr as usize;
        self.stubs.write().map_err(|_| io::Error::other("LazyStubTable poisoned"))?.insert(
            symbol.clone(),
            LazyStubEntry { symbol, stub_addr: addr, compiled: false, target_addr: None },
        );
        Ok(addr)
    }

    pub fn resolve_and_patch(
        &self,
        arena: &CodeArena,
        symbol: &str,
        compiled_addr: *const u8,
    ) -> io::Result<()> {
        // A competing patch or registration must not change the entry
        // between selecting the stub and publishing its target.
        let mut guard =
            self.stubs.write().map_err(|_| io::Error::other("LazyStubTable poisoned"))?;
        let entry = guard
            .get_mut(symbol)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "stub not found"))?;
        HotPatcher::patch_jump(arena, entry.stub_addr as *mut u8, compiled_addr)?;
        entry.compiled = true;
        entry.target_addr = Some(compiled_addr as usize);
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.stubs.read().map(|g| g.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Default for LazyStubTable {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    fn rejects_invalid_slots_before_access() {
        assert!(CodeArena::reserve(usize::MAX).is_err());
        let arena = CodeArena::reserve(65536).unwrap();
        let base = arena.base_addr() as *mut u8;
        for ptr in [std::ptr::null_mut(), base, base.wrapping_add(8192)] {
            assert_eq!(
                HotPatcher::patch_jump(&arena, ptr, ptr).unwrap_err().kind(),
                io::ErrorKind::InvalidInput
            );
        }
        let ptr = arena.emit_executable(&[0; 16]).unwrap();
        assert!(HotPatcher::patch_jump(&arena, ptr.wrapping_add(1), ptr).is_err());
        assert!(arena.patch_atomic_u32(ptr.wrapping_add(16), 0).is_err());
        assert!(HotPatcher::patch_jump(&arena, ptr, usize::MAX as *const u8).is_err());
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn concurrent_stub_updates_publish_the_installed_target() {
        let arena = CodeArena::reserve(64 * 1024).unwrap();
        let table = LazyStubTable::new();
        let stub = table.register_stub(&arena, "test").unwrap();
        let targets = arena.emit_batch(&[&[0xc3], &[0xc3]]).unwrap();
        std::thread::scope(|scope| {
            for ptr in targets {
                let target = ptr as usize;
                let (arena, table) = (&arena, &table);
                scope.spawn(move || {
                    for _ in 0..32 {
                        table.resolve_and_patch(arena, "test", target as *const u8).unwrap();
                    }
                });
            }
        });
        // All writers have joined and the stub lives until the arena drops.
        let bytes = unsafe { std::slice::from_raw_parts(stub as *const u8, 8) };
        assert_eq!(&bytes[5..], &[0xc3; 3]);
        let offset = i32::from_le_bytes(bytes[1..5].try_into().unwrap());
        let installed = (stub + 5).checked_add_signed(offset as isize).unwrap();
        let stubs = table.stubs.read().unwrap();
        assert!(stubs["test"].compiled);
        assert_eq!(stubs["test"].target_addr, Some(installed));
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn live_hotpatch_redirects_execution() {
        let arena = CodeArena::reserve(64 * 1024).unwrap();
        // fn() -> i32 { 10 }:  mov eax, 10; ret; + padding for 5-byte JMP
        let fn_v1: [u8; 16] = [
            0xB8, 10, 0, 0, 0,    // mov eax, 10
            0xC3, // ret
            0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90,
        ];
        // fn() -> i32 { 42 }:  mov eax, 42; ret
        let fn_v2: [u8; 6] = [0xB8, 42, 0, 0, 0, 0xC3];

        let p1 = arena.emit_executable(&fn_v1).unwrap();
        let p2 = arena.emit_executable(&fn_v2).unwrap();

        let f: extern "C" fn() -> i32 = unsafe { std::mem::transmute(p1) };
        assert_eq!(f(), 10);

        HotPatcher::patch_jump(&arena, p1, p2).unwrap();
        assert_eq!(f(), 42);
    }
}
