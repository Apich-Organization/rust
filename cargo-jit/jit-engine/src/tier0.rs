//! Tier 0 zero-startup execution engine:
//! 1. Fast MIR/bytecode interpreter for one-shot initialization & cold paths.
//! 2. Copy-and-Patch stencil emitter for sub-millisecond native code generation.

use std::io;

use crate::arena::CodeArena;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier0Op {
    LoadImm(i64),
    AddImm(i64),
    MulImm(i64),
    Ret,
}

pub struct Tier0Engine;

impl Tier0Engine {
    /// Interprets a compact Tier 0 instruction sequence with zero compilation latency.
    pub fn interpret(ops: &[Tier0Op]) -> i64 {
        let mut acc: i64 = 0;
        for op in ops {
            match *op {
                Tier0Op::LoadImm(v) => acc = v,
                Tier0Op::AddImm(v) => acc = acc.wrapping_add(v),
                Tier0Op::MulImm(v) => acc = acc.wrapping_mul(v),
                Tier0Op::Ret => return acc,
            }
        }
        acc
    }

    /// Copy-and-Patch: stitches a pre-baked native return-constant stencil into
    /// `CodeArena` without running an optimizer or register allocator.
    pub fn copy_and_patch_const_i32(arena: &CodeArena, value: i32) -> io::Result<*mut u8> {
        #[cfg(target_arch = "x86_64")]
        {
            let mut stencil = [0xB8, 0, 0, 0, 0, 0xC3]; // mov eax, imm32; ret
            stencil[1..5].copy_from_slice(&value.to_le_bytes());
            arena.emit_executable(&stencil)
        }
        #[cfg(target_arch = "aarch64")]
        {
            let v = value as u32;
            let lo = v & 0xFFFF;
            let hi = (v >> 16) & 0xFFFF;
            let mut stencil = Vec::with_capacity(12);
            stencil.extend_from_slice(&(0x5280_0000 | (lo << 5)).to_le_bytes()); // movz w0, #lo
            stencil.extend_from_slice(&(0x72A0_0000 | (hi << 5)).to_le_bytes()); // movk w0, #hi, lsl #16
            stencil.extend_from_slice(&0xD65F_03C0u32.to_le_bytes()); // ret
            arena.emit_executable(&stencil)
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            let _ = (arena, value);
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "copy-and-patch stencil unsupported on this target",
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tier0_interpreter_works() {
        let res = Tier0Engine::interpret(&[
            Tier0Op::LoadImm(7),
            Tier0Op::MulImm(6),
            Tier0Op::AddImm(3),
            Tier0Op::Ret,
        ]);
        assert_eq!(res, 45);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn tier0_copy_and_patch_executes() {
        let arena = CodeArena::reserve(64 * 1024).unwrap();
        let ptr = Tier0Engine::copy_and_patch_const_i32(&arena, 1337).unwrap();
        let f: extern "C" fn() -> i32 = unsafe { std::mem::transmute(ptr) };
        assert_eq!(f(), 1337);
    }
}
