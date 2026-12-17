//! Reabstraction Thunks for ABI boundary marshalling between polymorphic
//! hot code (indirect `*mut u8` + VWT/PWT arguments) and cold/FFI code
//! (standard register-passed ABI).

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AbiKind {
    PolymorphicIndirect,
    StandardRegister,
}

#[derive(Clone, Debug)]
pub struct ThunkBuffer {
    pub arch: &'static str,
    pub code: Vec<u8>,
    pub target_addr: usize,
    pub vwt_ptr: usize,
}

pub struct ReabstractionThunkEmitter;

impl ReabstractionThunkEmitter {
    /// Emits a minimal machine-code trampoline that injects the hidden VWT/PWT
    /// pointer or forwards directly to `target_addr`.
    pub fn emit_thunk(
        from: AbiKind,
        to: AbiKind,
        target_addr: usize,
        vwt_ptr: usize,
    ) -> ThunkBuffer {
        #[cfg(target_arch = "x86_64")]
        {
            let mut code = Vec::with_capacity(32);
            if from == AbiKind::StandardRegister && to == AbiKind::PolymorphicIndirect {
                // Inject hidden VWT pointer into R10 (scratch), then mov rax, imm64; jmp rax.
                // 49 BA <vwt_ptr:8>  (mov r10, imm64)
                code.extend_from_slice(&[0x49, 0xBA]);
                code.extend_from_slice(&(vwt_ptr as u64).to_le_bytes());
            }
            // 48 B8 <target_addr:8> (mov rax, imm64)
            code.extend_from_slice(&[0x48, 0xB8]);
            code.extend_from_slice(&(target_addr as u64).to_le_bytes());
            // FF E0 (jmp rax)
            code.extend_from_slice(&[0xFF, 0xE0]);
            ThunkBuffer { arch: "x86_64", code, target_addr, vwt_ptr }
        }

        #[cfg(target_arch = "aarch64")]
        {
            let mut code = Vec::with_capacity(40);
            let emit_movz_movk = |buf: &mut Vec<u8>, reg: u32, val: u64| {
                let hw0 = (val & 0xFFFF) as u32;
                let hw1 = ((val >> 16) & 0xFFFF) as u32;
                let hw2 = ((val >> 32) & 0xFFFF) as u32;
                let hw3 = ((val >> 48) & 0xFFFF) as u32;
                buf.extend_from_slice(&(0xD280_0000 | (hw0 << 5) | reg).to_le_bytes());
                buf.extend_from_slice(&(0xF2A0_0000 | (hw1 << 5) | reg).to_le_bytes());
                buf.extend_from_slice(&(0xF2C0_0000 | (hw2 << 5) | reg).to_le_bytes());
                buf.extend_from_slice(&(0xF2E0_0000 | (hw3 << 5) | reg).to_le_bytes());
            };
            if from == AbiKind::StandardRegister && to == AbiKind::PolymorphicIndirect {
                // Inject hidden VWT pointer into X17 (IP1 scratch).
                emit_movz_movk(&mut code, 17, vwt_ptr as u64);
            }
            emit_movz_movk(&mut code, 16, target_addr as u64);
            // BR X16 = 0xD61F0200
            code.extend_from_slice(&0xD61F_0200u32.to_le_bytes());
            ThunkBuffer { arch: "aarch64", code, target_addr, vwt_ptr }
        }

        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            let _ = (from, to);
            ThunkBuffer { arch: "other", code: Vec::new(), target_addr, vwt_ptr }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emits_non_empty_reabstraction_thunk() {
        let thunk = ReabstractionThunkEmitter::emit_thunk(
            AbiKind::StandardRegister,
            AbiKind::PolymorphicIndirect,
            0x1234_5678_9abc_def0,
            0x0fed_cba9_8765_4321,
        );
        assert!(!thunk.code.is_empty());
    }
}
