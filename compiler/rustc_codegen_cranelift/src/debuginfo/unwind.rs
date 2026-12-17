//! Unwind info generation (`.eh_frame`)

use cranelift_codegen::FinalizedMachExceptionHandler;
use cranelift_codegen::ir::Endianness;
use cranelift_codegen::isa::unwind::UnwindInfo;
use cranelift_module::DataId;
#[cfg(feature = "jit")]
use cranelift_module::FuncId;
use cranelift_object::ObjectProduct;
use gimli::write::{Address, CieId, EhFrame, FrameTable, Section};
use gimli::{Encoding, Format, RunTimeEndian};

use super::emit::{DebugRelocName, address_for_data, address_for_func};
use super::gcc_except_table::{
    Action, ActionKind, ActionTable, CallSite, CallSiteTable, GccExceptTable, TypeInfoTable,
};
use super::object::WriteDebugInfo;
use crate::prelude::*;

#[derive(Clone)]
pub(crate) struct OwnedCallSite {
    pub(crate) ret_addr: u32,
    pub(crate) handlers: Vec<(u32, u32)>,
}

pub(crate) fn extract_owned_call_sites(
    compiled: &cranelift_codegen::CompiledCode,
) -> Vec<OwnedCallSite> {
    if !cfg!(feature = "unwinding") {
        return Vec::new();
    }
    compiled
        .buffer
        .call_sites()
        .map(|cs| OwnedCallSite {
            ret_addr: cs.ret_addr,
            handlers: cs
                .exception_handlers
                .iter()
                .map(|&h| match h {
                    FinalizedMachExceptionHandler::Tag(tag, landingpad) => {
                        (tag.as_u32(), landingpad)
                    }
                    _ => unreachable!(),
                })
                .collect(),
        })
        .collect()
}

pub(crate) const EXCEPTION_HANDLER_CLEANUP: u32 = 0;
pub(crate) const EXCEPTION_HANDLER_CATCH: u32 = 1;

pub(crate) struct UnwindContext {
    endian: RunTimeEndian,
    frame_table: FrameTable,
    cie_id: Option<CieId>,
    #[cfg(all(feature = "jit", windows))]
    win_entries: Vec<(FuncId, u32, UnwindInfo)>,
}

impl UnwindContext {
    pub(crate) fn new(module: &mut dyn Module, pic_eh_frame: bool) -> Self {
        let endian = match module.isa().endianness() {
            Endianness::Little => RunTimeEndian::Little,
            Endianness::Big => RunTimeEndian::Big,
        };
        let mut frame_table = FrameTable::default();

        let cie_id = if let Some(mut cie) = module.isa().create_systemv_cie() {
            let ptr_encoding = if pic_eh_frame {
                gimli::DwEhPe(gimli::DW_EH_PE_pcrel.0 | gimli::DW_EH_PE_sdata4.0)
            } else {
                gimli::DW_EH_PE_absptr
            };

            cie.fde_address_encoding = ptr_encoding;

            // FIXME only add personality function and lsda when necessary: https://github.com/rust-lang/rust/blob/1f76d219c906f0112bb1872f33aa977164c53fa6/compiler/rustc_codegen_ssa/src/mir/mod.rs#L200-L204
            if cfg!(feature = "unwinding") {
                let code_ptr_encoding = if pic_eh_frame {
                    if module.isa().triple().architecture == target_lexicon::Architecture::X86_64 {
                        gimli::DwEhPe(
                            gimli::DW_EH_PE_indirect.0
                                | gimli::DW_EH_PE_pcrel.0
                                | gimli::DW_EH_PE_sdata4.0,
                        )
                    } else if let target_lexicon::Architecture::Aarch64(_) =
                        module.isa().triple().architecture
                    {
                        gimli::DwEhPe(
                            gimli::DW_EH_PE_indirect.0
                                | gimli::DW_EH_PE_pcrel.0
                                | gimli::DW_EH_PE_sdata8.0,
                        )
                    } else {
                        todo!()
                    }
                } else {
                    gimli::DwEhPe(gimli::DW_EH_PE_indirect.0 | gimli::DW_EH_PE_absptr.0)
                };

                cie.lsda_encoding = Some(ptr_encoding);

                // FIXME use eh_personality lang item instead
                let personality = module
                    .declare_function(
                        "rust_eh_personality",
                        Linkage::Import,
                        &Signature {
                            params: vec![
                                AbiParam::new(types::I32),
                                AbiParam::new(types::I32),
                                AbiParam::new(types::I64),
                                AbiParam::new(module.target_config().pointer_type()),
                                AbiParam::new(module.target_config().pointer_type()),
                            ],
                            returns: vec![AbiParam::new(types::I32)],
                            call_conv: module.target_config().default_call_conv,
                        },
                    )
                    .unwrap();

                // Use indirection here to support PIC the case where rust_eh_personality is defined in
                // another DSO.
                let personality_ref = module
                    .declare_data("DW.ref.rust_eh_personality", Linkage::Local, false, false)
                    .unwrap();

                let mut personality_ref_data = DataDescription::new();
                // Note: Must not use define_zeroinit. The unwinder can't handle this being in the .bss
                // section.
                let pointer_bytes = usize::from(module.target_config().pointer_bytes());
                personality_ref_data.define(vec![0; pointer_bytes].into_boxed_slice());
                let personality_func_ref =
                    module.declare_func_in_data(personality, &mut personality_ref_data);
                personality_ref_data.write_function_addr(0, personality_func_ref);

                module.define_data(personality_ref, &personality_ref_data).unwrap();

                cie.personality = Some((code_ptr_encoding, address_for_data(personality_ref)));
            }

            Some(frame_table.add_cie(cie))
        } else {
            None
        };

        UnwindContext {
            endian,
            frame_table,
            cie_id,
            #[cfg(all(feature = "jit", windows))]
            win_entries: Vec::new(),
        }
    }

    pub(crate) fn add_function(
        &mut self,
        module: &mut dyn Module,
        func_id: FuncId,
        context: &Context,
    ) {
        let Some(compiled) = context.compiled_code() else {
            return;
        };
        let code_len = compiled.code_buffer().len() as u32;
        let Some(unwind_info) = compiled.create_unwind_info(module.isa()).unwrap() else {
            return;
        };
        let call_sites = extract_owned_call_sites(compiled);
        self.add_unwind_info(module, func_id, code_len, unwind_info, &call_sites);
    }

    pub(crate) fn add_unwind_info(
        &mut self,
        module: &mut dyn Module,
        func_id: FuncId,
        code_len: u32,
        unwind_info: UnwindInfo,
        call_sites: &[OwnedCallSite],
    ) {
        let triple = module.isa().triple();
        let is_jit = !module.isa().flags().is_pic();
        if !is_jit
            && matches!(triple.operating_system, target_lexicon::OperatingSystem::MacOSX { .. })
            && triple.architecture == target_lexicon::Architecture::X86_64
        {
            // The object crate doesn't currently support DW_GNU_EH_PE_absptr, which macOS
            // requires for unwinding tables. See gimli-rs/object#415.
            return;
        }

        match unwind_info {
            UnwindInfo::SystemV(unwind_info) => {
                let mut fde = unwind_info.to_fde(address_for_func(func_id));

                // FIXME only add personality function and lsda when necessary: https://github.com/rust-lang/rust/blob/1f76d219c906f0112bb1872f33aa977164c53fa6/compiler/rustc_codegen_ssa/src/mir/mod.rs#L200-L204
                if cfg!(feature = "unwinding") {
                    // FIXME use unique symbol name derived from function name
                    let lsda = module.declare_anonymous_data(false, false).unwrap();

                    let encoding = Encoding {
                        format: Format::Dwarf32,
                        version: 1,
                        address_size: module.isa().frontend_config().pointer_bytes(),
                    };

                    let mut gcc_except_table_data = GccExceptTable {
                        call_sites: CallSiteTable(vec![]),
                        actions: ActionTable::new(),
                        type_info: TypeInfoTable::new(gimli::DW_EH_PE_udata4),
                    };

                    let catch_type = gcc_except_table_data.type_info.add(Address::Constant(0));
                    let catch_action = gcc_except_table_data
                        .actions
                        .add(Action { kind: ActionKind::Catch(catch_type), next_action: None });

                    for call_site in call_sites {
                        if call_site.handlers.is_empty() {
                            gcc_except_table_data.call_sites.0.push(CallSite {
                                start: u64::from(call_site.ret_addr - 1),
                                length: 1,
                                landing_pad: 0,
                                action_entry: None,
                            });
                        }
                        for &(tag, landingpad) in &call_site.handlers {
                            match tag {
                                EXCEPTION_HANDLER_CLEANUP => {
                                    gcc_except_table_data.call_sites.0.push(CallSite {
                                        start: u64::from(call_site.ret_addr - 1),
                                        length: 1,
                                        landing_pad: u64::from(landingpad),
                                        action_entry: None,
                                    })
                                }
                                EXCEPTION_HANDLER_CATCH => {
                                    gcc_except_table_data.call_sites.0.push(CallSite {
                                        start: u64::from(call_site.ret_addr - 1),
                                        length: 1,
                                        landing_pad: u64::from(landingpad),
                                        action_entry: Some(catch_action),
                                    })
                                }
                                _ => unreachable!(),
                            }
                        }
                    }

                    let mut gcc_except_table = super::emit::WriterRelocate::new(self.endian);

                    gcc_except_table_data.write(&mut gcc_except_table, encoding).unwrap();

                    let mut data = DataDescription::new();
                    data.define(gcc_except_table.writer.into_vec().into_boxed_slice());
                    data.set_custom_section(".gcc_except_table");

                    for reloc in &gcc_except_table.relocs {
                        match reloc.name {
                            DebugRelocName::Section(_id) => unreachable!(),
                            DebugRelocName::Symbol(id) => {
                                let id = id.try_into().unwrap();
                                if id & 1 << 31 == 0 {
                                    let func_ref = module
                                        .declare_func_in_data(FuncId::from_u32(id), &mut data);
                                    data.write_function_addr(reloc.offset, func_ref);
                                } else {
                                    let gv = module.declare_data_in_data(
                                        DataId::from_u32(id & !(1 << 31)),
                                        &mut data,
                                    );
                                    data.write_data_addr(reloc.offset, gv, 0);
                                }
                            }
                        };
                    }

                    module.define_data(lsda, &data).unwrap();
                    fde.lsda = Some(address_for_data(lsda));
                }

                self.frame_table.add_fde(self.cie_id.unwrap(), fde);
            }
            UnwindInfo::WindowsX64(_) | UnwindInfo::WindowsArm64(_) => {
                #[cfg(all(feature = "jit", windows))]
                if is_jit {
                    self.win_entries.push((func_id, code_len, unwind_info));
                }
                #[cfg(not(all(feature = "jit", windows)))]
                let _ = code_len;
            }
            unwind_info => unimplemented!("{:?}", unwind_info),
        }
    }

    pub(crate) fn emit(self, product: &mut ObjectProduct) {
        let mut eh_frame = EhFrame::from(super::emit::WriterRelocate::new(self.endian));
        self.frame_table.write_eh_frame(&mut eh_frame).unwrap();

        if !eh_frame.0.writer.slice().is_empty() {
            let id = eh_frame.id();
            let section_id = product.add_debug_section(id, eh_frame.0.writer.into_vec());
            let mut section_map = FxHashMap::default();
            section_map.insert(id, section_id);

            let use_section_symbol = product.object.format() != object::BinaryFormat::MachO;
            for reloc in &eh_frame.0.relocs {
                product.add_debug_reloc(&section_map, &section_id, reloc, use_section_symbol);
            }
        }
    }

    #[cfg(all(feature = "jit", windows))]
    pub(crate) unsafe fn register_jit(
        self,
        jit_module: &cranelift_jit::JITModule,
        arena_state: Option<
            &std::sync::Arc<std::sync::Mutex<crate::driver::cargo_jit::ArenaSlabState>>,
        >,
    ) -> UnwindRegistration {
        let Some(arena_arc) = arena_state else {
            return UnwindRegistration::empty();
        };
        let Ok(mut arena) = arena_arc.lock() else {
            return UnwindRegistration::empty();
        };
        let arena_base = arena.base_addr();
        let arena_end = arena_base.saturating_add(arena.reserved_bytes());
        let mut packed_uw: Vec<u8> = Vec::new();
        let mut raw_entries: Vec<(u32, u32, usize)> = Vec::new();

        for (func_id, code_len, info) in self.win_entries {
            if code_len == 0 {
                continue;
            }
            let fn_addr = jit_module.get_finalized_function(func_id) as usize;
            if fn_addr < arena_base
                || fn_addr.saturating_add(code_len as usize) > arena_end
                || fn_addr - arena_base > u32::MAX as usize
            {
                continue;
            }
            let begin_rva = (fn_addr - arena_base) as u32;
            while packed_uw.len() % 4 != 0 {
                packed_uw.push(0);
            }
            let uw_off = packed_uw.len();
            match info {
                UnwindInfo::WindowsX64(win_x64) => {
                    let sz = win_x64.emit_size();
                    let start = packed_uw.len();
                    packed_uw.resize(start + sz, 0);
                    win_x64.emit(&mut packed_uw[start..start + sz]);
                    raw_entries.push((begin_rva, begin_rva.saturating_add(code_len), uw_off));
                }
                UnwindInfo::WindowsArm64(win_arm64) => {
                    let raw_bytes = win_arm64.code_words() as usize * 4;
                    let mut body = vec![0xE4u8; raw_bytes + 4];
                    win_arm64.emit(&mut body[..raw_bytes]);
                    let code_words = (body.len() / 4).max(1);
                    let func_words = code_len / 4;
                    if func_words > 0x3FFFF || code_words > 255 {
                        continue;
                    }
                    let start = packed_uw.len();
                    if code_words <= 31 {
                        packed_uw.resize(start + 4 + body.len(), 0);
                        let header: u32 = (func_words & 0x3FFFF) | ((code_words as u32) << 27);
                        packed_uw[start..start + 4].copy_from_slice(&header.to_le_bytes());
                        packed_uw[start + 4..start + 4 + body.len()].copy_from_slice(&body);
                    } else {
                        packed_uw.resize(start + 8 + body.len(), 0);
                        let header: u32 = func_words & 0x3FFFF;
                        let ext_header: u32 = (code_words as u32) << 16;
                        packed_uw[start..start + 4].copy_from_slice(&header.to_le_bytes());
                        packed_uw[start + 4..start + 8].copy_from_slice(&ext_header.to_le_bytes());
                        packed_uw[start + 8..start + 8 + body.len()].copy_from_slice(&body);
                    }
                    raw_entries.push((begin_rva, 0, uw_off));
                }
                _ => {}
            }
        }

        let uw_base_rva = if packed_uw.is_empty() {
            0u32
        } else if let Ok(uw_ptr) = arena.alloc_ro_bytes(&packed_uw, 4) {
            let _ = arena.protect_ro_tail();
            let diff = (uw_ptr as usize).saturating_sub(arena_base);
            if diff > u32::MAX as usize {
                return UnwindRegistration::empty();
            }
            diff as u32
        } else {
            return UnwindRegistration::empty();
        };
        drop(arena);

        raw_entries.sort_unstable_by_key(|e| e.0);
        let mut table: Vec<u32> = Vec::with_capacity(raw_entries.len() * 3);
        for (begin_rva, end_rva, uw_off) in raw_entries {
            let uw_rva = uw_base_rva.saturating_add(uw_off as u32);
            #[cfg(target_arch = "x86_64")]
            {
                table.push(begin_rva);
                table.push(end_rva);
                table.push(uw_rva);
            }
            #[cfg(target_arch = "aarch64")]
            {
                let _ = end_rva;
                table.push(begin_rva);
                table.push(uw_rva);
            }
        }

        if table.is_empty() {
            return UnwindRegistration::empty();
        }
        #[cfg(target_arch = "x86_64")]
        let stride = 3usize;
        #[cfg(target_arch = "aarch64")]
        let stride = 2usize;
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let stride = 3usize;
        let entry_count = (table.len() / stride) as u32;
        if entry_count == 0 {
            return UnwindRegistration::empty();
        }
        unsafe extern "system" {
            fn RtlAddFunctionTable(
                function_table: *const std::ffi::c_void,
                entry_count: u32,
                base_address: u64,
            ) -> u8;
        }
        let ok = unsafe {
            RtlAddFunctionTable(
                table.as_ptr().cast::<std::ffi::c_void>(),
                entry_count,
                arena_base as u64,
            )
        };
        UnwindRegistration {
            win_table: if ok != 0 { Some(table) } else { None },
            #[cfg(not(windows))]
            eh_frame: None,
        }
    }

    #[cfg(all(feature = "jit", not(windows)))]
    pub(crate) unsafe fn register_jit(
        self,
        jit_module: &cranelift_jit::JITModule,
        _arena_state: Option<
            &std::sync::Arc<std::sync::Mutex<crate::driver::cargo_jit::ArenaSlabState>>,
        >,
    ) -> UnwindRegistration {
        let mut eh_frame = EhFrame::from(super::emit::WriterRelocate::new(self.endian));
        self.frame_table.write_eh_frame(&mut eh_frame).unwrap();

        if eh_frame.0.writer.slice().is_empty() {
            return UnwindRegistration::empty();
        }

        let mut eh_frame = eh_frame.0.relocate_for_jit(jit_module);
        eh_frame.extend(&[0, 0, 0, 0]);

        #[cfg(target_os = "macos")]
        unsafe {
            let start = eh_frame.as_ptr();
            let end = start.add(eh_frame.len());
            let mut current = start;
            while current.add(4) <= end {
                let len = std::ptr::read_unaligned(current as *const u32) as usize;
                if len == 0 || len == 0xFFFF_FFFF || current.add(4 + len) > end {
                    break;
                }
                if len >= 4 {
                    let cie_id = std::ptr::read_unaligned(current.add(4) as *const u32);
                    if cie_id != 0 {
                        __register_frame(current);
                    }
                }
                current = current.add(len + 4);
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            unsafe { __register_frame(eh_frame.as_ptr()) };
        }
        UnwindRegistration { eh_frame: Some(eh_frame) }
    }
}

#[cfg(feature = "jit")]
pub(crate) struct UnwindRegistration {
    #[cfg(windows)]
    win_table: Option<Vec<u32>>,
    #[cfg(not(windows))]
    eh_frame: Option<Vec<u8>>,
}

#[cfg(feature = "jit")]
unsafe impl Send for UnwindRegistration {}
#[cfg(feature = "jit")]
unsafe impl Sync for UnwindRegistration {}

#[cfg(feature = "jit")]
impl UnwindRegistration {
    pub(crate) fn empty() -> Self {
        Self {
            #[cfg(windows)]
            win_table: None,
            #[cfg(not(windows))]
            eh_frame: None,
        }
    }
}

#[cfg(feature = "jit")]
impl Drop for UnwindRegistration {
    fn drop(&mut self) {
        #[cfg(windows)]
        if let Some(ref table) = self.win_table {
            unsafe extern "system" {
                fn RtlDeleteFunctionTable(function_table: *const std::ffi::c_void) -> u8;
            }
            unsafe {
                RtlDeleteFunctionTable(table.as_ptr().cast::<std::ffi::c_void>());
            }
        }
        #[cfg(all(not(windows), target_os = "macos"))]
        if let Some(ref eh_frame) = self.eh_frame {
            unsafe extern "C" {
                fn __deregister_frame(fde: *const u8);
            }
            unsafe {
                let start = eh_frame.as_ptr();
                let end = start.add(eh_frame.len());
                let mut current = start;
                while current.add(4) <= end {
                    let len = std::ptr::read_unaligned(current as *const u32) as usize;
                    if len == 0 || len == 0xFFFF_FFFF || current.add(4 + len) > end {
                        break;
                    }
                    if len >= 4 {
                        let cie_id = std::ptr::read_unaligned(current.add(4) as *const u32);
                        if cie_id != 0 {
                            __deregister_frame(current);
                        }
                    }
                    current = current.add(len + 4);
                }
            }
        }
        #[cfg(all(not(windows), not(target_os = "macos")))]
        if let Some(ref eh_frame) = self.eh_frame {
            unsafe extern "C" {
                fn __deregister_frame(fde: *const u8);
            }
            unsafe {
                __deregister_frame(eh_frame.as_ptr());
            }
        }
    }
}

unsafe extern "C" {
    // libunwind import
    fn __register_frame(fde: *const u8);
}
