//! Parallel MIR lowering. Workers see immutable predeclarations and own their
//! CLIF functions and constant graphs. Only the owner touches the real module.
//! Compile with batch-local IDs. Rebase raw relocations and any retained IR
//! in mono-item order before linking.
use cranelift_codegen::control::ControlPlane;
use cranelift_codegen::ir::{UserExternalName, UserFuncName};
use cranelift_codegen::isa::TargetIsa;
use cranelift_module::{
    DataId, FuncOrDataId, ModuleDeclarations, ModuleError, ModuleReloc, ModuleRelocTarget,
    ModuleResult,
};
use rustc_data_structures::sync::{IntoDynSyncSend, par_map};
use rustc_middle::dep_graph::DepNode;
use rustc_span::sym;

use super::{LoweredFnSlot, TypeDebugContext, fingerprint_clif_fn};
use crate::prelude::*;

pub(super) struct Job<'tcx> {
    pub instance: Instance<'tcx>,
    pub node: Option<DepNode>,
    pub dbg_loc: Option<(String, String, u32, u32)>,
}

impl<'tcx> Job<'tcx> {
    fn lower(
        &mut self,
        tcx: TyCtxt<'tcx>,
        module: &mut dyn Module,
        isa_key: u128,
    ) -> LoweredFnSlot {
        let codegened = crate::base::codegen_fn(
            tcx,
            sym::dummy_cgu_name,
            None,
            &mut TypeDebugContext::default(),
            Function::new(),
            module,
            self.instance,
        );
        let (clif_hash, anonymous) = fingerprint_clif_fn(&codegened.func, module, isa_key);
        LoweredFnSlot {
            codegened,
            clif_hash,
            anonymous,
            cached_hit: None,
            raw: None,
            dbg_loc: self.dbg_loc.take(),
            constants: None,
        }
    }

    fn tracked(
        node: Option<DepNode>,
        tcx: TyCtxt<'tcx>,
        lower: impl FnOnce() -> LoweredFnSlot,
    ) -> LoweredFnSlot {
        // A green node was already copied to the current graph, even if its
        // machine code needs fresh data. Only record a task for a new node.
        if let Some(node) = node {
            tcx.dep_graph
                .with_task(
                    node,
                    tcx,
                    lower,
                    Some(|_, slot| {
                        let key = if !slot.codegened.inline_asm.is_empty() {
                            0
                        } else {
                            slot.constants.as_ref().map_or(slot.clif_hash, |(key, _)| *key)
                        };
                        rustc_data_structures::fingerprint::Fingerprint::from_le_bytes(
                            key.to_le_bytes(),
                        )
                    }),
                )
                .0
        } else {
            lower()
        }
    }
}

struct Batch<'a> {
    isa: &'a dyn TargetIsa,
    base: &'a ModuleDeclarations,
    decls: ModuleDeclarations,
    data: Vec<(DataId, DataDescription)>,
    wrappers: Vec<(FuncId, Function)>,
}

impl Module for Batch<'_> {
    fn isa(&self) -> &dyn TargetIsa {
        self.isa
    }
    fn declarations(&self) -> &ModuleDeclarations {
        &self.decls
    }

    fn declare_function(
        &mut self,
        name: &str,
        linkage: Linkage,
        sig: &Signature,
    ) -> ModuleResult<FuncId> {
        // Preserve the owner's linkage (in particular, colocated calls).
        if self.decls.get_name(name).is_none()
            && let Some(FuncOrDataId::Func(id)) = self.base.get_name(name)
        {
            let decl = self.base.get_function_decl(id);
            self.decls.declare_function(name, decl.linkage, &decl.signature)?;
        }
        Ok(self.decls.declare_function(name, linkage, sig)?.0)
    }

    fn declare_anonymous_function(&mut self, sig: &Signature) -> ModuleResult<FuncId> {
        self.decls.declare_anonymous_function(sig)
    }

    fn declare_data(
        &mut self,
        name: &str,
        linkage: Linkage,
        writable: bool,
        tls: bool,
    ) -> ModuleResult<DataId> {
        if self.decls.get_name(name).is_none()
            && let Some(FuncOrDataId::Data(id)) = self.base.get_name(name)
        {
            let decl = self.base.get_data_decl(id);
            self.decls.declare_data(name, decl.linkage, decl.writable, decl.tls)?;
        }
        Ok(self.decls.declare_data(name, linkage, writable, tls)?.0)
    }

    fn declare_anonymous_data(&mut self, writable: bool, tls: bool) -> ModuleResult<DataId> {
        self.decls.declare_anonymous_data(writable, tls)
    }

    fn define_data(&mut self, id: DataId, data: &DataDescription) -> ModuleResult<()> {
        self.data.push((id, data.clone()));
        Ok(())
    }

    fn define_function_with_control_plane(
        &mut self,
        id: FuncId,
        ctx: &mut Context,
        _: &mut ControlPlane,
    ) -> ModuleResult<()> {
        // Inline assembly can introduce wrapper functions during lowering.
        self.wrappers.push((id, ctx.func.clone()));
        Ok(())
    }

    fn define_function_bytes(
        &mut self,
        _: FuncId,
        _: u64,
        _: &[u8],
        _: &[ModuleReloc],
    ) -> ModuleResult<()> {
        unreachable!("machine code is published only on the JIT module owner")
    }
}

struct Bindings {
    functions: Vec<FuncId>,
    data: Vec<DataId>,
}

impl Bindings {
    fn function(&self, id: FuncId) -> FuncId {
        self.functions[id.as_u32() as usize]
    }
    fn data(&self, id: DataId) -> DataId {
        self.data[id.as_u32() as usize]
    }
    fn index(&self, namespace: u32, index: u32) -> u32 {
        match namespace {
            0 => self.functions[index as usize].as_u32(),
            1 => self.data[index as usize].as_u32(),
            _ => unreachable!("unexpected CLIF user namespace"),
        }
    }

    fn rebind(&self, func: &mut Function, id: FuncId) {
        func.name = UserFuncName::user(0, id.as_u32());
        let params = &mut func.params;
        let names: Vec<_> = params
            .user_named_funcs()
            .iter()
            .map(|(key, name)| {
                (
                    key,
                    UserExternalName {
                        namespace: name.namespace,
                        index: self.index(name.namespace, name.index),
                    },
                )
            })
            .collect();
        // reset_user_func_name also maintains a reverse map. Move through
        // unused names so permutations cannot clobber an existing entry.
        for (i, (key, _)) in names.iter().enumerate() {
            params.reset_user_func_name(
                *key,
                UserExternalName { namespace: u32::MAX, index: i as u32 },
            );
        }
        for (key, name) in names {
            params.reset_user_func_name(key, name);
        }
    }

    fn reloc(&self, target: &mut ModuleRelocTarget) {
        match target {
            ModuleRelocTarget::User { namespace, index } => *index = self.index(*namespace, *index),
            ModuleRelocTarget::FunctionOffset(id, _) => *id = self.function(*id),
            ModuleRelocTarget::KnownSymbol(_) | ModuleRelocTarget::LibCall(_) => {}
        }
    }
}

#[derive(Default)]
struct Recorded {
    greens: Vec<Green>,
    decls: ModuleDeclarations,
    data: Vec<(DataId, DataDescription)>,
    wrappers: Vec<(FuncId, Function)>,
    slots: Vec<LoweredFnSlot>,
}

impl Recorded {
    fn publish(self, module: &mut dyn Module, slots: &mut Vec<LoweredFnSlot>) -> ModuleResult<()> {
        let mut ids = Bindings { functions: Vec::new(), data: Vec::new() };
        for (id, d) in self.decls.get_functions() {
            debug_assert_eq!(id.as_u32() as usize, ids.functions.len());
            ids.functions.push(match &d.name {
                Some(name) => module.declare_function(name, d.linkage, &d.signature)?,
                None => module.declare_anonymous_function(&d.signature)?,
            });
        }
        for (id, d) in self.decls.get_data_objects() {
            debug_assert_eq!(id.as_u32() as usize, ids.data.len());
            ids.data.push(match &d.name {
                Some(name) => module.declare_data(name, d.linkage, d.writable, d.tls)?,
                None => module.declare_anonymous_data(d.writable, d.tls)?,
            });
        }
        // Declare all objects before defining any, including cyclic constants.
        for (local, mut desc) in self.data {
            for target in desc.function_decls.values_mut().chain(desc.data_decls.values_mut()) {
                ids.reloc(target);
            }
            match module.define_data(ids.data(local), &desc) {
                // constant::data_id_for_static emits this weak reference once per use.
                Err(ModuleError::DuplicateDefinition(_))
                    if self
                        .decls
                        .get_data_decl(local)
                        .name
                        .as_ref()
                        .is_some_and(|s| s.starts_with("_rust_extern_with_linkage_")) => {}
                r => r?,
            }
        }
        for (local, mut func) in self.wrappers {
            let id = ids.function(local);
            ids.rebind(&mut func, id);
            let mut ctx = Context::new();
            ctx.func = func;
            module.define_function(id, &mut ctx)?;
        }
        for mut slot in self.slots {
            let f = &mut slot.codegened;
            f.func_id = ids.function(f.func_id);
            if let Some(raw) = &mut slot.raw {
                for reloc in &mut raw.relocs {
                    ids.reloc(&mut reloc.name);
                }
            } else if slot.cached_hit.is_none() {
                ids.rebind(&mut f.func, f.func_id);
            }
            for local in &mut slot.anonymous {
                *local = ids.data(*local);
            }
            slots.push(slot);
        }
        Ok(())
    }
}

type Green = (
    FuncId,
    String,
    std::sync::Arc<super::CachedCompiledFn>,
    Option<std::sync::Arc<super::Constants>>,
    Option<(String, String, u32, u32)>,
);

pub(super) fn lower<'tcx>(
    tcx: TyCtxt<'tcx>,
    module: &mut dyn Module,
    mut jobs: Vec<Job<'tcx>>,
    isa_key: u128,
    slots: &mut Vec<LoweredFnSlot>,
) -> Vec<Green> {
    if jobs.is_empty() {
        return Vec::new();
    }
    // One producer per machine-code shape. Duplicates retain their IR in case
    // the producer has relocations which cannot be expressed symbolically.
    let claimed = std::sync::Mutex::new(rustc_data_structures::fx::FxHashSet::default());
    let base = IntoDynSyncSend((module.isa(), module.declarations()));
    let chunk = jobs.len().div_ceil(64).clamp(1, 32);
    let groups: Vec<_> = par_map(jobs.chunks_mut(chunk), |items| {
        let (isa, base) = *base;
        if rustc_jit_hooks::preparation_cancelled() {
            return IntoDynSyncSend(Recorded::default());
        }
        let mut batch =
            Batch { isa, base, decls: Default::default(), data: Vec::new(), wrappers: Vec::new() };
        let mut greens = Vec::new();
        let mut results: Vec<_> = items
            .iter_mut()
            .filter_map(|job| {
                if let Some(node) = job.node
                    && let Some((prev, _)) = tcx.dep_graph.try_mark_green(tcx, &node)
                {
                    job.node = None;
                    let fp = tcx.dep_graph.data().unwrap().prev_value_fingerprint_of(prev);
                    let hash = u128::from_le_bytes(fp.to_le_bytes());
                    let name = tcx.symbol_name(job.instance).name;
                    if hash != 0
                        && let Some((id, code, constants)) =
                            super::green_product(tcx, base, &name, hash, isa_key)
                    {
                        greens.push((id, name.to_string(), code, constants, job.dbg_loc.take()));
                        return None;
                    }
                }
                Some(Job::tracked(job.node, tcx, || {
                    let before = batch.data.len();
                    let mut slot = job.lower(tcx, &mut batch, isa_key);
                    if job.node.is_some() && slot.codegened.inline_asm.is_empty() {
                        slot.constants = super::Constants::capture(
                            &batch,
                            slot.clif_hash,
                            std::mem::take(&mut slot.codegened.location_sources),
                            &slot.anonymous,
                            &batch.data[before..],
                        );
                    }
                    slot
                }))
            })
            .collect();
        if !results.is_empty()
            && let Ok(cache) = super::resident_dylib_cache().lock()
        {
            for slot in &mut results {
                slot.cached_hit = cache.fn_cache.get(slot.clif_hash);
            }
        }
        let mut work = Vec::new();
        if results.iter().any(|slot| slot.cached_hit.is_none()) {
            let mut seen = claimed.lock().unwrap();
            for (index, slot) in results.iter_mut().enumerate() {
                if slot.cached_hit.is_none() && seen.insert(slot.clif_hash) {
                    let f = &mut slot.codegened;
                    work.push((index, std::mem::replace(&mut f.func, Function::new()), f.func_id));
                }
            }
        }
        if !work.is_empty() && !rustc_jit_hooks::preparation_cancelled() {
            let compiled = super::super::cargo_jit::compile_chunk(isa, &mut work).unwrap_or_else(
                |(idx, message)| {
                    tcx.dcx().fatal(format!(
                        "cranelift compile failed for `{}`: {message}",
                        results[idx].codegened.symbol_name
                    ))
                },
            );
            for item in compiled {
                let index = item.index;
                results[index].raw = Some(item);
            }
        }
        IntoDynSyncSend(Recorded {
            greens,
            decls: batch.decls,
            data: batch.data,
            wrappers: batch.wrappers,
            slots: results,
        })
    });
    if rustc_jit_hooks::preparation_cancelled() {
        return Vec::new();
    }
    let mut greens = Vec::new();
    for IntoDynSyncSend(mut group) in groups {
        greens.append(&mut group.greens);
        if let Err(e) = group.publish(module, slots) {
            tcx.dcx().fatal(format!("could not publish JIT declarations: {e}"))
        }
    }
    greens
}
