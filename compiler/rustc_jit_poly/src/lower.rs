//! Polymorphic MIR lowering descriptor builder.

use rustc_hir::def_id::DefId;
use rustc_middle::mir::Body;
use rustc_middle::ty::{AssocKind, GenericParamDefKind, TyCtxt, TypeVisitableExt};

use crate::escape_hatch::{EscapeHatchReason, detect_escape_hatch};
use crate::witness::{ConstGenericDesc, ProtocolWitnessDesc};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PolyParamKind {
    /// Original type parameter `T` erased to `*mut u8` + hidden VWT pointer.
    ErasedTypePtr { param_index: u32, name: String },
    /// Const generic lowered to a runtime `usize` parameter.
    RuntimeConstUsize(ConstGenericDesc),
    /// Trait predicate lowered to a hidden PWT pointer.
    ProtocolWitness(ProtocolWitnessDesc),
}

#[derive(Clone, Debug)]
pub struct PolyAllocaSite {
    pub local_index: usize,
    pub type_param_index: u32,
}

#[derive(Clone, Debug)]
pub struct PolyFieldOffsetQuery {
    pub struct_id_hash: u64,
    pub field_index: usize,
}

#[derive(Clone, Debug)]
pub struct PolyLoweredItem {
    pub def_id: DefId,
    pub symbol_name: String,
    pub fallback_reason: Option<EscapeHatchReason>,
    pub hidden_params: Vec<PolyParamKind>,
    pub dynamic_allocas: Vec<PolyAllocaSite>,
    pub field_offset_queries: Vec<PolyFieldOffsetQuery>,
}

pub struct PolyMirLowering;

impl PolyMirLowering {
    pub fn analyze_and_lower<'tcx>(tcx: TyCtxt<'tcx>, def_id: DefId) -> PolyLoweredItem {
        let symbol_name = tcx.def_path_str(def_id);
        let body: &Body<'tcx> = tcx.optimized_mir(def_id);

        if let Some(reason) = detect_escape_hatch(tcx, def_id, body) {
            rustc_jit_hooks::poly_mir().record_fallback();
            return PolyLoweredItem {
                def_id,
                symbol_name,
                fallback_reason: Some(reason),
                hidden_params: Vec::new(),
                dynamic_allocas: Vec::new(),
                field_offset_queries: Vec::new(),
            };
        }

        let mut hidden_params = Vec::new();
        // Walk parent generics as well as own generics (e.g. methods on `impl<T> Foo<T>`).
        let mut cur_def = Some(def_id);
        let mut chain = Vec::new();
        while let Some(did) = cur_def {
            let g = tcx.generics_of(did);
            chain.push(g);
            cur_def = g.parent;
        }
        for generics in chain.into_iter().rev() {
            for param in &generics.own_params {
                match param.kind {
                    GenericParamDefKind::Type { .. } => {
                        hidden_params.push(PolyParamKind::ErasedTypePtr {
                            param_index: param.index,
                            name: param.name.to_string(),
                        });
                    }
                    GenericParamDefKind::Const { .. } => {
                        hidden_params.push(PolyParamKind::RuntimeConstUsize(ConstGenericDesc {
                            param_index: param.index,
                            param_name: param.name.to_string(),
                        }));
                    }
                    GenericParamDefKind::Lifetime => {}
                }
            }
        }

        let param_env = tcx.param_env(def_id);
        for clause in param_env.caller_bounds() {
            if let Some(trait_pred) = clause.as_trait_clause() {
                let trait_def_id = trait_pred.def_id();
                let mut method_count = 0usize;
                let mut assoc_type_count = 0usize;
                for item in tcx.associated_items(trait_def_id).in_definition_order() {
                    match item.kind {
                        AssocKind::Fn { .. } => method_count += 1,
                        AssocKind::Type { .. } => assoc_type_count += 1,
                        AssocKind::Const { .. } => {}
                    }
                }
                hidden_params.push(PolyParamKind::ProtocolWitness(ProtocolWitnessDesc {
                    trait_def_id,
                    trait_name: tcx.def_path_str(trait_def_id),
                    method_count,
                    assoc_type_count,
                    supertrait_count: 0,
                }));
            }
        }

        let mut dynamic_allocas = Vec::new();
        for (idx, local) in body.local_decls.iter_enumerated() {
            if local.ty.has_param() {
                let type_param_index = match local.ty.kind() {
                    rustc_middle::ty::Param(p) => p.index,
                    _ => 0,
                };
                dynamic_allocas
                    .push(PolyAllocaSite { local_index: idx.as_usize(), type_param_index });
            }
        }

        rustc_jit_hooks::poly_mir().record_intercepted();
        PolyLoweredItem {
            def_id,
            symbol_name,
            fallback_reason: None,
            hidden_params,
            dynamic_allocas,
            field_offset_queries: Vec::new(),
        }
    }
}
