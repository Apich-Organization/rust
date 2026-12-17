//! Escape-hatch detection for items that must fall back to traditional
//! on-demand monomorphization (e.g. `transmute`, SIMD, inline `asm!`,
//! `#[inline(always)]`).

use rustc_hir::def_id::DefId;
use rustc_middle::mir::{Body, StatementKind, TerminatorKind};
use rustc_middle::ty::TyCtxt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EscapeHatchReason {
    Transmute,
    InlineAsm,
    Simd,
    InlineAlways,
}

pub fn detect_escape_hatch<'tcx>(
    tcx: TyCtxt<'tcx>,
    def_id: DefId,
    body: &Body<'tcx>,
) -> Option<EscapeHatchReason> {
    let codegen_attrs = tcx.codegen_fn_attrs(def_id);
    if matches!(codegen_attrs.inline, rustc_attr_ir::InlineAttr::Always) {
        return Some(EscapeHatchReason::InlineAlways);
    }

    for bb in body.basic_blocks.iter() {
        for stmt in &bb.statements {
            if let StatementKind::Assign(assign) = &stmt.kind
                && let rustc_middle::mir::Rvalue::Cast(rustc_middle::mir::CastKind::Transmute, _, _) =
                    &assign.1
            {
                return Some(EscapeHatchReason::Transmute);
            }
        }
        if let Some(term) = &bb.terminator {
            if matches!(term.kind, TerminatorKind::InlineAsm { .. }) {
                return Some(EscapeHatchReason::InlineAsm);
            }
        }
    }

    for local_decl in body.local_decls.iter() {
        if local_decl.ty.is_simd() {
            return Some(EscapeHatchReason::Simd);
        }
    }

    None
}

pub fn should_fallback_to_mono<'tcx>(tcx: TyCtxt<'tcx>, def_id: DefId, body: &Body<'tcx>) -> bool {
    detect_escape_hatch(tcx, def_id, body).is_some()
}
