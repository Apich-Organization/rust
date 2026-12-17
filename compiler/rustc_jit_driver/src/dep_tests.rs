//! Queries `DepGraph` + transitive MIR call-graph reachability to identify
//! the minimal set of `#[test]` functions that need re-execution.

#![allow(rustc::potential_query_instability)]

use std::collections::VecDeque;

use rustc_data_structures::fx::{FxHashMap, FxHashSet};
use rustc_hir::def::DefKind;
use rustc_hir::def_id::DefId;
use rustc_middle::dep_graph::{DepKind, DepNode};
use rustc_middle::mir::{AggregateKind, Const, Operand, Rvalue, StatementKind, TerminatorKind};
use rustc_middle::ty::{self, AssocContainer, Ty, TyCtxt};

fn is_test_fn<'tcx>(tcx: TyCtxt<'tcx>, def_id: DefId) -> (bool, bool) {
    #[allow(deprecated)]
    let attrs = tcx.get_all_attrs(def_id);
    let is_test = attrs.iter().any(|attr| {
        attr.has_name(rustc_span::sym::test)
            || matches!(
                attr,
                rustc_hir::Attribute::Parsed(rustc_attr_ir::AttributeKind::RustcTestMarker(..))
            )
    });
    let is_ignored = attrs.iter().any(|attr| {
        attr.has_name(rustc_span::sym::ignore)
            || matches!(
                attr,
                rustc_hir::Attribute::Parsed(rustc_attr_ir::AttributeKind::Ignore { .. })
            )
    });
    (is_test, is_ignored)
}

fn record_ty<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>, callees: &mut FxHashSet<String>) {
    for arg in ty.walk() {
        if let Some(inner) = arg.as_type() {
            match *inner.kind() {
                ty::FnDef(did, _)
                | ty::Closure(did, _)
                | ty::Coroutine(did, _)
                | ty::CoroutineClosure(did, _)
                    if did.is_local() =>
                {
                    callees.insert(tcx.def_path_str(did));
                }
                _ => {}
            }
        }
    }
}

fn record_adt_drops<'tcx>(
    tcx: TyCtxt<'tcx>,
    ty: Ty<'tcx>,
    callees: &mut FxHashSet<String>,
    visited_adts: &mut FxHashSet<DefId>,
) {
    for arg in ty.walk() {
        if let Some(inner) = arg.as_type()
            && let ty::Adt(adt, _) = *inner.kind()
            && visited_adts.insert(adt.did())
        {
            if let Some(dtor) = adt.destructor(tcx)
                && dtor.did.is_local()
            {
                callees.insert(tcx.def_path_str(dtor.did));
            }
            if adt.did().is_local() {
                for field in adt.all_fields() {
                    let fty = tcx.type_of(field.did).instantiate_identity().skip_normalization();
                    record_adt_drops(tcx, fty, callees, visited_adts);
                }
            }
        }
    }
}

fn walk_alloc_ptrs<'tcx>(
    tcx: TyCtxt<'tcx>,
    alloc_id: rustc_middle::mir::interpret::AllocId,
    callees: &mut FxHashSet<String>,
    visited_allocs: &mut FxHashSet<rustc_middle::mir::interpret::AllocId>,
) {
    if !visited_allocs.insert(alloc_id) {
        return;
    }
    match tcx.global_alloc(alloc_id) {
        rustc_middle::mir::interpret::GlobalAlloc::Function { instance }
            if instance.def_id().is_local() =>
        {
            callees.insert(tcx.def_path_str(instance.def_id()));
        }
        rustc_middle::mir::interpret::GlobalAlloc::Static(did) if did.is_local() => {
            callees.insert(tcx.def_path_str(did));
        }
        rustc_middle::mir::interpret::GlobalAlloc::Memory(alloc) => {
            for &ptr_prov in alloc.inner().provenance().ptrs().values() {
                walk_alloc_ptrs(tcx, ptr_prov.alloc_id(), callees, visited_allocs);
            }
        }
        _ => {}
    }
}

fn inspect_operand<'tcx>(tcx: TyCtxt<'tcx>, op: &Operand<'tcx>, callees: &mut FxHashSet<String>) {
    if let Operand::Constant(c) = op {
        record_ty(tcx, c.ty(), callees);
        match c.const_ {
            Const::Unevaluated(uv, _) if uv.def.is_local() => {
                callees.insert(tcx.def_path_str(uv.def));
            }
            Const::Val(val, _) => {
                let mut visited = FxHashSet::default();
                match val {
                    rustc_middle::mir::ConstValue::Scalar(
                        rustc_middle::mir::interpret::Scalar::Ptr(ptr, _),
                    ) => {
                        walk_alloc_ptrs(tcx, ptr.provenance.alloc_id(), callees, &mut visited);
                    }
                    rustc_middle::mir::ConstValue::Indirect { alloc_id, .. }
                    | rustc_middle::mir::ConstValue::Slice { alloc_id, .. } => {
                        walk_alloc_ptrs(tcx, alloc_id, callees, &mut visited);
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }
}

// We only check `promoted_body.is_stolen()` to safely borrow `mir_promoted` before
// `mir_borrowck` steals it, falling back to `optimized_mir` otherwise.
#[allow(rustc::untracked_query_information)]
fn collect_local_callees<'tcx>(tcx: TyCtxt<'tcx>, def_id: DefId) -> Vec<String> {
    let mut callees = FxHashSet::default();

    let is_const_or_static = matches!(
        tcx.def_kind(def_id),
        DefKind::Const | DefKind::AssocConst | DefKind::Static { .. }
    );
    if !tcx.def_kind(def_id).is_fn_like() && !is_const_or_static {
        return Vec::new();
    }
    if !tcx.is_mir_available(def_id) {
        return Vec::new();
    }
    let promoted_guard;
    let body: &rustc_middle::mir::Body<'tcx> = if is_const_or_static {
        if let Some(local_id) = def_id.as_local()
            && tcx.is_trivial_const(local_id)
        {
            return Vec::new();
        }
        tcx.mir_for_ctfe(def_id)
    } else if let Some(local_id) = def_id.as_local()
        && let (promoted_body, _) = tcx.mir_promoted(local_id)
        && !promoted_body.is_stolen()
    {
        promoted_guard = promoted_body.borrow();
        &promoted_guard
    } else {
        tcx.optimized_mir(def_id)
    };

    for bb in body.basic_blocks.iter() {
        for stmt in &bb.statements {
            if let StatementKind::Assign(assign) = &stmt.kind {
                match &assign.1 {
                    Rvalue::Use(op, _) | Rvalue::Repeat(op, _) | Rvalue::UnaryOp(_, op) => {
                        inspect_operand(tcx, op, &mut callees)
                    }
                    Rvalue::BinaryOp(_, lhs_rhs) => {
                        inspect_operand(tcx, &lhs_rhs.0, &mut callees);
                        inspect_operand(tcx, &lhs_rhs.1, &mut callees);
                    }
                    Rvalue::ThreadLocalRef(did) if did.is_local() => {
                        callees.insert(tcx.def_path_str(*did));
                    }
                    Rvalue::Cast(_kind, op, ty) => {
                        inspect_operand(tcx, op, &mut callees);
                        record_ty(tcx, *ty, &mut callees);
                    }
                    Rvalue::Aggregate(kind, ops) => {
                        for op in ops {
                            inspect_operand(tcx, op, &mut callees);
                        }
                        match &**kind {
                            AggregateKind::Closure(did, _)
                            | AggregateKind::Coroutine(did, _)
                            | AggregateKind::CoroutineClosure(did, _)
                                if did.is_local() =>
                            {
                                callees.insert(tcx.def_path_str(*did));
                            }
                            _ => {}
                        }
                    }
                    _ => {}
                }
            }
        }
        if let Some(term) = &bb.terminator {
            match &term.kind {
                TerminatorKind::Call { func, args, .. } => {
                    inspect_operand(tcx, func, &mut callees);
                    for a in args {
                        inspect_operand(tcx, &a.node, &mut callees);
                    }
                }
                TerminatorKind::Assert { cond, .. }
                | TerminatorKind::SwitchInt { discr: cond, .. } => {
                    inspect_operand(tcx, cond, &mut callees);
                }
                TerminatorKind::Drop { place, .. } => {
                    let drop_ty = place.ty(&body.local_decls, tcx).ty;
                    record_ty(tcx, drop_ty, &mut callees);
                    let mut visited_adts = FxHashSet::default();
                    record_adt_drops(tcx, drop_ty, &mut callees, &mut visited_adts);
                }
                _ => {}
            }
        }
    }

    callees.into_iter().collect()
}

/// Collects test items in the local crate whose `DepGraph` node or transitive
/// callees are dirty (red or uncached), enabling zero-cost precision test filtering.
pub fn collect_dirty_tests<'tcx>(tcx: TyCtxt<'tcx>) -> Option<Vec<String>> {
    if std::env::var("CARGO_JIT_UPSTREAM_DIRTY").as_deref() == Ok("1") {
        rustc_jit_hooks::dep_tests().set_counts(0, 0);
        return None;
    }
    if !tcx.dep_graph.is_fully_enabled() {
        rustc_jit_hooks::dep_tests().set_counts(0, 0);
        return None;
    }

    let include_ignored = std::env::var("CARGO_JIT_INCLUDE_IGNORED").as_deref() == Ok("1");
    let mut test_paths: FxHashSet<String> = FxHashSet::default();
    let mut red_defs: FxHashSet<DefId> = FxHashSet::default();
    let mut all_owners: Vec<DefId> = Vec::new();

    for local_def_id in tcx.hir_body_owners() {
        let def_id = local_def_id.to_def_id();
        all_owners.push(def_id);

        let (is_test, is_ignored) = is_test_fn(tcx, def_id);
        if is_test && (!is_ignored || include_ignored) {
            test_paths.insert(tcx.def_path_str(def_id));
        }

        let root_id = tcx.typeck_root_def_id_local(local_def_id);
        let hir_node = DepNode::construct(tcx, DepKind::hir_owner, &root_id);
        let hir_green = tcx.dep_graph.try_mark_green(tcx, &hir_node).is_some();
        let mir_green = if tcx.def_kind(def_id).is_fn_like() {
            let opt_node = DepNode::construct(tcx, DepKind::optimized_mir, &def_id);
            tcx.dep_graph.try_mark_green(tcx, &opt_node).is_some()
        } else if matches!(tcx.def_kind(def_id), DefKind::Static { .. }) {
            let static_node = DepNode::construct(tcx, DepKind::eval_static_initializer, &def_id);
            tcx.dep_graph.try_mark_green(tcx, &static_node).is_some()
        } else if matches!(tcx.def_kind(def_id), DefKind::Const | DefKind::AssocConst) {
            if tcx.is_trivial_const(local_def_id) {
                true
            } else {
                let ctfe_node = DepNode::construct(tcx, DepKind::mir_for_ctfe, &def_id);
                tcx.dep_graph.try_mark_green(tcx, &ctfe_node).is_some()
            }
        } else {
            true
        };
        if !hir_green || !mir_green {
            red_defs.insert(def_id);
        }
    }

    let total_tests = test_paths.len();
    if red_defs.is_empty() {
        rustc_jit_hooks::dep_tests().set_counts(total_tests, total_tests);
        return Some(Vec::new());
    }
    if red_defs.len() == all_owners.len() {
        rustc_jit_hooks::dep_tests().set_counts(total_tests, 0);
        return None;
    }

    let crate_key = format!(
        "{}:{:?}:{}",
        tcx.crate_name(rustc_hir::def_id::LOCAL_CRATE),
        tcx.stable_crate_id(rustc_hir::def_id::LOCAL_CRATE),
        tcx.sess.io.input.file_name(tcx.sess).prefer_local_unconditionally(),
    );
    let mut reverse_edges: FxHashMap<String, Vec<String>> = FxHashMap::default();
    let mut external_trait_impl_paths: FxHashSet<String> = FxHashSet::default();
    let mut live_owner_paths: FxHashSet<String> = FxHashSet::default();

    let has_test_filter =
        std::env::var("CARGO_JIT_TEST_FILTER").ok().is_some_and(|s| !s.is_empty());
    let mut bailed_early = false;
    rustc_jit_hooks::call_graph().with_crate_callees_mut(
        &crate_key,
        |cached_callees, _any_unsize| {
            if cached_callees.is_empty() && all_owners.len() > 2000 && has_test_filter {
                bailed_early = true;
                return;
            }
            for &def_id in &all_owners {
                let caller_path = tcx.def_path_str(def_id);
                live_owner_paths.insert(caller_path.clone());
                let callees = if !red_defs.contains(&def_id)
                    && let Some(hit) = cached_callees.get(&caller_path)
                {
                    hit
                } else {
                    let c = collect_local_callees(tcx, def_id);
                    cached_callees.entry(caller_path.clone()).insert_entry(c).into_mut()
                };
                for callee in callees.iter() {
                    reverse_edges.entry(callee.clone()).or_default().push(caller_path.clone());
                }
                if let Some(assoc) = tcx.opt_associated_item(def_id)
                    && matches!(assoc.container, AssocContainer::TraitImpl(_))
                {
                    if let Some(trait_item_id) = assoc.trait_item_def_id() {
                        if trait_item_id.is_local() {
                            reverse_edges
                                .entry(caller_path.clone())
                                .or_default()
                                .push(tcx.def_path_str(trait_item_id));
                        } else {
                            external_trait_impl_paths.insert(caller_path);
                        }
                    } else {
                        external_trait_impl_paths.insert(caller_path);
                    }
                }
            }
            cached_callees.retain(|k, _| live_owner_paths.contains(k));
        },
    );
    if bailed_early {
        rustc_jit_hooks::dep_tests().set_counts(total_tests, 0);
        return None;
    }

    // Reverse BFS from all red definitions to find all transitively affected tests.
    let mut visited: FxHashSet<String> = FxHashSet::default();
    let mut queue: VecDeque<String> = VecDeque::new();
    for red_id in red_defs {
        let p = tcx.def_path_str(red_id);
        if visited.insert(p.clone()) {
            queue.push_back(p);
        }
    }

    let mut dirty_tests = Vec::new();
    while let Some(node) = queue.pop_front() {
        if external_trait_impl_paths.contains(&node) {
            rustc_jit_hooks::dep_tests().set_counts(total_tests, 0);
            return None;
        }
        if test_paths.contains(&node) {
            dirty_tests.push(node.clone());
        }
        if let Some(callers) = reverse_edges.get(&node) {
            for caller in callers {
                if visited.insert(caller.clone()) {
                    queue.push_back(caller.clone());
                }
            }
        }
    }

    let skipped = total_tests.saturating_sub(dirty_tests.len());
    rustc_jit_hooks::dep_tests().set_counts(total_tests, skipped);
    Some(dirty_tests)
}
