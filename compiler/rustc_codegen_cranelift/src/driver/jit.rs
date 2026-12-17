//! The JIT driver uses [`cranelift_jit`] to JIT execute programs without writing any object
//! files, with contiguous arena memory, parallel Cranelift compilation,
//! function-level caching, cross-platform unwind registration, and resident
//! cached re-execution.

pub(crate) mod constants;
mod lowering;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use constants::Constants;
use cranelift_jit::{JITBuilder, JITModule};
use rustc_codegen_ssa::CrateInfo;
use rustc_codegen_ssa::base::{allocator_kind_for_codegen, allocator_shim_contents};
use rustc_middle::middle::codegen_fn_attrs::CodegenFnAttrFlags;
use rustc_middle::mono::MonoItem;
use rustc_session::Session;
use rustc_span::sym;
use rustc_structures::NativeLibKind;

use super::cargo_jit::{
    __cargo_jit_tls_get, ArenaJitMemoryProvider, ArenaSlabState, CachedCompiledFn,
    ResidentExecEntry, ResidentLibModule, ResidentTestEntry, compile_and_load_jit_global_asm,
    compile_batch, ensure_mega_cold_bundle_symbols, env_flag_enabled, env_nonempty_path,
    execute_main, execute_test_suite, fingerprint_clif_fn, is_purely_external_instance,
    is_sysroot_lib, jit_trace, register_cranelift_hooks, resident_dylib_cache,
    resolve_cached_relocs, try_convert_relocs,
};
use crate::base::CodegenedFunction;
use crate::debuginfo::TypeDebugContext;
use crate::prelude::*;
use crate::unwind_module::UnwindModule;

fn create_jit_module(
    tcx: TyCtxt<'_>,
    crate_info: &CrateInfo,
) -> (
    UnwindModule<JITModule>,
    Option<DebugContext>,
    Option<Arc<Mutex<ArenaSlabState>>>,
    Arc<dyn Fn(&str) -> Option<*const u8> + Send + Sync>,
    Arc<Mutex<rustc_data_structures::fx::FxHashSet<String>>>,
) {
    let isa = crate::build_isa(tcx.sess, true);
    let mut jit_builder = JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());
    crate::compiler_builtins::register_functions_for_jit(&mut jit_builder);
    jit_builder.symbol("__cargo_jit_tls_get", __cargo_jit_tls_get as *const u8);
    #[cfg(unix)]
    jit_builder.symbol("__cargo_jit_native_tls", super::cargo_jit::native_tls_get as *const u8);
    let (lookup_fn, local_misses) = dep_symbol_lookup_fn(tcx.sess, crate_info.clone());
    let lookup_for_jit = Arc::clone(&lookup_fn);
    jit_builder.symbol_lookup_fn(Box::new(move |sym| lookup_for_jit(sym)));

    let arena_mb: usize =
        std::env::var("CARGO_JIT_ARENA_MB").ok().and_then(|s| s.parse().ok()).unwrap_or(1024);
    let arena_state = match ArenaJitMemoryProvider::new(arena_mb.saturating_mul(1024 * 1024)) {
        Ok(provider) => {
            let st = Arc::clone(&provider.state);
            jit_builder.memory_provider(Box::new(provider));
            Some(st)
        }
        Err(_) => None,
    };

    let mut jit_module = UnwindModule::new(JITModule::new(jit_builder), false);

    let cx = if tcx.sess.opts.debuginfo == rustc_session::config::DebugInfo::None
        || tcx.sess.opts.unstable_opts.jit_lazy_debuginfo
    {
        None
    } else {
        DebugContext::new(tcx, jit_module.isa(), false, "dummy_cgu_name")
    };

    if let Some(kind) = allocator_kind_for_codegen(tcx) {
        crate::allocator::codegen(tcx, &mut jit_module, &allocator_shim_contents(tcx, kind));
    }

    (jit_module, cx, arena_state, lookup_fn, local_misses)
}

#[derive(Clone)]
struct CollectedTest {
    display_path: String,
    def_path: String,
    sym_name: String,
    should_panic: bool,
    expected_panic: Option<String>,
    ignored: bool,
}

fn extract_expected_panic(attrs: &[rustc_hir::Attribute]) -> (bool, Option<String>) {
    for attr in attrs {
        if let rustc_hir::Attribute::Parsed(rustc_attr_ir::AttributeKind::ShouldPanic { reason }) =
            attr
        {
            return (true, reason.map(|s| s.as_str().to_owned()));
        }
        if attr.has_name(sym::should_panic) {
            if let Some(s) = attr.value_str() {
                return (true, Some(s.as_str().to_owned()));
            }
            if let Some(items) = attr.meta_item_list() {
                for item in items {
                    if item.has_name(sym::expected)
                        && let Some(s) = item.value_str()
                    {
                        return (true, Some(s.as_str().to_owned()));
                    }
                }
            }
            return (true, None);
        }
    }
    (false, None)
}

struct LoweredFnSlot {
    codegened: CodegenedFunction,
    clif_hash: u128,
    anonymous: Vec<cranelift_module::DataId>,
    constants: Option<(u128, Arc<Constants>)>,
    raw: Option<super::cargo_jit::CompiledParallelItem>,
    cached_hit: Option<Arc<CachedCompiledFn>>,
    dbg_loc: Option<(String, String, u32, u32)>,
}

fn define_cached(
    tcx: TyCtxt<'_>,
    jit_module: &mut UnwindModule<JITModule>,
    func_id: cranelift_module::FuncId,
    symbol: &str,
    cached: &CachedCompiledFn,
    anonymous: &[cranelift_module::DataId],
) -> usize {
    let code_len = cached.code.len();
    let relocs = resolve_cached_relocs(&cached.relocs, jit_module, func_id, anonymous);
    if let Err(e) =
        jit_module.define_function_bytes(func_id, cached.alignment, &cached.code, &relocs)
    {
        tcx.dcx().fatal(format!("failed to define cached function `{}`: {e:?}", symbol));
    }
    if let Some(ref uw) = cached.unwind_info {
        jit_module.add_unwind_info(func_id, code_len as u32, uw.clone(), &cached.call_sites);
    }
    code_len
}

// Only reuse a previous product when rustc proved its tracked inputs green.
// Local calls require a current declaration. External calls can restore their
// imported signature. Anonymous references need a matching constant graph.
fn green_product(
    tcx: TyCtxt<'_>,
    module: &cranelift_module::ModuleDeclarations,
    name: &str,
    hash: u128,
    isa_key: u128,
) -> Option<(cranelift_module::FuncId, Arc<CachedCompiledFn>, Option<Arc<Constants>>)> {
    use cranelift_module::FuncOrDataId::Func;

    use super::cargo_jit::CachedRelocTarget;
    let Func(id) = module.get_name(name)? else { return None };
    let (product, constants) = {
        let cache = resident_dylib_cache().lock().ok()?;
        let constants = cache.fn_cache.constants.get(&hash).cloned();
        let key = constants.as_ref().map_or(hash, |graph| graph.code_key);
        (cache.fn_cache.get(key)?, constants)
    };
    if constants.as_ref().is_some_and(|graph| !graph.locations.current(tcx))
        || product.isa_key != isa_key
        || !product.relocs.iter().all(|reloc| match &reloc.target {
            CachedRelocTarget::Func { name, import } => match module.get_name(name) {
                Some(Func(id)) => {
                    let decl = module.get_function_decl(id);
                    match import {
                        Some(sig) => decl.linkage == Linkage::Import && decl.signature == **sig,
                        None => decl.linkage != Linkage::Import,
                    }
                }
                None => import.is_some(),
                _ => false,
            },
            CachedRelocTarget::Data { .. } => false,
            CachedRelocTarget::AnonymousData(_) => constants.is_some(),
            CachedRelocTarget::LocalOffset(_) => true,
            CachedRelocTarget::LibCall(_) | CachedRelocTarget::KnownSymbol(_) => true,
        })
    {
        return None;
    }
    Some((id, product, constants))
}

pub(crate) fn run_jit(
    tcx: TyCtxt<'_>,
    target_cpu: String,
    jit_args: Vec<String>,
    first_codegen: bool,
) -> Option<i32> {
    let backend_start = std::time::Instant::now();
    register_cranelift_hooks();

    let emit_lib_mode = env_flag_enabled("CARGO_JIT_EMIT_LIB");
    let test_mode = env_flag_enabled("CARGO_JIT_TEST_MODE");

    if !emit_lib_mode
        && !test_mode
        && !tcx.crate_types().contains(&rustc_structures::CrateType::Executable)
    {
        tcx.dcx().fatal("can't jit non-executable crate");
    }

    let output_filenames = tcx.output_filenames(());
    let crate_info = CrateInfo::new(tcx, target_cpu);
    let should_write_ir = crate::pretty_clif::should_write_ir(tcx.sess);
    let collect_start = std::time::Instant::now();
    let mono_items = if test_mode && env_flag_enabled("CARGO_JIT_RESIDENT") {
        let collected = rustc_monomorphize::collect_crate_mono_items_for_jit(tcx);
        collected
            .into_iter()
            .map(|m| {
                (
                    m,
                    rustc_middle::mono::MonoItemData {
                        linkage: rustc_attr_ir::Linkage::External,
                        visibility: rustc_middle::mono::Visibility::Default,
                        inlined: false,
                        size_estimate: 0,
                    },
                )
            })
            .collect::<FxHashMap<_, _>>()
            .into_iter()
            .collect::<Vec<(_, _)>>()
    } else {
        let cgus = tcx.collect_and_partition_mono_items(()).codegen_units;
        cgus.iter()
            .map(|cgu| cgu.items_in_deterministic_order(tcx).into_iter())
            .flatten()
            .collect::<FxHashMap<_, _>>()
            .into_iter()
            .collect::<Vec<(_, _)>>()
    };

    let mono_items_set: rustc_data_structures::fx::FxHashSet<MonoItem<'_>> =
        mono_items.iter().map(|(m, _)| *m).collect();
    let mut test_entries: Vec<CollectedTest> = Vec::new();
    let mut ignored_count = 0usize;
    let mut extra_test_items: Vec<(MonoItem<'_>, rustc_middle::mono::MonoItemData)> = Vec::new();
    let mut used_dirty_filter = false;

    if test_mode {
        let dirty_set: Option<rustc_data_structures::fx::FxHashSet<String>> =
            if std::env::var("CARGO_JIT_PRECISION_DEPGRAPH").as_deref() == Ok("1") {
                rustc_jit_hooks::dep_tests()
                    .take_dirty_tests()
                    .map(|list| list.into_iter().collect())
            } else {
                None
            };
        used_dirty_filter = dirty_set.is_some();
        let filter = std::env::var("CARGO_JIT_TEST_FILTER").ok().filter(|s| !s.is_empty());
        let test_args: Vec<String> = std::env::var("CARGO_JIT_TEST_ARGS")
            .unwrap_or_default()
            .split('\n')
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect();
        let run_ignored_only = test_args.iter().any(|a| a == "--ignored");
        let include_ignored = test_args.iter().any(|a| a == "--include-ignored" || a == "--list");
        let exact = test_args.iter().any(|a| a == "--exact");

        for local_def_id in tcx.hir_body_owners() {
            let def_id = local_def_id.to_def_id();
            #[allow(deprecated)]
            let attrs = tcx.get_all_attrs(def_id);
            let mut marker_name: Option<String> = None;
            let mut is_test = false;
            for a in attrs {
                if let rustc_hir::Attribute::Parsed(
                    rustc_attr_ir::AttributeKind::RustcTestMarker(sym_name),
                ) = a
                {
                    is_test = true;
                    marker_name = Some(sym_name.as_str().to_owned());
                    break;
                }
                if a.has_name(sym::test) {
                    is_test = true;
                }
            }
            if !is_test {
                continue;
            }
            let def_path = tcx.def_path_str(def_id);
            let display_path = marker_name.unwrap_or_else(|| def_path.clone());
            let ignored = attrs.iter().any(|a| {
                a.has_name(sym::ignore)
                    || matches!(
                        a,
                        rustc_hir::Attribute::Parsed(rustc_attr_ir::AttributeKind::Ignore { .. })
                    )
            });
            if let Some(ref f) = filter {
                let matches = if exact { &display_path == f } else { display_path.contains(f) };
                if !matches {
                    continue;
                }
            }
            if let Some(ref dirty) = dirty_set
                && !dirty.contains(&def_path)
            {
                continue;
            }
            if ignored && !run_ignored_only && !include_ignored {
                ignored_count += 1;
                continue;
            }
            if run_ignored_only && !ignored {
                continue;
            }
            let sig = tcx.fn_sig(def_id).instantiate_identity().skip_binder();
            if !sig.inputs().is_empty() || !sig.output().is_unit() {
                tcx.dcx().fatal(format!("invalid resident test thunk for {display_path}"));
            }
            let (should_panic, expected_panic) = extract_expected_panic(attrs);
            let instance = ty::Instance::mono(tcx, def_id);
            let sym_name = tcx.symbol_name(instance).name.to_string();
            let mono_item = MonoItem::Fn(instance);
            if !mono_items_set.contains(&mono_item) {
                extra_test_items.push((
                    mono_item,
                    rustc_middle::mono::MonoItemData {
                        linkage: rustc_attr_ir::Linkage::External,
                        visibility: rustc_middle::mono::Visibility::Default,
                        inlined: false,
                        size_estimate: 0,
                    },
                ));
            }
            test_entries.push(CollectedTest {
                display_path,
                def_path,
                sym_name,
                should_panic,
                expected_panic,
                ignored,
            });
        }
    }

    let mut all_items = mono_items;
    all_items.extend(extra_test_items);
    let trace_path = env_nonempty_path("CARGO_JIT_TRACE");
    let mono_us = collect_start.elapsed().as_micros();
    let wait = std::time::Instant::now();
    if rustc_jit_hooks::preparation_cancelled() {
        return Some(1);
    }
    if !rustc_jit_hooks::wait_for_bundle() {
        tcx.dcx().fatal("cold dependency link failed before JIT code generation");
    }
    let bundle_wait_us = wait.elapsed().as_micros();
    let (mut jit_module, mut debug_context, arena_state, lookup_fn, local_misses) =
        create_jit_module(tcx, &crate_info);
    let mut cached_context = Context::new();

    jit_trace(
        trace_path.as_deref(),
        &format!(
            "backend pid={} setup_us={} mono_and_tests_us={} bundle_wait_us={bundle_wait_us}",
            std::process::id(),
            backend_start.elapsed().as_micros().saturating_sub(mono_us + bundle_wait_us),
            mono_us
        ),
    );
    let t_run = std::time::Instant::now();
    jit_trace(
        trace_path.as_deref(),
        &format!("start_run_jit mono_items={} tests={}", all_items.len(), test_entries.len()),
    );

    if test_mode && test_entries.is_empty() {
        // An edit can remove the last test. Never leave a previous entry
        // reachable when the daemon records the new source generation.
        if let Ok(cache_key) = std::env::var("CARGO_JIT_CACHE_KEY")
            && !cache_key.is_empty()
            && let Ok(mut cache) = resident_dylib_cache().lock()
        {
            cache.resident_exec_cache.remove(&cache_key);
        }
        rustc_jit_hooks::mem_rmeta().set_compile_succeeded(true);
        println!("\nrunning 0 tests\n");
        println!(
            "\ntest result: ok. 0 passed; 0 failed; {ignored_count} ignored; 0 measured; 0 filtered out; finished in 0.00s\n"
        );
        if env_flag_enabled("CARGO_JIT_RESIDENT") {
            return Some(0);
        }
        std::process::exit(0);
    }

    if !emit_lib_mode && let Ok(mut cache) = resident_dylib_cache().lock() {
        let local_krate = tcx.crate_name(LOCAL_CRATE).to_string();
        let depends_on_local_lib = crate_info
            .used_crates
            .iter()
            .any(|&c| crate_info.crate_name[&c].as_str() == local_krate);
        if !depends_on_local_lib {
            if let Some(old_mod) = cache.resident_lib_modules.remove(&local_krate) {
                cache.resident_exec_cache.clear();
                for old_sym in old_mod.symbols {
                    cache.resident_jit_symbols.remove(&old_sym);
                }
            }
            cache.resident_jit_crates.remove(&local_krate);
        }
        if !cache.resident_jit_symbols.is_empty() {
            all_items.retain(|(mono_item, _)| match *mono_item {
                MonoItem::Fn(inst) if is_purely_external_instance(inst) => {
                    !cache.resident_jit_symbols.contains_key(&*tcx.symbol_name(inst).name)
                }
                _ => true,
            });
        }
    }

    let lazy_dbg = tcx.sess.opts.unstable_opts.jit_lazy_debuginfo;
    let can_use_fn_cache = !should_write_ir && debug_context.is_none();
    let mut all_global_asm = String::new();
    let mut lowered_slots: Vec<LoweredFnSlot> = Vec::new();
    let mut type_dbg = TypeDebugContext::default();

    let mut fn_code_sizes: Vec<(
        cranelift_module::FuncId,
        usize,
        Option<(String, String, u32, u32)>,
    )> = Vec::with_capacity(all_items.len());

    let isa_key = super::cargo_jit::fingerprint_isa(&jit_module);
    let track = first_codegen
        && can_use_fn_cache
        && tcx.dep_graph.is_fully_enabled()
        && env_flag_enabled("CARGO_JIT_RESIDENT");
    let mut green_hits = 0;
    let mut replayed = 0;
    // Stage 1: validate, lower and compile disjoint batches, then rebase IDs.
    tcx.sess.time("codegen mono items", || {
        // Warm declaration queries on rustc's bounded
        // pool. The module stays on its owner thread so IDs remain deterministic.
        // Lowering reads the queries again inside each tracked task.
        let prewarm = std::time::Instant::now();
        let proofs: Vec<_> = if track {
            rustc_data_structures::sync::par_map(all_items.iter().map(|(item, _)| *item), |item| {
                use rustc_middle::ty::layout::FnAbiOf;
                let MonoItem::Fn(instance) = item else { return None };
                let _ = tcx.symbol_name(instance);
                let _ =
                    FullyMonomorphizedLayoutCx(tcx).fn_abi_of_instance(instance, ty::List::empty());
                let node = item.codegen_dep_node(tcx);
                Some(node)
            })
        } else {
            Vec::new()
        };
        let prewarm_us = prewarm.elapsed().as_micros();
        super::predefine_mono_items(tcx, &mut jit_module, &all_items);
        jit_trace(
            trace_path.as_deref(),
            &format!(
                "prewarm_us={prewarm_us} declare_us={}",
                prewarm.elapsed().as_micros().saturating_sub(prewarm_us)
            ),
        );
        let mut jobs = Vec::new();
        for (idx, (mono_item, _)) in all_items.iter().enumerate() {
            match *mono_item {
                MonoItem::Fn(inst) => {
                    if tcx
                        .codegen_instance_attrs(inst.def)
                        .flags
                        .contains(CodegenFnAttrFlags::NAKED)
                    {
                        tcx.dcx().span_fatal(
                            tcx.def_span(inst.def_id()),
                            "Naked asm is not supported in JIT mode",
                        );
                    }
                    let dbg_loc = if lazy_dbg {
                        let span = tcx.def_span(inst.def_id());
                        let loc = tcx.sess.source_map().lookup_char_pos(span.lo());
                        Some((
                            tcx.symbol_name(inst).name.to_string(),
                            format!("{:?}", loc.file.name),
                            loc.line as u32,
                            loc.col_display as u32,
                        ))
                    } else {
                        None
                    };
                    let proof = proofs.get(idx).copied().flatten();
                    if can_use_fn_cache {
                        jobs.push(lowering::Job { instance: inst, node: proof, dbg_loc });
                    } else {
                        let codegened = crate::base::codegen_fn(
                            tcx,
                            sym::dummy_cgu_name,
                            debug_context.as_mut(),
                            &mut type_dbg,
                            Function::new(),
                            &mut jit_module,
                            inst,
                        );
                        lowered_slots.push(LoweredFnSlot {
                            codegened,
                            clif_hash: 0,
                            anonymous: Vec::new(),
                            constants: None,
                            cached_hit: None,
                            raw: None,
                            dbg_loc,
                        });
                    }
                }
                MonoItem::Static(def_id) => {
                    crate::constant::codegen_static(tcx, &mut jit_module, def_id);
                }
                MonoItem::GlobalAsm(item_id) => {
                    rustc_codegen_ssa::base::codegen_global_asm(
                        &mut crate::global_asm::GlobalAsmContext {
                            tcx,
                            global_asm: &mut all_global_asm,
                        },
                        item_id,
                    );
                }
            }
        }
        let greens = lowering::lower(tcx, &mut jit_module, jobs, isa_key, &mut lowered_slots);
        if rustc_jit_hooks::preparation_cancelled() {
            return;
        }
        for (id, name, cached, constants, dbg_loc) in greens {
            let bindings = if let Some(graph) = constants {
                replayed += 1;
                graph
                    .instantiate(&mut jit_module)
                    .unwrap_or_else(|e| tcx.dcx().fatal(format!("JIT constants for {name}: {e}")))
            } else {
                Vec::new()
            };
            let len = define_cached(tcx, &mut jit_module, id, &name, &cached, &bindings);
            fn_code_sizes.push((id, len, dbg_loc));
            green_hits += 1;
        }
    });

    if rustc_jit_hooks::preparation_cancelled() {
        return Some(1);
    }
    if !emit_lib_mode && !test_mode {
        crate::main_shim::maybe_create_entry_wrapper(tcx, &mut jit_module, true, true);
    }

    tcx.dcx().abort_if_errors();
    jit_trace(
        trace_path.as_deref(),
        &format!(
            "stage1_lower_done slots={} green_hits={green_hits} replayed={replayed} ms={}",
            lowered_slots.len(),
            t_run.elapsed().as_millis()
        ),
    );

    // Stage 2. A machine-code shape can be shared even on a cold build.
    // Share only symbolic relocations: each duplicate binds its own constants.
    let mut misses = Vec::new();
    let mut compiled = Vec::new();
    let mut rebound = 0;
    let mut primary = FxHashMap::default();
    for (idx, slot) in lowered_slots.iter_mut().enumerate() {
        if let Some(mut item) = slot.raw.take() {
            primary.insert(slot.clif_hash, idx);
            item.index = idx;
            compiled.push(item);
        } else if slot.cached_hit.is_some() {
            rebound += usize::from(!slot.anonymous.is_empty());
        }
    }

    let compile = |indices: &[usize], slots: &mut [LoweredFnSlot]| {
        let mut work: Vec<_> = indices
            .iter()
            .map(|&idx| {
                let item = &mut slots[idx].codegened;
                (idx, std::mem::replace(&mut item.func, Function::new()), item.func_id)
            })
            .collect();
        compile_batch(jit_module.isa(), &mut work).unwrap_or_else(|(idx, message)| {
            tcx.dcx().fatal(format!(
                "cranelift compile failed for `{}`: {message}",
                slots[idx].codegened.symbol_name
            ))
        })
    };

    let mut products = FxHashMap::default();
    for c in &compiled {
        let slot = &lowered_slots[c.index];
        if let Some(relocs) =
            try_convert_relocs(&c.relocs, &jit_module, slot.codegened.func_id, &slot.anonymous)
        {
            products.insert(
                c.index,
                Arc::new(CachedCompiledFn {
                    isa_key,
                    alignment: c.alignment,
                    code: Arc::clone(&c.code),
                    relocs,
                    unwind_info: c.unwind_info.clone(),
                    call_sites: c.call_sites.clone(),
                }),
            );
        }
    }

    let mut shared = 0;
    for (idx, slot) in lowered_slots.iter_mut().enumerate() {
        if !can_use_fn_cache
            || slot.cached_hit.is_some()
            || primary.get(&slot.clif_hash) == Some(&idx)
        {
            continue;
        }
        let first = primary[&slot.clif_hash];
        if let Some(product) = products.get(&first) {
            slot.cached_hit = Some(Arc::clone(product));
            shared += 1;
        } else {
            // Unrepresentable relocations belong to one function only.
            misses.push(idx);
        }
    }
    if !misses.is_empty() {
        compiled.extend(compile(&misses, &mut lowered_slots));
        compiled.sort_unstable_by_key(|item| item.index);
    }
    if can_use_fn_cache && let Ok(mut cache) = resident_dylib_cache().lock() {
        for (idx, product) in products {
            cache.fn_cache.insert(lowered_slots[idx].clif_hash, product);
        }
        for slot in &mut lowered_slots {
            if let Some((key, graph)) = slot.constants.take() {
                cache.fn_cache.insert_constants(key, graph);
            }
        }
    }
    jit_trace(
        trace_path.as_deref(),
        &format!(
            "stage2_compile_done misses={} rebound={rebound} shared={shared} ms={}",
            compiled.len(),
            t_run.elapsed().as_millis()
        ),
    );

    // Stage 3. par_map preserves input order. Consume each raw result once.
    let mut compiled = compiled.into_iter().peekable();
    for (idx, slot) in lowered_slots.into_iter().enumerate() {
        let func_id = slot.codegened.func_id;
        let code_len: usize;
        if let Some(cached) = slot.cached_hit {
            all_global_asm.push_str(&slot.codegened.inline_asm);
            code_len = define_cached(
                tcx,
                &mut jit_module,
                func_id,
                &slot.codegened.symbol_name,
                &cached,
                &slot.anonymous,
            );
        } else if let Some(raw) = compiled.next_if(|item| item.index == idx) {
            all_global_asm.push_str(&slot.codegened.inline_asm);
            code_len = raw.code.len();
            if let Err(e) =
                jit_module.define_function_bytes(func_id, raw.alignment, &raw.code, &raw.relocs)
            {
                tcx.dcx().fatal(format!(
                    "failed to define compiled function `{}`: {e:?}",
                    slot.codegened.symbol_name
                ));
            }
            if let Some(uw) = raw.unwind_info {
                jit_module.add_unwind_info(func_id, code_len as u32, uw, &raw.call_sites);
            }
        } else {
            if slot.codegened.func.layout.entry_block().is_none() {
                tcx.dcx().fatal(format!(
                    "internal error: missing compiled code for `{}`",
                    slot.codegened.symbol_name
                ));
            }
            code_len = slot.codegened.func.layout.blocks().count().max(1) * 16;
            crate::base::compile_fn(
                &tcx.prof,
                tcx.dcx(),
                output_filenames,
                should_write_ir,
                &mut cached_context,
                &mut jit_module,
                debug_context.as_mut(),
                &mut all_global_asm,
                slot.codegened,
            );
        }
        fn_code_sizes.push((func_id, code_len, slot.dbg_loc));
    }
    jit_trace(
        trace_path.as_deref(),
        &format!("stage3_define_done ms={}", t_run.elapsed().as_millis()),
    );

    if !all_global_asm.is_empty() {
        compile_and_load_jit_global_asm(tcx, &all_global_asm);
    }

    if let Some(spec_path) = env_nonempty_path("CARGO_JIT_MEGA_COLD_SPEC") {
        let mut imported_syms: Vec<String> = Vec::new();
        {
            let decls = jit_module.declarations();
            for (_fid, decl) in decls.get_functions() {
                if decl.linkage == Linkage::Import
                    && let Some(ref name) = decl.name
                {
                    imported_syms.push(name.clone());
                }
            }
            for (_did, decl) in decls.get_data_objects() {
                if decl.linkage == Linkage::Import
                    && let Some(ref name) = decl.name
                {
                    imported_syms.push(name.clone());
                }
            }
        }
        match ensure_mega_cold_bundle_symbols(&spec_path, &imported_syms, &|s| {
            lookup_fn(s).is_some()
        }) {
            Ok(_) => {
                if let Ok(mut m) = local_misses.lock() {
                    m.clear();
                }
            }
            Err(e) => {
                if let Ok(mut m) = local_misses.lock() {
                    m.clear();
                }
                tcx.dcx().fatal(format!("failed to build mega cold bundle: {e}"));
            }
        }
        jit_trace(
            trace_path.as_deref(),
            &format!("mega_cold_done ms={}", t_run.elapsed().as_millis()),
        );
    }

    let (jit_module, unwind_reg) = jit_module.finalize_definitions(arena_state.as_ref());
    jit_trace(trace_path.as_deref(), &format!("finalize_done ms={}", t_run.elapsed().as_millis()));
    rustc_jit_hooks::mem_rmeta().set_compile_succeeded(true);

    if lazy_dbg {
        let dbg_table = rustc_jit_hooks::lazy_debuginfo();
        for (func_id, code_len, dbg_loc) in fn_code_sizes {
            if let Some((sym, file, line, col)) = dbg_loc {
                let start = jit_module.get_finalized_function(func_id) as usize;
                let entry =
                    rustc_jit_hooks::PcSpanEntry { func_symbol: sym, offset: 0, file, line, col };
                dbg_table.record_span(entry.clone());
                dbg_table.record_pc_range(start, start.saturating_add(code_len), entry);
            }
        }
        dbg_table.finalize_pc_ranges();
    }

    if emit_lib_mode {
        let krate_name = tcx.crate_name(LOCAL_CRATE).to_string();
        if let Ok(mut cache) = resident_dylib_cache().lock() {
            if let Some(old_mod) = cache.resident_lib_modules.remove(&krate_name) {
                cache.resident_exec_cache.clear();
                for old_sym in &old_mod.symbols {
                    cache.resident_jit_symbols.remove(old_sym);
                }
                drop(old_mod);
            }
            cache.resident_jit_crates.insert(krate_name.clone());
            let mut new_symbols = Vec::new();
            for (mono_item, _) in &all_items {
                match *mono_item {
                    MonoItem::Fn(inst) => {
                        let sym_name = tcx.symbol_name(inst).name;
                        if let Some(cranelift_module::FuncOrDataId::Func(func_id)) =
                            jit_module.get_name(&*sym_name)
                        {
                            let ptr = jit_module.get_finalized_function(func_id);
                            let owned = (&*sym_name).to_owned();
                            cache.resident_jit_symbols.insert(owned.clone(), ptr as usize);
                            new_symbols.push(owned);
                        }
                    }
                    MonoItem::Static(def_id) => {
                        let sym_name = tcx.symbol_name(ty::Instance::mono(tcx, def_id)).name;
                        if let Some(cranelift_module::FuncOrDataId::Data(data_id)) =
                            jit_module.get_name(&*sym_name)
                        {
                            let (ptr, _) = jit_module.get_finalized_data(data_id);
                            let owned = (&*sym_name).to_owned();
                            cache.resident_jit_symbols.insert(owned.clone(), ptr as usize);
                            new_symbols.push(owned);
                        }
                    }
                    MonoItem::GlobalAsm(_) => {}
                }
            }
            cache.resident_lib_modules.insert(
                krate_name,
                ResidentLibModule {
                    _module: jit_module,
                    _unwind: unwind_reg,
                    _arena: arena_state,
                    symbols: new_symbols,
                },
            );
        }
        let code = if tcx.sess.dcx().has_errors().is_some() { 1 } else { 0 };
        if std::env::var_os("CARGO_JIT_RESIDENT").is_some() {
            return Some(code);
        }
        std::process::exit(code);
    }

    let cache_key_env = std::env::var("CARGO_JIT_CACHE_KEY").ok().filter(|s| !s.is_empty());
    let need_snapshot = cache_key_env.is_some() && !used_dirty_filter;
    let writable_snapshot = if need_snapshot {
        arena_state
            .as_ref()
            .and_then(|st| st.lock().ok().map(|g| g.snapshot_writable_data()))
            .unwrap_or_else(|| super::cargo_jit::WritableDataSnapshot { slabs: Vec::new() })
    } else {
        super::cargo_jit::WritableDataSnapshot { slabs: Vec::new() }
    };

    if test_mode {
        let resolved_tests: Vec<ResidentTestEntry> = test_entries
            .iter()
            .map(|t| {
                let ptr_opt = if let Some(cranelift_module::FuncOrDataId::Func(func_id)) =
                    jit_module.get_name(&t.sym_name)
                {
                    Some(jit_module.get_finalized_function(func_id))
                } else {
                    resident_dylib_cache().lock().ok().and_then(|c| {
                        c.resident_jit_symbols.get(&t.sym_name).map(|&a| a as *const u8)
                    })
                };
                let ptr = ptr_opt.unwrap_or_else(|| {
                    tcx.dcx().fatal(format!("missing compiled test {}", t.display_path))
                });
                ResidentTestEntry {
                    path: t.display_path.clone(),
                    def_path: t.def_path.clone(),
                    ptr: ptr as usize,
                    should_panic: t.should_panic,
                    expected_panic: t.expected_panic.clone(),
                    ignored: t.ignored,
                }
            })
            .collect();

        let test_args_exec: Vec<String> = std::env::var("CARGO_JIT_TEST_ARGS")
            .unwrap_or_default()
            .split('\n')
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect();
        let code = if tcx.sess.dcx().has_errors().is_some() {
            1
        } else if tcx.sess.opts.unstable_opts.jit_prepare_only {
            0
        } else {
            execute_test_suite(&resolved_tests, ignored_count, None, &test_args_exec, None)
        };
        let has_errors = tcx.sess.dcx().has_errors().is_some();
        jit_trace(
            trace_path.as_deref(),
            &format!("exec_tests_done code={code} ms={}", t_run.elapsed().as_millis()),
        );

        if let Some(ref cache_key) = cache_key_env
            && let Ok(mut cache) = resident_dylib_cache().lock()
        {
            if used_dirty_filter || has_errors {
                cache.resident_exec_cache.remove(cache_key);
            } else {
                cache.resident_exec_cache.insert(
                    cache_key.clone(),
                    Arc::new(ResidentExecEntry {
                        _module: Mutex::new(jit_module),
                        _unwind: unwind_reg,
                        _arena: arena_state,
                        writable_snapshot,
                        crate_name: tcx.crate_name(LOCAL_CRATE).to_string(),
                        entry_main: None,
                        test_entries: resolved_tests,
                        ignored_count,
                    }),
                );
            }
        }

        if env_flag_enabled("CARGO_JIT_RESIDENT") {
            return Some(code);
        }
        std::process::exit(code);
    }

    if std::env::var_os("CARGO_JIT_QUIET").is_none() {
        println!(
            "Rustc codegen cranelift will JIT run the executable, because -Cllvm-args=mode=jit was passed"
        );
    }

    let start_sig = Signature {
        params: vec![
            AbiParam::new(jit_module.target_config().pointer_type()),
            AbiParam::new(jit_module.target_config().pointer_type()),
        ],
        returns: vec![AbiParam::new(jit_module.target_config().pointer_type() /*isize*/)],
        call_conv: jit_module.target_config().default_call_conv,
    };
    let mut jit_module_mut = jit_module;
    let start_func_id =
        jit_module_mut.declare_function("main", Linkage::Import, &start_sig).unwrap();
    let finalized_start: *const u8 = jit_module_mut.get_finalized_function(start_func_id);
    let crate_name = tcx.crate_name(LOCAL_CRATE).to_string();

    let effective_jit_args: Vec<String> = std::env::var("CARGO_JIT_RUN_ARGS")
        .ok()
        .filter(|s| !s.is_empty())
        .map(|s| s.split('\n').filter(|a| !a.is_empty()).map(str::to_owned).collect())
        .unwrap_or(jit_args);
    let finalized_addr = finalized_start as usize;
    let ret = if tcx.sess.dcx().has_errors().is_some() {
        1
    } else if tcx.sess.opts.unstable_opts.jit_prepare_only {
        0
    } else {
        execute_main(finalized_addr as *const u8, &crate_name, &effective_jit_args)
    };

    if tcx.sess.dcx().has_errors().is_none()
        && let Ok(cache_key) = std::env::var("CARGO_JIT_CACHE_KEY")
        && !cache_key.is_empty()
        && let Ok(mut cache) = resident_dylib_cache().lock()
    {
        cache.resident_exec_cache.insert(
            cache_key,
            Arc::new(ResidentExecEntry {
                _module: Mutex::new(jit_module_mut),
                _unwind: unwind_reg,
                _arena: arena_state,
                writable_snapshot,
                crate_name,
                entry_main: Some(finalized_start as usize),
                test_entries: Vec::new(),
                ignored_count: 0,
            }),
        );
    }

    if env_flag_enabled("CARGO_JIT_RESIDENT") {
        return Some(ret);
    }
    std::process::exit(ret);
}

fn dep_symbol_lookup_fn(
    sess: &Session,
    crate_info: CrateInfo,
) -> (
    Arc<dyn Fn(&str) -> Option<*const u8> + Send + Sync>,
    Arc<Mutex<rustc_data_structures::fx::FxHashSet<String>>>,
) {
    use rustc_middle::middle::dependency_format::Linkage;

    let mut dylib_paths = Vec::new();

    let data = crate_info
        .dependency_formats
        .get(&rustc_structures::CrateType::Executable)
        .or_else(|| crate_info.dependency_formats.get(&rustc_structures::CrateType::Dylib))
        .or_else(|| crate_info.dependency_formats.values().find(|v| !v.is_empty()));
    let resident_crates_snapshot: rustc_data_structures::fx::FxHashSet<String> =
        resident_dylib_cache().lock().map(|c| c.resident_jit_crates.clone()).unwrap_or_default();
    let cold_bundles_env: Vec<PathBuf> = std::env::var_os("CARGO_JIT_COLD_BUNDLES")
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.to_string_lossy().split('\n').filter(|p| !p.is_empty()).map(PathBuf::from).collect()
        })
        .unwrap_or_else(|| env_nonempty_path("CARGO_JIT_COLD_BUNDLE").into_iter().collect());
    let mega_spec_env = env_nonempty_path("CARGO_JIT_MEGA_COLD_SPEC");
    let active_mega_hash: Option<String> = mega_spec_env
        .as_ref()
        .and_then(|p| p.file_stem())
        .and_then(|s| s.to_str())
        .map(|s| s.strip_prefix("cold_mega_").unwrap_or(s).to_owned());
    let has_cold_bundle = !cold_bundles_env.is_empty() || mega_spec_env.is_some();

    if let Some(data) = data {
        for &cnum in crate_info.used_crates.iter().rev() {
            let Some(&linkage) = data.get(cnum) else {
                continue;
            };
            let src = &crate_info.used_crate_source[&cnum];
            match linkage {
                Linkage::NotLinked | Linkage::IncludedFromDylib => {}
                Linkage::Static => {
                    let name = crate_info.crate_name[&cnum];
                    if !has_cold_bundle && !resident_crates_snapshot.contains(name.as_str()) {
                        let mut diag =
                            sess.dcx().struct_err(format!("Can't load static lib {}", name));
                        diag.note("rustc_codegen_cranelift can only load dylibs in JIT mode.");
                        diag.emit();
                    }
                }
                Linkage::Dynamic => {
                    dylib_paths.push(src.dylib.as_ref().unwrap().clone());
                }
            }
        }
    } else {
        for &cnum in crate_info.used_crates.iter().rev() {
            if let Some(ref dylib_path) = crate_info.used_crate_source[&cnum].dylib {
                dylib_paths.push(dylib_path.clone());
            }
        }
        if dylib_paths.is_empty() {
            let sysroot_lib = sess
                .opts
                .sysroot
                .default
                .join("lib")
                .join("rustlib")
                .join(&sess.opts.target_triple.tuple())
                .join("lib");
            if let Ok(entries) = std::fs::read_dir(&sysroot_lib) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if let Some(name) = p.file_name().and_then(|n| n.to_str())
                        && (name.starts_with("std-") || name.starts_with("libstd-"))
                        && (name.ends_with(".dll")
                            || name.ends_with(".so")
                            || name.ends_with(".dylib"))
                    {
                        dylib_paths.push(p);
                    }
                }
            }
        }
    }

    let mut sysroot_libs = Vec::new();
    let mut bundle_libs = Vec::new();
    let mut native_libs = Vec::new();
    let mut hot_paths = Vec::new();
    if let Ok(mut cache) = resident_dylib_cache().lock() {
        for path in dylib_paths {
            if is_sysroot_lib(&path) {
                let lib = match cache.sysroot_libs.get(&path) {
                    Some(existing) => existing.clone(),
                    None => {
                        let loaded =
                            unsafe { libloading::Library::new(&path) }.unwrap_or_else(|e| {
                                sess.dcx().fatal(format!(
                                    "failed to load sysroot library `{}`: {e}",
                                    path.display()
                                ));
                            });
                        let arc = std::sync::Arc::new(loaded);
                        cache.sysroot_libs.insert(path, arc.clone());
                        arc
                    }
                };
                sysroot_libs.push(lib);
            } else {
                hot_paths.push(path);
            }
        }
        #[cfg(windows)]
        {
            for sys_dll in [
                "kernel32.dll",
                "ntdll.dll",
                "ws2_32.dll",
                "bcrypt.dll",
                "advapi32.dll",
                "user32.dll",
                "shell32.dll",
                "ole32.dll",
                "ucrtbase.dll",
                "msvcrt.dll",
            ] {
                let p = PathBuf::from(sys_dll);
                if let Some(lib) = cache.sysroot_libs.get(&p).cloned().or_else(|| {
                    unsafe { libloading::Library::new(sys_dll) }.ok().map(|l| {
                        let arc = std::sync::Arc::new(l);
                        cache.sysroot_libs.insert(p, arc.clone());
                        arc
                    })
                }) {
                    sysroot_libs.push(lib);
                }
            }
        }
        for bundle in &cold_bundles_env {
            if let Some(lib) = cache.pinned_cold_libs.get(bundle).cloned() {
                bundle_libs.push(lib);
            } else if let Ok(l) = unsafe { libloading::Library::new(bundle) } {
                let arc = std::sync::Arc::new(l);
                cache.pinned_cold_libs.insert(bundle.clone(), arc.clone());
                bundle_libs.push(arc);
            }
        }
        for lib_spec in &crate_info.used_libraries {
            let name = lib_spec.name.as_str();
            let mut candidates: Vec<PathBuf> = Vec::new();
            if matches!(lib_spec.kind, NativeLibKind::Dylib { .. } | NativeLibKind::Unspecified) {
                let dll_name = if cfg!(windows) {
                    format!("{name}.dll")
                } else if cfg!(target_os = "macos") {
                    format!("lib{name}.dylib")
                } else {
                    format!("lib{name}.so")
                };
                for sp in &sess.opts.search_paths {
                    candidates.push(sp.dir.join(&dll_name));
                }
                candidates.push(PathBuf::from(&dll_name));
            } else if cfg!(target_os = "macos")
                && matches!(lib_spec.kind, NativeLibKind::Framework { .. })
            {
                for sp in &sess.opts.search_paths {
                    candidates.push(sp.dir.join(format!("{name}.framework")).join(name));
                }
                candidates.push(PathBuf::from(format!(
                    "/System/Library/Frameworks/{name}.framework/{name}"
                )));
                candidates
                    .push(PathBuf::from(format!("/Library/Frameworks/{name}.framework/{name}")));
            }
            for cand in candidates {
                if let Some(lib) = cache.pinned_cold_libs.get(&cand).cloned() {
                    native_libs.push(lib);
                    break;
                } else if let Ok(l) = unsafe { libloading::Library::new(&cand) } {
                    let arc = std::sync::Arc::new(l);
                    cache.pinned_cold_libs.insert(cand, arc.clone());
                    native_libs.push(arc);
                    break;
                }
            }
        }
    } else {
        hot_paths = dylib_paths;
    }

    let hot_dylibs: std::sync::Arc<Vec<libloading::Library>> = std::sync::Arc::new(
        hot_paths
            .into_iter()
            .map(|path| {
                unsafe { libloading::Library::new(&path) }.unwrap_or_else(|e| {
                    sess.dcx().fatal(format!("failed to load dylib `{}`: {e}", path.display()));
                })
            })
            .collect(),
    );

    sess.dcx().abort_if_errors();

    let local_misses: Arc<Mutex<rustc_data_structures::fx::FxHashSet<String>>> =
        Arc::new(Mutex::new(rustc_data_structures::fx::FxHashSet::default()));
    let local_misses_ret = Arc::clone(&local_misses);

    let lookup: Arc<dyn Fn(&str) -> Option<*const u8> + Send + Sync> = Arc::new(move |sym_name| {
        if let Ok(misses) = local_misses.lock()
            && misses.contains(sym_name)
        {
            return None;
        }
        let mut stack_buf = [0u8; 512];
        let c_bytes: &[u8] = if sym_name.len() < stack_buf.len() {
            stack_buf[..sym_name.len()].copy_from_slice(sym_name.as_bytes());
            stack_buf[sym_name.len()] = 0;
            &stack_buf[..sym_name.len() + 1]
        } else {
            sym_name.as_bytes()
        };
        if let Ok(cache) = resident_dylib_cache().lock() {
            if let Some(&addr) = cache.resident_jit_symbols.get(sym_name) {
                return Some(addr as *const u8);
            }
            if let Some(ref hash) = active_mega_hash
                && let Some(dylib) = cache.active_mega_libs.get(hash)
                && let Ok(sym) = unsafe { dylib.get::<*const u8>(c_bytes) }
            {
                return Some(*sym);
            }
        }
        for dylib in hot_dylibs.iter() {
            if let Ok(sym) = unsafe { dylib.get::<*const u8>(c_bytes) } {
                return Some(*sym);
            }
        }
        for dylib in &bundle_libs {
            if let Ok(sym) = unsafe { dylib.get::<*const u8>(c_bytes) } {
                return Some(*sym);
            }
        }
        for dylib in &native_libs {
            if let Ok(sym) = unsafe { dylib.get::<*const u8>(c_bytes) } {
                return Some(*sym);
            }
        }
        if let Ok(mut cache) = resident_dylib_cache().lock() {
            if let Some(&addr) = cache.sysroot_symbols.get(sym_name)
                && addr != 0
            {
                return Some(addr as *const u8);
            }
            for dylib in &sysroot_libs {
                if let Ok(sym) = unsafe { dylib.get::<*const u8>(c_bytes) } {
                    let ptr = *sym;
                    cache.sysroot_symbols.insert(sym_name.to_owned(), ptr as usize);
                    return Some(ptr);
                }
            }
        } else {
            for dylib in &sysroot_libs {
                if let Ok(sym) = unsafe { dylib.get::<*const u8>(c_bytes) } {
                    return Some(*sym);
                }
            }
        }
        if let Ok(mut misses) = local_misses.lock() {
            misses.insert(sym_name.to_owned());
        }
        None
    });
    (lookup, local_misses_ret)
}
