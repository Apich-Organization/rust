//! Tier 1 Cranelift JIT backend with hot-loop profiling and OSR descriptor support.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, RwLock};

use cranelift_codegen::ir::types::I64;
use cranelift_codegen::ir::{AbiParam, InstBuilder};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OsrDescriptor {
    pub func_name: String,
    pub loop_header_offset: usize,
    pub call_count: u64,
    pub promoted_monomorphic: bool,
}

pub struct Tier1Engine {
    module: Mutex<JITModule>,
    call_counts: RwLock<HashMap<String, AtomicU64>>,
    osr_threshold: u64,
}

impl Tier1Engine {
    pub fn new(osr_threshold: u64) -> Result<Self, String> {
        let builder = JITBuilder::new(cranelift_module::default_libcall_names())
            .map_err(|e| format!("failed to initialize Cranelift JITBuilder: {e}"))?;
        let module = JITModule::new(builder);
        Ok(Self {
            module: Mutex::new(module),
            call_counts: RwLock::new(HashMap::new()),
            osr_threshold,
        })
    }

    /// Compiles a binary `fn(i64, i64) -> i64` expression via Cranelift Tier 1
    /// and returns a callable function pointer.
    pub fn compile_add_i64(&self, name: &str) -> Result<*const u8, String> {
        let mut module =
            self.module.lock().map_err(|_| "Tier1Engine module mutex poisoned".to_string())?;
        let mut ctx = module.make_context();
        ctx.func.signature.params.push(AbiParam::new(I64));
        ctx.func.signature.params.push(AbiParam::new(I64));
        ctx.func.signature.returns.push(AbiParam::new(I64));

        let id = module
            .declare_function(name, Linkage::Export, &ctx.func.signature)
            .map_err(|e| format!("declare_function failed: {e}"))?;

        let target_config = module.target_config();
        let mut fb_ctx = FunctionBuilderContext::new();
        {
            let mut builder = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
            let entry = builder.create_block();
            builder.append_block_params_for_function_params(entry);
            builder.switch_to_block(entry);
            builder.seal_block(entry);
            let a = builder.block_params(entry)[0];
            let b = builder.block_params(entry)[1];
            let sum = builder.ins().iadd(a, b);
            builder.ins().return_(&[sum]);
            builder.finalize(target_config);
        }

        module.define_function(id, &mut ctx).map_err(|e| format!("define_function failed: {e}"))?;
        module.clear_context(&mut ctx);
        module.finalize_definitions().map_err(|e| format!("finalize_definitions failed: {e}"))?;
        Ok(module.get_finalized_function(id))
    }

    /// Records a function/loop invocation and returns an OSR promotion descriptor
    /// once the hotness threshold is crossed (read-lock fast path).
    pub fn record_invocation(
        &self,
        func_name: &str,
        loop_header_offset: usize,
    ) -> Option<OsrDescriptor> {
        if let Ok(guard) = self.call_counts.read()
            && let Some(counter) = guard.get(func_name)
        {
            let count = counter.fetch_add(1, Ordering::Relaxed) + 1;
            return (count == self.osr_threshold).then(|| OsrDescriptor {
                func_name: func_name.to_owned(),
                loop_header_offset,
                call_count: count,
                promoted_monomorphic: true,
            });
        }
        let mut guard = self.call_counts.write().ok()?;
        let counter = guard.entry(func_name.to_owned()).or_insert_with(|| AtomicU64::new(0));
        let count = counter.fetch_add(1, Ordering::Relaxed) + 1;
        (count == self.osr_threshold).then(|| OsrDescriptor {
            func_name: func_name.to_owned(),
            loop_header_offset,
            call_count: count,
            promoted_monomorphic: true,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cranelift_tier1_compiles_and_runs() {
        let engine = Tier1Engine::new(100).unwrap();
        let ptr = engine.compile_add_i64("jit_test_add").unwrap();
        let f: extern "C" fn(i64, i64) -> i64 = unsafe { std::mem::transmute(ptr) };
        assert_eq!(f(19, 23), 42);
    }

    #[test]
    fn osr_triggers_at_threshold() {
        let engine = Tier1Engine::new(3).unwrap();
        assert!(engine.record_invocation("hot_loop", 0x10).is_none());
        assert!(engine.record_invocation("hot_loop", 0x10).is_none());
        let osr = engine.record_invocation("hot_loop", 0x10).unwrap();
        assert!(osr.promoted_monomorphic);
        assert_eq!(osr.call_count, 3);
    }
}
