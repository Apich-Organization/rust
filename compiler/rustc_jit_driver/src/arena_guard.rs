//! Monitors process RSS & in-memory `.rmeta` footprint and signals whole-arena
//! reset when the configured threshold (default 2 GiB) is reached.

use rustc_middle::ty::TyCtxt;

pub struct HotArenaGuard {
    threshold_bytes: usize,
}

impl HotArenaGuard {
    pub fn new(threshold_bytes: usize) -> Self {
        rustc_jit_hooks::arena_telemetry().set_threshold_bytes(threshold_bytes);
        Self { threshold_bytes }
    }

    pub fn observe_tcx<'tcx>(&self, _tcx: TyCtxt<'tcx>) -> bool {
        let rss = current_process_rss_bytes();
        let rmeta_bytes = rustc_jit_hooks::mem_rmeta().total_bytes();
        let footprint = rss.max(rmeta_bytes);
        rustc_jit_hooks::arena_telemetry().set_current_bytes(footprint);
        footprint >= self.threshold_bytes
    }

    pub fn should_reset(&self) -> bool {
        rustc_jit_hooks::arena_telemetry().needs_reset()
    }

    pub fn mark_reset(&self) {
        rustc_jit_hooks::arena_telemetry().reset();
    }
}

pub fn current_process_rss_bytes() -> usize {
    rustc_jit_hooks::current_process_rss_bytes()
}
