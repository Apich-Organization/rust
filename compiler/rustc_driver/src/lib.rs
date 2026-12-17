// This crate is intentionally empty and a re-export of `rustc_driver_impl` to allow the code in
// `rustc_driver_impl` to be compiled in parallel with other crates.

#[doc(no_inline)]
pub use rustc_driver_impl::*;
pub use rustc_jit_driver::{
    rustc_jit_bundle_state, rustc_jit_cancel, rustc_jit_clear_caches, rustc_jit_enable_cargo_mode,
    rustc_jit_exec_cached, rustc_jit_invoke, rustc_jit_last_compile_ok,
    rustc_jit_take_execution_ms, rustc_jit_telemetry, rustc_jit_telemetry_v2,
};
