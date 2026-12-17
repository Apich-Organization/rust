//! Tiered JIT engine (`Tier 0` Copy-and-Patch/Interpreter, `Tier 1` Cranelift),
//! contiguous virtual address space `CodeArena`, lazy stubs, atomic function
//! hot-patching, and multi-level high-speed cache.

pub mod arena;
pub mod cache;
pub mod hotpatch;
pub mod tier0;
pub mod tier1;

pub use arena::CodeArena;
pub use cache::JitCache;
pub use hotpatch::{HotPatcher, LazyStubTable};
pub use tier0::{Tier0Engine, Tier0Op};
pub use tier1::{OsrDescriptor, Tier1Engine};
