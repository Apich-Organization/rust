//! Polymorphic (devirtualized / Swift-style witness-table) MIR lowering
//! for `cargo-jit`.
//!
//! Instead of modifying `rustc_middle::mir` core enums, generic MIR bodies
//! are lowered into concrete-signature descriptors where type parameters
//! become `*mut u8`, stack locals become `jit_alloca(size, align)` calls,
//! const generics become runtime `usize` arguments, and trait bounds become
//! Protocol Witness Table (PWT) pointers.

pub mod escape_hatch;
pub mod lower;
pub mod witness;

pub use escape_hatch::{EscapeHatchReason, detect_escape_hatch, should_fallback_to_mono};
pub use lower::{PolyLoweredItem, PolyMirLowering, PolyParamKind};
pub use witness::{ConstGenericDesc, ProtocolWitnessDesc, ValueWitnessDesc};
