//! Metadata descriptors for Value Witness Tables (VWT), Protocol Witness
//! Tables (PWT), and lowered Const Generics.

use rustc_hir::def_id::DefId;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValueWitnessDesc {
    pub type_name: String,
    pub type_id_hash: u64,
    pub has_drop: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProtocolWitnessDesc {
    pub trait_def_id: DefId,
    pub trait_name: String,
    pub method_count: usize,
    pub assoc_type_count: usize,
    pub supertrait_count: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConstGenericDesc {
    pub param_index: u32,
    pub param_name: String,
}
