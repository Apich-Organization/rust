//! Value Witness Tables (VWT), Protocol Witness Tables (PWT), and
//! runtime canonical struct layout cache.

use std::collections::HashMap;
use std::sync::RwLock;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ValueWitnessTable {
    pub size: usize,
    pub align: usize,
    pub stride: usize,
    pub type_id: u64,
    pub drop_in_place: Option<unsafe extern "C" fn(*mut u8)>,
}

impl ValueWitnessTable {
    pub fn of<T: 'static>(type_id: u64) -> Self {
        let size = size_of::<T>();
        let align = align_of::<T>().max(1);
        let stride = (size + align - 1) & !(align - 1);
        unsafe extern "C" fn drop_impl<T>(ptr: *mut u8) {
            unsafe {
                std::ptr::drop_in_place(ptr.cast::<T>());
            }
        }
        Self {
            size,
            align,
            stride,
            type_id,
            drop_in_place: if std::mem::needs_drop::<T>() { Some(drop_impl::<T>) } else { None },
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ProtocolWitnessTable {
    pub trait_id: u64,
    pub methods_ptr: *const usize,
    pub method_count: usize,
    pub assoc_vwts_ptr: *const *const ValueWitnessTable,
    pub assoc_count: usize,
    pub super_pwts_ptr: *const *const ProtocolWitnessTable,
    pub super_count: usize,
}

unsafe impl Send for ProtocolWitnessTable {}
unsafe impl Sync for ProtocolWitnessTable {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComputedStructLayout {
    pub size: usize,
    pub align: usize,
    pub offsets: Vec<usize>,
}

/// Concurrent cache keyed by `(struct_id, [vwt_type_ids...])` computing
/// declaration-order canonical struct layouts at runtime.
pub struct StructLayoutCache {
    cache: RwLock<HashMap<(u64, Vec<u64>), ComputedStructLayout>>,
}

impl StructLayoutCache {
    pub fn new() -> Self {
        Self { cache: RwLock::new(HashMap::new()) }
    }

    pub fn get_or_compute(
        &self,
        struct_id: u64,
        fields: &[ValueWitnessTable],
    ) -> ComputedStructLayout {
        let key: Vec<u64> = fields.iter().map(|f| f.type_id).collect();
        if let Ok(guard) = self.cache.read()
            && let Some(hit) = guard.get(&(struct_id, key.clone()))
        {
            return hit.clone();
        }

        let computed = compute_canonical_layout(fields);
        if let Ok(mut guard) = self.cache.write() {
            guard.insert((struct_id, key), computed.clone());
        }
        computed
    }

    pub fn len(&self) -> usize {
        self.cache.read().map(|g| g.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Default for StructLayoutCache {
    fn default() -> Self {
        Self::new()
    }
}

pub fn compute_canonical_layout(fields: &[ValueWitnessTable]) -> ComputedStructLayout {
    let mut offset = 0usize;
    let mut max_align = 1usize;
    let mut offsets = Vec::with_capacity(fields.len());

    for f in fields {
        let align = f.align.max(1);
        max_align = max_align.max(align);
        offset = (offset + align - 1) & !(align - 1);
        offsets.push(offset);
        offset = offset.saturating_add(f.size);
    }

    let size = (offset + max_align - 1) & !(max_align - 1);
    ComputedStructLayout { size, align: max_align, offsets }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_layout_preserves_declaration_order() {
        let cache = StructLayoutCache::new();
        let fields = [
            ValueWitnessTable::of::<u8>(1),
            ValueWitnessTable::of::<u64>(2),
            ValueWitnessTable::of::<u8>(1),
        ];
        let layout = cache.get_or_compute(42, &fields);
        assert_eq!(layout.offsets, vec![0, 8, 16]);
        assert_eq!(layout.align, 8);
        assert_eq!(layout.size, 24);
        assert_eq!(cache.len(), 1);
        // Second lookup hits cache.
        let cached = cache.get_or_compute(42, &fields);
        assert_eq!(cached, layout);
    }
}
