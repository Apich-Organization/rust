//! A CLIF shape alone does not identify a constant. Keep a second, content-
//! addressed product for the dependency graph. Only closed, immutable graphs
//! can be replayed. Never retain module IDs, rustc allocations or host pointers.
use std::hash::Hash;
use std::sync::Arc;

use cranelift_module::{DataDescription, DataId, Init, Module, ModuleRelocTarget, ModuleResult};
use rustc_data_structures::fx::FxHashMap;
use rustc_data_structures::stable_hash::StableHasher;
use rustc_middle::ty::TyCtxt;
use rustc_span::{RemapPathScopeComponents, SourceFileHash, Span, StableSourceFileId};

// A green MIR body may move down a file. The raw lookup performed by
// span_as_caller_location is not an incremental query. Guard its output
// separately, including the path as rendered under --remap-path-prefix.
#[derive(Default, Hash)]
pub(crate) struct LocationSources(Vec<(StableSourceFileId, SourceFileHash, String)>);

impl LocationSources {
    pub(crate) fn record(&mut self, tcx: TyCtxt<'_>, span: Span) {
        let span = span.ctxt().outer_expn().expansion_cause().unwrap_or(span);
        let file = tcx.sess.source_map().lookup_source_file(span.lo());
        if !self.0.iter().any(|(id, _, _)| *id == file.stable_id) {
            let path =
                file.name.display(RemapPathScopeComponents::MACRO).to_string_lossy().into_owned();
            self.0.push((file.stable_id, file.src_hash, path));
        }
    }

    pub(super) fn current(&self, tcx: TyCtxt<'_>) -> bool {
        self.0.iter().all(|(id, hash, path)| {
            tcx.sess.source_map().source_file_by_stable_id(*id).is_some_and(|file| {
                file.src_hash == *hash
                    && file.name.display(RemapPathScopeComponents::MACRO).to_string_lossy() == *path
            })
        })
    }
}

#[derive(Hash)]
struct Object {
    bytes: Box<[u8]>,
    align: u64,
    pointers: Vec<(u32, usize, i64)>,
}

#[derive(Hash)]
pub(crate) struct Constants {
    pub(super) code_key: u128,
    pub(super) locations: LocationSources,
    roots: Vec<usize>,
    objects: Vec<Object>,
}

impl Constants {
    pub(super) fn capture(
        module: &dyn Module,
        code_key: u128,
        locations: LocationSources,
        roots: &[DataId],
        data: &[(DataId, DataDescription)],
    ) -> Option<(u128, Arc<Self>)> {
        // Bound both the work per function and the bytes retained by the cache.
        if roots.is_empty() || data.len() > 256 {
            return None;
        }
        let indices: FxHashMap<_, _> =
            data.iter().enumerate().map(|(i, (id, _))| (*id, i)).collect();
        let roots = roots.iter().map(|id| indices.get(id).copied()).collect::<Option<_>>()?;
        let mut objects = Vec::with_capacity(data.len());
        let mut budget = 64 * 1024usize;
        for (id, desc) in data {
            let decl = module.declarations().get_data_decl(*id);
            if decl.name.is_some()
                || decl.writable
                || decl.tls
                || desc.used
                || desc.custom_section.is_some()
                || !desc.function_relocs.is_empty()
            {
                return None;
            }
            let Init::Bytes { contents } = &desc.init else { return None };
            budget = budget.checked_sub(contents.len())?;
            let mut pointers = Vec::with_capacity(desc.data_relocs.len());
            for &(offset, target, addend) in &desc.data_relocs {
                let ModuleRelocTarget::User { namespace: 1, index } = desc.data_decls[target]
                else {
                    return None;
                };
                pointers.push((offset, *indices.get(&DataId::from_u32(index))?, addend));
            }
            objects.push(Object { bytes: contents.clone(), align: desc.align?, pointers });
        }
        let graph = Self { code_key, locations, roots, objects };
        let mut hash = StableHasher::new();
        graph.hash(&mut hash);
        let fingerprint = hash.finish::<rustc_data_structures::fingerprint::Fingerprint>();
        Some((u128::from_le_bytes(fingerprint.to_le_bytes()), Arc::new(graph)))
    }

    pub(crate) fn size(&self) -> usize {
        size_of::<Self>()
            + size_of_val(self.locations.0.as_slice())
            + self.locations.0.iter().map(|(_, _, s)| s.len()).sum::<usize>()
            + size_of_val(self.roots.as_slice())
            + self
                .objects
                .iter()
                .map(|obj| {
                    size_of::<Object>() + obj.bytes.len() + size_of_val(obj.pointers.as_slice())
                })
                .sum::<usize>()
    }

    pub(super) fn instantiate(&self, module: &mut dyn Module) -> ModuleResult<Vec<DataId>> {
        let ids = (0..self.objects.len())
            .map(|_| module.declare_anonymous_data(false, false))
            .collect::<ModuleResult<Vec<_>>>()?;
        for (&id, obj) in ids.iter().zip(&self.objects) {
            let mut desc = DataDescription::new();
            desc.define(obj.bytes.clone());
            desc.set_align(obj.align);
            for &(offset, target, addend) in &obj.pointers {
                let gv = module.declare_data_in_data(ids[target], &mut desc);
                desc.write_data_addr(offset, gv, addend);
            }
            module.define_data(id, &desc)?;
        }
        Ok(self.roots.iter().map(|&i| ids[i]).collect())
    }
}
