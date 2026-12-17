//! Runtime compatibility layer for `cargo-jit`.
//!
//! Provides Swift-style VWT/PWT metadata tables, runtime canonical struct
//! layout caching, dynamic `jit_alloca`, Zygote `checkpoint!()`, lazy
//! `PC -> Span` debuginfo Panic Hook, `.eh_frame` / SEH unwinding
//! registration, Reabstraction Thunks, and cross-dylib TLS support.

pub mod thunk;
pub mod tls;
pub mod unwind;
pub mod witness;

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{OnceLock, RwLock};

pub use thunk::{AbiKind, ReabstractionThunkEmitter, ThunkBuffer};
pub use tls::TlsRegistry;
pub use unwind::{UnwindHandle, register_eh_frame, register_eh_frame_with_base};
pub use witness::{
    ComputedStructLayout, ProtocolWitnessTable, StructLayoutCache, ValueWitnessTable,
};

// ---------------------------------------------------------------------------
// Dynamic stack/arena allocation helper (`jit_alloca`)
// ---------------------------------------------------------------------------

/// Owned `align`-aligned buffer for dynamically-sized polymorphic locals.
pub struct AlignedBuffer {
    ptr: std::ptr::NonNull<u8>,
    layout: std::alloc::Layout,
}

impl AlignedBuffer {
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    pub fn len(&self) -> usize {
        self.layout.size()
    }

    pub fn is_empty(&self) -> bool {
        self.layout.size() == 0
    }
}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        if self.layout.size() > 0 {
            unsafe {
                std::alloc::dealloc(self.ptr.as_ptr(), self.layout);
            }
        }
    }
}

/// Allocates `size` zeroed bytes aligned to `align` for dynamically-sized local
/// variables in polymorphic JIT frames.
pub fn jit_alloca(size: usize, align: usize) -> AlignedBuffer {
    let align = align.max(1).next_power_of_two();
    let size = size.max(1);
    let layout =
        std::alloc::Layout::from_size_align(size, align).expect("invalid jit_alloca size/align");
    let raw = unsafe { std::alloc::alloc_zeroed(layout) };
    let ptr = std::ptr::NonNull::new(raw).expect("jit_alloca OOM");
    AlignedBuffer { ptr, layout }
}

// ---------------------------------------------------------------------------
// Zygote `jit::checkpoint!()` barrier
// ---------------------------------------------------------------------------

pub struct CheckpointRegistry {
    reached: AtomicBool,
    label: RwLock<Option<String>>,
}

impl CheckpointRegistry {
    fn new() -> Self {
        Self { reached: AtomicBool::new(false), label: RwLock::new(None) }
    }

    pub fn mark_checkpoint(&self, label: &str) {
        if let Ok(mut guard) = self.label.write() {
            *guard = Some(label.to_owned());
        }
        self.reached.store(true, Ordering::Release);
    }

    pub fn is_reached(&self) -> bool {
        self.reached.load(Ordering::Acquire)
    }

    pub fn last_label(&self) -> Option<String> {
        self.label.read().ok().and_then(|g| g.clone())
    }

    pub fn reset(&self) {
        self.reached.store(false, Ordering::Release);
        if let Ok(mut guard) = self.label.write() {
            *guard = None;
        }
    }
}

pub fn checkpoints() -> &'static CheckpointRegistry {
    static REG: OnceLock<CheckpointRegistry> = OnceLock::new();
    REG.get_or_init(CheckpointRegistry::new)
}

#[macro_export]
macro_rules! checkpoint {
    () => {
        $crate::checkpoints().mark_checkpoint(concat!(file!(), ":", line!()))
    };
    ($name:expr) => {
        $crate::checkpoints().mark_checkpoint($name)
    };
}

// ---------------------------------------------------------------------------
// Lazy Debuginfo (PC -> MIR Span) + Panic Hook
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpanLocation {
    pub symbol: String,
    pub file: String,
    pub line: u32,
    pub col: u32,
}

pub struct LazyDebugInfo {
    /// Sorted or keyed by `(pc_start, pc_end)` -> `SpanLocation`.
    ranges: RwLock<Vec<(usize, usize, SpanLocation)>>,
    symbol_map: RwLock<HashMap<String, SpanLocation>>,
}

impl LazyDebugInfo {
    pub fn new() -> Self {
        Self { ranges: RwLock::new(Vec::new()), symbol_map: RwLock::new(HashMap::new()) }
    }

    pub fn insert_pc_range(&self, start: usize, end: usize, loc: SpanLocation) {
        if let Ok(mut guard) = self.symbol_map.write() {
            guard.insert(loc.symbol.clone(), loc.clone());
        }
        if let Ok(mut guard) = self.ranges.write() {
            guard.push((start, end, loc));
        }
    }

    pub fn lookup_pc(&self, pc: usize) -> Option<SpanLocation> {
        let guard = self.ranges.read().ok()?;
        guard.iter().find(|(s, e, _)| pc >= *s && pc < *e).map(|(_, _, loc)| loc.clone())
    }

    pub fn lookup_symbol(&self, sym: &str) -> Option<SpanLocation> {
        self.symbol_map.read().ok().and_then(|g| g.get(sym).cloned())
    }

    pub fn clear(&self) {
        if let Ok(mut g) = self.ranges.write() {
            g.clear();
        }
        if let Ok(mut g) = self.symbol_map.write() {
            g.clear();
        }
    }
}

impl Default for LazyDebugInfo {
    fn default() -> Self {
        Self::new()
    }
}

pub fn lazy_debuginfo() -> &'static LazyDebugInfo {
    static INFO: OnceLock<LazyDebugInfo> = OnceLock::new();
    INFO.get_or_init(LazyDebugInfo::new)
}

/// Installs a panic hook that resolves JIT PC addresses from `lazy_debuginfo()`
/// when DWARF debuginfo is disabled.
pub fn install_panic_hook() {
    static INSTALLED: OnceLock<()> = OnceLock::new();
    INSTALLED.get_or_init(|| {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let payload_sym = info.payload().downcast_ref::<&str>().copied();
            if let Some(sym) = payload_sym
                && let Some(mapped) = lazy_debuginfo().lookup_symbol(sym)
            {
                eprintln!(
                    "[jit-rt] mapped panic location -> {}:{}:{} ({})",
                    mapped.file, mapped.line, mapped.col, mapped.symbol
                );
            } else if let Some(loc) = info.location()
                && let Some(mapped) = lazy_debuginfo().lookup_symbol(loc.file())
            {
                eprintln!(
                    "[jit-rt] mapped panic location -> {}:{}:{} ({})",
                    mapped.file, mapped.line, mapped.col, mapped.symbol
                );
            }
            prev(info);
        }));
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_macro_records_location() {
        checkpoints().reset();
        checkpoint!("tokio_ready");
        assert!(checkpoints().is_reached());
        assert_eq!(checkpoints().last_label().as_deref(), Some("tokio_ready"));
    }

    #[test]
    fn lazy_debuginfo_pc_lookup() {
        let dbg = LazyDebugInfo::new();
        dbg.insert_pc_range(
            0x1000,
            0x1040,
            SpanLocation {
                symbol: "crate::foo".into(),
                file: "src/lib.rs".into(),
                line: 42,
                col: 5,
            },
        );
        let hit = dbg.lookup_pc(0x1018).unwrap();
        assert_eq!(hit.line, 42);
        assert!(dbg.lookup_pc(0x2000).is_none());
    }
}
