//! Cross-dylib Thread Local Storage (TLS) descriptor registry.

use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TlsDescriptor {
    pub module_id: u64,
    pub offset: usize,
    pub size: usize,
    pub align: usize,
}

pub struct TlsRegistry {
    descriptors: RwLock<HashMap<String, TlsDescriptor>>,
}

impl TlsRegistry {
    fn new() -> Self {
        Self { descriptors: RwLock::new(HashMap::new()) }
    }

    pub fn register(&self, symbol: impl Into<String>, desc: TlsDescriptor) {
        if let Ok(mut guard) = self.descriptors.write() {
            guard.insert(symbol.into(), desc);
        }
    }

    pub fn get(&self, symbol: &str) -> Option<TlsDescriptor> {
        self.descriptors.read().ok().and_then(|g| g.get(symbol).cloned())
    }

    pub fn count(&self) -> usize {
        self.descriptors.read().map(|g| g.len()).unwrap_or(0)
    }
}

pub fn tls_registry() -> &'static TlsRegistry {
    static REG: OnceLock<TlsRegistry> = OnceLock::new();
    REG.get_or_init(TlsRegistry::new)
}
