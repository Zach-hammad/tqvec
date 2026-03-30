//! TurboIndex: HNSW + TurboQuant quantization combined.

use crate::distance::Distance;

/// Configuration for TurboIndex.
#[derive(Debug, Clone)]
pub struct TurboIndexConfig {
    pub dim: usize,
    pub bits: usize,
    pub distance: Distance,
    pub m: usize,
    pub ef_construction: usize,
    pub ef_search: usize,
    pub seed: u64,
}

impl Default for TurboIndexConfig {
    fn default() -> Self {
        Self {
            dim: 128,
            bits: 4,
            distance: Distance::Cosine,
            m: 16,
            ef_construction: 200,
            ef_search: 100,
            seed: 42,
        }
    }
}

/// Quantized HNSW index.
pub struct TurboIndex<K> {
    _phantom: std::marker::PhantomData<K>,
}

impl<K: std::hash::Hash + Eq + Clone> TurboIndex<K> {
    pub fn new(_config: TurboIndexConfig) -> Self {
        Self {
            _phantom: std::marker::PhantomData,
        }
    }
}
