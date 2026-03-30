//! Distance metrics and search result types.

/// Distance metric for vector search.
#[derive(Debug, Clone, Copy)]
pub enum Distance {
    Cosine,
    L2,
}

/// A single search result.
#[derive(Debug, Clone)]
pub struct SearchResult<K> {
    pub key: K,
    pub distance: f64,
}
