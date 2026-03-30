//! # tqvec — Near-Optimal Vector Quantization + HNSW Search
//!
//! Combines TurboQuant (Zandieh et al. 2025) near-optimal vector quantization
//! with a custom HNSW implementation for compressed approximate nearest neighbor search.
//!
//! ## Quick Start
//!
//! ```rust
//! use tqvec::{TurboIndex, TurboIndexConfig, Distance};
//!
//! let config = TurboIndexConfig {
//!     dim: 128,
//!     bits: 4,
//!     distance: Distance::Cosine,
//!     ..Default::default()
//! };
//! let mut index = TurboIndex::<u64>::new(config);
//! // index.insert(1, &my_vector);
//! // let results = index.search(&query, 10);
//! ```
//!
//! ## Two Layers
//!
//! 1. **Quantizer** ([`TurboQuantCodebook`]) — standalone compression/decompression + ADC distance
//! 2. **Index** ([`TurboIndex`]) — HNSW graph with built-in quantization

mod codebook;
mod distance;
mod hnsw;
mod index;
mod quantize;

pub use distance::{Distance, SearchResult};
pub use index::{TurboIndex, TurboIndexConfig};
pub use quantize::{QuantizedVector, TurboQuantCodebook, TurboQuantConfig};
