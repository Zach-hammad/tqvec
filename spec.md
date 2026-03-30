# tqvec — Near-Optimal Vector Quantization + HNSW Search for Rust

## Overview

A pure Rust library for compressed vector search. Combines TurboQuant (Zandieh et al. 2025)
near-optimal vector quantization with a custom HNSW implementation that natively supports
asymmetric distance computation on quantized vectors.

**Two layers:**
1. `TurboQuantCodebook` — standalone quantizer (compress, reconstruct, ADC distance)
2. `TurboIndex` — HNSW index with built-in TurboQuant compression + ADC search

8-14x compression with 0.995 cosine similarity at 4-bit. No C++ dependencies. No unsafe.
Zero external HNSW dependencies — our own implementation for full ADC integration.

## Target Users

- Rust developers building semantic search, RAG, recommendation systems
- Teams migrating from FAISS/Annoy/Qdrant who want an embedded (no server) solution
- Anyone storing >100K vectors who needs compression without quality loss

## Goals

1. Extract TurboQuant quantizer from repotoire into a standalone crate
2. Implement HNSW from scratch with native ADC distance support
3. Publish to crates.io as `tqvec`
4. Include benchmarks comparing recall@k vs brute force at various bit-widths

## Non-Goals

- Server/client architecture (that's Qdrant)
- GPU acceleration
- Product quantization, binary quantization (TurboQuant only, for now)
- Disk-based indexes (in-memory only, for now)

---

## Architecture

### Why custom HNSW (not hnswlib-rs)

Existing Rust HNSW libraries (hnswlib-rs, instant-distance, hora) separate distance computation
from storage via stateless Metric/Distance traits. TurboQuant's ADC requires **per-query state**
(a precomputed distance table). Stateless distance traits can't support this without interior
mutability hacks. Building HNSW ourselves (~600-800 lines) gives full control over the distance
function, allowing the search loop to precompute the ADC table once and reuse it for all
distance computations during traversal.

### Crate Structure

```
tqvec/
  Cargo.toml
  src/
    lib.rs              — re-exports, top-level docs
    quantize.rs         — TurboQuantCodebook, QuantizedVector, pack/unpack, ADC, Lloyd-Max
    hnsw.rs             — HNSW graph: insert, search, layers, neighbor selection
    index.rs            — TurboIndex<K>: quantize + HNSW + ADC search combined
    distance.rs         — Distance enum (Cosine, L2)
    codebook.rs         — Lloyd-Max codebook tables for multiple bit-widths (2, 3, 4, 8)
  benches/
    throughput.rs       — criterion: insert/search throughput on synthetic data (10K-100K)
  examples/
    basic.rs            — minimal usage example
    benchmark.rs        — full recall@k benchmark (downloads SIFT or uses synthetic)
```

### Dependencies

```toml
[dependencies]
nalgebra = "0.33"
rand = "0.9"
rand_chacha = "0.9"
# v0.2 additions:
# rayon = "1"              # parallel insert
# parking_lot = "0.12"    # concurrent insert+search
serde = { version = "1", features = ["derive"], optional = true }

[dev-dependencies]
criterion = { version = "0.5", features = ["html_reports"] }

[features]
default = []
serde = ["dep:serde", "nalgebra/serde-serialize"]
```

No hnswlib-rs, no C/C++ dependencies, no FFI.

**License:** MIT OR Apache-2.0 (dual, Rust ecosystem standard)

---

## API Design

### Quantizer (standalone)

```rust
use tqvec::{TurboQuantCodebook, TurboQuantConfig};

// Create codebook (precomputes rotation matrix + Lloyd-Max centroids)
let config = TurboQuantConfig { dim: 512, bits: 4, seed: 42 };
let codebook = TurboQuantCodebook::new(config);

// Quantize a vector
let compressed = codebook.quantize(&vector);  // → QuantizedVector (64 bytes for 512D at 4-bit)

// Reconstruct (lossy)
let reconstructed = codebook.reconstruct(&compressed);

// Fast ADC distance (query stays uncompressed)
let table = codebook.build_distance_table(&query);
let dist = codebook.adc_distance(&table, &compressed);  // squared L2 on unit vectors
// For cosine similarity: cos_sim ≈ 1 - dist / 2
```

### Index (HNSW + quantizer)

```rust
use tqvec::{TurboIndex, TurboIndexConfig, Distance};

// Create index
let config = TurboIndexConfig {
    dim: 512,
    bits: 4,
    distance: Distance::Cosine,
    // HNSW params (sensible defaults)
    m: 32,                  // max neighbors per layer
    ef_construction: 200,   // beam width during construction
    ef_search: 100,         // beam width during search
};
let mut index = TurboIndex::<u64>::new(config);

// Insert vectors (quantized + indexed)
index.insert(42, &vector1);
index.insert(43, &vector2);

// Search (returns top-k by similarity, most similar first)
let results = index.search(&query, 10);  // → Vec<SearchResult<u64>>
// results[0].key = 42, results[0].distance = 0.05

// Optional: serde serialization
#[cfg(feature = "serde")]
let bytes = bincode::serialize(&index).unwrap();
```

### Distance

```rust
pub enum Distance {
    Cosine,         // 1 - cos(a, b), normalized internally
    L2,             // ||a - b||², ADC directly
}

/// A single search result.
pub struct SearchResult<K> {
    pub key: K,
    pub distance: f64,  // f64 for consistency with ADC internals
}
```

Inner product deferred to v0.2 (requires QJL correction from the paper's stage 2).

---

## HNSW Implementation

Custom implementation based on Malkov & Yashunin 2016. ~600-800 lines.

### Data Structures

```rust
/// A single node in the HNSW graph.
struct HnswNode {
    /// Quantized vector (compressed storage).
    vector: QuantizedVector,
    /// Neighbors at each layer. neighbors[0] = layer 0 (densest), neighbors[max_layer] = top.
    neighbors: Vec<Vec<u32>>,
    /// Maximum layer this node participates in.
    max_layer: usize,
}

/// The HNSW graph (internal, not exposed to users).
pub struct HnswGraph {
    nodes: Vec<HnswNode>,
    entry_point: Option<u32>,
    max_layer: usize,
    m: usize,               // max neighbors per layer
    m_max0: usize,           // max neighbors at layer 0 (typically 2*m)
    ef_construction: usize,
    ml: f64,                 // level generation factor: 1/ln(m)
}

/// The user-facing index combining HNSW + quantizer + key mapping.
pub struct TurboIndex<K: Hash + Eq + Clone + Send + Sync> {
    graph: HnswGraph,
    codebook: TurboQuantCodebook,
    config: TurboIndexConfig,
    key_to_id: HashMap<K, u32>,    // user key → internal node ID
    id_to_key: Vec<K>,              // internal node ID → user key (for search results)
}
```

### Key Operations

**Insert (Algorithm 1 from Malkov & Yashunin):**
1. Quantize vector with TurboQuantCodebook
2. Assign random layer level: `floor(-ln(uniform()) * ml)`
3. Greedy descent from entry point to the node's assigned layer (ef=1, beam width 1)
4. At each layer from the node's layer down to 0: beam search with ef_construction candidates,
   select M best (M_max0 at layer 0), add bidirectional edges. When adding a bidirectional
   edge to an existing node causes it to exceed M_max (or M_max0 at layer 0), prune its
   neighbor list by keeping the M_max closest.

**Insert uses ADC distances** (precompute table from the new uncompressed vector, compute ADC
against existing quantized vectors). This is consistent with search and fast. The tradeoff:
graph construction quality is slightly lower than exact-distance construction, but avoids the
cost of reconstructing every neighbor during insert. Acceptable for the compression use case.

**Search (Algorithm 5):**
1. Precompute ADC distance table for query (ONCE)
2. Greedy search from entry point through upper layers (beam width 1)
3. At layer 0: beam search with ef_search candidates using ADC distances
4. Return top-k from candidates

**Key insight for ADC integration:**
The search function precomputes `codebook.build_distance_table(&query)` before entering the
graph traversal loop. All distance calls during traversal use `codebook.adc_distance(&table, &node.vector)`.
This is impossible with stateless distance traits (like hnswlib-rs's Metric) — it requires
owning the distance table in the search function's scope.

### Neighbor Selection

Simple heuristic (not the shrink heuristic) for v0.1:
- Keep the M closest neighbors at each layer
- At layer 0, keep M_max0 = 2*M neighbors

---

## Quantizer Implementation

Extracted from repotoire's `src/quantize/turbo_quant.rs` with these changes:

1. **No repotoire-specific imports** — verified clean, no `crate::` references
2. **Multi-bitwidth codebooks** — `codebook.rs` provides hardcoded Lloyd-Max centroids for
   N(0,1) at 2-bit (4 levels), 3-bit (8 levels), 4-bit (16 levels), 8-bit (256 levels).
   Centroids for 2, 3, 4 bit are small constant arrays. 8-bit requires 256 values — either
   hardcode or compute via iterative Lloyd-Max at construction time (~50ms once).
3. **Feature-gated serde** — `#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]`
   on QuantizedVector and TurboQuantCodebook. nalgebra's `serde-serialize` feature enabled
   conditionally for DMatrix serialization.
4. **Distance-aware ADC** — ADC returns squared L2 by default. For Cosine, vectors are
   L2-normalized before rotation (already the case). For L2 on unnormalized vectors,
   norms must be incorporated: `dist = adc_dist * norm_a * norm_b` (approximate).

### Lloyd-Max Codebook Values

Hardcoded N(0,1) optimal centroids, scaled by `1/sqrt(dim)`:

| Bits | Levels | Centroids (N(0,1), sorted) |
|------|--------|---------------------------|
| 2 | 4 | [-1.510, -0.4528, 0.4528, 1.510] |
| 3 | 8 | [-1.748, -1.050, -0.5006, -0.08942, 0.08942, 0.5006, 1.050, 1.748] |
| 4 | 16 | [-2.733, -2.069, -1.618, -1.256, -0.9424, -0.6568, -0.3882, -0.1284, 0.1284, 0.3882, 0.6568, 0.9424, 1.256, 1.618, 2.069, 2.733] |
| 8 | 256 | Computed at construction via iterative Lloyd-Max (~50ms) |

---

## Benchmarks

### Criterion micro-benchmarks (`benches/throughput.rs`)

Synthetic random vectors, 10K-100K scale. Measures:
- Insert throughput (vectors/sec)
- Search throughput (queries/sec at k=10)
- Quantize/reconstruct throughput
- ADC distance throughput

### Full recall benchmark (`examples/benchmark.rs`)

Standalone binary, not part of `cargo test`. Uses:
- Synthetic random vectors (128D, 512D at 10K, 100K)
- SIFT-128 (downloaded on first run, cached)

Reports:
- recall@1, recall@10, recall@100
- Memory: raw bytes vs compressed bytes
- QPS (queries per second)
- Comparison: TurboQuant 2/3/4/8-bit recall curves

---

## Release Plan

### v0.1.0 — MVP

- TurboQuantCodebook (4-bit, with 2/3/8 bit codebooks ready)
- Custom HNSW (insert, search, simple neighbor selection)
- TurboIndex combining both (Cosine, L2)
- Serde serialization (feature flag)
- Criterion benchmarks + recall example
- README with usage examples and benchmark results
- MIT OR Apache-2.0 license
- Publish to crates.io

### v0.2.0 — Production hardening

- Inner product distance (QJL correction)
- SIMD acceleration for ADC inner loop
- Shrink heuristic for neighbor selection
- Concurrent search via parking_lot RwLock
- Batch insert via rayon

### v0.3.0 — Advanced features

- Hybrid quantization (outlier channels at higher bit-width)
- Python bindings via PyO3
- Memory-mapped index for large datasets

---

## File Origins

| tqvec file | Source | Changes |
|----------------|--------|---------|
| `src/quantize.rs` | `repotoire-cli/src/quantize/turbo_quant.rs` | Remove serde unconditional derive, add cfg_attr, add multi-bitwidth |
| `src/codebook.rs` | New | Hardcoded Lloyd-Max tables for 2/3/4/8-bit |
| `src/hnsw.rs` | New | Custom HNSW implementation (~600-800 lines) |
| `src/index.rs` | New | TurboIndex combining quantizer + HNSW |
| `src/distance.rs` | New | Distance enum |
| `src/lib.rs` | New | Re-exports |

---

## References

- Zandieh et al. 2025 — "TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate"
- Malkov & Yashunin 2016 — "Efficient and Robust Approximate Nearest Neighbor using HNSW Graphs"
- Lloyd 1982 — "Least squares quantization in PCM"
- Jegou et al. 2011 — "Product quantization for nearest neighbor search" (ADC technique)
