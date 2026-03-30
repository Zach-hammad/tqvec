# turboquant — Near-Optimal Vector Quantization + HNSW Search for Rust

## Overview

A pure Rust library for compressed vector search. Combines TurboQuant (Zandieh et al. 2025)
near-optimal vector quantization with HNSW approximate nearest neighbor search via hnswlib-rs.

**Two layers:**
1. `TurboQuantCodebook` — standalone quantizer (compress, reconstruct, ADC distance)
2. `TurboIndex` — HNSW index with built-in TurboQuant compression

8-14x compression with 0.995 cosine similarity at 4-bit. No C++ dependencies. No unsafe.

## Target Users

- Rust developers building semantic search, RAG, recommendation systems
- Teams migrating from FAISS/Annoy/Qdrant who want an embedded (no server) solution
- Anyone storing >100K vectors who needs compression without quality loss

## Goals

1. Extract TurboQuant quantizer from repotoire into a standalone crate
2. Wrap hnswlib-rs with a quantized VectorStore for compressed HNSW search
3. Publish to crates.io as `turboquant`
4. Include benchmarks comparing recall@k vs brute force at various bit-widths

## Non-Goals

- Server/client architecture (that's Qdrant)
- GPU acceleration
- Product quantization, binary quantization (TurboQuant only, for now)
- Disk-based indexes (in-memory only, for now)

---

## Architecture

### Crate Structure

```
turboquant/
  Cargo.toml
  src/
    lib.rs              — re-exports, top-level docs
    quantize.rs         — TurboQuantCodebook, QuantizedVector, pack/unpack, ADC
    index.rs            — TurboIndex<K> wrapping hnswlib-rs
    distance.rs         — Distance trait (Cosine, L2, InnerProduct)
  benches/
    recall.rs           — criterion benchmarks: recall@k, throughput, compression
  examples/
    basic.rs            — minimal usage example
    benchmark.rs        — full benchmark with synthetic + real data
```

### Dependencies

```toml
[dependencies]
nalgebra = "0.33"
rand = "0.9"
rand_chacha = "0.9"
hnswlib-rs = "0.4"        # HNSW graph + VectorStore trait
serde = { version = "1", features = ["derive"], optional = true }

[dev-dependencies]
criterion = "0.5"

[features]
default = []
serde = ["dep:serde"]
```

---

## API Design

### Quantizer (standalone)

```rust
use turboquant::{TurboQuantCodebook, TurboQuantConfig};

// Create codebook (precomputes rotation matrix + Lloyd-Max centroids)
let config = TurboQuantConfig { dim: 512, bits: 4, seed: 42 };
let codebook = TurboQuantCodebook::new(config);

// Quantize a vector
let compressed = codebook.quantize(&vector);  // → QuantizedVector (64 bytes for 512D)

// Reconstruct (lossy)
let reconstructed = codebook.reconstruct(&compressed);

// Fast ADC distance (query stays uncompressed)
let table = codebook.build_distance_table(&query);
let dist = codebook.adc_distance(&table, &compressed);  // squared L2 on unit vectors
```

### Index (HNSW + quantizer)

```rust
use turboquant::{TurboIndex, TurboIndexConfig, Distance};

// Create index
let config = TurboIndexConfig {
    dim: 512,
    bits: 4,
    distance: Distance::Cosine,
    // HNSW params (sensible defaults)
    max_neighbors: 32,      // M parameter
    ef_construction: 200,
    ef_search: 100,
};
let mut index = TurboIndex::<u64>::new(config);

// Insert vectors (quantized + indexed)
index.insert(42, &vector1);
index.insert(43, &vector2);
// ... bulk insert
index.par_insert(&[(44, &v3), (45, &v4)]);  // parallel via rayon

// Search (returns top-k by distance)
let results = index.search(&query, 10);  // → Vec<(u64, f64)> — (key, distance)

// Optional: serde serialization
let bytes = index.to_bytes();
let index2 = TurboIndex::from_bytes(&bytes);
```

### Distance Trait

```rust
pub enum Distance {
    Cosine,         // 1 - cos(a, b)
    L2,             // ||a - b||²
    InnerProduct,   // -<a, b> (negative for max-similarity search)
}
```

The ADC computation adapts based on distance metric. For Cosine: normalize + ADC. For L2: ADC
directly. For InnerProduct: would need the QJL correction (stage 2) — deferred, document as
"Cosine and L2 only" for v0.1.

---

## Quantizer Implementation

Extracted from repotoire's `src/quantize/turbo_quant.rs` with these changes:

1. **Remove repotoire-specific imports** — no `crate::detectors::base` references
2. **Add configurable bit-widths** — support 2, 3, 4, 8 bit (not just hardcoded 4)
3. **Add Distance-aware ADC** — ADC returns the right distance metric
4. **Add serde feature** — optional serialization for QuantizedVector and TurboQuantCodebook
5. **Add SIMD hints** — `#[target_feature(enable = "avx2")]` for ADC inner loop (future)

The core algorithm is identical to what we built and benchmarked in repotoire.

---

## Index Implementation

`TurboIndex<K>` wraps hnswlib-rs by implementing their `VectorStore` trait with quantized storage.

### How it works:

1. **Insert**: quantize the vector, store `QuantizedVector` in a `Vec`, insert into HNSW graph
2. **Search**: build ADC distance table for the query, use it as the distance function during
   HNSW graph traversal. hnswlib-rs calls our VectorStore for distances — we return ADC distances.
3. **Reranking** (optional): after HNSW returns top-k candidates, reconstruct and compute exact
   distances for the final ranking. Configurable via `rerank: bool` in config.

### Key insight:

hnswlib-rs decouples the graph from storage via the `VectorStore` trait. We implement this trait
with a store that holds quantized vectors. When hnswlib-rs needs a distance during graph traversal,
our store computes it via ADC — no decompression needed. This means the entire HNSW search
operates on compressed data.

---

## Benchmarks

### Datasets

- **Synthetic**: random 512D vectors (various scales: 10K, 100K, 1M)
- **SIFT-128**: standard ANN benchmark (128D, 1M vectors)
- **Real embeddings**: if available via download

### Metrics

- recall@1, recall@10, recall@100
- queries per second
- index build time
- memory usage (raw vs quantized)
- compression ratio

### Comparison

- TurboQuant 4-bit vs brute force (our own)
- TurboQuant 4-bit vs 2-bit vs 8-bit (quality/compression tradeoff)
- If feasible: vs FAISS IVF-PQ (Python, for reference)

---

## Release Plan

### v0.1.0 — MVP

- TurboQuantCodebook (2, 3, 4, 8 bit)
- TurboIndex with hnswlib-rs (Cosine, L2)
- Serde serialization (feature flag)
- Criterion benchmarks
- README with usage examples and benchmark table
- Publish to crates.io

### v0.2.0 — Production hardening

- Inner product distance (QJL correction from paper)
- SIMD acceleration for ADC
- Batch insert/search APIs
- Memory-mapped index for large datasets

### v0.3.0 — Advanced features

- Hybrid quantization (outlier channels at higher bit-width)
- IVF pre-filtering (for billion-scale)
- Python bindings via PyO3

---

## File Origins

| turboquant file | Source | Changes |
|----------------|--------|---------|
| `src/quantize.rs` | `repotoire-cli/src/quantize/turbo_quant.rs` | Remove repotoire imports, add multi-bitwidth, add serde feature |
| `src/index.rs` | New | Wraps hnswlib-rs with quantized VectorStore |
| `src/distance.rs` | New | Distance enum + metric implementations |
| `src/lib.rs` | New | Re-exports |

---

## References

- Zandieh et al. 2025 — "TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate"
- Malkov & Yashunin 2016 — "Efficient and Robust Approximate Nearest Neighbor using HNSW Graphs"
- hnswlib-rs — https://github.com/jean-pierreBoth/hnswlib-rs
