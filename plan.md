# tqvec Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a pure Rust vector search crate combining TurboQuant quantization with custom HNSW, publish to crates.io as `tqvec`.

**Architecture:** Standalone quantizer (rotation + Lloyd-Max scalar quantization + ADC) extracted from repotoire. Custom HNSW graph with native ADC distance support during traversal. TurboIndex orchestrates both with user key mapping.

**Tech Stack:** Rust, nalgebra (QR), rand_chacha (seeded RNG), criterion (benchmarks). No external HNSW dependency.

**Spec:** `spec.md`

---

## File Structure

### New Files
| File | Responsibility |
|------|---------------|
| `Cargo.toml` | Crate metadata, deps (nalgebra, rand, rand_chacha, optional serde) |
| `LICENSE-MIT` | MIT license text |
| `LICENSE-APACHE` | Apache-2.0 license text |
| `src/lib.rs` | Re-exports, crate-level docs |
| `src/codebook.rs` | Lloyd-Max centroid tables for 2/3/4-bit, iterative solver for 8-bit |
| `src/quantize.rs` | TurboQuantCodebook, QuantizedVector, pack/unpack, ADC |
| `src/distance.rs` | Distance enum (Cosine, L2), SearchResult<K> |
| `src/hnsw.rs` | HnswGraph, HnswNode, insert, search, neighbor selection |
| `src/index.rs` | TurboIndex<K> orchestrating quantizer + HNSW + key mapping |
| `benches/throughput.rs` | Criterion: insert/search/quantize throughput |
| `examples/basic.rs` | Minimal usage example |

---

### Task 1: Project scaffold

**Files:**
- Create: `Cargo.toml`, `LICENSE-MIT`, `LICENSE-APACHE`, `src/lib.rs`

- [ ] **Step 1: Create Cargo.toml**

```toml
[package]
name = "tqvec"
version = "0.1.0"
edition = "2021"
description = "Near-optimal vector quantization + HNSW search. TurboQuant compression with 8-14x reduction and 0.995 cosine similarity."
license = "MIT OR Apache-2.0"
repository = "https://github.com/Zach-hammad/tqvec"
keywords = ["vector-search", "quantization", "hnsw", "nearest-neighbor", "embedding"]
categories = ["algorithms", "science", "compression"]

[dependencies]
nalgebra = "0.33"
rand = "0.9"
rand_chacha = "0.9"
serde = { version = "1", features = ["derive"], optional = true }

[dev-dependencies]
criterion = { version = "0.5", features = ["html_reports"] }

[features]
default = []
serde = ["dep:serde", "nalgebra/serde-serialize"]

[[bench]]
name = "throughput"
harness = false
```

- [ ] **Step 2: Create license files**

Create `LICENSE-MIT` and `LICENSE-APACHE` with standard text. Use 2026 as the year, Zach Hammad as copyright holder.

- [ ] **Step 3: Create src/lib.rs**

```rust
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
```

- [ ] **Step 4: Create stub modules so it compiles**

Create empty stub files so `cargo check` passes:

`src/codebook.rs`:
```rust
//! Lloyd-Max codebook tables for multiple bit-widths.
```

`src/distance.rs`:
```rust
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
```

`src/hnsw.rs`:
```rust
//! HNSW graph implementation (Malkov & Yashunin 2016).
```

`src/index.rs`:
```rust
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

impl<K: std::hash::Hash + Eq + Clone + Send + Sync> TurboIndex<K> {
    pub fn new(_config: TurboIndexConfig) -> Self {
        Self { _phantom: std::marker::PhantomData }
    }
}
```

`src/quantize.rs`:
```rust
//! TurboQuant vector quantization.

/// Configuration for TurboQuant quantizer.
#[derive(Debug, Clone)]
pub struct TurboQuantConfig {
    pub dim: usize,
    pub bits: usize,
    pub seed: u64,
}

impl Default for TurboQuantConfig {
    fn default() -> Self {
        Self { dim: 128, bits: 4, seed: 42 }
    }
}

/// Precomputed quantization state.
pub struct TurboQuantCodebook;

/// A quantized vector.
#[derive(Debug, Clone)]
pub struct QuantizedVector {
    pub indices: Vec<u8>,
    pub norm: f64,
}
```

- [ ] **Step 5: Verify it compiles**

Run: `cargo check`

- [ ] **Step 6: Commit**

```bash
git add -A
git commit -m "feat: project scaffold with Cargo.toml, licenses, stub modules"
```

---

### Task 2: Lloyd-Max codebook tables

**Files:**
- Modify: `src/codebook.rs`

- [ ] **Step 1: Implement codebook module**

```rust
//! Lloyd-Max codebook tables for multiple bit-widths.
//!
//! Provides precomputed optimal quantizer centroids for N(0, 1/d) distributions
//! at 2, 3, 4, and 8 bits per coordinate. Centroids are scaled by 1/sqrt(dim).

/// Standard N(0,1) Lloyd-Max centroids for 2-bit (4 levels).
const CENTROIDS_2BIT: &[f64] = &[-1.510, -0.4528, 0.4528, 1.510];

/// Standard N(0,1) Lloyd-Max centroids for 3-bit (8 levels).
const CENTROIDS_3BIT: &[f64] = &[
    -1.748, -1.050, -0.5006, -0.08942,
     0.08942, 0.5006, 1.050, 1.748,
];

/// Standard N(0,1) Lloyd-Max centroids for 4-bit (16 levels).
const CENTROIDS_4BIT: &[f64] = &[
    -2.733, -2.069, -1.618, -1.256, -0.9424, -0.6568, -0.3882, -0.1284,
     0.1284, 0.3882, 0.6568, 0.9424, 1.256, 1.618, 2.069, 2.733,
];

/// Get Lloyd-Max codebook (centroids + decision boundaries) for the given dimension and bit-width.
///
/// Returns (centroids, boundaries) scaled by 1/sqrt(dim).
/// Supports bits = 2, 3, 4. For bits = 8, use `compute_codebook_iterative`.
pub fn lloyd_max_codebook(dim: usize, bits: usize) -> (Vec<f64>, Vec<f64>) {
    let std_centroids: &[f64] = match bits {
        2 => CENTROIDS_2BIT,
        3 => CENTROIDS_3BIT,
        4 => CENTROIDS_4BIT,
        8 => {
            // Compute iteratively for 256 levels
            return compute_codebook_iterative(dim, 8);
        }
        _ => panic!("Unsupported bit-width: {bits}. Supported: 2, 3, 4, 8"),
    };

    let scale = 1.0 / (dim as f64).sqrt();
    let centroids: Vec<f64> = std_centroids.iter().map(|&c| c * scale).collect();
    let boundaries: Vec<f64> = centroids.windows(2).map(|w| (w[0] + w[1]) / 2.0).collect();
    (centroids, boundaries)
}

/// Iterative Lloyd-Max optimization for arbitrary bit-width on N(0, 1/d).
///
/// Runs ~300 iterations of the Lloyd-Max algorithm using numerical integration
/// (Simpson's rule) over the Gaussian PDF with sigma = 1/sqrt(dim).
fn compute_codebook_iterative(dim: usize, bits: usize) -> (Vec<f64>, Vec<f64>) {
    let num_levels = 1usize << bits;
    let sigma = 1.0 / (dim as f64).sqrt();

    // Initialize centroids uniformly over [-3*sigma, 3*sigma]
    let range = 3.0 * sigma;
    let step = 2.0 * range / num_levels as f64;
    let mut centroids: Vec<f64> = (0..num_levels)
        .map(|i| -range + step * (i as f64 + 0.5))
        .collect();

    // Gaussian PDF
    let pdf = |x: f64| -> f64 {
        (-x * x / (2.0 * sigma * sigma)).exp() / (sigma * (2.0 * std::f64::consts::PI).sqrt())
    };

    // Numerical integration via Simpson's rule
    let integrate = |a: f64, b: f64, f: &dyn Fn(f64) -> f64| -> f64 {
        let n = 100; // quadrature points
        let h = (b - a) / n as f64;
        let mut sum = f(a) + f(b);
        for i in 1..n {
            let x = a + i as f64 * h;
            sum += if i % 2 == 0 { 2.0 * f(x) } else { 4.0 * f(x) };
        }
        sum * h / 3.0
    };

    // Lloyd-Max iterations
    for _ in 0..300 {
        // Update boundaries (midpoints)
        let boundaries: Vec<f64> = centroids.windows(2).map(|w| (w[0] + w[1]) / 2.0).collect();

        // Update centroids (conditional expectations)
        let mut new_centroids = Vec::with_capacity(num_levels);
        for k in 0..num_levels {
            let lo = if k == 0 { -6.0 * sigma } else { boundaries[k - 1] };
            let hi = if k == num_levels - 1 { 6.0 * sigma } else { boundaries[k] };

            let numerator = integrate(lo, hi, &|x| x * pdf(x));
            let denominator = integrate(lo, hi, &pdf);

            if denominator.abs() > 1e-15 {
                new_centroids.push(numerator / denominator);
            } else {
                new_centroids.push(centroids[k]); // keep old if region is empty
            }
        }
        centroids = new_centroids;
    }

    let boundaries: Vec<f64> = centroids.windows(2).map(|w| (w[0] + w[1]) / 2.0).collect();
    (centroids, boundaries)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_4bit_has_16_centroids() {
        let (c, b) = lloyd_max_codebook(128, 4);
        assert_eq!(c.len(), 16);
        assert_eq!(b.len(), 15);
    }

    #[test]
    fn test_2bit_has_4_centroids() {
        let (c, b) = lloyd_max_codebook(128, 2);
        assert_eq!(c.len(), 4);
        assert_eq!(b.len(), 3);
    }

    #[test]
    fn test_3bit_has_8_centroids() {
        let (c, b) = lloyd_max_codebook(128, 3);
        assert_eq!(c.len(), 8);
        assert_eq!(b.len(), 7);
    }

    #[test]
    fn test_centroids_symmetric() {
        for bits in [2, 3, 4] {
            let (c, _) = lloyd_max_codebook(128, bits);
            let n = c.len();
            for i in 0..n / 2 {
                assert!(
                    (c[i] + c[n - 1 - i]).abs() < 1e-6,
                    "bits={bits}: c[{i}]={} + c[{}]={} != 0",
                    c[i], n - 1 - i, c[n - 1 - i]
                );
            }
        }
    }

    #[test]
    fn test_centroids_sorted() {
        for bits in [2, 3, 4] {
            let (c, b) = lloyd_max_codebook(128, bits);
            for w in c.windows(2) { assert!(w[0] < w[1]); }
            for w in b.windows(2) { assert!(w[0] < w[1]); }
        }
    }

    #[test]
    fn test_8bit_iterative() {
        let (c, b) = lloyd_max_codebook(128, 8);
        assert_eq!(c.len(), 256);
        assert_eq!(b.len(), 255);
        // Should be sorted
        for w in c.windows(2) { assert!(w[0] < w[1]); }
        // Should be roughly symmetric
        let mid = c.len() / 2;
        assert!((c[mid - 1] + c[mid]).abs() < 0.01);
    }

    #[test]
    #[should_panic(expected = "Unsupported bit-width")]
    fn test_unsupported_bitwidth() {
        lloyd_max_codebook(128, 5);
    }
}
```

- [ ] **Step 2: Run tests**

Run: `cargo test codebook -- --nocapture`
Expected: 6 tests pass

- [ ] **Step 3: Commit**

```bash
git add src/codebook.rs
git commit -m "feat(codebook): Lloyd-Max tables for 2/3/4/8-bit quantization"
```

---

### Task 3: TurboQuant quantizer

**Files:**
- Modify: `src/quantize.rs`

Extract from repotoire's `src/quantize/turbo_quant.rs`. Key changes:
- Use `crate::codebook::lloyd_max_codebook` instead of inline `lloyd_max_codebook_4bit`
- Support arbitrary bit-widths via `config.bits`
- Feature-gate serde: `#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]`
- Keep: TurboQuantConfig, TurboQuantCodebook, QuantizedVector, DistanceTable
- Keep: pack_4bit, unpack_4bit (v0.1 uses 4-bit packing only. 2-bit and 8-bit packing deferred — store unpacked u8 indices for non-4-bit widths, accept memory overhead. 3-bit doesn't align to bytes so also uses unpacked u8.)
- Keep: quantize_scalar, build_distance_table, adc_distance
- Keep: all tests
- Drop: knn_search, knn_search_rerank (replaced by TurboIndex)

The file is ~250 lines. The source to extract from is at:
`/home/zach/personal/repotoire/repotoire/repotoire-cli/src/quantize/turbo_quant.rs`

- [ ] **Step 1: Write the full quantize.rs**

Read `/home/zach/personal/repotoire/repotoire/repotoire-cli/src/quantize/turbo_quant.rs` and extract into `src/quantize.rs` with these changes:

1. Replace `lloyd_max_codebook_4bit(d)` call with `crate::codebook::lloyd_max_codebook(d, b)` (multi-bitwidth)
2. Change serde derives to `#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]`
3. Remove `knn_search` and `knn_search_rerank` methods (replaced by TurboIndex)
4. Remove `uniform_codebook_4bit` (was only for benchmarking)
5. Keep: TurboQuantConfig, TurboQuantCodebook, QuantizedVector, DistanceTable
6. Keep: pack_4bit, unpack_4bit, quantize_scalar (all pub)
7. Keep: new(), quantize(), reconstruct(), build_distance_table(), adc_distance() (all pub)
8. Keep: all unit tests (pack/unpack, codebook, rotation, cosine, norm, ADC)
9. Add `use crate::codebook::lloyd_max_codebook;` at the top
10. The `TurboQuantConfig.bits` field is used by `new()` to select the right codebook

- [ ] **Step 2: Run tests**

Run: `cargo test quantize -- --nocapture`
Expected: all quantizer tests pass (pack/unpack, codebook, rotation, cosine, ADC)

- [ ] **Step 3: Commit**

```bash
git add src/quantize.rs
git commit -m "feat(quantize): TurboQuant quantizer extracted from repotoire"
```

---

### Task 4: HNSW graph

**Files:**
- Modify: `src/hnsw.rs`

This is the largest task — ~600 lines. Implement from the Malkov & Yashunin 2016 paper.

- [ ] **Step 1: Data structures**

```rust
use crate::quantize::{QuantizedVector, TurboQuantCodebook, DistanceTable};

/// A single node in the HNSW graph.
pub(crate) struct HnswNode {
    pub vector: QuantizedVector,
    pub neighbors: Vec<Vec<u32>>,  // neighbors[layer] = vec of node IDs
    pub max_layer: usize,
}

/// HNSW graph configuration.
pub(crate) struct HnswConfig {
    pub m: usize,              // max neighbors per layer
    pub m_max0: usize,          // max neighbors at layer 0 (2*m)
    pub ef_construction: usize,
    pub ml: f64,                // 1/ln(m)
}

/// The HNSW graph.
pub(crate) struct HnswGraph {
    pub nodes: Vec<HnswNode>,
    pub entry_point: Option<u32>,
    pub max_layer: usize,
    config: HnswConfig,
}
```

- [ ] **Step 2: Layer assignment**

```rust
impl HnswGraph {
    pub fn new(m: usize, ef_construction: usize) -> Self {
        Self {
            nodes: Vec::new(),
            entry_point: None,
            max_layer: 0,
            config: HnswConfig {
                m,
                m_max0: 2 * m,
                ef_construction,
                ml: 1.0 / (m as f64).ln(),
            },
        }
    }

    /// Assign a random layer level for a new node.
    fn random_level(&self, rng: &mut impl rand::Rng) -> usize {
        let r: f64 = rng.random();
        (-r.ln() * self.config.ml).floor() as usize
    }
}
```

- [ ] **Step 3: Greedy search (single nearest, used for upper layers)**

```rust
    /// Greedy search from a start node, returning the nearest node at the given layer.
    fn greedy_search_layer(
        &self,
        table: &DistanceTable,
        codebook: &TurboQuantCodebook,
        start: u32,
        layer: usize,
    ) -> u32 {
        let mut current = start;
        let mut current_dist = codebook.adc_distance(table, &self.nodes[current as usize].vector);

        loop {
            let mut changed = false;
            for &neighbor in &self.nodes[current as usize].neighbors[layer] {
                let dist = codebook.adc_distance(table, &self.nodes[neighbor as usize].vector);
                if dist < current_dist {
                    current = neighbor;
                    current_dist = dist;
                    changed = true;
                }
            }
            if !changed { break; }
        }
        current
    }
```

- [ ] **Step 4: Beam search (ef candidates, used for layer 0 and construction)**

```rust
    /// Beam search returning ef nearest candidates at a given layer.
    fn search_layer(
        &self,
        table: &DistanceTable,
        codebook: &TurboQuantCodebook,
        entry: u32,
        ef: usize,
        layer: usize,
    ) -> Vec<(u32, f64)> {
        use std::collections::{BinaryHeap, HashSet};
        use std::cmp::Ordering;

        #[derive(PartialEq)]
        struct Candidate(f64, u32); // (distance, node_id)
        impl Eq for Candidate {}
        impl PartialOrd for Candidate {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                other.0.partial_cmp(&self.0) // min-heap by distance
            }
        }
        impl Ord for Candidate {
            fn cmp(&self, other: &Self) -> Ordering {
                self.partial_cmp(other).unwrap_or(Ordering::Equal)
            }
        }

        let entry_dist = codebook.adc_distance(table, &self.nodes[entry as usize].vector);
        let mut visited = HashSet::new();
        visited.insert(entry);

        let mut candidates = BinaryHeap::new(); // min-heap (closest first)
        candidates.push(Candidate(entry_dist, entry));

        let mut results: Vec<(u32, f64)> = vec![(entry, entry_dist)];

        while let Some(Candidate(dist, node)) = candidates.pop() {
            // If this candidate is farther than the worst in results and we have ef, stop
            if results.len() >= ef {
                let worst = results.iter().map(|(_, d)| *d).fold(f64::NEG_INFINITY, f64::max);
                if dist > worst { break; }
            }

            for &neighbor in &self.nodes[node as usize].neighbors[layer] {
                if visited.contains(&neighbor) { continue; }
                visited.insert(neighbor);

                let n_dist = codebook.adc_distance(table, &self.nodes[neighbor as usize].vector);

                if results.len() < ef {
                    results.push((neighbor, n_dist));
                    candidates.push(Candidate(n_dist, neighbor));
                } else {
                    let worst_idx = results.iter().enumerate()
                        .max_by(|a, b| a.1.1.partial_cmp(&b.1.1).unwrap_or(Ordering::Equal))
                        .map(|(i, _)| i);
                    if let Some(wi) = worst_idx {
                        if n_dist < results[wi].1 {
                            results[wi] = (neighbor, n_dist);
                            candidates.push(Candidate(n_dist, neighbor));
                        }
                    }
                }
            }
        }

        results.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));
        results
    }
```

- [ ] **Step 5: Insert**

```rust
    /// Insert a pre-quantized vector into the graph.
    /// `original` is the uncompressed vector for higher-quality ADC table construction.
    pub fn insert(
        &mut self,
        vector: QuantizedVector,
        original: &[f64],
        codebook: &TurboQuantCodebook,
        rng: &mut impl rand::Rng,
    ) -> u32 {
        let level = self.random_level(rng);
        let node_id = self.nodes.len() as u32;

        // Create node with empty neighbor lists for each layer
        self.nodes.push(HnswNode {
            vector,
            neighbors: (0..=level).map(|_| Vec::new()).collect(),
            max_layer: level,
        });

        // First node — set as entry point
        let entry = match self.entry_point {
            Some(ep) => ep,
            None => {
                self.entry_point = Some(node_id);
                self.max_layer = level;
                return node_id;
            }
        };

        // Build ADC table from the original uncompressed vector (higher quality)
        let table = codebook.build_distance_table(original);

        // Phase 1: Greedy descent from entry point through upper layers
        let mut current = entry;
        for layer in (level + 1..=self.max_layer).rev() {
            current = self.greedy_search_layer(&table, codebook, current, layer);
        }

        // Phase 2: Insert at each layer from level down to 0
        let top = level.min(self.max_layer);
        for layer in (0..=top).rev() {
            let neighbors = self.search_layer(&table, codebook, current, self.config.ef_construction, layer);
            let m_max = if layer == 0 { self.config.m_max0 } else { self.config.m };

            // Select M closest
            let selected: Vec<u32> = neighbors.iter().take(m_max).map(|(id, _)| *id).collect();

            // Add edges: node_id → selected
            self.nodes[node_id as usize].neighbors[layer] = selected.clone();

            // Add reverse edges: selected → node_id (with pruning)
            for &neighbor in &selected {
                let n = neighbor as usize;
                if layer < self.nodes[n].neighbors.len() {
                    self.nodes[n].neighbors[layer].push(node_id);
                    // Prune if over capacity
                    if self.nodes[n].neighbors[layer].len() > m_max {
                        // Keep closest m_max
                        let n_table = codebook.build_distance_table(
                            &codebook.reconstruct(&self.nodes[n].vector)
                        );
                        let mut scored: Vec<(u32, f64)> = self.nodes[n].neighbors[layer]
                            .iter()
                            .map(|&id| (id, codebook.adc_distance(&n_table, &self.nodes[id as usize].vector)))
                            .collect();
                        scored.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
                        scored.truncate(m_max);
                        self.nodes[n].neighbors[layer] = scored.into_iter().map(|(id, _)| id).collect();
                    }
                }
            }

            if !neighbors.is_empty() {
                current = neighbors[0].0; // closest neighbor as entry for next layer
            }
        }

        // Update entry point if new node has higher layer
        if level > self.max_layer {
            self.entry_point = Some(node_id);
            self.max_layer = level;
        }

        node_id
    }
```

- [ ] **Step 6: Search**

```rust
    /// Search for k nearest neighbors using ADC.
    pub fn search(
        &self,
        query: &[f64],
        codebook: &TurboQuantCodebook,
        k: usize,
        ef_search: usize,
    ) -> Vec<(u32, f64)> {
        let entry = match self.entry_point {
            Some(ep) => ep,
            None => return vec![],
        };

        let table = codebook.build_distance_table(query);

        // Greedy descent through upper layers
        let mut current = entry;
        for layer in (1..=self.max_layer).rev() {
            current = self.greedy_search_layer(&table, codebook, current, layer);
        }

        // Beam search at layer 0
        let mut results = self.search_layer(&table, codebook, current, ef_search, 0);
        results.truncate(k);
        results
    }
```

- [ ] **Step 7: Write tests**

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantize::{TurboQuantCodebook, TurboQuantConfig};
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    fn make_codebook() -> TurboQuantCodebook {
        TurboQuantCodebook::new(TurboQuantConfig { dim: 32, bits: 4, seed: 42 })
    }

    fn random_vec(rng: &mut ChaCha8Rng, dim: usize) -> Vec<f64> {
        use rand::Rng;
        (0..dim).map(|_| {
            let u1: f64 = rng.random();
            let u2: f64 = rng.random();
            (-2.0 * (1.0 - u1).ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        }).collect()
    }

    #[test]
    fn test_empty_graph_search() {
        let cb = make_codebook();
        let graph = HnswGraph::new(16, 200);
        let query = vec![0.0; 32];
        let results = graph.search(&query, &cb, 10, 100);
        assert!(results.is_empty());
    }

    #[test]
    fn test_single_insert_and_search() {
        let cb = make_codebook();
        let mut graph = HnswGraph::new(16, 200);
        let mut rng = ChaCha8Rng::seed_from_u64(123);
        let v = random_vec(&mut rng, 32);
        let qv = cb.quantize(&v);
        graph.insert(qv, &v, &cb, &mut rng);

        let results = graph.search(&v, &cb, 1, 100);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].0, 0); // should find the only node
    }

    #[test]
    fn test_insert_100_search_10() {
        let cb = make_codebook();
        let mut graph = HnswGraph::new(16, 200);
        let mut rng = ChaCha8Rng::seed_from_u64(456);

        let vecs: Vec<Vec<f64>> = (0..100).map(|_| random_vec(&mut rng, 32)).collect();
        for v in &vecs {
            let qv = cb.quantize(v);
            graph.insert(qv, &cb, &mut rng);
        }

        // Search for the first vector — should find itself as nearest
        let results = graph.search(&vecs[0], &cb, 10, 100);
        assert_eq!(results.len(), 10);
        assert_eq!(results[0].0, 0); // nearest should be itself
        // Results should be sorted by distance
        for w in results.windows(2) {
            assert!(w[0].1 <= w[1].1);
        }
    }

    #[test]
    fn test_random_level_distribution() {
        let graph = HnswGraph::new(16, 200);
        let mut rng = ChaCha8Rng::seed_from_u64(789);
        let levels: Vec<usize> = (0..1000).map(|_| graph.random_level(&mut rng)).collect();
        // Most should be layer 0
        let layer0 = levels.iter().filter(|&&l| l == 0).count();
        assert!(layer0 > 500, "expected majority at layer 0, got {layer0}");
        // Some should be higher
        let higher = levels.iter().filter(|&&l| l > 0).count();
        assert!(higher > 50, "expected some higher layers, got {higher}");
    }
}
```

- [ ] **Step 8: Run tests**

Run: `cargo test hnsw -- --nocapture`

- [ ] **Step 9: Commit**

```bash
git add src/hnsw.rs
git commit -m "feat(hnsw): custom HNSW graph with ADC distance integration"
```

---

### Task 5: TurboIndex orchestration

**Files:**
- Modify: `src/index.rs`

- [ ] **Step 1: Implement TurboIndex**

```rust
use crate::distance::{Distance, SearchResult};
use crate::hnsw::HnswGraph;
use crate::quantize::{TurboQuantCodebook, TurboQuantConfig};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::collections::HashMap;
use std::hash::Hash;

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
            dim: 128, bits: 4, distance: Distance::Cosine,
            m: 16, ef_construction: 200, ef_search: 100, seed: 42,
        }
    }
}

/// Quantized HNSW index with user key mapping.
pub struct TurboIndex<K: Hash + Eq + Clone + Send + Sync> {
    graph: HnswGraph,
    codebook: TurboQuantCodebook,
    config: TurboIndexConfig,
    key_to_id: HashMap<K, u32>,
    id_to_key: Vec<K>,
    rng: ChaCha8Rng,
}

impl<K: Hash + Eq + Clone + Send + Sync> TurboIndex<K> {
    pub fn new(config: TurboIndexConfig) -> Self {
        let codebook = TurboQuantCodebook::new(TurboQuantConfig {
            dim: config.dim,
            bits: config.bits,
            seed: config.seed,
        });
        let graph = HnswGraph::new(config.m, config.ef_construction);
        let rng = ChaCha8Rng::seed_from_u64(config.seed);
        Self {
            graph, codebook, config,
            key_to_id: HashMap::new(),
            id_to_key: Vec::new(),
            rng,
        }
    }

    /// Insert a vector with a user key.
    pub fn insert(&mut self, key: K, vector: &[f64]) {
        let qv = self.codebook.quantize(vector);
        let node_id = self.graph.insert(qv, vector, &self.codebook, &mut self.rng);
        self.key_to_id.insert(key.clone(), node_id);
        self.id_to_key.push(key);
    }

    /// Search for k nearest neighbors.
    pub fn search(&self, query: &[f64], k: usize) -> Vec<SearchResult<K>> {
        let results = self.graph.search(query, &self.codebook, k, self.config.ef_search);
        results.into_iter().map(|(id, dist)| {
            let cos_dist = match self.config.distance {
                Distance::Cosine => 1.0 - dist / 2.0, // convert squared L2 to cosine sim
                Distance::L2 => dist,
            };
            SearchResult {
                key: self.id_to_key[id as usize].clone(),
                distance: cos_dist,
            }
        }).collect()
    }

    /// Number of vectors in the index.
    pub fn len(&self) -> usize { self.id_to_key.len() }

    /// Whether the index is empty.
    pub fn is_empty(&self) -> bool { self.id_to_key.is_empty() }
}
```

- [ ] **Step 2: Write tests**

```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_insert_and_search() {
        let mut index = TurboIndex::<u64>::new(TurboIndexConfig {
            dim: 32, bits: 4, ..Default::default()
        });

        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let vecs: Vec<Vec<f64>> = (0..50).map(|_| {
            use rand::Rng;
            (0..32).map(|_| {
                let u1: f64 = rng.random();
                let u2: f64 = rng.random();
                (-2.0 * (1.0 - u1).ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
            }).collect()
        }).collect();

        for (i, v) in vecs.iter().enumerate() {
            index.insert(i as u64, v);
        }
        assert_eq!(index.len(), 50);

        let results = index.search(&vecs[0], 5);
        assert_eq!(results.len(), 5);
        assert_eq!(results[0].key, 0); // should find itself
    }

    #[test]
    fn test_empty_search() {
        let index = TurboIndex::<u64>::new(TurboIndexConfig {
            dim: 32, bits: 4, ..Default::default()
        });
        let results = index.search(&vec![0.0; 32], 10);
        assert!(results.is_empty());
    }
}
```

- [ ] **Step 3: Run tests**

Run: `cargo test index -- --nocapture`

- [ ] **Step 4: Commit**

```bash
git add src/index.rs
git commit -m "feat(index): TurboIndex combining quantizer + HNSW + key mapping"
```

---

### Task 6: Example + benchmark

**Files:**
- Create: `examples/basic.rs`
- Create: `benches/throughput.rs`

- [ ] **Step 1: Create basic example**

```rust
//! Basic tqvec usage example.
//!
//! Run: cargo run --example basic

use tqvec::{TurboIndex, TurboIndexConfig, Distance};

fn main() {
    let config = TurboIndexConfig {
        dim: 128,
        bits: 4,
        distance: Distance::Cosine,
        ..Default::default()
    };
    let mut index = TurboIndex::<u64>::new(config);

    // Insert 1000 random vectors
    let mut rng = rand::rng();
    let vecs: Vec<Vec<f64>> = (0..1000).map(|_| {
        use rand::Rng;
        (0..128).map(|_| rng.random::<f64>() - 0.5).collect()
    }).collect();

    for (i, v) in vecs.iter().enumerate() {
        index.insert(i as u64, v);
    }
    println!("Indexed {} vectors", index.len());

    // Search
    let results = index.search(&vecs[0], 5);
    println!("Top 5 neighbors of vector 0:");
    for r in &results {
        println!("  key={}, distance={:.4}", r.key, r.distance);
    }
}
```

- [ ] **Step 2: Create criterion benchmark**

```rust
use criterion::{criterion_group, criterion_main, Criterion};
use tqvec::{TurboIndex, TurboIndexConfig, TurboQuantCodebook, TurboQuantConfig, Distance};

fn bench_quantize(c: &mut Criterion) {
    let cb = TurboQuantCodebook::new(TurboQuantConfig { dim: 128, bits: 4, seed: 42 });
    let v: Vec<f64> = (0..128).map(|i| (i as f64) * 0.01).collect();
    c.bench_function("quantize_128d_4bit", |b| {
        b.iter(|| cb.quantize(&v));
    });
}

fn bench_adc_distance(c: &mut Criterion) {
    let cb = TurboQuantCodebook::new(TurboQuantConfig { dim: 128, bits: 4, seed: 42 });
    let v: Vec<f64> = (0..128).map(|i| (i as f64) * 0.01).collect();
    let qv = cb.quantize(&v);
    let table = cb.build_distance_table(&v);
    c.bench_function("adc_distance_128d", |b| {
        b.iter(|| cb.adc_distance(&table, &qv));
    });
}

fn bench_search(c: &mut Criterion) {
    let mut index = TurboIndex::<u64>::new(TurboIndexConfig {
        dim: 128, bits: 4, distance: Distance::Cosine, ..Default::default()
    });
    let vecs: Vec<Vec<f64>> = (0..10_000).map(|i| {
        (0..128).map(|j| ((i * 128 + j) as f64 * 0.001).sin()).collect()
    }).collect();
    for (i, v) in vecs.iter().enumerate() { index.insert(i as u64, v); }

    let query = &vecs[0];
    c.bench_function("search_10k_k10", |b| {
        b.iter(|| index.search(query, 10));
    });
}

criterion_group!(benches, bench_quantize, bench_adc_distance, bench_search);
criterion_main!(benches);
```

- [ ] **Step 3: Run example**

Run: `cargo run --example basic`

- [ ] **Step 4: Run benchmarks**

Run: `cargo bench`

- [ ] **Step 5: Commit**

```bash
git add examples/ benches/
git commit -m "feat: add basic example and criterion benchmarks"
```

---

### Task 7: Final verification + README

- [ ] **Step 1: Run full test suite**

Run: `cargo test`

- [ ] **Step 2: Run clippy**

Run: `cargo clippy -- -D warnings`

- [ ] **Step 3: Run fmt**

Run: `cargo fmt -- --check`

- [ ] **Step 4: Create README.md**

Write a README with:
- One-sentence description
- Quick start code example (from the spec's API section)
- Feature list (quantization, HNSW, ADC, multi-bitwidth)
- Benchmark results (from criterion run)
- License

- [ ] **Step 5: Run example one more time**

Run: `cargo run --example basic`

- [ ] **Step 6: Commit**

```bash
git add -A
git commit -m "docs: add README, final verification"
```

- [ ] **Step 7: Create GitHub repo and push**

```bash
gh repo create Zach-hammad/tqvec --public --description "Near-optimal vector quantization + HNSW search for Rust" --source .
git push -u origin main
```
