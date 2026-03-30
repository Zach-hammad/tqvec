# tqvec

Near-optimal vector quantization + HNSW search for Rust.

Combines [TurboQuant](https://arxiv.org/abs/2504.19874) (Zandieh et al. 2025) near-optimal vector quantization with a custom HNSW graph for compressed approximate nearest neighbor search.

## Quick Start

```rust
use tqvec::{TurboIndex, TurboIndexConfig, Distance};

let config = TurboIndexConfig {
    dim: 128,
    bits: 4,
    distance: Distance::Cosine,
    ..Default::default()
};
let mut index = TurboIndex::<u64>::new(config);

// Insert vectors
index.insert(0, &my_vector);
index.insert(1, &another_vector);

// Search
let results = index.search(&query, 10);
for r in &results {
    println!("key={}, distance={:.4}", r.key, r.distance);
}
```

## Features

- **TurboQuant quantization** — random orthogonal rotation + Lloyd-Max scalar quantization (2, 3, 4, 8-bit)
- **Custom HNSW graph** — hierarchical navigable small world with native ADC distance during traversal
- **Asymmetric Distance Computation** — precomputed distance tables for fast approximate search
- **8-14x memory reduction** — 4-bit quantization compresses 128D f64 vectors from 1024 bytes to ~72 bytes
- **0.995+ cosine similarity** — near-lossless compression quality at 4-bit
- **Key mapping** — generic `TurboIndex<K>` maps user keys (strings, IDs, etc.) to internal node IDs
- **Deterministic** — seeded RNG for reproducible results

## Benchmarks

Run with `cargo bench`:

```
cargo bench
```

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT License](LICENSE-MIT) at your option.
