//! Basic tqvec usage example.
//!
//! Run: cargo run --example basic

use rand::Rng;
use tqvec::{Distance, TurboIndex, TurboIndexConfig};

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
    let vecs: Vec<Vec<f64>> = (0..1000)
        .map(|_| (0..128).map(|_| rng.random::<f64>() - 0.5).collect())
        .collect();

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
