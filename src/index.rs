//! TurboIndex: HNSW + TurboQuant quantization combined.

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

/// Quantized HNSW index with user key mapping.
pub struct TurboIndex<K: Hash + Eq + Clone> {
    graph: HnswGraph,
    codebook: TurboQuantCodebook,
    config: TurboIndexConfig,
    key_to_id: HashMap<K, u32>,
    id_to_key: Vec<K>,
    rng: ChaCha8Rng,
}

impl<K: Hash + Eq + Clone> TurboIndex<K> {
    pub fn new(config: TurboIndexConfig) -> Self {
        let codebook = TurboQuantCodebook::new(TurboQuantConfig {
            dim: config.dim,
            bits: config.bits,
            seed: config.seed,
        });
        let graph = HnswGraph::new(config.m, config.ef_construction);
        let rng = ChaCha8Rng::seed_from_u64(config.seed);
        Self {
            graph,
            codebook,
            config,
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
        let results = self
            .graph
            .search(query, &self.codebook, k, self.config.ef_search);
        results
            .into_iter()
            .map(|(id, dist)| {
                let cos_dist = match self.config.distance {
                    Distance::Cosine => dist / 2.0,
                    Distance::L2 => dist,
                };
                SearchResult {
                    key: self.id_to_key[id as usize].clone(),
                    distance: cos_dist,
                }
            })
            .collect()
    }

    /// Number of vectors in the index.
    pub fn len(&self) -> usize {
        self.id_to_key.len()
    }

    /// Whether the index is empty.
    pub fn is_empty(&self) -> bool {
        self.id_to_key.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_insert_and_search() {
        let mut index = TurboIndex::<u64>::new(TurboIndexConfig {
            dim: 32,
            bits: 4,
            ..Default::default()
        });

        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let vecs: Vec<Vec<f64>> = (0..50)
            .map(|_| {
                use rand::Rng;
                (0..32)
                    .map(|_| {
                        let u1: f64 = rng.random();
                        let u2: f64 = rng.random();
                        (-2.0 * (1.0 - u1).ln()).sqrt()
                            * (2.0 * std::f64::consts::PI * u2).cos()
                    })
                    .collect()
            })
            .collect();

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
            dim: 32,
            bits: 4,
            ..Default::default()
        });
        let results = index.search(&vec![0.0; 32], 10);
        assert!(results.is_empty());
    }
}
