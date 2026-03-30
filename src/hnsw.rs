//! HNSW graph implementation (Malkov & Yashunin 2016).
//!
//! Hierarchical Navigable Small World graph for approximate nearest neighbor search.
//! Uses ADC (Asymmetric Distance Computation) via TurboQuant for compressed distance calculations.

use crate::quantize::{QuantizedVector, TurboQuantCodebook, DistanceTable};

/// A single node in the HNSW graph.
pub(crate) struct HnswNode {
    pub vector: QuantizedVector,
    pub neighbors: Vec<Vec<u32>>, // neighbors[layer] = vec of node IDs
    pub max_layer: usize,
}

/// HNSW graph configuration.
pub(crate) struct HnswConfig {
    pub m: usize,              // max neighbors per layer
    pub m_max0: usize,         // max neighbors at layer 0 (2*m)
    pub ef_construction: usize,
    pub ml: f64,               // 1/ln(m)
}

/// The HNSW graph.
pub(crate) struct HnswGraph {
    pub nodes: Vec<HnswNode>,
    pub entry_point: Option<u32>,
    pub max_layer: usize,
    config: HnswConfig,
}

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
            if !changed {
                break;
            }
        }
        current
    }

    /// Beam search returning ef nearest candidates at a given layer.
    fn search_layer(
        &self,
        table: &DistanceTable,
        codebook: &TurboQuantCodebook,
        entry: u32,
        ef: usize,
        layer: usize,
    ) -> Vec<(u32, f64)> {
        use std::cmp::Ordering;
        use std::collections::{BinaryHeap, HashSet};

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
                let worst = results
                    .iter()
                    .map(|(_, d)| *d)
                    .fold(f64::NEG_INFINITY, f64::max);
                if dist > worst {
                    break;
                }
            }

            for &neighbor in &self.nodes[node as usize].neighbors[layer] {
                if visited.contains(&neighbor) {
                    continue;
                }
                visited.insert(neighbor);

                let n_dist =
                    codebook.adc_distance(table, &self.nodes[neighbor as usize].vector);

                if results.len() < ef {
                    results.push((neighbor, n_dist));
                    candidates.push(Candidate(n_dist, neighbor));
                } else {
                    let worst_idx = results
                        .iter()
                        .enumerate()
                        .max_by(|a, b| {
                            a.1 .1
                                .partial_cmp(&b.1 .1)
                                .unwrap_or(Ordering::Equal)
                        })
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

        results.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        results
    }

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
            let neighbors = self.search_layer(
                &table,
                codebook,
                current,
                self.config.ef_construction,
                layer,
            );
            let m_max = if layer == 0 {
                self.config.m_max0
            } else {
                self.config.m
            };

            // Select M closest
            let selected: Vec<u32> =
                neighbors.iter().take(m_max).map(|(id, _)| *id).collect();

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
                        let n_table = codebook
                            .build_distance_table(&codebook.reconstruct(&self.nodes[n].vector));
                        let mut scored: Vec<(u32, f64)> = self.nodes[n].neighbors[layer]
                            .iter()
                            .map(|&id| {
                                (
                                    id,
                                    codebook
                                        .adc_distance(&n_table, &self.nodes[id as usize].vector),
                                )
                            })
                            .collect();
                        scored.sort_by(|a, b| {
                            a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal)
                        });
                        scored.truncate(m_max);
                        self.nodes[n].neighbors[layer] =
                            scored.into_iter().map(|(id, _)| id).collect();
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantize::{TurboQuantCodebook, TurboQuantConfig};
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    fn make_codebook() -> TurboQuantCodebook {
        TurboQuantCodebook::new(TurboQuantConfig {
            dim: 32,
            bits: 4,
            seed: 42,
        })
    }

    fn random_vec(rng: &mut ChaCha8Rng, dim: usize) -> Vec<f64> {
        use rand::Rng;
        (0..dim)
            .map(|_| {
                let u1: f64 = rng.random();
                let u2: f64 = rng.random();
                (-2.0 * (1.0 - u1).ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
            })
            .collect()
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
            graph.insert(qv, v, &cb, &mut rng);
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
