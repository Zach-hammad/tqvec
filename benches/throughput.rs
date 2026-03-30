use criterion::{criterion_group, criterion_main, Criterion};
use tqvec::{Distance, TurboIndex, TurboIndexConfig, TurboQuantCodebook, TurboQuantConfig};

fn bench_quantize(c: &mut Criterion) {
    let cb = TurboQuantCodebook::new(TurboQuantConfig {
        dim: 128,
        bits: 4,
        seed: 42,
    });
    let v: Vec<f64> = (0..128).map(|i| (i as f64) * 0.01).collect();
    c.bench_function("quantize_128d_4bit", |b| {
        b.iter(|| cb.quantize(&v));
    });
}

fn bench_adc_distance(c: &mut Criterion) {
    let cb = TurboQuantCodebook::new(TurboQuantConfig {
        dim: 128,
        bits: 4,
        seed: 42,
    });
    let v: Vec<f64> = (0..128).map(|i| (i as f64) * 0.01).collect();
    let qv = cb.quantize(&v);
    let table = cb.build_distance_table(&v);
    c.bench_function("adc_distance_128d", |b| {
        b.iter(|| cb.adc_distance(&table, &qv));
    });
}

fn bench_search(c: &mut Criterion) {
    let mut index = TurboIndex::<u64>::new(TurboIndexConfig {
        dim: 128,
        bits: 4,
        distance: Distance::Cosine,
        ..Default::default()
    });
    let vecs: Vec<Vec<f64>> = (0..10_000)
        .map(|i| {
            (0..128)
                .map(|j| ((i * 128 + j) as f64 * 0.001).sin())
                .collect()
        })
        .collect();
    for (i, v) in vecs.iter().enumerate() {
        index.insert(i as u64, v);
    }

    let query = &vecs[0];
    c.bench_function("search_10k_k10", |b| {
        b.iter(|| index.search(query, 10));
    });
}

criterion_group!(benches, bench_quantize, bench_adc_distance, bench_search);
criterion_main!(benches);
