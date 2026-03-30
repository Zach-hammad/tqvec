use criterion::criterion_group;
use criterion::criterion_main;

fn bench_placeholder(_c: &mut criterion::Criterion) {
    // TODO: implement benchmarks
}

criterion_group!(benches, bench_placeholder);
criterion_main!(benches);
