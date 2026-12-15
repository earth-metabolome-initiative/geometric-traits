//! Criterion benchmark for the crossing-minimal position of every node of
//! radial drawings of 10, 30 and 100 points with 1.5 edges per node.

use core::hint::black_box;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use geometric_traits::traits::algorithms::{
    constrained_stress::LayoutNode,
    crossing_minimal_position::{CrossingMinimalPosition, Placement, Region, StraightLineDrawing},
};

/// Linear congruential generator, enough for a fixed benchmark input.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 =
            self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }

    fn below(&mut self, bound: usize) -> usize {
        usize::try_from(self.next()).unwrap() % bound
    }
}

/// Nodes on a circle of radius 500 in a shuffled order, joined by a spanning
/// tree plus random edges.
fn radial(count: usize) -> StraightLineDrawing<f64> {
    let mut random = Lcg(7);
    let mut order: Vec<usize> = (0..count).collect();
    for index in (1..count).rev() {
        order.swap(index, random.below(index + 1));
    }
    let step = core::f64::consts::TAU / f64::from(u32::try_from(count).unwrap());
    let nodes = order
        .iter()
        .map(|&slot| {
            let angle = step * f64::from(u32::try_from(slot).unwrap());
            LayoutNode { center: [500.0 * angle.cos(), 500.0 * angle.sin()], size: [0.0, 0.0] }
        })
        .collect();
    let mut edges = Vec::with_capacity(count * 3 / 2);
    for node in 1..count {
        edges.push([random.below(node), node]);
    }
    while edges.len() < count * 3 / 2 {
        let (source, destination) = (random.below(count), random.below(count));
        if source < destination && !edges.contains(&[source, destination]) {
            edges.push([source, destination]);
        }
    }
    StraightLineDrawing { nodes, edges }
}

fn bench_crossing_minimal_position(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("crossing_minimal_position_every_node");
    group.sample_size(10);
    let region = Region::Rectangle { center: [0.0, 0.0], size: [1_600.0, 1_600.0] };
    for count in [10, 30, 100] {
        let solver = CrossingMinimalPosition::new(radial(count), |_, _| 1.0).unwrap();
        group.bench_with_input(BenchmarkId::from_parameter(count), &solver, |bencher, solver| {
            bencher.iter(|| {
                for (node, rectangle) in solver.nodes().iter().enumerate() {
                    let placement = Placement { preferred: rectangle.center, region };
                    black_box(solver.best_position(node, &placement, 1.0).unwrap());
                }
            });
        });
    }
    group.finish();
}

criterion_group!(benches, bench_crossing_minimal_position);
criterion_main!(benches);
