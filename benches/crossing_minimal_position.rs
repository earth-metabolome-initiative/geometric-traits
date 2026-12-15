//! Criterion benchmark for one round of crossing-minimal node moves on a
//! radial drawing of 30 labelled nodes and 45 edges.

use core::hint::black_box;

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use geometric_traits::traits::algorithms::{
    constrained_stress::LayoutNode,
    crossing_minimal_position::{CrossingMinimalPosition, Placement, Region, StraightLineDrawing},
};

const NODES: usize = 30;
const EDGES: usize = 45;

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
fn drawing() -> StraightLineDrawing<f64> {
    let mut random = Lcg(7);
    let mut order: Vec<usize> = (0..NODES).collect();
    for index in (1..NODES).rev() {
        order.swap(index, random.below(index + 1));
    }
    let step = core::f64::consts::TAU / f64::from(u32::try_from(NODES).unwrap());
    let nodes = order
        .iter()
        .map(|&slot| {
            let angle = step * f64::from(u32::try_from(slot).unwrap());
            LayoutNode { center: [500.0 * angle.cos(), 500.0 * angle.sin()], size: [60.0, 20.0] }
        })
        .collect();
    let mut edges = Vec::with_capacity(EDGES);
    for node in 1..NODES {
        edges.push([random.below(node), node]);
    }
    while edges.len() < EDGES {
        let (source, destination) = (random.below(NODES), random.below(NODES));
        if source < destination && !edges.contains(&[source, destination]) {
            edges.push([source, destination]);
        }
    }
    StraightLineDrawing { nodes, edges }
}

fn bench_crossing_minimal_position(criterion: &mut Criterion) {
    let drawing = drawing();
    let placements: Vec<Placement<f64>> = drawing
        .nodes
        .iter()
        .map(|node| {
            Placement {
                preferred: node.center,
                region: Region::Disc { center: node.center, radius: 300.0 },
            }
        })
        .collect();
    criterion.bench_function("crossing_minimal_position_round_30_nodes", |bencher| {
        bencher.iter_batched(
            || CrossingMinimalPosition::new(drawing.clone(), |_, _| 1.0).unwrap(),
            |mut solver| black_box(solver.minimize_crossings(&placements, 5.0, 1).unwrap()),
            BatchSize::SmallInput,
        );
    });
}

criterion_group!(benches, bench_crossing_minimal_position);
criterion_main!(benches);
