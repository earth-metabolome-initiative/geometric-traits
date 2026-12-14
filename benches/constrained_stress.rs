//! Criterion benchmark for one step of the constrained stress layout on a
//! graph of 100 nodes, 150 edges and 10 groups with non-overlap.

use core::hint::black_box;

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use geometric_traits::{
    impls::{CSR2D, SquareCSR2D},
    prelude::*,
    traits::{
        EdgesBuilder,
        algorithms::constrained_stress::{
            Axis, ConstrainedStressLayout, ConstrainedStressProblem, GroupPadding, LayoutGroup,
            LayoutNode, SeparationConstraint, StressTerms,
        },
    },
};

const NODES: usize = 100;
const EDGES: usize = 150;
const GROUP_SIZE: usize = 10;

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

    fn unit(&mut self) -> f64 {
        f64::from(u32::try_from(self.next() & 0xFFFF_FFFF).unwrap()) / 4_294_967_296.0
    }
}

/// A spanning tree plus random edges, with downward constraints along every
/// third tree edge.
fn problem() -> ConstrainedStressProblem<f64> {
    let mut random = Lcg(7);
    let nodes = (0..NODES)
        .map(|_| {
            LayoutNode {
                center: [random.unit() * 1_000.0, random.unit() * 1_000.0],
                size: [40.0 + random.unit() * 80.0, 20.0 + random.unit() * 10.0],
            }
        })
        .collect();
    let mut edges = Vec::with_capacity(EDGES);
    let mut constraints = Vec::new();
    for node in 1..NODES {
        let parent = random.below(node);
        edges.push((parent, node));
        if node % 3 == 0 {
            constraints.push(SeparationConstraint {
                axis: Axis::Y,
                left: parent,
                right: node,
                gap: 60.0,
            });
        }
    }
    while edges.len() < EDGES {
        let (source, destination) = (random.below(NODES), random.below(NODES));
        if source < destination && !edges.contains(&(source, destination)) {
            edges.push((source, destination));
        }
    }
    edges.sort_unstable();
    let graph: SquareCSR2D<CSR2D<usize, usize, usize>> = DiEdgesBuilder::default()
        .expected_number_of_edges(edges.len())
        .expected_shape(NODES)
        .edges(edges.into_iter())
        .build()
        .unwrap();
    let padding = GroupPadding { x_min: 10.0, x_max: 10.0, y_min: 30.0, y_max: 10.0 };
    let groups = (0..NODES)
        .collect::<Vec<_>>()
        .chunks(GROUP_SIZE)
        .map(|members| LayoutGroup { members: members.to_vec(), padding })
        .collect();
    ConstrainedStressProblem {
        nodes,
        terms: graph.stress_terms(80.0, 400.0),
        constraints,
        avoid_overlaps: true,
        groups,
    }
}

fn bench_constrained_stress(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("constrained_stress_step");
    let mut layout = ConstrainedStressLayout::new(problem()).unwrap();
    for (label, steps_before) in [("first", 0), ("after_30", 30)] {
        for _ in 0..steps_before {
            layout.step();
        }
        group.bench_function(label, |bencher| {
            bencher.iter_batched(
                || layout.clone(),
                |mut layout| black_box(layout.step()),
                BatchSize::SmallInput,
            );
        });
    }
    group.finish();
}

criterion_group!(benches, bench_constrained_stress);
criterion_main!(benches);
