//! Criterion benchmarks for the multicriteria layout on the graphs of
//! `multicriteria_layout_graphlayouts.json.gz` and on lattices, in the
//! configurations of graphlayouts' `stress_radii` and `spx_major`.

#[path = "../tests/it/support/fixture_io.rs"]
mod fixture_io;

use core::hint::black_box;
use std::collections::VecDeque;

use criterion::{BatchSize, BenchmarkId, Criterion, criterion_group, criterion_main};
use fixture_io::load_fixture_json;
use geometric_traits::traits::algorithms::{
    constrained_stress::{LayoutNode, StressTerm},
    multicriteria_layout::{
        Criterion as LayoutCriterion, CrossingTerm, MulticriteriaLayout, MulticriteriaProblem,
        Phase, RadialTerm, Schedule,
    },
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    edges: Vec<[usize; 2]>,
    radii: Vec<f64>,
    start: Vec<[f64; 2]>,
}

/// Linear congruential generator, enough for fixed starting positions.
struct Lcg(u64);

impl Lcg {
    fn unit(&mut self) -> f64 {
        self.0 =
            self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        f64::from(u32::try_from(self.0 >> 32).unwrap()) / 4_294_967_296.0
    }
}

/// Graph of `rows` by `columns` nodes numbered row by row, with starting
/// positions spread over a square of side `2 * sqrt(n)`.
fn lattice(rows: usize, columns: usize) -> Case {
    let mut edges = Vec::new();
    for row in 0..rows {
        for column in 0..columns {
            let node = row * columns + column;
            if column + 1 < columns {
                edges.push([node, node + 1]);
            }
            if row + 1 < rows {
                edges.push([node, node + columns]);
            }
        }
    }
    let count = rows * columns;
    let half = f64::from(u32::try_from(count).unwrap()).sqrt();
    let mut random = Lcg(7);
    let start = (0..count)
        .map(|_| [(random.unit() * 2.0 - 1.0) * half, (random.unit() * 2.0 - 1.0) * half])
        .collect();
    Case { name: format!("lattice_{rows}x{columns}"), edges, radii: Vec::new(), start }
}

/// Stress terms over hop distances, weighted by their inverse square.
fn stress(case: &Case) -> Vec<StressTerm<f64>> {
    let count = case.start.len();
    let mut neighbours = vec![Vec::new(); count];
    for &[first, second] in &case.edges {
        neighbours[first].push(second);
        neighbours[second].push(first);
    }
    let mut terms = Vec::new();
    let mut hops = vec![usize::MAX; count];
    for source in 0..count {
        hops.fill(usize::MAX);
        hops[source] = 0;
        let mut queue = VecDeque::from([source]);
        while let Some(node) = queue.pop_front() {
            for &next in &neighbours[node] {
                if hops[next] == usize::MAX {
                    hops[next] = hops[node] + 1;
                    queue.push_back(next);
                }
            }
        }
        for (destination, &hop) in hops.iter().enumerate().skip(source + 1) {
            let distance = f64::from(u32::try_from(hop).unwrap());
            terms.push(StressTerm { source, destination, distance, weight: distance.powi(-2) });
        }
    }
    terms
}

fn nodes(case: &Case, size: f64) -> Vec<LayoutNode<f64>> {
    case.start.iter().map(|&center| LayoutNode { center, size: [size, size] }).collect()
}

fn crossings(case: &Case, weight: f64) -> Vec<CrossingTerm<f64>> {
    let mut terms = Vec::new();
    for (index, &first) in case.edges.iter().enumerate() {
        for &second in &case.edges[index + 1..] {
            if !first.iter().any(|node| second.contains(node)) {
                terms.push(CrossingTerm { first, second, weight });
            }
        }
    }
    terms
}

fn radial(case: &Case) -> Vec<RadialTerm<f64>> {
    case.radii
        .iter()
        .enumerate()
        .map(|(node, &radius)| {
            RadialTerm { node, center: [0.0, 0.0], radius, aspect: 1.0, weight: radius.powi(-2) }
        })
        .collect()
}

/// `stress_major` then `stress_radii`, graphlayouts' `layout_with_centrality`.
fn radial_layout(problem: MulticriteriaProblem<f64>) -> [f64; 2] {
    let mut layout = MulticriteriaLayout::new(problem).unwrap();
    while layout.phase() != Phase::Refinement {
        layout.step();
    }
    layout.position(0)
}

/// `stress_major` then `spx_major` with its stopping rule.
fn spx_layout(problem: MulticriteriaProblem<f64>) -> [f64; 2] {
    let mut layout = MulticriteriaLayout::new(problem).unwrap();
    while layout.phase() != Phase::Refinement {
        layout.step();
    }
    let mut previous = -1.0;
    for _ in 0..500 {
        let stress = layout.step();
        if previous > 0.0
            && (previous - stress) / previous <= 1e-4
            && layout.evaluate(LayoutCriterion::Crossing) == 0.0
        {
            break;
        }
        previous = stress;
    }
    layout.restore_best();
    layout.position(0)
}

fn bench(criterion: &mut Criterion) {
    let fixture: Fixture = load_fixture_json("multicriteria_layout_graphlayouts.json.gz");
    let lattices = [lattice(6, 10), lattice(20, 20)];

    let mut group = criterion.benchmark_group("multicriteria_layout_radial");
    for case in &fixture.cases {
        let problem = MulticriteriaProblem {
            nodes: nodes(case, 0.0),
            stress: stress(case),
            radial: radial(case),
            ..MulticriteriaProblem::default()
        };
        group.bench_function(BenchmarkId::from_parameter(&case.name), |bencher| {
            bencher.iter_batched(
                || problem.clone(),
                |problem| black_box(radial_layout(problem)),
                BatchSize::LargeInput,
            );
        });
    }
    group.finish();

    let mut group = criterion.benchmark_group("multicriteria_layout_spx");
    for case in &fixture.cases {
        let problem = MulticriteriaProblem {
            nodes: nodes(case, 0.0),
            stress: stress(case),
            crossings: crossings(case, 2.0),
            schedule: Schedule { ramp_steps: 0, blend: 0.0, ..Schedule::default() },
            ..MulticriteriaProblem::default()
        };
        group.bench_function(BenchmarkId::from_parameter(&case.name), |bencher| {
            bencher.iter_batched(
                || problem.clone(),
                |problem| black_box(spx_layout(problem)),
                BatchSize::LargeInput,
            );
        });
    }
    group.finish();

    let mut group = criterion.benchmark_group("multicriteria_layout_sweep");
    for case in fixture.cases.iter().chain(&lattices) {
        let problem = MulticriteriaProblem {
            nodes: nodes(case, 0.3),
            stress: stress(case),
            radial: radial(case),
            crossings: crossings(case, 1.0),
            avoid_overlaps: true,
            schedule: Schedule {
                stress_sweeps: 0,
                ramp_steps: 0,
                blend: 0.8,
                ..Schedule::default()
            },
        };
        let mut layout = MulticriteriaLayout::new(problem).unwrap();
        group.bench_function(BenchmarkId::from_parameter(&case.name), |bencher| {
            bencher.iter(|| black_box(layout.step()));
        });
    }
    group.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);
