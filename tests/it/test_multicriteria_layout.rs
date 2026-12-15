//! Tests of the multicriteria layout against graphlayouts radial and SPX
//! layouts (`tests/fixtures/multicriteria_layout_graphlayouts.json.gz`).
#![cfg(feature = "std")]

use geometric_traits::traits::algorithms::{
    constrained_stress::{LayoutNode, StressTerm},
    multicriteria_layout::{
        Criterion, CrossingTerm, MulticriteriaLayout, MulticriteriaLayoutError,
        MulticriteriaProblem, Phase, RadialTerm, Schedule,
    },
};
use serde::Deserialize;

use crate::support::fixture_io::load_fixture_json;

/// SplitMix64, so the tests need no random number crate.
struct Random(u64);

impl Random {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    fn uniform(&mut self, low: f64, high: f64) -> f64 {
        let unit = f64::from(u32::try_from(self.next_u64() >> 32).unwrap()) / 4_294_967_296.0;
        low + (high - low) * unit
    }
}

fn node(x: f64, y: f64) -> LayoutNode<f64> {
    LayoutNode { center: [x, y], size: [0.0, 0.0] }
}

fn run(problem: MulticriteriaProblem<f64>, steps: usize) -> MulticriteriaLayout<f64> {
    let mut layout = MulticriteriaLayout::new(problem).unwrap();
    for _ in 0..steps {
        let objective = layout.step();
        assert!(objective.is_finite(), "objective {objective}");
    }
    layout
}

/// Steps until the refinement, then `steps` more, and restores the best layout.
fn refine(problem: MulticriteriaProblem<f64>, steps: usize) -> MulticriteriaLayout<f64> {
    let mut layout = MulticriteriaLayout::new(problem).unwrap();
    while layout.phase() != Phase::Refinement {
        layout.step();
    }
    for _ in 0..steps {
        layout.step();
    }
    layout.restore_best();
    layout
}

#[derive(Debug, Deserialize)]
struct GraphlayoutsFixture {
    cases: Vec<GraphlayoutsCase>,
}

#[derive(Debug, Deserialize)]
struct GraphlayoutsCase {
    name: String,
    edges: Vec<[usize; 2]>,
    radii: Vec<f64>,
    start: Vec<[f64; 2]>,
    expected: Vec<[f64; 2]>,
    spx_crossings: usize,
}

impl GraphlayoutsCase {
    fn load() -> Vec<Self> {
        let fixture: GraphlayoutsFixture =
            load_fixture_json("multicriteria_layout_graphlayouts.json.gz");
        fixture.cases
    }

    /// Stress terms over hop distances, weighted by their inverse square.
    fn stress(&self) -> Vec<StressTerm<f64>> {
        let count = self.radii.len();
        let mut neighbours = vec![Vec::new(); count];
        for &[first, second] in &self.edges {
            neighbours[first].push(second);
            neighbours[second].push(first);
        }
        let mut terms = Vec::new();
        for source in 0..count {
            let mut hops = vec![usize::MAX; count];
            hops[source] = 0;
            let mut queue = std::collections::VecDeque::from([source]);
            while let Some(node) = queue.pop_front() {
                for &next in &neighbours[node] {
                    if hops[next] == usize::MAX {
                        hops[next] = hops[node] + 1;
                        queue.push_back(next);
                    }
                }
            }
            for (destination, &count) in hops.iter().enumerate().skip(source + 1) {
                let distance = f64::from(u32::try_from(count).unwrap());
                terms.push(StressTerm { source, destination, distance, weight: distance.powi(-2) });
            }
        }
        terms
    }

    /// Every pair of edges without a shared endpoint.
    fn crossings(&self, weight: f64) -> Vec<CrossingTerm<f64>> {
        let mut terms = Vec::new();
        for (index, &first) in self.edges.iter().enumerate() {
            for &second in &self.edges[index + 1..] {
                if !first.iter().any(|node| second.contains(node)) {
                    terms.push(CrossingTerm { first, second, weight });
                }
            }
        }
        terms
    }

    /// Radial terms weighted by the inverse square radius, as graphlayouts
    /// weighs them.
    fn radial(&self) -> Vec<RadialTerm<f64>> {
        self.radii
            .iter()
            .enumerate()
            .map(|(node, &radius)| {
                RadialTerm {
                    node,
                    center: [0.0, 0.0],
                    radius,
                    aspect: 1.0,
                    weight: radius.powi(-2),
                }
            })
            .collect()
    }

    fn crossing_count(&self, layout: &MulticriteriaLayout<f64>) -> usize {
        let orientation = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| {
            (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        };
        self.crossings(1.0)
            .iter()
            .filter(|term| {
                let [a, b] = term.first.map(|node| layout.position(node));
                let [c, d] = term.second.map(|node| layout.position(node));
                orientation(a, b, c) * orientation(a, b, d) < 0.0
                    && orientation(c, d, a) * orientation(c, d, b) < 0.0
            })
            .count()
    }

    fn start(&self) -> Vec<LayoutNode<f64>> {
        self.start.iter().map(|&[x, y]| node(x, y)).collect()
    }

    fn random_start(&self, seed: u64) -> Vec<LayoutNode<f64>> {
        let mut random = Random(seed);
        self.radii
            .iter()
            .map(|_| node(random.uniform(-3.0, 3.0), random.uniform(-3.0, 3.0)))
            .collect()
    }
}

#[test]
fn test_radial_layout_matches_graphlayouts() {
    for case in GraphlayoutsCase::load() {
        let mut layout = MulticriteriaLayout::new(MulticriteriaProblem {
            nodes: case.start(),
            stress: case.stress(),
            radial: case.radial(),
            ..MulticriteriaProblem::default()
        })
        .unwrap();
        while layout.phase() != Phase::Refinement {
            layout.step();
        }
        for (node, expected) in case.expected.iter().enumerate() {
            let actual = layout.position(node);
            let deviation = (actual[0] - expected[0]).hypot(actual[1] - expected[1]);
            assert!(deviation < 1e-9, "{} node {node}: {actual:?} != {expected:?}", case.name);
        }
    }
}

/// Stress plus crossings from graphlayouts' stress layout, with graphlayouts'
/// crossing weight and sweep budget.
#[test]
fn test_crossing_force_matches_or_beats_graphlayouts_spx() {
    for case in GraphlayoutsCase::load() {
        let problem = MulticriteriaProblem {
            nodes: case.start(),
            stress: case.stress(),
            crossings: case.crossings(2.0),
            schedule: Schedule { ramp_steps: 0, blend: 0.0, ..Schedule::default() },
            ..MulticriteriaProblem::default()
        };
        let layout = refine(problem, 500);
        let crossings = case.crossing_count(&layout);
        assert!(
            crossings <= case.spx_crossings,
            "{}: {crossings} crossings, graphlayouts {}",
            case.name,
            case.spx_crossings
        );
    }
}

/// Per graph over 256 starts, and at most half more on the binary tree. There
/// the force can hold an edge from a node next to the root, at radius 0.015,
/// across an edge one ring out that the stress alone would untangle.
#[test]
fn test_crossing_force_lowers_the_crossings_of_radial_layouts() {
    for case in GraphlayoutsCase::load() {
        let mut totals = [0; 2];
        for seed in 0..256 {
            for (total, weight) in totals.iter_mut().zip([0.0, 1.0]) {
                let problem = MulticriteriaProblem {
                    nodes: case.random_start(seed),
                    stress: case.stress(),
                    radial: case.radial(),
                    crossings: case.crossings(weight),
                    schedule: Schedule { blend: 0.8, ..Schedule::default() },
                    ..MulticriteriaProblem::default()
                };
                *total += case.crossing_count(&refine(problem, 100));
            }
        }
        let [without, with] = totals;
        let allowed = if case.name == "binary_tree" { without * 3 / 2 } else { without };
        assert!(
            with <= allowed,
            "{}: {with} crossings with the force, {without} without",
            case.name
        );
    }
}

#[test]
fn test_crossing_force_uncrosses_the_diagonals_of_a_square() {
    let edge = |source, destination| {
        StressTerm { source, destination, distance: 8.0_f64.sqrt(), weight: 1.0 }
    };
    let problem = MulticriteriaProblem {
        nodes: vec![node(0.0, 0.0), node(2.0, 2.0), node(0.0, 2.0), node(2.0, 0.0)],
        stress: vec![edge(0, 1), edge(2, 3)],
        crossings: vec![CrossingTerm { first: [0, 1], second: [2, 3], weight: 1.0 }],
        schedule: Schedule { stress_sweeps: 0, ramp_steps: 0, blend: 0.0, ..Schedule::default() },
        ..MulticriteriaProblem::default()
    };
    let start = MulticriteriaLayout::new(problem.clone()).unwrap();
    assert_eq!(start.evaluate(Criterion::Crossing), 1.0);
    let layout = run(problem, 20);
    assert_eq!(layout.evaluate(Criterion::Crossing), 0.0);
}

#[test]
fn test_radial_term_alone_puts_every_node_on_its_ring() {
    for aspect in [1.0, 2.0] {
        let ring =
            |node, radius| RadialTerm { node, center: [1.0, -1.0], radius, aspect, weight: 1.0 };
        let problem = MulticriteriaProblem {
            nodes: vec![node(1.0, -1.0), node(3.0, 1.0), node(1.0, 1.0), node(3.0, -1.0)],
            radial: vec![ring(0, 0.0), ring(1, 1.0), ring(2, 2.0), ring(3, 2.0)],
            ..MulticriteriaProblem::default()
        };
        let layout = run(problem, 10);
        assert_eq!(layout.number_of_nodes(), 4);
        for (node, radius) in [0.0, 1.0, 2.0, 2.0].into_iter().enumerate() {
            let [x, y] = layout.position(node);
            let distance = ((x - 1.0) / aspect).hypot(y + 1.0);
            assert!((distance - radius).abs() < 1e-12, "aspect {aspect} node {node}: {distance}");
        }
    }
}

/// The refinement ends where the blended objective has no gradient.
#[test]
fn test_refinement_converges_to_a_stationary_point_on_elliptic_rings() {
    let stress: Vec<_> = (0..5)
        .flat_map(|source| {
            (source + 1..5).map(move |destination| {
                let distance = f64::from(u32::try_from(destination - source).unwrap());
                StressTerm { source, destination, distance, weight: distance.powi(-2) }
            })
        })
        .collect();
    let radial: Vec<_> = [0.5_f64, 1.0, 1.5, 2.0, 2.5]
        .into_iter()
        .enumerate()
        .map(|(node, radius)| {
            RadialTerm { node, center: [1.0, -1.0], radius, aspect: 2.0, weight: radius.powi(-2) }
        })
        .collect();
    let blend = 0.8;
    let problem = |nodes: Vec<LayoutNode<f64>>| {
        MulticriteriaProblem {
            nodes,
            stress: stress.clone(),
            radial: radial.clone(),
            schedule: Schedule { stress_sweeps: 0, ramp_steps: 0, blend, ..Schedule::default() },
            ..MulticriteriaProblem::default()
        }
    };
    let start = (0..5).map(|index| node(f64::from(index), f64::from(index % 2))).collect();
    let layout = run(problem(start), 5000);
    let positions: Vec<[f64; 2]> = (0..5).map(|index| layout.position(index)).collect();
    let objective = |positions: &[[f64; 2]]| {
        let layout =
            MulticriteriaLayout::new(problem(positions.iter().map(|&[x, y]| node(x, y)).collect()))
                .unwrap();
        (1.0 - blend) * layout.evaluate(Criterion::Stress)
            + blend * layout.evaluate(Criterion::Radial)
    };
    for index in 0..5 {
        for axis in 0..2 {
            let step = 1e-6;
            let mut shifted = positions.clone();
            shifted[index][axis] += step;
            let up = objective(&shifted);
            shifted[index][axis] -= 2.0 * step;
            let down = objective(&shifted);
            let gradient = (up - down) / (2.0 * step);
            assert!(gradient.abs() < 1e-4, "node {index} axis {axis}: gradient {gradient}");
        }
    }
}

#[test]
fn test_restored_layout_has_the_fewest_crossings_seen() {
    let case = GraphlayoutsCase::load().into_iter().find(|case| case.name == "zachary").unwrap();
    let mut layout = MulticriteriaLayout::new(MulticriteriaProblem {
        nodes: case.random_start(1),
        stress: case.stress(),
        radial: case.radial(),
        crossings: case.crossings(3.0),
        schedule: Schedule { blend: 0.8, ..Schedule::default() },
        ..MulticriteriaProblem::default()
    })
    .unwrap();
    while layout.phase() != Phase::Refinement {
        layout.step();
    }
    let mut seen = vec![layout.evaluate(Criterion::Crossing)];
    for _ in 0..50 {
        layout.step();
        seen.push(layout.evaluate(Criterion::Crossing));
    }
    let fewest = seen.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(fewest < seen[seen.len() - 1], "the last layout has the fewest crossings, {seen:?}");
    layout.restore_best();
    assert_eq!(layout.evaluate(Criterion::Crossing), fewest);
}

#[test]
fn test_overlap_projection_keeps_rectangles_apart() {
    let case = GraphlayoutsCase::load().into_iter().find(|case| case.name == "zachary").unwrap();
    for avoid_overlaps in [false, true] {
        let nodes: Vec<_> =
            case.start().into_iter().map(|node| LayoutNode { size: [0.6, 0.3], ..node }).collect();
        let mut layout = MulticriteriaLayout::new(MulticriteriaProblem {
            nodes,
            stress: case.stress(),
            radial: case.radial(),
            crossings: case.crossings(1.0),
            avoid_overlaps,
            schedule: Schedule { blend: 0.8, ..Schedule::default() },
        })
        .unwrap();
        let mut largest: f64 = layout.evaluate(Criterion::Overlap);
        for _ in 0..200 {
            layout.step();
            largest = largest.max(layout.evaluate(Criterion::Overlap));
        }
        if avoid_overlaps {
            assert!(largest < 1e-12, "overlap {largest}");
        } else {
            assert!(largest > 0.1, "the rectangles never overlap, {largest}");
        }
    }
}

#[test]
fn test_stress_between_coincident_nodes_moves_neither() {
    let problem = MulticriteriaProblem {
        nodes: vec![node(1.0, 1.0), node(1.0, 1.0)],
        stress: vec![StressTerm { source: 0, destination: 1, distance: 2.0, weight: 0.5 }],
        ..MulticriteriaProblem::default()
    };
    let layout = run(problem, 10);
    assert_eq!(layout.evaluate(Criterion::Stress), 2.0);
    assert_eq!([layout.position(0), layout.position(1)], [[1.0, 1.0]; 2]);
}

#[test]
fn test_invalid_problems_are_rejected() {
    use MulticriteriaLayoutError as Error;
    let base = || {
        MulticriteriaProblem {
            nodes: vec![node(0.0, 0.0), node(1.0, 0.0), node(0.0, 1.0), node(1.0, 1.0)],
            ..MulticriteriaProblem::default()
        }
    };
    let stress = |source, destination, distance, weight| {
        StressTerm { source, destination, distance, weight }
    };
    let crossing = |first, second, weight| CrossingTerm { first, second, weight };
    let radial =
        |node, radius, aspect| RadialTerm { node, center: [0.0, 0.0], radius, aspect, weight: 1.0 };
    let cases: Vec<(MulticriteriaProblem<f64>, Error)> = vec![
        (
            MulticriteriaProblem { nodes: vec![node(f64::NAN, 0.0)], ..base() },
            Error::NonFiniteCenter { node: 0 },
        ),
        (
            MulticriteriaProblem {
                nodes: vec![LayoutNode { center: [0.0, 0.0], size: [-1.0, 0.0] }],
                ..base()
            },
            Error::InvalidSize { node: 0 },
        ),
        (
            MulticriteriaProblem { stress: vec![stress(0, 4, 1.0, 1.0)], ..base() },
            Error::NodeOutOfRange { criterion: Criterion::Stress, term: 0 },
        ),
        (
            MulticriteriaProblem { stress: vec![stress(1, 1, 1.0, 1.0)], ..base() },
            Error::RepeatedNode { criterion: Criterion::Stress, term: 0 },
        ),
        (
            MulticriteriaProblem { stress: vec![stress(0, 1, -1.0, 1.0)], ..base() },
            Error::InvalidTerm { criterion: Criterion::Stress, term: 0 },
        ),
        (
            MulticriteriaProblem {
                crossings: vec![crossing([0, 1], [2, 3], 1.0), crossing([0, 1], [1, 2], 1.0)],
                ..base()
            },
            Error::RepeatedNode { criterion: Criterion::Crossing, term: 1 },
        ),
        (
            MulticriteriaProblem {
                crossings: vec![crossing([0, 1], [2, 3], f64::INFINITY)],
                ..base()
            },
            Error::InvalidTerm { criterion: Criterion::Crossing, term: 0 },
        ),
        (
            MulticriteriaProblem { radial: vec![radial(0, 1.0, 0.0)], ..base() },
            Error::InvalidTerm { criterion: Criterion::Radial, term: 0 },
        ),
        (
            MulticriteriaProblem { radial: vec![radial(9, 1.0, 1.0)], ..base() },
            Error::NodeOutOfRange { criterion: Criterion::Radial, term: 0 },
        ),
        (
            MulticriteriaProblem {
                schedule: Schedule { blend: 1.5, ..Schedule::default() },
                ..base()
            },
            Error::InvalidSchedule,
        ),
        (
            MulticriteriaProblem {
                schedule: Schedule { stress_tolerance: f64::NAN, ..Schedule::default() },
                ..base()
            },
            Error::InvalidSchedule,
        ),
    ];
    for (problem, error) in cases {
        assert_eq!(MulticriteriaLayout::new(problem).unwrap_err(), error);
    }
}
