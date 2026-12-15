//! Tests of the multicriteria layout against PyTorch autograd fixtures
//! (`tests/fixtures/multicriteria_layout_torch.json.gz`) and graphlayouts
//! radial layouts (`tests/fixtures/multicriteria_layout_graphlayouts.json.gz`).
#![cfg(feature = "std")]

use geometric_traits::traits::algorithms::{
    constrained_stress::{
        ConstrainedStressLayout, ConstrainedStressProblem, LayoutNode, StressTerm,
    },
    multicriteria_layout::{
        Criterion, CrossingTerm, LearningSchedule, MulticriteriaLayout, MulticriteriaLayoutError,
        MulticriteriaProblem, OverlapTerm, RadialTerm, SampleSizes, SeparatingLine,
    },
};
use serde::Deserialize;

use crate::support::fixture_io::load_fixture_json;

const CRITERIA: [Criterion; 4] =
    [Criterion::Stress, Criterion::Crossing, Criterion::Radial, Criterion::Overlap];

#[derive(Debug, Deserialize)]
struct TorchFixture {
    cases: Vec<TorchCase>,
}

#[derive(Debug, Deserialize)]
struct TorchStress {
    source: usize,
    destination: usize,
    distance: f64,
    weight: f64,
}

#[derive(Debug, Deserialize)]
struct TorchCrossing {
    first: [usize; 2],
    second: [usize; 2],
    weight: f64,
}

#[derive(Debug, Deserialize)]
struct TorchLine {
    normal: [f64; 2],
    offset: f64,
}

#[derive(Debug, Deserialize)]
struct TorchRadial {
    node: usize,
    center: [f64; 2],
    radius: f64,
    aspect: f64,
    weight: f64,
}

#[derive(Debug, Deserialize)]
struct TorchOverlap {
    first: usize,
    second: usize,
    weight: f64,
}

#[derive(Debug, Deserialize)]
struct TorchExpected {
    loss: f64,
    gradient: Vec<[f64; 2]>,
}

#[derive(Debug, Deserialize)]
struct TorchExpectations {
    stress: TorchExpected,
    crossing: TorchExpected,
    radial: TorchExpected,
    overlap: TorchExpected,
}

#[derive(Debug, Deserialize)]
struct TorchCase {
    positions: Vec<[f64; 2]>,
    sizes: Vec<[f64; 2]>,
    stress: Vec<TorchStress>,
    crossings: Vec<TorchCrossing>,
    lines: Vec<TorchLine>,
    radial: Vec<TorchRadial>,
    overlaps: Vec<TorchOverlap>,
    expected: TorchExpectations,
}

impl TorchCase {
    fn layout(&self) -> MulticriteriaLayout<f64> {
        let problem = MulticriteriaProblem {
            nodes: self
                .positions
                .iter()
                .zip(&self.sizes)
                .map(|(&center, &size)| LayoutNode { center, size })
                .collect(),
            stress: self
                .stress
                .iter()
                .map(|term| {
                    StressTerm {
                        source: term.source,
                        destination: term.destination,
                        distance: term.distance,
                        weight: term.weight,
                    }
                })
                .collect(),
            crossings: self
                .crossings
                .iter()
                .map(|term| {
                    CrossingTerm { first: term.first, second: term.second, weight: term.weight }
                })
                .collect(),
            radial: self
                .radial
                .iter()
                .map(|term| {
                    RadialTerm {
                        node: term.node,
                        center: term.center,
                        radius: term.radius,
                        aspect: term.aspect,
                        weight: term.weight,
                    }
                })
                .collect(),
            overlaps: self
                .overlaps
                .iter()
                .map(|term| {
                    OverlapTerm { first: term.first, second: term.second, weight: term.weight }
                })
                .collect(),
            ..MulticriteriaProblem::default()
        };
        let mut layout = MulticriteriaLayout::new(problem).unwrap();
        for (term, line) in self.lines.iter().enumerate() {
            layout.set_line(term, SeparatingLine { normal: line.normal, offset: line.offset });
        }
        layout
    }

    fn expected(&self, criterion: Criterion) -> &TorchExpected {
        match criterion {
            Criterion::Stress => &self.expected.stress,
            Criterion::Crossing => &self.expected.crossing,
            Criterion::Radial => &self.expected.radial,
            Criterion::Overlap => &self.expected.overlap,
        }
    }
}

fn close(actual: f64, expected: f64, tolerance: f64) -> bool {
    (actual - expected).abs() <= tolerance * (1.0 + expected.abs())
}

#[test]
fn test_criteria_match_torch_autograd() {
    let fixture: TorchFixture = load_fixture_json("multicriteria_layout_torch.json.gz");
    for (index, case) in fixture.cases.iter().enumerate() {
        let layout = case.layout();
        for criterion in CRITERIA {
            let actual = layout.evaluate(criterion);
            let expected = case.expected(criterion);
            assert!(
                close(actual.loss, expected.loss, 1e-12),
                "case {index} {criterion:?}: loss {} != {}",
                actual.loss,
                expected.loss
            );
            for (node, (actual, expected)) in
                actual.gradient.iter().zip(&expected.gradient).enumerate()
            {
                assert!(
                    close(actual[0], expected[0], 1e-12) && close(actual[1], expected[1], 1e-12),
                    "case {index} {criterion:?} node {node}: gradient {actual:?} != {expected:?}"
                );
            }
        }
    }
}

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

    fn index(&mut self, count: usize) -> usize {
        usize::try_from(self.next_u64() % u64::try_from(count).unwrap()).unwrap()
    }
}

fn random_problem(random: &mut Random) -> MulticriteriaProblem<f64> {
    let count = 4 + random.index(6);
    let nodes = (0..count)
        .map(|_| {
            LayoutNode {
                center: [random.uniform(-3.0, 3.0), random.uniform(-3.0, 3.0)],
                size: [random.uniform(0.0, 3.0), random.uniform(0.0, 3.0)],
            }
        })
        .collect();
    let mut stress = Vec::new();
    let mut overlaps = Vec::new();
    for source in 0..count {
        for destination in source + 1..count {
            let (distance, weight) = (random.uniform(0.5, 4.0), random.uniform(0.1, 2.0));
            stress.push(StressTerm { source, destination, distance, weight });
            overlaps.push(OverlapTerm {
                first: source,
                second: destination,
                weight: random.uniform(0.1, 2.0),
            });
        }
    }
    let crossings = (0..4)
        .map(|_| {
            let mut nodes: Vec<usize> = (0..count).collect();
            for slot in 0..4 {
                let other = slot + random.index(count - slot);
                nodes.swap(slot, other);
            }
            CrossingTerm {
                first: [nodes[0], nodes[1]],
                second: [nodes[2], nodes[3]],
                weight: random.uniform(0.1, 2.0),
            }
        })
        .collect();
    let radial = (0..count)
        .map(|node| {
            RadialTerm {
                node,
                center: [random.uniform(-1.0, 1.0), random.uniform(-1.0, 1.0)],
                radius: random.uniform(0.0, 3.0),
                aspect: random.uniform(0.5, 2.0),
                weight: random.uniform(0.1, 2.0),
            }
        })
        .collect();
    MulticriteriaProblem {
        nodes,
        stress,
        crossings,
        radial,
        overlaps,
        seed: random.next_u64(),
        ..MulticriteriaProblem::default()
    }
}

fn loss_at(
    problem: &MulticriteriaProblem<f64>,
    lines: &[SeparatingLine<f64>],
    node: usize,
    axis: usize,
    shift: f64,
    criterion: Criterion,
) -> f64 {
    let mut problem = problem.clone();
    problem.nodes[node].center[axis] += shift;
    let mut layout = MulticriteriaLayout::new(problem).unwrap();
    for (term, &line) in lines.iter().enumerate() {
        layout.set_line(term, line);
    }
    layout.evaluate(criterion).loss
}

#[test]
fn test_gradients_match_central_differences() {
    let mut random = Random(17);
    let step = 1e-6;
    for case in 0..50 {
        let problem = random_problem(&mut random);
        let layout = MulticriteriaLayout::new(problem.clone()).unwrap();
        let lines: Vec<_> = (0..problem.crossings.len()).map(|term| layout.line(term)).collect();
        for criterion in CRITERIA {
            let gradient = layout.evaluate(criterion).gradient;
            for (node, node_gradient) in gradient.iter().enumerate() {
                for (axis, &derivative) in node_gradient.iter().enumerate() {
                    let forward = loss_at(&problem, &lines, node, axis, step, criterion);
                    let backward = loss_at(&problem, &lines, node, axis, -step, criterion);
                    let difference = (forward - backward) / (2.0 * step);
                    assert!(
                        (difference - derivative).abs() <= 1e-5 * (1.0 + difference.abs()),
                        "case {case} {criterion:?} node {node} axis {axis}: {derivative} != \
                         {difference}"
                    );
                }
            }
        }
    }
}

fn node(x: f64, y: f64) -> LayoutNode<f64> {
    LayoutNode { center: [x, y], size: [0.0, 0.0] }
}

fn run(problem: MulticriteriaProblem<f64>, steps: usize) -> MulticriteriaLayout<f64> {
    let mut layout = MulticriteriaLayout::new(problem).unwrap();
    for _ in 0..steps {
        let loss = layout.step();
        assert!(loss.is_finite(), "loss {loss}");
    }
    layout
}

#[test]
fn test_radial_term_alone_puts_every_node_on_its_ring() {
    for aspect in [1.0, 2.0] {
        let ring =
            |node, radius| RadialTerm { node, center: [0.0, 0.0], radius, aspect, weight: 1.0 };
        let problem = MulticriteriaProblem {
            nodes: vec![node(0.0, 0.0), node(2.0, 2.0), node(0.0, 2.0), node(2.0, 0.0)],
            radial: vec![ring(0, 0.0), ring(1, 1.0), ring(2, 2.0), ring(3, 2.0)],
            ..MulticriteriaProblem::default()
        };
        let layout = run(problem, 500);
        assert_eq!(layout.number_of_nodes(), 4);
        for (node, radius) in [0.0, 1.0, 2.0, 2.0].into_iter().enumerate() {
            let [x, y] = layout.position(node);
            let distance = (x / aspect).hypot(y);
            assert!((distance - radius).abs() < 1e-9, "aspect {aspect} node {node}: {distance}");
        }
    }
}

fn orientation(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// Whether two segments with distinct endpoints cross at a point inside both.
fn cross(first: [[f64; 2]; 2], second: [[f64; 2]; 2]) -> bool {
    let [a, b] = first;
    let [c, d] = second;
    orientation(a, b, c) * orientation(a, b, d) < 0.0
        && orientation(c, d, a) * orientation(c, d, b) < 0.0
}

fn crossing_count(positions: &[[f64; 2]], edges: &[[usize; 2]]) -> usize {
    let segment = |[source, destination]: [usize; 2]| [positions[source], positions[destination]];
    let mut count = 0;
    for (index, &first) in edges.iter().enumerate() {
        for &second in &edges[index + 1..] {
            if !first.iter().any(|node| second.contains(node))
                && cross(segment(first), segment(second))
            {
                count += 1;
            }
        }
    }
    count
}

#[test]
fn test_crossing_term_uncrosses_the_diagonals_of_a_square() {
    let edges = [[0, 1], [2, 3]];
    for seed in 0..16 {
        let problem = MulticriteriaProblem {
            nodes: vec![node(0.0, 0.0), node(2.0, 2.0), node(0.0, 2.0), node(2.0, 0.0)],
            crossings: vec![CrossingTerm { first: [0, 1], second: [2, 3], weight: 1.0 }],
            seed,
            ..MulticriteriaProblem::default()
        };
        let start = MulticriteriaLayout::new(problem.clone()).unwrap();
        assert_eq!(crossing_count(start.positions(), &edges), 1);
        assert!(start.evaluate(Criterion::Crossing).loss > 0.0);
        let layout = run(problem, 200);
        assert_eq!(crossing_count(layout.positions(), &edges), 0, "seed {seed}");
    }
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
}

impl GraphlayoutsCase {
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

    fn problem(
        &self,
        nodes: Vec<LayoutNode<f64>>,
        radial_weight: f64,
    ) -> MulticriteriaProblem<f64> {
        MulticriteriaProblem {
            nodes,
            stress: self.stress(),
            radial: self
                .radii
                .iter()
                .enumerate()
                .map(|(node, &radius)| {
                    RadialTerm {
                        node,
                        center: [0.0, 0.0],
                        radius,
                        aspect: 1.0,
                        weight: radial_weight,
                    }
                })
                .collect(),
            ..MulticriteriaProblem::default()
        }
    }
}

#[test]
fn test_radial_stress_keeps_the_graphlayouts_radii() {
    let fixture: GraphlayoutsFixture =
        load_fixture_json("multicriteria_layout_graphlayouts.json.gz");
    for case in &fixture.cases {
        let nodes = case.start.iter().map(|&[x, y]| node(x, y)).collect();
        let layout = run(case.problem(nodes, 1000.0), 10_000);
        for (node, (actual, expected)) in layout.positions().iter().zip(&case.expected).enumerate()
        {
            let [actual, expected] = [actual[0].hypot(actual[1]), expected[0].hypot(expected[1])];
            assert!(
                (actual - expected).abs() < 1e-2,
                "{} node {node}: radius {actual} != {expected}",
                case.name
            );
        }
    }
}

#[test]
fn test_stress_alone_reaches_the_majorization_stress() {
    let fixture: GraphlayoutsFixture =
        load_fixture_json("multicriteria_layout_graphlayouts.json.gz");
    for case in &fixture.cases {
        let nodes: Vec<_> = case.start.iter().map(|&[x, y]| node(x, y)).collect();
        let stress = case.stress();
        let terms = f64::from(u32::try_from(stress.len()).unwrap());
        let mut majorization = ConstrainedStressLayout::new(ConstrainedStressProblem {
            nodes: nodes.clone(),
            terms: stress.clone(),
            ..ConstrainedStressProblem::default()
        })
        .unwrap();
        while majorization.step() > 1e-9 {}
        let layout =
            run(MulticriteriaProblem { nodes, stress, ..MulticriteriaProblem::default() }, 10_000);
        let [actual, expected] =
            [layout.evaluate(Criterion::Stress).loss * terms, majorization.stress()];
        assert!(actual <= expected * 1.01, "{}: stress {actual} above {expected}", case.name);
    }
}

/// Radial layouts are refined from the same stress and radial optimum with and
/// without crossing terms, on the graphs whose rings leave crossings to remove.
#[test]
fn test_crossing_weight_lowers_the_crossing_count_of_ringed_layouts() {
    let fixture: GraphlayoutsFixture =
        load_fixture_json("multicriteria_layout_graphlayouts.json.gz");
    for case in fixture.cases.iter().filter(|case| ["zachary", "random"].contains(&&*case.name)) {
        let mut totals = [0_usize; 2];
        for seed in 0..8 {
            let mut random = Random(seed);
            let nodes = case
                .radii
                .iter()
                .map(|_| node(random.uniform(-3.0, 3.0), random.uniform(-3.0, 3.0)))
                .collect();
            let radial = run(MulticriteriaProblem { seed, ..case.problem(nodes, 1.0) }, 2000);
            for (total, weight) in totals.iter_mut().zip([0.0, 10.0]) {
                let nodes = radial.positions().iter().map(|&[x, y]| node(x, y)).collect();
                let problem = MulticriteriaProblem {
                    crossings: case.crossings(weight),
                    schedule: LearningSchedule {
                        learning_rate: 0.1,
                        ..LearningSchedule::default()
                    },
                    seed,
                    ..case.problem(nodes, 1.0)
                };
                let layout = run(problem, 2000);
                *total += crossing_count(layout.positions(), &case.edges);
            }
        }
        let [without, with] = totals;
        assert!(with < without, "{}: {with} crossings with the term, {without} without", case.name);
    }
}

#[test]
fn test_stress_between_coincident_nodes_has_a_finite_loss_and_no_gradient() {
    let problem = MulticriteriaProblem {
        nodes: vec![node(1.0, 1.0), node(1.0, 1.0)],
        stress: vec![StressTerm { source: 0, destination: 1, distance: 2.0, weight: 0.5 }],
        ..MulticriteriaProblem::default()
    };
    let layout = run(problem, 10);
    let evaluation = layout.evaluate(Criterion::Stress);
    assert_eq!(evaluation.loss, 2.0);
    assert_eq!(evaluation.gradient, vec![[0.0, 0.0]; 2]);
    assert_eq!(layout.positions(), &[[1.0, 1.0]; 2]);
}

#[test]
fn test_learning_rate_decays_on_a_plateau_down_to_its_floor() {
    let problem = MulticriteriaProblem {
        nodes: vec![node(0.0, 0.0), node(3.0, 4.0)],
        stress: vec![StressTerm { source: 0, destination: 1, distance: 5.0, weight: 1.0 }],
        schedule: LearningSchedule {
            learning_rate: 1.0,
            decay: 0.5,
            patience: 2,
            minimum_learning_rate: 0.2,
            ..LearningSchedule::default()
        },
        ..MulticriteriaProblem::default()
    };
    let mut layout = MulticriteriaLayout::new(problem).unwrap();
    let rates: Vec<f64> = (0..13)
        .map(|_| {
            assert_eq!(layout.step(), 0.0);
            layout.learning_rate()
        })
        .collect();
    assert_eq!(rates, [1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.25, 0.25, 0.25, 0.2, 0.2, 0.2, 0.2]);
}

#[test]
fn test_same_input_and_seed_give_bit_identical_positions() {
    let mut random = Random(3);
    for _ in 0..8 {
        let mut problem = random_problem(&mut random);
        problem.sample_sizes = SampleSizes { stress: 3, crossing: 1, radial: 2, overlap: 5 };
        let first = run(problem.clone(), 300);
        let second = run(problem.clone(), 300);
        let bits = |layout: &MulticriteriaLayout<f64>| -> Vec<[u64; 2]> {
            layout.positions().iter().map(|[x, y]| [x.to_bits(), y.to_bits()]).collect()
        };
        assert_eq!(bits(&first), bits(&second));
        problem.seed = problem.seed.wrapping_add(1);
        assert_ne!(bits(&first), bits(&run(problem, 300)));
    }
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
                overlaps: vec![OverlapTerm { first: 2, second: 2, weight: 1.0 }],
                ..base()
            },
            Error::RepeatedNode { criterion: Criterion::Overlap, term: 0 },
        ),
        (
            MulticriteriaProblem {
                sample_sizes: SampleSizes { crossing: 0, ..SampleSizes::default() },
                ..base()
            },
            Error::ZeroSampleSize { criterion: Criterion::Crossing },
        ),
        (
            MulticriteriaProblem {
                schedule: LearningSchedule { momentum: 1.0, ..LearningSchedule::default() },
                ..base()
            },
            Error::InvalidSchedule,
        ),
    ];
    for (problem, error) in cases {
        assert_eq!(MulticriteriaLayout::new(problem).unwrap_err(), error);
    }
}
