//! Integration tests for the constrained stress layout.
#![cfg(feature = "std")]

use geometric_traits::{
    impls::{CSR2D, SquareCSR2D},
    prelude::*,
    traits::{
        EdgesBuilder,
        algorithms::constrained_stress::{
            Axis, ConstrainedStressError, ConstrainedStressLayout, ConstrainedStressProblem,
            GroupPadding, LayoutGroup, LayoutNode, SeparationConstraint, StressTerm, StressTerms,
        },
    },
};

const SETTLED: f64 = 0.1;
const STEP_LIMIT: usize = 2_000;
const TOLERANCE: f64 = 1e-6;

struct SplitMix(u64);

impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        value ^ (value >> 31)
    }

    fn below(&mut self, bound: usize) -> usize {
        usize::try_from(self.next() % u64::try_from(bound).unwrap()).unwrap()
    }

    fn unit(&mut self) -> f64 {
        f64::from(u32::try_from(self.next() >> 32).unwrap()) / 4_294_967_296.0
    }
}

/// A repository-graph-sized problem: a spanning tree plus extra edges, with
/// downward constraints along the tree and one group per block of ten nodes.
struct Scenario {
    nodes: Vec<LayoutNode<f64>>,
    edges: Vec<(usize, usize)>,
    groups: Vec<LayoutGroup<f64>>,
    constraints: Vec<SeparationConstraint<f64>>,
}

fn build_scenario(count: usize, extra_edges: usize, group_size: usize, seed: u64) -> Scenario {
    let mut random = SplitMix(seed);
    let nodes = (0..count)
        .map(|_| {
            LayoutNode {
                center: [random.unit() * 1_000.0, random.unit() * 1_000.0],
                size: [40.0 + random.unit() * 80.0, 20.0 + random.unit() * 10.0],
            }
        })
        .collect();
    let mut edges = Vec::new();
    let mut constraints = Vec::new();
    for node in 1..count {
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
        if node % 7 == 0 {
            constraints.push(SeparationConstraint {
                axis: Axis::X,
                left: parent,
                right: node,
                gap: 30.0,
            });
        }
    }
    while edges.len() < count - 1 + extra_edges {
        let (source, destination) = (random.below(count), random.below(count));
        if source != destination && !edges.contains(&(source, destination)) {
            edges.push((source, destination));
        }
    }
    let padding = GroupPadding { x_min: 10.0, x_max: 10.0, y_min: 30.0, y_max: 10.0 };
    let groups = if group_size == 0 {
        Vec::new()
    } else {
        (0..count)
            .collect::<Vec<_>>()
            .chunks(group_size)
            .map(|members| LayoutGroup { members: members.to_vec(), padding })
            .collect()
    };
    Scenario { nodes, edges, groups, constraints }
}

fn terms_of(count: usize, edges: &[(usize, usize)]) -> Vec<StressTerm<f64>> {
    let mut sorted: Vec<(usize, usize)> = edges
        .iter()
        .flat_map(|&(source, destination)| [(source, destination), (destination, source)])
        .collect();
    sorted.sort_unstable();
    sorted.dedup();
    let graph: SquareCSR2D<CSR2D<usize, usize, usize>> = DiEdgesBuilder::default()
        .expected_number_of_edges(sorted.len())
        .expected_shape(count)
        .edges(sorted.into_iter())
        .build()
        .unwrap();
    graph.stress_terms(80.0, 400.0)
}

fn problem(
    scenario: &Scenario,
    avoid_overlaps: bool,
    groups: bool,
) -> ConstrainedStressProblem<f64> {
    ConstrainedStressProblem {
        nodes: scenario.nodes.clone(),
        terms: terms_of(scenario.nodes.len(), &scenario.edges),
        constraints: scenario.constraints.clone(),
        avoid_overlaps,
        groups: if groups { scenario.groups.clone() } else { Vec::new() },
    }
}

/// Steps until no node moves more than [`SETTLED`], returning the step count.
fn converge(layout: &mut ConstrainedStressLayout<f64>) -> usize {
    for steps in 1..=STEP_LIMIT {
        if layout.step() <= SETTLED {
            return steps;
        }
    }
    panic!("the layout did not settle within {STEP_LIMIT} steps");
}

fn rectangle(
    layout: &ConstrainedStressLayout<f64>,
    nodes: &[LayoutNode<f64>],
    node: usize,
) -> [f64; 4] {
    let [x, y] = layout.position(node);
    let [width, height] = nodes[node].size;
    [x - width / 2.0, x + width / 2.0, y - height / 2.0, y + height / 2.0]
}

fn group_rectangle(
    layout: &ConstrainedStressLayout<f64>,
    nodes: &[LayoutNode<f64>],
    group: &LayoutGroup<f64>,
) -> [f64; 4] {
    let mut bounds = [f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY];
    for &member in &group.members {
        let [x_min, x_max, y_min, y_max] = rectangle(layout, nodes, member);
        bounds = [
            bounds[0].min(x_min),
            bounds[1].max(x_max),
            bounds[2].min(y_min),
            bounds[3].max(y_max),
        ];
    }
    let padding = group.padding;
    [
        bounds[0] - padding.x_min,
        bounds[1] + padding.x_max,
        bounds[2] - padding.y_min,
        bounds[3] + padding.y_max,
    ]
}

fn overlap(first: [f64; 4], second: [f64; 4]) -> f64 {
    let x = first[1].min(second[1]) - first[0].max(second[0]);
    let y = first[3].min(second[3]) - first[2].max(second[2]);
    x.min(y)
}

fn assert_constraints_hold(
    layout: &ConstrainedStressLayout<f64>,
    constraints: &[SeparationConstraint<f64>],
) {
    for constraint in constraints {
        let positions = layout.coordinates(constraint.axis);
        let slack = positions[constraint.right] - positions[constraint.left] - constraint.gap;
        assert!(slack >= -TOLERANCE, "{constraint:?} is violated by {slack}");
    }
}

#[test]
fn test_separation_constraints_hold_after_convergence() {
    let scenario = build_scenario(60, 30, 0, 1);
    assert!(scenario.constraints.iter().any(|constraint| constraint.axis == Axis::X));
    assert!(scenario.constraints.iter().any(|constraint| constraint.axis == Axis::Y));
    let mut layout = ConstrainedStressLayout::new(problem(&scenario, false, false)).unwrap();
    converge(&mut layout);
    assert_constraints_hold(&layout, &scenario.constraints);
}

#[test]
fn test_non_overlap_and_groups_hold_after_convergence() {
    let scenario = build_scenario(100, 50, 10, 2);
    let mut layout = ConstrainedStressLayout::new(problem(&scenario, true, true)).unwrap();
    converge(&mut layout);
    assert_constraints_hold(&layout, &scenario.constraints);
    let nodes = &scenario.nodes;
    for first in 0..nodes.len() {
        for second in first + 1..nodes.len() {
            let overlap =
                overlap(rectangle(&layout, nodes, first), rectangle(&layout, nodes, second));
            assert!(overlap <= TOLERANCE, "nodes {first} and {second} overlap by {overlap}");
        }
    }
    for (index, first) in scenario.groups.iter().enumerate() {
        for second in &scenario.groups[index + 1..] {
            let overlap = overlap(
                group_rectangle(&layout, nodes, first),
                group_rectangle(&layout, nodes, second),
            );
            assert!(overlap <= TOLERANCE, "groups {first:?} and {second:?} overlap by {overlap}");
        }
    }
}

#[test]
fn test_nodes_outside_a_group_stay_outside_its_rectangle() {
    let scenario = build_scenario(40, 20, 0, 3);
    let groups = vec![
        LayoutGroup {
            members: (0..8).collect(),
            padding: GroupPadding { x_min: 5.0, x_max: 5.0, y_min: 25.0, y_max: 5.0 },
        },
        LayoutGroup {
            members: (8..14).collect(),
            padding: GroupPadding { x_min: 5.0, x_max: 5.0, y_min: 25.0, y_max: 5.0 },
        },
    ];
    let mut layout = ConstrainedStressLayout::new(ConstrainedStressProblem {
        groups: groups.clone(),
        ..problem(&scenario, true, false)
    })
    .unwrap();
    converge(&mut layout);
    for group in &groups {
        let bounds = group_rectangle(&layout, &scenario.nodes, group);
        for node in 14..scenario.nodes.len() {
            let overlap = overlap(bounds, rectangle(&layout, &scenario.nodes, node));
            assert!(overlap <= TOLERANCE, "node {node} enters {group:?} by {overlap}");
        }
    }
}

/// Groups constrained both ways on one axis end up apart on the other axis.
#[test]
fn test_groups_constrained_both_ways_separate_on_the_other_axis() {
    let node = |x: f64, y: f64| LayoutNode { center: [x, y], size: [40.0, 20.0] };
    let nodes = vec![node(0.0, 0.0), node(10.0, 30.0), node(5.0, 10.0), node(15.0, 40.0)];
    let below = |left, right| SeparationConstraint { axis: Axis::Y, left, right, gap: 50.0 };
    let constraints = vec![below(0, 2), below(3, 1)];
    let padding = GroupPadding { x_min: 5.0, x_max: 5.0, y_min: 15.0, y_max: 5.0 };
    let groups = vec![
        LayoutGroup { members: vec![0, 1], padding },
        LayoutGroup { members: vec![2, 3], padding },
    ];
    let terms = (0..4)
        .flat_map(|source| (source + 1..4).map(move |destination| (source, destination)))
        .map(|(source, destination)| {
            StressTerm { source, destination, distance: 60.0, weight: 1.0 / 3600.0 }
        })
        .collect();
    let mut layout = ConstrainedStressLayout::new(ConstrainedStressProblem {
        nodes: nodes.clone(),
        terms,
        constraints: constraints.clone(),
        avoid_overlaps: true,
        groups: groups.clone(),
    })
    .unwrap();
    converge(&mut layout);
    assert_constraints_hold(&layout, &constraints);
    let [first, second] =
        [&groups[0], &groups[1]].map(|group| group_rectangle(&layout, &nodes, group));
    let horizontal_gap = first[0].max(second[0]) - first[1].min(second[1]);
    assert!(horizontal_gap >= -TOLERANCE, "groups {first:?} and {second:?} overlap on x");
}

#[test]
fn test_stress_never_increases_under_fixed_constraints() {
    let scenario = build_scenario(60, 30, 0, 4);
    let mut layout = ConstrainedStressLayout::new(problem(&scenario, false, false)).unwrap();
    layout.step();
    let mut previous = layout.stress();
    for _ in 0..200 {
        layout.step();
        let stress = layout.stress();
        assert!(stress <= previous * (1.0 + 1e-12), "stress rose from {previous} to {stress}");
        previous = stress;
    }
}

#[test]
fn test_stress_never_increases_with_regenerated_non_overlap_constraints() {
    let scenario = build_scenario(100, 50, 10, 5);
    let mut layout = ConstrainedStressLayout::new(problem(&scenario, true, true)).unwrap();
    layout.step();
    let mut previous = layout.stress();
    for step in 0..200 {
        layout.step();
        let stress = layout.stress();
        assert!(
            stress <= previous * (1.0 + 1e-12),
            "step {step}: stress rose from {previous} to {stress}"
        );
        previous = stress;
    }
}

#[test]
fn test_adding_a_node_to_a_converged_layout_converges_faster() {
    let scenario = build_scenario(60, 30, 10, 6);
    let mut layout = ConstrainedStressLayout::new(problem(&scenario, true, true)).unwrap();
    converge(&mut layout);

    let mut grown = build_scenario(60, 30, 10, 6);
    let parent = 17;
    let [x, y] = layout.position(parent);
    for (node, settled) in grown.nodes.iter_mut().enumerate() {
        settled.center = layout.position(node);
    }
    grown.nodes.push(LayoutNode { center: [x + 50.0, y + 70.0], size: [60.0, 25.0] });
    grown.edges.push((parent, 60));
    grown.groups[1].members.push(60);
    grown.constraints.push(SeparationConstraint {
        axis: Axis::Y,
        left: parent,
        right: 60,
        gap: 60.0,
    });
    let mut warm = ConstrainedStressLayout::new(problem(&grown, true, true)).unwrap();
    let warm_steps = converge(&mut warm);

    for (node, initial) in grown.nodes.iter_mut().zip(&scenario.nodes) {
        node.center = initial.center;
    }
    let mut cold = ConstrainedStressLayout::new(problem(&grown, true, true)).unwrap();
    let cold_steps = converge(&mut cold);
    assert!(warm_steps < cold_steps, "warm start took {warm_steps} steps, cold start {cold_steps}");
}

#[test]
fn test_layout_is_bit_identical_across_runs() {
    let run = || {
        let scenario = build_scenario(50, 25, 10, 7);
        let mut layout = ConstrainedStressLayout::new(problem(&scenario, true, true)).unwrap();
        for _ in 0..20 {
            layout.step();
        }
        [Axis::X, Axis::Y].map(|axis| {
            layout.coordinates(axis).iter().map(|value| value.to_bits()).collect::<Vec<_>>()
        })
    };
    assert_eq!(run(), run());
}

#[test]
fn test_stress_terms_follow_edges_against_their_direction() {
    let graph: SquareCSR2D<CSR2D<usize, usize, usize>> = DiEdgesBuilder::default()
        .expected_number_of_edges(2)
        .expected_shape(4)
        .edges(vec![(0, 1), (2, 1)].into_iter())
        .build()
        .unwrap();
    let terms = graph.stress_terms(10.0, 99.0);
    let distance = |source, destination| {
        terms
            .iter()
            .find(|term| term.source == source && term.destination == destination)
            .unwrap()
            .distance
    };
    assert_eq!(distance(0, 2), 20.0);
    assert_eq!(distance(1, 2), 10.0);
    assert_eq!(distance(0, 3), 99.0);
}

#[test]
fn test_invalid_problems_are_rejected() {
    let node = LayoutNode { center: [0.0, 0.0], size: [1.0, 1.0] };
    let base = ConstrainedStressProblem { nodes: vec![node; 2], ..Default::default() };
    let invalid =
        |problem: ConstrainedStressProblem<f64>| ConstrainedStressLayout::new(problem).unwrap_err();

    let mut nodes = vec![node; 2];
    nodes[1].center[0] = f64::NAN;
    assert_eq!(
        invalid(ConstrainedStressProblem { nodes, ..base.clone() }),
        ConstrainedStressError::NonFiniteCenter { node: 1 }
    );
    let mut nodes = vec![node; 2];
    nodes[0].size[1] = -1.0;
    assert_eq!(
        invalid(ConstrainedStressProblem { nodes, ..base.clone() }),
        ConstrainedStressError::InvalidSize { node: 0 }
    );

    let term = StressTerm { source: 0, destination: 1, distance: 1.0, weight: 1.0 };
    for (term, error) in [
        (
            StressTerm { destination: 2, ..term },
            ConstrainedStressError::TermNodeOutOfRange { term: 0 },
        ),
        (StressTerm { destination: 0, ..term }, ConstrainedStressError::SelfTerm { term: 0 }),
        (StressTerm { distance: -1.0, ..term }, ConstrainedStressError::InvalidTerm { term: 0 }),
        (
            StressTerm { weight: f64::INFINITY, ..term },
            ConstrainedStressError::InvalidTerm { term: 0 },
        ),
    ] {
        assert_eq!(invalid(ConstrainedStressProblem { terms: vec![term], ..base.clone() }), error);
    }

    let constraint = SeparationConstraint { axis: Axis::X, left: 0, right: 1, gap: 1.0 };
    for (constraint, error) in [
        (
            SeparationConstraint { right: 2, ..constraint },
            ConstrainedStressError::ConstraintNodeOutOfRange { constraint: 0 },
        ),
        (
            SeparationConstraint { right: 0, ..constraint },
            ConstrainedStressError::SelfConstraint { constraint: 0 },
        ),
        (
            SeparationConstraint { gap: f64::NAN, ..constraint },
            ConstrainedStressError::NonFiniteGap { constraint: 0 },
        ),
    ] {
        assert_eq!(
            invalid(ConstrainedStressProblem { constraints: vec![constraint], ..base.clone() }),
            error
        );
    }

    let group = LayoutGroup { members: vec![0], padding: GroupPadding::default() };
    for (groups, error) in [
        (
            vec![LayoutGroup { members: Vec::new(), ..group.clone() }],
            ConstrainedStressError::EmptyGroup { group: 0 },
        ),
        (
            vec![LayoutGroup { members: vec![2], ..group.clone() }],
            ConstrainedStressError::GroupMemberOutOfRange { group: 0 },
        ),
        (
            vec![group.clone(), group.clone()],
            ConstrainedStressError::RepeatedGroupMember { node: 0 },
        ),
        (
            vec![LayoutGroup {
                padding: GroupPadding { y_min: -1.0, ..group.padding },
                ..group.clone()
            }],
            ConstrainedStressError::InvalidPadding { group: 0 },
        ),
    ] {
        assert_eq!(invalid(ConstrainedStressProblem { groups, ..base.clone() }), error);
    }
}

#[test]
fn test_unsatisfiable_cycle_keeps_positions_finite() {
    let node = LayoutNode { center: [0.0, 0.0], size: [1.0, 1.0] };
    let constraint = |left, right| SeparationConstraint { axis: Axis::X, left, right, gap: 1.0 };
    let mut layout = ConstrainedStressLayout::new(ConstrainedStressProblem {
        nodes: vec![node; 3],
        terms: vec![StressTerm { source: 0, destination: 2, distance: 2.0, weight: 0.25 }],
        constraints: vec![constraint(0, 1), constraint(1, 2), constraint(2, 0)],
        avoid_overlaps: true,
        groups: Vec::new(),
    })
    .unwrap();
    for _ in 0..50 {
        assert!(layout.step().is_finite());
    }
    assert!((0..3).all(|node| layout.position(node).into_iter().all(f64::is_finite)));
}
