//! Differential tests of the constrained stress layout against outputs
//! recorded from WebCola (`tests/fixtures/constrained_stress_webcola.json.gz`).
#![cfg(feature = "std")]

use geometric_traits::{
    impls::{CSR2D, SquareCSR2D},
    prelude::*,
    traits::{
        EdgesBuilder,
        algorithms::constrained_stress::{
            Axis, ConstrainedStressLayout, ConstrainedStressProblem, LayoutNode,
            SeparationConstraint, StressTerms,
        },
    },
};
use serde::Deserialize;

use crate::support::fixture_io::load_fixture_json;

#[derive(Debug, Deserialize)]
struct Fixture {
    oracle: String,
    projection: Vec<ProjectionCase>,
    overlap_removal: Vec<OverlapCase>,
    layout: Vec<LayoutCase>,
}

#[derive(Debug, Deserialize)]
struct Separation {
    #[serde(default)]
    axis: Option<String>,
    left: usize,
    right: usize,
    gap: f64,
}

impl Separation {
    fn constraint(&self) -> SeparationConstraint<f64> {
        let axis = if self.axis.as_deref() == Some("y") { Axis::Y } else { Axis::X };
        SeparationConstraint { axis, left: self.left, right: self.right, gap: self.gap }
    }
}

#[derive(Debug, Deserialize)]
struct ProjectionCase {
    desired: Vec<f64>,
    constraints: Vec<Separation>,
    expected: Vec<f64>,
}

#[derive(Debug, Deserialize)]
struct Node {
    center: [f64; 2],
    size: [f64; 2],
}

impl Node {
    fn layout_node(&self) -> LayoutNode<f64> {
        LayoutNode { center: self.center, size: self.size }
    }
}

#[derive(Debug, Deserialize)]
struct OverlapCase {
    nodes: Vec<Node>,
    expected: Vec<[f64; 2]>,
}

#[derive(Debug, Deserialize)]
struct LayoutCase {
    name: String,
    edge_length: f64,
    nodes: Vec<Node>,
    edges: Vec<[usize; 2]>,
    constraints: Vec<Separation>,
    avoid_overlaps: bool,
    expected: Vec<[f64; 2]>,
    stress: f64,
}

fn fixture() -> Fixture {
    let fixture: Fixture = load_fixture_json("constrained_stress_webcola.json.gz");
    assert!(fixture.oracle.starts_with("webcola "), "unexpected oracle {}", fixture.oracle);
    fixture
}

/// Without stress terms a step is the projection of the starting centres.
fn single_step(problem: ConstrainedStressProblem<f64>) -> ConstrainedStressLayout<f64> {
    let mut layout = ConstrainedStressLayout::new(problem).unwrap();
    layout.step();
    layout
}

#[test]
fn test_projection_matches_webcola_vpsc() {
    for (index, case) in fixture().projection.iter().enumerate() {
        let layout = single_step(ConstrainedStressProblem {
            nodes: case
                .desired
                .iter()
                .map(|&x| LayoutNode { center: [x, 0.0], size: [0.0, 0.0] })
                .collect(),
            constraints: case.constraints.iter().map(Separation::constraint).collect(),
            ..Default::default()
        });
        for (node, (&actual, &expected)) in
            layout.coordinates(Axis::X).iter().zip(&case.expected).enumerate()
        {
            assert!(
                (actual - expected).abs() <= 1e-9 * (1.0 + expected.abs()),
                "case {index} node {node}: {actual} != {expected}"
            );
        }
    }
}

#[test]
fn test_overlap_removal_matches_webcola() {
    for (index, case) in fixture().overlap_removal.iter().enumerate() {
        let layout = single_step(ConstrainedStressProblem {
            nodes: case.nodes.iter().map(Node::layout_node).collect(),
            avoid_overlaps: true,
            ..Default::default()
        });
        for (node, expected) in case.expected.iter().enumerate() {
            let actual = layout.position(node);
            for axis in 0..2 {
                assert!(
                    (actual[axis] - expected[axis]).abs() <= 1e-4,
                    "case {index} node {node}: {actual:?} != {expected:?}"
                );
            }
        }
    }
}

impl LayoutCase {
    fn problem(&self, centers: &[[f64; 2]]) -> ConstrainedStressProblem<f64> {
        let mut edges: Vec<(usize, usize)> = self
            .edges
            .iter()
            .flat_map(|&[first, second]| [(first, second), (second, first)])
            .collect();
        edges.sort_unstable();
        let graph: SquareCSR2D<CSR2D<usize, usize, usize>> = DiEdgesBuilder::default()
            .expected_number_of_edges(edges.len())
            .expected_shape(self.nodes.len())
            .edges(edges.into_iter())
            .build()
            .unwrap();
        ConstrainedStressProblem {
            nodes: self
                .nodes
                .iter()
                .zip(centers)
                .map(|(node, &center)| LayoutNode { center, size: node.size })
                .collect(),
            terms: graph.stress_terms(self.edge_length, 10.0 * self.edge_length),
            constraints: self.constraints.iter().map(Separation::constraint).collect(),
            avoid_overlaps: self.avoid_overlaps,
            groups: Vec::new(),
        }
    }

    fn starting_centers(&self) -> Vec<[f64; 2]> {
        self.nodes.iter().map(|node| node.center).collect()
    }
}

fn pairwise_distances(positions: &[[f64; 2]]) -> Vec<f64> {
    positions
        .iter()
        .enumerate()
        .flat_map(|(index, first)| {
            positions[index + 1..]
                .iter()
                .map(move |second| (first[0] - second[0]).hypot(first[1] - second[1]))
        })
        .collect()
}

/// From the same start and without non-overlap, both solvers settle on the
/// same layout up to a rigid motion.
#[test]
fn test_layout_without_non_overlap_converges_to_the_webcola_layout() {
    for case in fixture().layout.iter().filter(|case| !case.avoid_overlaps) {
        let mut layout =
            ConstrainedStressLayout::new(case.problem(&case.starting_centers())).unwrap();
        for _ in 0..20_000 {
            if layout.step() <= 1e-7 {
                break;
            }
        }
        let stress = layout.stress();
        assert!(
            (stress - case.stress).abs() <= 1e-6 * (1.0 + case.stress),
            "{}: stress {stress} differs from WebCola's {}",
            case.name,
            case.stress
        );
        let ours: Vec<[f64; 2]> = (0..case.nodes.len()).map(|node| layout.position(node)).collect();
        for (actual, expected) in
            pairwise_distances(&ours).iter().zip(pairwise_distances(&case.expected))
        {
            assert!(
                (actual - expected).abs() <= 2e-3 * case.edge_length,
                "{}: distance {actual} differs from WebCola's {expected}",
                case.name
            );
        }
    }
}

/// Every layout WebCola converged to, non-overlap included, is a fixed point
/// of a step, except where WebCola dropped a caller constraint on a cycle
/// with its own non-overlap constraints.
#[test]
fn test_webcola_layouts_are_fixed_points() {
    let fixture = fixture();
    let satisfying: Vec<&LayoutCase> = fixture
        .layout
        .iter()
        .filter(|case| {
            case.constraints.iter().all(|separation| {
                let constraint = separation.constraint();
                let axis = usize::from(constraint.axis == Axis::Y);
                case.expected[constraint.right][axis] - case.expected[constraint.left][axis]
                    >= constraint.gap - 1e-6
            })
        })
        .collect();
    assert!(satisfying.len() + 2 >= fixture.layout.len());
    for case in satisfying {
        let mut layout = ConstrainedStressLayout::new(case.problem(&case.expected)).unwrap();
        let moved = layout.step();
        assert!(moved <= 1e-3, "{}: a step from WebCola's layout moved {moved}", case.name);
        let stress = layout.stress();
        assert!(
            (stress - case.stress).abs() <= 1e-6 * (1.0 + case.stress),
            "{}: stress {stress} differs from WebCola's {}",
            case.name,
            case.stress
        );
    }
}
