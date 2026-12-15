//! Differential tests of crossing-minimal positions against moves recorded
//! from OGDF (`tests/fixtures/crossing_minimal_position_ogdf.json.gz`).
#![cfg(feature = "std")]

use geometric_traits::traits::algorithms::{
    constrained_stress::LayoutNode,
    crossing_minimal_position::{CrossingMinimalPosition, Placement, Region, StraightLineDrawing},
};
use serde::Deserialize;

use crate::support::fixture_io::load_fixture_json;

const OGDF_MISSES: [usize; 3] = [23, 82, 131];

#[derive(Debug, Deserialize)]
struct Fixture {
    bounding_box: [f64; 4],
    cases: Vec<Case>,
}

#[derive(Debug, Deserialize)]
struct Case {
    positions: Vec<[f64; 2]>,
    edges: Vec<[usize; 2]>,
    node: usize,
    before: u32,
    after: u32,
    moved: [f64; 2],
}

fn crossings(positions: &[[f64; 2]], edges: &[[usize; 2]]) -> f64 {
    let nodes = positions.iter().map(|&center| LayoutNode { center, size: [0.0, 0.0] }).collect();
    CrossingMinimalPosition::new(StraightLineDrawing { nodes, edges: edges.to_vec() }, |_, _| 1.0)
        .unwrap()
        .crossings()
}

#[test]
fn test_crossing_minimal_position_matches_ogdf() {
    let fixture: Fixture = load_fixture_json("crossing_minimal_position_ogdf.json.gz");
    assert!(fixture.cases.len() > 300);
    let [x_min, y_min, x_max, y_max] = fixture.bounding_box;
    let region = Region::Rectangle {
        center: [f64::midpoint(x_min, x_max), f64::midpoint(y_min, y_max)],
        size: [x_max - x_min, y_max - y_min],
    };
    for (index, case) in fixture.cases.iter().enumerate() {
        assert_eq!(crossings(&case.positions, &case.edges), f64::from(case.before), "case {index}");
        let mut moved = case.positions.clone();
        moved[case.node] = case.moved;
        assert_eq!(crossings(&moved, &case.edges), f64::from(case.after), "case {index}");

        let nodes =
            case.positions.iter().map(|&center| LayoutNode { center, size: [0.0, 0.0] }).collect();
        let solver = CrossingMinimalPosition::new(
            StraightLineDrawing { nodes, edges: case.edges.clone() },
            |_, _| 1.0,
        )
        .unwrap();
        let placement = Placement { preferred: case.positions[case.node], region };
        let best = solver.best_position(case.node, &placement, 1e-6).unwrap().unwrap();
        let lowest = best.crossings.min(f64::from(case.before));
        if OGDF_MISSES.contains(&index) {
            assert!(lowest < f64::from(case.after), "case {index}: {best:?}");
        } else {
            assert_eq!(lowest, f64::from(case.after), "case {index}: {best:?}");
        }
    }
}
