//! Integration tests for weighted crossings and crossing-minimal positions.
#![cfg(feature = "std")]

use geometric_traits::traits::algorithms::{
    constrained_stress::LayoutNode,
    crossing_minimal_position::{
        CrossingMinimalPosition, CrossingMinimalPositionError, Placement, Region,
        StraightLineDrawing, Validity,
    },
};
use serde::Deserialize;

use crate::support::fixture_io::load_fixture_json;

const CLEARANCE: f64 = 0.05;

struct SplitMix(u64);

impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        value ^ (value >> 31)
    }

    fn unit(&mut self) -> f64 {
        f64::from(u32::try_from(self.next() >> 32).expect("32 bits")) / 4_294_967_296.0
    }

    fn below(&mut self, bound: usize) -> usize {
        let bound = u64::try_from(bound).expect("small bound");
        usize::try_from(self.next() % bound).expect("below a usize bound")
    }
}

fn point(x: f64, y: f64) -> LayoutNode<f64> {
    LayoutNode { center: [x, y], size: [0.0, 0.0] }
}

fn unit_weight(_: usize, _: usize) -> f64 {
    1.0
}

fn distance(left: [f64; 2], right: [f64; 2]) -> f64 {
    (left[0] - right[0]).hypot(left[1] - right[1])
}

/// Distance from `point` to the axis-aligned box of half extents `half`
/// around `center`.
fn box_distance(point: [f64; 2], center: [f64; 2], half: [f64; 2]) -> f64 {
    let gap = |axis: usize| ((point[axis] - center[axis]).abs() - half[axis]).max(0.0);
    gap(0).hypot(gap(1))
}

/// Least value of a convex function of `t` in `[0, 1]`, by ternary search.
fn convex_minimum(function: impl Fn(f64) -> f64) -> f64 {
    let (mut low, mut high) = (0.0_f64, 1.0_f64);
    for _ in 0..60 {
        let first = low + (high - low) / 3.0;
        let second = high - (high - low) / 3.0;
        if function(first) <= function(second) {
            high = second;
        } else {
            low = first;
        }
    }
    function(f64::midpoint(low, high))
}

fn along(start: [f64; 2], end: [f64; 2], fraction: f64) -> [f64; 2] {
    [start[0] + (end[0] - start[0]) * fraction, start[1] + (end[1] - start[1]) * fraction]
}

/// Smallest of the three clearances a position of `node` keeps under
/// `validity`.
fn clearance_kept(
    drawing: &StraightLineDrawing<f64>,
    node: usize,
    position: [f64; 2],
    validity: Validity,
) -> f64 {
    let half = |index: usize| drawing.nodes[index].size.map(|extent| extent / 2.0);
    let cleared = |index: usize| {
        match validity {
            Validity::EdgesClearRectangles => half(index),
            Validity::RectanglesApart => [0.0, 0.0],
        }
    };
    let own = half(node);
    let mut kept = f64::INFINITY;
    for (other, rectangle) in drawing.nodes.iter().enumerate() {
        if other != node {
            let grown = [half(other)[0] + own[0], half(other)[1] + own[1]];
            kept = kept.min(box_distance(position, rectangle.center, grown));
        }
    }
    for &[a, b] in &drawing.edges {
        if a == node || b == node {
            let neighbour = if a == node { b } else { a };
            let anchor = drawing.nodes[neighbour].center;
            for (other, rectangle) in drawing.nodes.iter().enumerate() {
                if other != node && other != neighbour {
                    kept = kept.min(convex_minimum(|fraction| {
                        box_distance(
                            along(anchor, position, fraction),
                            rectangle.center,
                            cleared(other),
                        )
                    }));
                }
            }
        } else {
            let [start, end] = [drawing.nodes[a].center, drawing.nodes[b].center];
            kept = kept.min(convex_minimum(|fraction| {
                box_distance(along(start, end, fraction), position, cleared(node))
            }));
        }
    }
    kept
}

fn in_region(region: Region<f64>, position: [f64; 2], tolerance: f64) -> bool {
    match region {
        Region::Disc { center, radius } => distance(position, center) <= radius + tolerance,
        Region::Rectangle { center, size } => {
            (0..2).all(|axis| (position[axis] - center[axis]).abs() <= size[axis] / 2.0 + tolerance)
        }
    }
}

fn crossings_with(
    drawing: &StraightLineDrawing<f64>,
    node: usize,
    position: [f64; 2],
    weight: impl Fn(usize, usize) -> f64,
) -> f64 {
    let mut moved = drawing.clone();
    moved.nodes[node].center = position;
    CrossingMinimalPosition::new(moved, weight).unwrap().crossings()
}

struct Case {
    drawing: StraightLineDrawing<f64>,
    weights: Vec<Vec<f64>>,
}

impl Case {
    fn random(random: &mut SplitMix, boxes: bool) -> Self {
        let count = 4 + random.below(4);
        let nodes = (0..count)
            .map(|_| {
                let size =
                    if boxes { [random.unit() * 0.8, random.unit() * 0.8] } else { [0.0, 0.0] };
                LayoutNode { center: [random.unit() * 10.0, random.unit() * 10.0], size }
            })
            .collect();
        let mut edges: Vec<[usize; 2]> = Vec::new();
        for _ in 0..2 * count {
            let source = random.below(count);
            let destination = (source + 1 + random.below(count - 1)) % count;
            edges.push([source, destination]);
        }
        let mut weights = vec![vec![0.0; edges.len()]; edges.len()];
        for first in 0..edges.len() {
            for second in first + 1..edges.len() {
                let weight = [0.0, 1.0, 1.0, 2.5][random.below(4)];
                weights[first][second] = weight;
                weights[second][first] = weight;
            }
        }
        Self { drawing: StraightLineDrawing { nodes, edges }, weights }
    }

    fn weight(&self) -> impl Fn(usize, usize) -> f64 + '_ {
        |first, second| {
            assert!(first < second, "weight called with {first} and {second}");
            self.weights[first][second]
        }
    }
}

fn random_placement(random: &mut SplitMix, current: [f64; 2]) -> Placement<f64> {
    let center = [random.unit() * 10.0, random.unit() * 10.0];
    let region = if random.below(2) == 0 {
        Region::Disc { center, radius: 1.0 + random.unit() * 4.0 }
    } else {
        Region::Rectangle { center, size: [2.0 + random.unit() * 6.0, 2.0 + random.unit() * 6.0] }
    };
    let preferred =
        if random.below(2) == 0 { current } else { [random.unit() * 10.0, random.unit() * 10.0] };
    Placement { preferred, region }
}

#[test]
fn test_crossings_count_each_crossing_pair_once_with_its_weight() {
    // A star of three spokes through a triangle, the spoke into the triangle
    // corner touching it at a node it does not share.
    let drawing = StraightLineDrawing {
        nodes: vec![
            point(0.0, 0.0),
            point(4.0, 0.0),
            point(0.0, 4.0),
            point(4.0, 4.0),
            point(2.0, -1.0),
            point(2.0, 5.0),
            point(1.0, 1.0),
        ],
        edges: vec![[0, 3], [1, 2], [4, 5], [6, 3], [0, 1]],
    };
    let weights = [[0.0, 2.0, 3.0, 5.0, 7.0], [0.0, 0.0, 11.0, 13.0, 17.0]];
    let solver = CrossingMinimalPosition::new(drawing.clone(), |first: usize, second: usize| {
        if first < 2 { weights[first][second] } else { 100.0 }
    })
    .unwrap();
    // (0,3) crosses (1,2) and (4,5). (1,2) crosses (4,5) and (6,3). (4,5)
    // crosses (6,3) and (0,1). (0,3) and (6,3) share node 3.
    assert!((solver.crossings() - (2.0 + 3.0 + 11.0 + 13.0 + 100.0 + 100.0)).abs() < 1e-12);
    let unweighted = CrossingMinimalPosition::new(drawing, unit_weight).unwrap();
    assert!((unweighted.crossings() - 6.0).abs() < 1e-12);
}

#[test]
fn test_crossings_count_touching_and_overlapping_segments() {
    let drawing = StraightLineDrawing {
        nodes: vec![
            point(0.0, 0.0),
            point(4.0, 0.0),
            point(2.0, 0.0),
            point(2.0, 3.0),
            point(3.0, 0.0),
            point(6.0, 0.0),
        ],
        edges: vec![[0, 1], [2, 3], [4, 5]],
    };
    let solver = CrossingMinimalPosition::new(drawing, unit_weight).unwrap();
    // (2,3) ends on (0,1), and (4,5) overlaps it.
    assert!((solver.crossings() - 2.0).abs() < 1e-12);
}

#[test]
fn test_best_position_keeps_moved_edges_off_other_nodes() {
    // Node 2 sits on the edge from the preferred position to node 1.
    let drawing = StraightLineDrawing {
        nodes: vec![point(0.0, 0.0), point(10.0, 0.0), point(5.0, 0.0)],
        edges: vec![[0, 1]],
    };
    let solver = CrossingMinimalPosition::new(drawing, unit_weight).unwrap();
    let placement = Placement {
        preferred: [0.0, 0.0],
        region: Region::Disc { center: [0.0, 0.0], radius: 1.0 },
    };
    let best = solver.best_position(0, &placement, CLEARANCE).unwrap().unwrap();
    // The tangent from node 1 to the clearance disc of node 2 passes the origin
    // at twice the clearance.
    assert!((distance(best.position, [0.0, 0.0]) - 2.0 * CLEARANCE).abs() < 1e-9, "{best:?}");
}

#[test]
fn test_best_position_in_a_region_centred_on_a_neighbour() {
    let drawing = StraightLineDrawing {
        nodes: vec![point(0.0, 0.0), point(3.0, 0.0), point(3.0, 2.0)],
        edges: vec![[0, 1]],
    };
    let solver = CrossingMinimalPosition::new(drawing, unit_weight).unwrap();
    let placement = Placement {
        preferred: [3.0, 0.0],
        region: Region::Disc { center: [3.0, 0.0], radius: 1.0 },
    };
    let best = solver.best_position(0, &placement, CLEARANCE).unwrap().unwrap();
    assert!((distance(best.position, [3.0, 0.0]) - CLEARANCE).abs() < 1e-9, "{best:?}");
}

#[test]
fn test_best_position_keeps_rectangles_apart() {
    let drawing = StraightLineDrawing {
        nodes: vec![
            LayoutNode { center: [0.0, 0.0], size: [2.0, 2.0] },
            LayoutNode { center: [1.0, 0.0], size: [2.0, 2.0] },
        ],
        edges: Vec::new(),
    };
    let solver = CrossingMinimalPosition::new(drawing, unit_weight).unwrap();
    let placement = Placement {
        preferred: [0.0, 0.0],
        region: Region::Rectangle { center: [0.0, 0.0], size: [20.0, 20.0] },
    };
    let best = solver.best_position(0, &placement, CLEARANCE).unwrap().unwrap();
    assert!(distance(best.position, [-1.0 - CLEARANCE, 0.0]) < 1e-9, "{best:?}");
}

#[test]
fn test_best_position_is_none_without_a_valid_position() {
    // Node 1 lies within the clearance of node 2, so the edge to node 1 always
    // passes too close to node 2.
    let drawing = StraightLineDrawing {
        nodes: vec![point(0.0, 0.0), point(5.0, 0.0), point(5.0, 0.01)],
        edges: vec![[0, 1]],
    };
    let mut solver = CrossingMinimalPosition::new(drawing, unit_weight).unwrap();
    let placement = Placement {
        preferred: [0.0, 0.0],
        region: Region::Disc { center: [0.0, 0.0], radius: 1.0 },
    };
    assert_eq!(solver.best_position(0, &placement, CLEARANCE).unwrap(), None);
    assert!(!solver.move_node(0, &placement, CLEARANCE).unwrap());
    assert_eq!(solver.nodes()[0].center, [0.0, 0.0]);
}

#[test]
fn test_rectangles_apart_lets_edges_pass_over_rectangles() {
    let drawing = StraightLineDrawing {
        nodes: vec![
            point(0.0, 0.0),
            point(4.0, 0.0),
            LayoutNode { center: [2.0, 0.3], size: [1.0, 1.0] },
        ],
        edges: vec![[0, 1]],
    };
    let placement = Placement {
        preferred: [0.0, 0.0],
        region: Region::Disc { center: [0.0, 0.0], radius: 0.5 },
    };
    let solver = CrossingMinimalPosition::new(drawing, unit_weight).unwrap();
    assert_eq!(solver.best_position(0, &placement, CLEARANCE).unwrap(), None);
    let solver = solver.with_validity(Validity::RectanglesApart);
    let apart = solver.best_position(0, &placement, CLEARANCE).unwrap().unwrap();
    assert_eq!(apart.position, [0.0, 0.0]);
}

#[test]
fn test_rectangles_apart_matches_the_default_on_points() {
    let mut random = SplitMix(13);
    for case_index in 0..40 {
        let case = Case::random(&mut random, false);
        let node = random.below(case.drawing.nodes.len());
        let placement = random_placement(&mut random, case.drawing.nodes[node].center);
        let solver = CrossingMinimalPosition::new(case.drawing.clone(), case.weight()).unwrap();
        let clear = solver.best_position(node, &placement, CLEARANCE).unwrap();
        let solver = solver.with_validity(Validity::RectanglesApart);
        let apart = solver.best_position(node, &placement, CLEARANCE).unwrap();
        assert_eq!(clear, apart, "case {case_index}");
    }
}

#[test]
fn test_best_position_ignores_pairs_of_zero_weight() {
    let drawing = StraightLineDrawing {
        nodes: vec![point(0.0, 0.0), point(2.0, 2.0), point(0.0, 2.0), point(2.0, 0.0)],
        edges: vec![[0, 1], [2, 3]],
    };
    let solver = CrossingMinimalPosition::new(drawing, |_, _| 0.0).unwrap();
    let placement = Placement {
        preferred: [0.0, 0.0],
        region: Region::Disc { center: [0.0, 0.0], radius: 3.0 },
    };
    let best = solver.best_position(0, &placement, CLEARANCE).unwrap().unwrap();
    assert_eq!(best.position, [0.0, 0.0]);
}

/// Checks on random drawings that the best position under `validity` keeps
/// the clearance and that no valid grid point has fewer crossings, or as few
/// and closer to the preferred position.
fn assert_best_beats_every_valid_grid_point(validity: Validity, seed: u64) {
    let mut random = SplitMix(seed);
    let mut checked = 0;
    for case_index in 0..40 {
        let case = Case::random(&mut random, case_index % 2 == 1);
        let node = random.below(case.drawing.nodes.len());
        let placement = random_placement(&mut random, case.drawing.nodes[node].center);
        let solver = CrossingMinimalPosition::new(case.drawing.clone(), case.weight())
            .unwrap()
            .with_validity(validity);
        let best = solver.best_position(node, &placement, CLEARANCE).unwrap();
        let (center, reach) = match placement.region {
            Region::Disc { center, radius } => (center, [radius, radius]),
            Region::Rectangle { center, size } => (center, [size[0] / 2.0, size[1] / 2.0]),
        };
        if let Some(best) = best {
            assert!(in_region(placement.region, best.position, 1e-9), "case {case_index}");
            let kept = clearance_kept(&case.drawing, node, best.position, validity);
            assert!(kept >= CLEARANCE * (1.0 - 1.0 / 512.0), "case {case_index} keeps {kept}");
            let counted = crossings_with(&case.drawing, node, best.position, case.weight());
            assert!((counted - best.crossings).abs() < 1e-9, "case {case_index}");
        }
        let steps = 30;
        for row in 0..=steps {
            for column in 0..=steps {
                let fraction = |step: usize| f64::from(u32::try_from(step).unwrap()) / 15.0 - 1.0;
                let position =
                    [center[0] + fraction(column) * reach[0], center[1] + fraction(row) * reach[1]];
                if !in_region(placement.region, position, 0.0)
                    || clearance_kept(&case.drawing, node, position, validity) < CLEARANCE
                {
                    continue;
                }
                let best =
                    best.unwrap_or_else(|| panic!("case {case_index}: {position:?} is valid"));
                let crossings = crossings_with(&case.drawing, node, position, case.weight());
                assert!(
                    crossings >= best.crossings - 1e-9,
                    "case {case_index}: {position:?} has {crossings} below {best:?}"
                );
                if crossings <= best.crossings + 1e-9 {
                    assert!(
                        distance(position, placement.preferred)
                            >= distance(best.position, placement.preferred) - 1e-9,
                        "case {case_index}: {position:?} is closer than {best:?}"
                    );
                }
                checked += 1;
            }
        }
    }
    assert!(checked > 5_000, "only {checked} valid grid points");
}

#[test]
fn test_best_position_beats_every_valid_grid_point() {
    assert_best_beats_every_valid_grid_point(Validity::EdgesClearRectangles, 7);
}

#[test]
fn test_rectangles_apart_best_position_beats_every_valid_grid_point() {
    assert_best_beats_every_valid_grid_point(Validity::RectanglesApart, 17);
}

#[test]
fn test_minimize_crossings_never_increases_the_count() {
    let mut random = SplitMix(11);
    for case_index in 0..40 {
        let case = Case::random(&mut random, case_index % 2 == 0);
        let placements: Vec<Placement<f64>> = case
            .drawing
            .nodes
            .iter()
            .map(|node| {
                Placement {
                    preferred: node.center,
                    region: Region::Disc { center: node.center, radius: 2.0 + random.unit() * 3.0 },
                }
            })
            .collect();
        for validity in [Validity::EdgesClearRectangles, Validity::RectanglesApart] {
            let mut solver = CrossingMinimalPosition::new(case.drawing.clone(), case.weight())
                .unwrap()
                .with_validity(validity);
            let mut previous = solver.crossings();
            for _ in 0..10 {
                let rounds = solver.minimize_crossings(&placements, CLEARANCE, 1).unwrap();
                assert_eq!(rounds, 1);
                let crossings = solver.crossings();
                assert!(
                    crossings <= previous + 1e-9,
                    "case {case_index} {validity:?}: {previous} to {crossings}"
                );
                previous = crossings;
            }
            let rounds = solver.minimize_crossings(&placements, CLEARANCE, 100).unwrap();
            assert!(rounds < 100, "case {case_index} {validity:?} ran {rounds} rounds");
            let settled = solver.crossings();
            for (node, placement) in placements.iter().enumerate() {
                if let Some(best) = solver.best_position(node, placement, CLEARANCE).unwrap() {
                    assert!(
                        best.crossings >= settled - 1e-9,
                        "case {case_index} {validity:?} node {node}"
                    );
                }
            }
        }
    }
}

/// A drawing whose caller routes edges around its rectangles, with the
/// weight of every pair of edges at `weights[first][second]`.
#[derive(Deserialize)]
struct RoutedDrawing {
    centers: Vec<[f64; 2]>,
    sizes: Vec<[f64; 2]>,
    edges: Vec<[usize; 2]>,
    weights: Vec<Vec<f64>>,
    clearance: f64,
    unit: f64,
}

#[test]
fn test_rectangles_apart_lowers_the_crossings_of_a_routed_drawing() {
    let fixture: RoutedDrawing = load_fixture_json("crossing_minimal_position_routed.json.gz");
    let drawing = StraightLineDrawing {
        nodes: fixture
            .centers
            .iter()
            .zip(&fixture.sizes)
            .map(|(&center, &size)| LayoutNode { center, size })
            .collect(),
        edges: fixture.edges,
    };
    let weights = &fixture.weights;
    let mut solver = CrossingMinimalPosition::new(drawing, |first, second| weights[first][second])
        .unwrap()
        .with_validity(Validity::RectanglesApart);
    let placements: Vec<Placement<f64>> = fixture
        .centers
        .iter()
        .map(|&center| {
            Placement {
                preferred: center,
                region: Region::Disc { center, radius: 2.0 * fixture.unit },
            }
        })
        .collect();
    for (node, placement) in placements.iter().enumerate() {
        assert!(
            solver.best_position(node, placement, fixture.clearance).unwrap().is_some(),
            "node {node}"
        );
    }
    let before = solver.crossings();
    solver.minimize_crossings(&placements, fixture.clearance, 20).unwrap();
    let after = solver.crossings();
    assert!(after < before / 10.0, "{before} to {after}");
    // Some rectangles of the drawing touch, and only a moved node keeps the
    // clearance.
    let nodes = solver.nodes();
    let moved = |node: usize| distance(nodes[node].center, placements[node].preferred) > 0.0;
    assert!((0..nodes.len()).any(moved));
    for (first, left) in nodes.iter().enumerate() {
        for (second, right) in nodes.iter().enumerate().skip(first + 1) {
            if moved(first) || moved(second) {
                let half = [0, 1].map(|axis| f64::midpoint(left.size[axis], right.size[axis]));
                let gap = box_distance(left.center, right.center, half);
                assert!(gap >= fixture.clearance * (1.0 - 1.0 / 512.0), "{first} and {second}");
            }
        }
    }
}

#[test]
fn test_errors() {
    let drawing = |nodes: Vec<LayoutNode<f64>>, edges: Vec<[usize; 2]>| {
        CrossingMinimalPosition::new(StraightLineDrawing { nodes, edges }, unit_weight).map(|_| ())
    };
    assert_eq!(
        drawing(vec![point(f64::NAN, 0.0)], Vec::new()),
        Err(CrossingMinimalPositionError::NonFiniteCenter { node: 0 })
    );
    assert_eq!(
        drawing(
            vec![point(0.0, 0.0), LayoutNode { center: [0.0, 0.0], size: [-1.0, 0.0] }],
            Vec::new()
        ),
        Err(CrossingMinimalPositionError::InvalidSize { node: 1 })
    );
    assert_eq!(
        drawing(vec![point(0.0, 0.0)], vec![[0, 1]]),
        Err(CrossingMinimalPositionError::EdgeNodeOutOfRange { edge: 0 })
    );
    assert_eq!(
        drawing(vec![point(0.0, 0.0), point(1.0, 0.0)], vec![[0, 1], [1, 1]]),
        Err(CrossingMinimalPositionError::SelfLoop { edge: 1 })
    );
    let mut solver = CrossingMinimalPosition::new(
        StraightLineDrawing { nodes: vec![point(0.0, 0.0), point(1.0, 0.0)], edges: vec![[0, 1]] },
        unit_weight,
    )
    .unwrap();
    let placement = Placement {
        preferred: [0.0, 0.0],
        region: Region::Disc { center: [0.0, 0.0], radius: 1.0 },
    };
    assert_eq!(
        solver.best_position(2, &placement, CLEARANCE),
        Err(CrossingMinimalPositionError::NodeOutOfRange { node: 2 })
    );
    for clearance in [0.0, -1.0, f64::INFINITY] {
        assert_eq!(
            solver.best_position(0, &placement, clearance),
            Err(CrossingMinimalPositionError::InvalidClearance)
        );
    }
    let invalid = [
        Placement { preferred: [f64::NAN, 0.0], ..placement },
        Placement { region: Region::Disc { center: [0.0, 0.0], radius: -1.0 }, ..placement },
        Placement {
            region: Region::Rectangle { center: [0.0, f64::INFINITY], size: [1.0, 1.0] },
            ..placement
        },
    ];
    for placement in invalid {
        assert_eq!(
            solver.move_node(1, &placement, CLEARANCE),
            Err(CrossingMinimalPositionError::InvalidPlacement { node: 1 })
        );
    }
    assert_eq!(
        solver.minimize_crossings(&[placement], CLEARANCE, 1),
        Err(CrossingMinimalPositionError::PlacementCount { expected: 2, found: 1 })
    );
    let moved_nothing = solver.clone().into_drawing();
    assert_eq!(
        solver.minimize_crossings(&[placement, invalid[0]], CLEARANCE, 1),
        Err(CrossingMinimalPositionError::InvalidPlacement { node: 1 })
    );
    assert_eq!(solver.into_drawing(), moved_nothing);
}
