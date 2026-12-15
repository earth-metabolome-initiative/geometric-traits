//! Weighted crossings of straight-line drawings and crossing-minimal node
//! positions.
//!
//! An edge is the segment between the centres of its two nodes. Two edges
//! cross when they share no node and their segments meet, and a crossing
//! counts with the weight the caller gives to the pair of edges.
//!
//! [`CrossingMinimalPosition::best_position`] moves one node, with every other
//! node fixed, to the valid position of least weighted crossings closest to a
//! preferred position, as the vertex movement heuristic of Radermacher,
//! Reichard, Rutter and Wagner (2019, <https://doi.org/10.1145/3325861>) does.
//! A position is valid when it lies in the region and keeps the clearance
//! from the sets its [`Validity`] names. By default the node rectangle keeps
//! it from every other rectangle and from every edge of other nodes, and every
//! edge of the node from every rectangle other than those of its endpoints.
//! Under [`Validity::RectanglesApart`] edges may pass over rectangles.
//!
//! The crossings of the moved node change only where one of its edges passes
//! through the centre of another node or where its centre lies on an edge,
//! so they are constant around every valid position. The closest valid point
//! of each part of the valid set is then the preferred position, a projection
//! of it onto a boundary curve of the valid set, or an intersection of two
//! boundary curves, and the solver checks every such candidate. It is
//! deterministic.
//!
//! # Example
//!
//! ```
//! use geometric_traits::traits::algorithms::{
//!     constrained_stress::LayoutNode,
//!     crossing_minimal_position::{
//!         CrossingMinimalPosition, Placement, Region, StraightLineDrawing,
//!     },
//! };
//!
//! let point = |x: f64, y: f64| LayoutNode { center: [x, y], size: [0.0, 0.0] };
//! let drawing = StraightLineDrawing {
//!     nodes: vec![
//!         point(0.0, 0.0),
//!         point(2.0, 2.0),
//!         point(0.0, 2.0),
//!         point(2.0, 0.0),
//!         point(5.0, 5.0),
//!     ],
//!     edges: vec![[0, 1], [2, 3], [1, 4]],
//! };
//! let mut solver = CrossingMinimalPosition::new(drawing, |_, _| 1.0).unwrap();
//! assert!((solver.crossings() - 1.0).abs() < 1e-12);
//!
//! let placement = Placement {
//!     preferred: [0.0, 0.0],
//!     region: Region::Disc { center: [0.0, 0.0], radius: 3.0 },
//! };
//! let clearance = 0.01;
//! let best = solver.best_position(0, &placement, clearance).unwrap().unwrap();
//! let expected = 1.0 + clearance / 2.0_f64.sqrt();
//! assert!(
//!     (best.position[0] - expected).abs() < 1e-9 && (best.position[1] - expected).abs() < 1e-9
//! );
//! assert!(best.crossings.abs() < 1e-12);
//!
//! assert!(solver.move_node(0, &placement, clearance).unwrap());
//! assert!(solver.crossings().abs() < 1e-12);
//! ```

use alloc::{collections::BinaryHeap, vec::Vec};
use core::cmp::Ordering;

use num_traits::Float;

use super::{
    constrained_stress::LayoutNode,
    plane::{Point, add, cross, dot, norm, scale, squared_norm, sub, unit},
};

/// A drawing whose edges are straight segments between node centres.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct StraightLineDrawing<F> {
    /// Node rectangles, zero-sized for points.
    pub nodes: Vec<LayoutNode<F>>,
    /// Edges as pairs of node indices.
    pub edges: Vec<[usize; 2]>,
}

/// The region a moved node centre stays in.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Region<F> {
    /// The closed disc of `radius` around `center`.
    Disc {
        /// Centre of the disc.
        center: [F; 2],
        /// Radius of the disc.
        radius: F,
    },
    /// The closed axis-aligned rectangle of width and height `size` around
    /// `center`.
    Rectangle {
        /// Centre of the rectangle.
        center: [F; 2],
        /// Width and height of the rectangle.
        size: [F; 2],
    },
}

/// Where a moved node may go and where it would rather be.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Placement<F> {
    /// Among valid positions of least weighted crossings, the closest to this
    /// one is chosen.
    pub preferred: [F; 2],
    /// Region the node centre stays in.
    pub region: Region<F>,
}

/// What a valid position of a moved node keeps the clearance from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Validity {
    /// The node rectangle keeps the clearance from every other rectangle and
    /// from every edge of other nodes, and every edge of the node keeps it
    /// from every rectangle other than those of its endpoints.
    #[default]
    EdgesClearRectangles,
    /// The node rectangle keeps the clearance from every other rectangle, the
    /// node centre from every edge of other nodes, and every edge of the node
    /// from the centre of every node other than its endpoints, for drawings
    /// that route edges around rectangles.
    RectanglesApart,
}

/// A node position and the weighted crossings of the drawing with the node
/// there.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NodePosition<F> {
    /// Centre of the node.
    pub position: [F; 2],
    /// Weighted crossings of the whole drawing.
    pub crossings: F,
}

/// Errors returned by [`CrossingMinimalPosition`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum CrossingMinimalPositionError {
    /// A node centre is not finite.
    #[error("Node {node} has a non-finite centre.")]
    NonFiniteCenter {
        /// Index of the node.
        node: usize,
    },
    /// A node size is negative or not finite.
    #[error("Node {node} has a negative or non-finite size.")]
    InvalidSize {
        /// Index of the node.
        node: usize,
    },
    /// An edge names a node that does not exist.
    #[error("Edge {edge} names a node out of range.")]
    EdgeNodeOutOfRange {
        /// Index of the edge.
        edge: usize,
    },
    /// An edge joins a node to itself.
    #[error("Edge {edge} joins a node to itself.")]
    SelfLoop {
        /// Index of the edge.
        edge: usize,
    },
    /// The node to move does not exist.
    #[error("Node {node} is out of range.")]
    NodeOutOfRange {
        /// Index of the node.
        node: usize,
    },
    /// The clearance is not positive and finite.
    #[error("The clearance is not positive and finite.")]
    InvalidClearance,
    /// A placement has a non-finite coordinate or a negative or non-finite
    /// region extent.
    #[error("The placement of node {node} is not finite or has a negative extent.")]
    InvalidPlacement {
        /// Index of the node.
        node: usize,
    },
    /// The number of placements differs from the number of nodes.
    #[error("Expected {expected} placements, found {found}.")]
    PlacementCount {
        /// Number of nodes.
        expected: usize,
        /// Number of placements.
        found: usize,
    },
}

/// Weighted crossing count and crossing-minimal node moves on a straight-line
/// drawing.
///
/// `weight(first, second)` is called with edge indices `first < second` and
/// gives the finite weight of a crossing between the two edges.
#[derive(Debug, Clone)]
pub struct CrossingMinimalPosition<F, W> {
    nodes: Vec<LayoutNode<F>>,
    edges: Vec<[usize; 2]>,
    incident: Vec<Vec<usize>>,
    weight: W,
    validity: Validity,
}

/// An edge of the moved node against an edge it may cross, as the fixed end
/// of the moved edge, the other segment and the weight of their crossing.
#[derive(Debug, Clone, Copy)]
struct Pair<F> {
    anchor: Point<F>,
    segment: [Point<F>; 2],
    weight: F,
}

impl<F: Float> Pair<F> {
    /// The weight of the pair when the moved node at `position` crosses it,
    /// else zero.
    fn weight_at(&self, position: Point<F>) -> F {
        if segments_meet(position, self.anchor, self.segment[0], self.segment[1]) {
            self.weight
        } else {
            F::zero()
        }
    }
}

impl<F: Float, W: Fn(usize, usize) -> F> CrossingMinimalPosition<F, W> {
    /// Validates the drawing.
    ///
    /// # Errors
    ///
    /// Returns an error for a non-finite centre, a negative or non-finite
    /// size, an edge naming a missing node or an edge joining a node to itself.
    pub fn new(
        drawing: StraightLineDrawing<F>,
        weight: W,
    ) -> Result<Self, CrossingMinimalPositionError> {
        let StraightLineDrawing { nodes, edges } = drawing;
        for (node, rectangle) in nodes.iter().enumerate() {
            if !rectangle.center.iter().all(|value| value.is_finite()) {
                return Err(CrossingMinimalPositionError::NonFiniteCenter { node });
            }
            if !rectangle.size.iter().all(|value| value.is_finite() && *value >= F::zero()) {
                return Err(CrossingMinimalPositionError::InvalidSize { node });
            }
        }
        let mut incident = alloc::vec![Vec::new(); nodes.len()];
        for (edge, &[source, destination]) in edges.iter().enumerate() {
            if source >= nodes.len() || destination >= nodes.len() {
                return Err(CrossingMinimalPositionError::EdgeNodeOutOfRange { edge });
            }
            if source == destination {
                return Err(CrossingMinimalPositionError::SelfLoop { edge });
            }
            incident[source].push(edge);
            incident[destination].push(edge);
        }
        Ok(Self { nodes, edges, incident, weight, validity: Validity::default() })
    }

    /// The solver with the positions it returns valid under `validity`.
    #[must_use]
    pub fn with_validity(mut self, validity: Validity) -> Self {
        self.validity = validity;
        self
    }

    /// The node rectangles at their current centres.
    #[must_use]
    pub fn nodes(&self) -> &[LayoutNode<F>] {
        &self.nodes
    }

    /// The drawing with the current centres.
    #[must_use]
    pub fn into_drawing(self) -> StraightLineDrawing<F> {
        StraightLineDrawing { nodes: self.nodes, edges: self.edges }
    }

    /// Weighted crossings of the drawing.
    #[must_use]
    pub fn crossings(&self) -> F {
        self.crossings_avoiding(None)
    }

    /// The valid position of least weighted crossings for `node` closest to
    /// the preferred position, or `None` when no position in the region is
    /// valid.
    ///
    /// Valid positions keep `clearance` up to a relative `2^-9`.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing node, a clearance that is not positive
    /// and finite, or a placement with a non-finite coordinate or a negative or
    /// non-finite extent.
    pub fn best_position(
        &self,
        node: usize,
        placement: &Placement<F>,
        clearance: F,
    ) -> Result<Option<NodePosition<F>>, CrossingMinimalPositionError> {
        self.check_move(node, placement, clearance)?;
        let pairs = self.pairs(node);
        Ok(self.locate(node, placement, clearance, &pairs).map(|(position, incident)| {
            NodePosition { position, crossings: self.crossings_avoiding(Some(node)) + incident }
        }))
    }

    /// Moves `node` to [`Self::best_position`] when that lowers the weighted
    /// crossings, and returns whether it moved.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::best_position`].
    pub fn move_node(
        &mut self,
        node: usize,
        placement: &Placement<F>,
        clearance: F,
    ) -> Result<bool, CrossingMinimalPositionError> {
        self.check_move(node, placement, clearance)?;
        Ok(self.move_checked(node, placement, clearance))
    }

    /// Moves every node in index order with [`Self::move_node`], round after
    /// round, until a round moves no node or after `max_rounds` rounds, and
    /// returns the number of rounds run.
    ///
    /// `placements[node]` is the placement of `node`. The weighted crossings
    /// never increase.
    ///
    /// # Errors
    ///
    /// Returns an error when the placements are not one per node, and the
    /// errors of [`Self::best_position`], before any node moves.
    pub fn minimize_crossings(
        &mut self,
        placements: &[Placement<F>],
        clearance: F,
        max_rounds: usize,
    ) -> Result<usize, CrossingMinimalPositionError> {
        if placements.len() != self.nodes.len() {
            return Err(CrossingMinimalPositionError::PlacementCount {
                expected: self.nodes.len(),
                found: placements.len(),
            });
        }
        for (node, placement) in placements.iter().enumerate() {
            self.check_move(node, placement, clearance)?;
        }
        let mut rounds = 0;
        while rounds < max_rounds {
            rounds += 1;
            let mut moved = false;
            for (node, placement) in placements.iter().enumerate() {
                moved |= self.move_checked(node, placement, clearance);
            }
            if !moved {
                break;
            }
        }
        Ok(rounds)
    }

    fn check_move(
        &self,
        node: usize,
        placement: &Placement<F>,
        clearance: F,
    ) -> Result<(), CrossingMinimalPositionError> {
        if node >= self.nodes.len() {
            return Err(CrossingMinimalPositionError::NodeOutOfRange { node });
        }
        if !(clearance.is_finite() && clearance > F::zero()) {
            return Err(CrossingMinimalPositionError::InvalidClearance);
        }
        let (center, extent) = match placement.region {
            Region::Disc { center, radius } => (center, [radius, radius]),
            Region::Rectangle { center, size } => (center, size),
        };
        let finite = placement.preferred.iter().chain(&center).all(|value| value.is_finite());
        if !finite || !extent.iter().all(|value| value.is_finite() && *value >= F::zero()) {
            return Err(CrossingMinimalPositionError::InvalidPlacement { node });
        }
        Ok(())
    }

    fn move_checked(&mut self, node: usize, placement: &Placement<F>, clearance: F) -> bool {
        let pairs = self.pairs(node);
        let current = incident_crossings(&pairs, self.nodes[node].center);
        if current <= least_crossings(&pairs) {
            return false;
        }
        match self.locate(node, placement, clearance, &pairs) {
            Some((position, crossings)) if crossings < current => {
                self.nodes[node].center = position;
                true
            }
            _ => false,
        }
    }

    /// Weighted crossings between edges not incident to `skipped`.
    fn crossings_avoiding(&self, skipped: Option<usize>) -> F {
        let mut total = F::zero();
        for (first, &[a, b]) in self.edges.iter().enumerate() {
            if skipped.is_some_and(|node| node == a || node == b) {
                continue;
            }
            for (second, &[c, d]) in self.edges.iter().enumerate().skip(first + 1) {
                if skipped.is_some_and(|node| node == c || node == d)
                    || a == c
                    || a == d
                    || b == c
                    || b == d
                {
                    continue;
                }
                let [p, q, r, s] = [a, b, c, d].map(|index| self.nodes[index].center);
                if segments_meet(p, q, r, s) {
                    total = total + (self.weight)(first, second);
                }
            }
        }
        total
    }

    /// The endpoint of `edge` other than `node`.
    fn neighbour(&self, edge: usize, node: usize) -> usize {
        let [source, destination] = self.edges[edge];
        if source == node { destination } else { source }
    }

    /// The pairs of nonzero weight an edge of `node` may cross.
    fn pairs(&self, node: usize) -> Vec<Pair<F>> {
        let mut pairs = Vec::new();
        for &edge in &self.incident[node] {
            let other = self.neighbour(edge, node);
            for (index, &[a, b]) in self.edges.iter().enumerate() {
                if [node, other].iter().any(|&shared| shared == a || shared == b) {
                    continue;
                }
                let weight = (self.weight)(edge.min(index), edge.max(index));
                if weight == F::zero() {
                    continue;
                }
                pairs.push(Pair {
                    anchor: self.nodes[other].center,
                    segment: [self.nodes[a].center, self.nodes[b].center],
                    weight,
                });
            }
        }
        pairs
    }

    /// The valid position of least crossings of `node` closest to the
    /// preferred position, with the crossings of its edges.
    fn locate(
        &self,
        node: usize,
        placement: &Placement<F>,
        clearance: F,
        pairs: &[Pair<F>],
    ) -> Option<(Point<F>, F)> {
        let two = F::one() + F::one();
        let tolerance = clearance / two.powi(10);
        let region = Bounds::new(placement.region);
        let obstacles = self.obstacles(node, clearance, tolerance, region)?;
        let mut curves = Curves { lines: Vec::new(), circles: Vec::new() };
        region.curves(&mut curves);
        for obstacle in &obstacles {
            obstacle.curves(clearance, &mut curves);
        }
        curves.lines.retain(|line| region.meets_line(line, tolerance));
        curves.circles.retain(|circle| region.meets_circle(circle, tolerance));
        curves.dedup_circles();
        let limit = clearance - tolerance;
        let valid =
            |point: Point<F>| obstacles.iter().all(|obstacle| obstacle.distance(point) >= limit);
        let (reach, extent) =
            self.nodes.iter().fold((F::zero(), F::zero()), |(reach, extent), rectangle| {
                let [x, y] = rectangle.center;
                let [width, height] = rectangle.size;
                (reach.max(x.abs()).max(y.abs()), extent.max(width).max(height))
            });
        let magnitude = (region.center[0].abs().max(region.center[1].abs()) + region.radius)
            .max(reach)
            + extent
            + clearance;
        let per_line = 1 + curves.lines.len() + 2 * curves.circles.len();
        let mut search =
            Search::new(pairs, placement.preferred, region, tolerance, magnitude, per_line, &valid);
        search.offer_preferred();
        search.collect(&curves);
        search.select().map(|point| {
            let inside = region.project(point);
            (inside, incident_crossings(pairs, inside))
        })
    }

    /// Everything a position of `node` must keep `clearance` from that can
    /// reach the region, or `None` when an edge of `node` cannot keep it from
    /// some rectangle anywhere.
    fn obstacles(
        &self,
        node: usize,
        clearance: F,
        tolerance: F,
        region: Bounds<F>,
    ) -> Option<Vec<Obstacle<F>>> {
        // Half extents of the rectangles that edges keep the clearance from.
        let cleared = |index: usize| {
            match self.validity {
                Validity::EdgesClearRectangles => self.nodes[index].size.map(half),
                Validity::RectanglesApart => [F::zero(); 2],
            }
        };
        let own = self.nodes[node].size.map(half);
        let reach = region.radius + clearance;
        let mut obstacles = Vec::new();
        for (other, rectangle) in self.nodes.iter().enumerate() {
            if other == node {
                continue;
            }
            let [width, height] = rectangle.size.map(half);
            let hull = Hull::of_box(rectangle.center, [width + own[0], height + own[1]]);
            if hull.distance(region.center) < reach {
                obstacles.push(Obstacle::Near(hull));
            }
        }
        let cleared_own = cleared(node);
        for &[a, b] in &self.edges {
            if a == node || b == node {
                continue;
            }
            let mut corners = [[F::zero(); 2]; 8];
            corners[..4].copy_from_slice(&box_corners(self.nodes[a].center, cleared_own));
            corners[4..].copy_from_slice(&box_corners(self.nodes[b].center, cleared_own));
            let hull = Hull::of(&mut corners);
            if hull.distance(region.center) < reach {
                obstacles.push(Obstacle::Near(hull));
            }
        }
        let mut neighbours: Vec<usize> =
            self.incident[node].iter().map(|&edge| self.neighbour(edge, node)).collect();
        neighbours.sort_unstable();
        neighbours.dedup();
        for &neighbour in &neighbours {
            let apex = self.nodes[neighbour].center;
            for (other, rectangle) in self.nodes.iter().enumerate() {
                if other == node || other == neighbour {
                    continue;
                }
                let hull = Hull::of_box(rectangle.center, cleared(other));
                let gap = hull.distance(apex);
                if gap < clearance - tolerance {
                    return None;
                }
                if segment_hull_distance(apex, region.center, &hull) < reach {
                    obstacles.push(Obstacle::Shadow { apex, hull });
                }
            }
        }
        Some(obstacles)
    }
}

/// The sum of the negative weights, below which no position brings the
/// crossings of the pairs.
fn least_crossings<F: Float>(pairs: &[Pair<F>]) -> F {
    pairs.iter().fold(F::zero(), |sum, pair| sum + pair.weight.min(F::zero()))
}

/// Weighted crossings of the edges of a node placed at `position`.
fn incident_crossings<F: Float>(pairs: &[Pair<F>], position: Point<F>) -> F {
    pairs.iter().fold(F::zero(), |sum, pair| sum + pair.weight_at(position))
}

/// A set a valid position keeps the clearance from.
#[derive(Debug, Clone, Copy)]
enum Obstacle<F> {
    /// The node centre keeps the clearance from the hull.
    Near(Hull<F>),
    /// The segment from `apex` to the node centre keeps the clearance from
    /// the hull.
    Shadow { apex: Point<F>, hull: Hull<F> },
}

impl<F: Float> Obstacle<F> {
    fn distance(&self, position: Point<F>) -> F {
        match self {
            Self::Near(hull) => hull.distance(position),
            Self::Shadow { apex, hull } => segment_hull_distance(*apex, position, hull),
        }
    }

    /// Adds the curves that hold the boundary of the set of positions closer
    /// than `clearance`.
    fn curves(&self, clearance: F, curves: &mut Curves<F>) {
        match self {
            Self::Near(hull) => hull.offset_curves(clearance, curves),
            Self::Shadow { apex, hull } => {
                hull.offset_curves(clearance, curves);
                hull.tangents(*apex, clearance, curves);
            }
        }
    }
}

/// A convex polygon of at most eight counterclockwise points, a segment for
/// two points and a point for one.
#[derive(Debug, Clone, Copy)]
struct Hull<F> {
    points: [Point<F>; 8],
    len: usize,
}

impl<F: Float> Hull<F> {
    fn of_box(center: Point<F>, half: [F; 2]) -> Self {
        Self::of(&mut box_corners(center, half))
    }

    /// Convex hull by the monotone chain, dropping collinear points.
    fn of(points: &mut [Point<F>]) -> Self {
        points.sort_by(|left, right| compare(left[0], right[0]).then(compare(left[1], right[1])));
        let mut chain = [[F::zero(); 2]; 17];
        let mut size = 0;
        for &point in points.iter() {
            extend(&mut chain, &mut size, 0, point);
        }
        let start = size - 1;
        for &point in points.iter().rev() {
            extend(&mut chain, &mut size, start, point);
        }
        size -= 1;
        // A single distinct point leaves two equal chain ends.
        let mut len = size.max(1);
        if len == 2 && chain[0] == chain[1] {
            len = 1;
        }
        let mut hull = Self { points: [[F::zero(); 2]; 8], len: 0 };
        hull.points[..len].copy_from_slice(&chain[..len]);
        hull.len = len;
        hull
    }

    fn edges(&self) -> impl Iterator<Item = [Point<F>; 2]> + '_ {
        let count = match self.len {
            1 => 0,
            2 => 1,
            len => len,
        };
        (0..count).map(|index| [self.points[index], self.points[(index + 1) % self.len]])
    }

    fn contains(&self, position: Point<F>) -> bool {
        self.len >= 3
            && self
                .edges()
                .all(|[start, end]| cross(sub(end, start), sub(position, start)) >= F::zero())
    }

    fn distance(&self, position: Point<F>) -> F {
        if self.contains(position) {
            return F::zero();
        }
        if self.len == 1 {
            return norm(sub(position, self.points[0]));
        }
        self.edges()
            .map(|[start, end]| point_segment_distance(position, start, end))
            .fold(F::infinity(), F::min)
    }

    /// Adds the circles around the corners and the edges moved outward by
    /// `clearance`.
    fn offset_curves(&self, clearance: F, curves: &mut Curves<F>) {
        for &point in &self.points[..self.len] {
            curves.circles.push(Circle { center: point, radius: clearance });
        }
        for [start, end] in self.edges() {
            let direction = unit(sub(end, start));
            let outward = [direction[1], -direction[0]];
            curves.lines.push(Line {
                point: add(start, scale(outward, clearance)),
                direction,
                apex: false,
            });
            if self.len == 2 {
                curves.lines.push(Line {
                    point: sub(start, scale(outward, clearance)),
                    direction,
                    apex: false,
                });
            }
        }
    }

    /// Adds the two lines through `apex` that touch the hull grown by
    /// `clearance` on either side.
    fn tangents(&self, apex: Point<F>, clearance: F, curves: &mut Curves<F>) {
        let mut middle = [F::zero(); 2];
        for &point in &self.points[..self.len] {
            middle = add(middle, point);
        }
        let count = F::from(self.len).unwrap_or_else(F::one);
        let reference = unit(sub(scale(middle, count.recip()), apex));
        let mut lowest = F::infinity();
        let mut highest = F::neg_infinity();
        for &point in &self.points[..self.len] {
            let offset = sub(point, apex);
            let length = norm(offset);
            let angle = cross(reference, offset).atan2(dot(reference, offset));
            let spread = (clearance / length).min(F::one()).asin();
            lowest = lowest.min(angle - spread);
            highest = highest.max(angle + spread);
        }
        for angle in [lowest, highest] {
            let (sine, cosine) = angle.sin_cos();
            let direction = [
                reference[0] * cosine - reference[1] * sine,
                reference[0] * sine + reference[1] * cosine,
            ];
            curves.lines.push(Line { point: apex, direction, apex: true });
        }
    }
}

/// Pushes `point` onto a monotone chain after popping the points above
/// `start` that do not turn left.
fn extend<F: Float>(chain: &mut [Point<F>; 17], size: &mut usize, start: usize, point: Point<F>) {
    while *size >= start + 2
        && cross(sub(chain[*size - 1], chain[*size - 2]), sub(point, chain[*size - 2])) <= F::zero()
    {
        *size -= 1;
    }
    chain[*size] = point;
    *size += 1;
}

/// Distance from the segment `start`, `end` to a hull.
fn segment_hull_distance<F: Float>(start: Point<F>, end: Point<F>, hull: &Hull<F>) -> F {
    if hull.contains(start) || hull.edges().any(|[a, b]| segments_meet(start, end, a, b)) {
        return F::zero();
    }
    let mut distance = hull.distance(start).min(hull.distance(end));
    for &point in &hull.points[..hull.len] {
        distance = distance.min(point_segment_distance(point, start, end));
    }
    distance
}

#[derive(Debug, Clone, Copy)]
struct Line<F> {
    point: Point<F>,
    /// Unit direction.
    direction: Point<F>,
    /// Whether `point` is the centre of a node other than the moved one.
    apex: bool,
}

#[derive(Debug, Clone, Copy)]
struct Circle<F> {
    center: Point<F>,
    radius: F,
}

struct Curves<F> {
    lines: Vec<Line<F>>,
    circles: Vec<Circle<F>>,
}

impl<F: Float> Curves<F> {
    /// Drops every circle equal to an earlier one.
    fn dedup_circles(&mut self) {
        let key = |circle: &Circle<F>| [circle.center[0], circle.center[1], circle.radius];
        let mut order: Vec<usize> = (0..self.circles.len()).collect();
        order.sort_by(|&left, &right| {
            key(&self.circles[left])
                .partial_cmp(&key(&self.circles[right]))
                .unwrap_or(Ordering::Equal)
                .then(left.cmp(&right))
        });
        let mut kept = alloc::vec![true; self.circles.len()];
        for window in order.windows(2) {
            if key(&self.circles[window[0]]) == key(&self.circles[window[1]]) {
                kept[window[1]] = false;
            }
        }
        let mut index = 0;
        self.circles.retain(|_| {
            index += 1;
            kept[index - 1]
        });
    }
}

/// A candidate position with its weighted crossings up to `Search::slack`,
/// its squared distance to the preferred position and the rank of its curves
/// in the order candidates are made.
#[derive(Debug, Clone, Copy)]
struct Candidate<F> {
    estimate: F,
    distance: F,
    point: Point<F>,
    order: usize,
}

impl<F: Float> Candidate<F> {
    /// Orders by distance to the preferred position, then by coordinates,
    /// then by the order candidates are made.
    fn rank(&self, other: &Self) -> Ordering {
        compare(self.distance, other.distance)
            .then(compare(self.point[0], other.point[0]))
            .then(compare(self.point[1], other.point[1]))
            .then(self.order.cmp(&other.order))
    }
}

impl<F: Float> PartialEq for Candidate<F> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl<F: Float> Eq for Candidate<F> {}

impl<F: Float> PartialOrd for Candidate<F> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Reversed, so a [`BinaryHeap`] pops the least estimate of the best rank
/// first.
impl<F: Float> Ord for Candidate<F> {
    fn cmp(&self, other: &Self) -> Ordering {
        compare(other.estimate, self.estimate).then(other.rank(self))
    }
}

/// The candidates of one move with their estimated crossings.
///
/// A pair crosses at the positions beyond its segment seen from its anchor,
/// the intersection of three half-planes, which meets a line in an interval.
/// The candidates on each line, sorted along it, count every pair from that
/// interval and call [`segments_meet`] only within `margin` of the boundary
/// of a half-plane, so every pair counts as [`incident_crossings`] counts it.
struct Search<'a, F> {
    pairs: &'a [Pair<F>],
    preferred: Point<F>,
    region: Bounds<F>,
    tolerance: F,
    /// Values of orientations below which rounding may flip their sign.
    margin: F,
    /// Bound on the rounding gap between an estimate and the crossings.
    slack: F,
    /// The sign of the orientation of the segment against the anchor of each
    /// pair, zero for pairs read with [`segments_meet`] at every candidate.
    signs: Vec<F>,
    degenerate: Vec<usize>,
    valid: &'a dyn Fn(Point<F>) -> bool,
    /// Crossings of a valid candidate, above which no candidate is kept.
    bound: Option<F>,
    found: Vec<Candidate<F>>,
    line_points: Vec<(F, Point<F>, usize)>,
    /// Weight entering the count at each candidate of a line.
    steps: Vec<F>,
    /// Weight of the pairs read with [`segments_meet`] at each candidate of a
    /// line.
    checked: Vec<F>,
}

impl<'a, F: Float> Search<'a, F> {
    /// `magnitude` bounds every coordinate of the nodes and of the region,
    /// and `per_line` the candidates on one line.
    fn new(
        pairs: &'a [Pair<F>],
        preferred: Point<F>,
        region: Bounds<F>,
        tolerance: F,
        magnitude: F,
        per_line: usize,
        valid: &'a dyn Fn(Point<F>) -> bool,
    ) -> Self {
        let two = F::one() + F::one();
        let margin = magnitude * magnitude * F::epsilon() * two.powi(16);
        // Products of coordinate differences stay finite.
        let sweeps = margin.is_normal() && (magnitude * magnitude * two.powi(6)).is_finite();
        let mut signs = Vec::with_capacity(pairs.len());
        let mut degenerate = Vec::new();
        for (index, pair) in pairs.iter().enumerate() {
            let [start, end] = pair.segment;
            let orientation = cross(sub(end, start), sub(pair.anchor, start));
            if sweeps && orientation.abs() >= margin {
                signs.push(orientation.signum());
            } else {
                signs.push(F::zero());
                degenerate.push(index);
            }
        }
        let total = pairs.iter().fold(F::zero(), |sum, pair| sum + pair.weight.abs());
        // Sums of integers below the inverse epsilon are exact.
        let exact = total * F::epsilon() <= F::one()
            && pairs.iter().all(|pair| pair.weight.fract() == F::zero());
        let operations = if exact {
            F::zero()
        } else {
            F::from(8 * (pairs.len() + 1) + 2 * per_line).unwrap_or_else(F::infinity)
        };
        Self {
            pairs,
            preferred,
            region,
            tolerance,
            margin,
            slack: F::epsilon() * total * operations,
            signs,
            degenerate,
            valid,
            bound: None,
            found: Vec::new(),
            line_points: Vec::new(),
            steps: Vec::new(),
            checked: Vec::new(),
        }
    }

    fn admits(&self, point: Point<F>) -> bool {
        point.iter().all(|value| value.is_finite()) && self.region.contains(point, self.tolerance)
    }

    fn offer(&mut self, point: Point<F>, estimate: F, order: usize) {
        if self.bound.is_some_and(|bound| estimate > bound + self.slack) {
            return;
        }
        let distance = squared_norm(sub(point, self.preferred));
        self.found.push(Candidate { estimate, distance, point, order });
    }

    /// Offers the preferred position, whose crossings bound the kept
    /// candidates when it is valid.
    fn offer_preferred(&mut self) {
        if self.admits(self.preferred) {
            let crossings = incident_crossings(self.pairs, self.preferred);
            if (self.valid)(self.preferred) {
                self.bound = Some(crossings);
            }
            self.offer(self.preferred, crossings, 0);
        }
    }

    fn offer_counted(&mut self, point: Point<F>, order: usize) {
        if self.admits(point) {
            self.offer(point, incident_crossings(self.pairs, point), order);
        }
    }

    /// Offers the projections of the preferred position onto every curve and
    /// the intersections of every two curves, numbered in that order.
    fn collect(&mut self, curves: &Curves<F>) {
        let preferred = self.preferred;
        let mut order = 1 + curves.lines.len();
        for circle in &curves.circles {
            let offset = sub(preferred, circle.center);
            let length = norm(offset);
            let direction = if length > F::zero() {
                scale(offset, length.recip())
            } else {
                [F::one(), F::zero()]
            };
            self.offer_counted(add(circle.center, scale(direction, circle.radius)), order);
            order += 1;
        }
        for (index, first) in curves.lines.iter().enumerate() {
            let mut points = core::mem::take(&mut self.line_points);
            points.clear();
            let mut push = |along: F, order: usize| {
                let point = add(first.point, scale(first.direction, along));
                if self.admits(point) {
                    points.push((along, point, order));
                }
            };
            push(dot(sub(preferred, first.point), first.direction), 1 + index);
            for second in &curves.lines[index + 1..] {
                // The centre of another node is never valid.
                if first.apex && second.apex && first.point == second.point {
                    continue;
                }
                let denominator = cross(first.direction, second.direction);
                if denominator != F::zero() {
                    push(
                        cross(sub(second.point, first.point), second.direction) / denominator,
                        order,
                    );
                    order += 1;
                }
            }
            for circle in &curves.circles {
                let offset = sub(first.point, circle.center);
                let middle = dot(offset, first.direction);
                let discriminant =
                    middle * middle - squared_norm(offset) + circle.radius * circle.radius;
                if discriminant >= F::zero() {
                    let root = discriminant.sqrt();
                    for along in [-middle - root, -middle + root] {
                        push(along, order);
                        order += 1;
                    }
                }
            }
            self.sweep(first, &mut points);
            self.line_points = points;
        }
        for (index, first) in curves.circles.iter().enumerate() {
            for second in &curves.circles[index + 1..] {
                let offset = sub(second.center, first.center);
                let distance = norm(offset);
                if distance == F::zero()
                    || distance > first.radius + second.radius
                    || distance < (first.radius - second.radius).abs()
                {
                    continue;
                }
                let two = F::one() + F::one();
                let along = (first.radius * first.radius - second.radius * second.radius
                    + distance * distance)
                    / (two * distance);
                let height = (first.radius * first.radius - along * along).max(F::zero()).sqrt();
                let direction = scale(offset, distance.recip());
                let base = add(first.center, scale(direction, along));
                let normal = [-direction[1], direction[0]];
                self.offer_counted(add(base, scale(normal, height)), order);
                self.offer_counted(sub(base, scale(normal, height)), order + 1);
                order += 2;
            }
        }
    }

    /// Offers the candidates at parameters `points` of `line`, counting their
    /// crossings in one pass along it.
    fn sweep(&mut self, line: &Line<F>, points: &mut [(F, Point<F>, usize)]) {
        if points.is_empty() {
            return;
        }
        points.sort_unstable_by(|left, right| compare(left.0, right.0));
        let count = points.len();
        let (low, high) = (points[0].0, points[count - 1].0);
        let first_from = |at: F| points.partition_point(|&(along, ..)| along < at);
        let first_after = |at: F| points.partition_point(|&(along, ..)| along <= at);
        let mut steps = core::mem::take(&mut self.steps);
        steps.clear();
        steps.resize(count + 1, F::zero());
        let mut checked = core::mem::take(&mut self.checked);
        checked.clear();
        checked.resize(count, F::zero());
        let mut check = |pair: usize, from: usize, to: usize| {
            for (slot, &(_, point, _)) in checked[from..to].iter_mut().zip(&points[from..to]) {
                *slot = *slot + self.pairs[pair].weight_at(point);
            }
        };
        for &pair in &self.degenerate {
            check(pair, 0, count);
        }
        for (index, pair) in self.pairs.iter().enumerate() {
            let sign = self.signs[index];
            if sign == F::zero() {
                continue;
            }
            let [start, end] = pair.segment;
            let [along_segment, to_start, to_end] =
                [sub(end, start), sub(start, pair.anchor), sub(end, pair.anchor)];
            let from_anchor = sub(line.point, pair.anchor);
            let forms = [
                (
                    -sign * cross(along_segment, sub(line.point, start)),
                    -sign * cross(along_segment, line.direction),
                ),
                (sign * cross(to_start, from_anchor), sign * cross(to_start, line.direction)),
                (-sign * cross(to_end, from_anchor), -sign * cross(to_end, line.direction)),
            ];
            let (mut maybe, mut inside) =
                ([F::neg_infinity(), F::infinity()], [F::neg_infinity(), F::infinity()]);
            for (value, slope) in forms {
                if slope > F::zero() {
                    maybe[0] = maybe[0].max((-self.margin - value) / slope);
                    inside[0] = inside[0].max((self.margin - value) / slope);
                } else if slope < F::zero() {
                    maybe[1] = maybe[1].min((-self.margin - value) / slope);
                    inside[1] = inside[1].min((self.margin - value) / slope);
                } else {
                    if value < -self.margin {
                        maybe = [F::infinity(), F::neg_infinity()];
                    }
                    if value < self.margin {
                        inside = [F::infinity(), F::neg_infinity()];
                    }
                }
            }
            if maybe[0] > maybe[1] || maybe[1] < low || maybe[0] > high {
                continue;
            }
            if inside[0] < inside[1] {
                let enter = if inside[0] < low { 0 } else { first_after(inside[0]) };
                let leave = if inside[1] > high { count } else { first_from(inside[1]) };
                if enter < leave {
                    steps[enter] = steps[enter] + pair.weight;
                    steps[leave] = steps[leave] - pair.weight;
                }
                if enter > 0 && points[enter - 1].0 >= maybe[0] {
                    check(index, first_from(maybe[0]), enter);
                }
                if leave < count && points[leave].0 <= maybe[1] {
                    check(index, leave, first_after(maybe[1]));
                }
            } else {
                check(index, first_from(maybe[0]), first_after(maybe[1]));
            }
        }
        let mut counted = F::zero();
        let mut lowest = (F::zero(), points[0].1);
        for (index, &(_, point, order)) in points.iter().enumerate() {
            counted = counted + steps[index];
            let estimate = counted + checked[index];
            if index == 0 || estimate < lowest.0 {
                lowest = (estimate, point);
            }
            self.offer(point, estimate, order);
        }
        self.steps = steps;
        self.checked = checked;
        self.tighten(lowest.0, lowest.1);
    }

    /// Lowers the bound to the crossings at `point` when it is valid and
    /// its `estimate` promises fewer.
    fn tighten(&mut self, estimate: F, point: Point<F>) {
        if self.bound.is_some_and(|bound| estimate + self.slack >= bound) {
            return;
        }
        let crossings = incident_crossings(self.pairs, point);
        if self.bound.is_none_or(|bound| crossings < bound) && (self.valid)(point) {
            self.bound = Some(crossings);
        }
    }

    /// The valid candidate of least crossings, closest to the preferred
    /// position among them.
    fn select(mut self) -> Option<Point<F>> {
        if let Some(bound) = self.bound {
            let limit = bound + self.slack;
            self.found.retain(|candidate| candidate.estimate <= limit);
        }
        let mut heap = BinaryHeap::from(self.found);
        let mut best: Option<(F, Candidate<F>)> = None;
        while let Some(candidate) = heap.pop() {
            let floor = candidate.estimate - self.slack;
            if let Some((lowest, chosen)) = &best {
                if floor > *lowest {
                    break;
                }
                if floor >= *lowest && candidate.rank(chosen) != Ordering::Less {
                    continue;
                }
            }
            let crossings = incident_crossings(self.pairs, candidate.point);
            let better = best.as_ref().is_none_or(|(lowest, chosen)| {
                crossings < *lowest
                    || (crossings == *lowest && candidate.rank(chosen) == Ordering::Less)
            });
            if better && (self.valid)(candidate.point) {
                best = Some((crossings, candidate));
            }
        }
        best.map(|(_, candidate)| candidate.point)
    }
}

/// A placement region with the radius of a disc around its centre that
/// holds it.
#[derive(Debug, Clone, Copy)]
struct Bounds<F> {
    region: Region<F>,
    center: Point<F>,
    radius: F,
}

impl<F: Float> Bounds<F> {
    fn new(region: Region<F>) -> Self {
        match region {
            Region::Disc { center, radius } => Self { region, center, radius },
            Region::Rectangle { center, size } => {
                Self { region, center, radius: half(size[0].hypot(size[1])) }
            }
        }
    }

    fn contains(&self, point: Point<F>, tolerance: F) -> bool {
        match self.region {
            Region::Disc { center, radius } => norm(sub(point, center)) <= radius + tolerance,
            Region::Rectangle { center, size } => {
                (0..2)
                    .all(|axis| (point[axis] - center[axis]).abs() <= half(size[axis]) + tolerance)
            }
        }
    }

    /// The point of the region closest to `point`.
    fn project(&self, point: Point<F>) -> Point<F> {
        match self.region {
            Region::Disc { center, radius } => {
                let offset = sub(point, center);
                let length = norm(offset);
                if length <= radius { point } else { add(center, scale(offset, radius / length)) }
            }
            Region::Rectangle { center, size } => {
                [0, 1].map(|axis| {
                    let extent = half(size[axis]);
                    point[axis].max(center[axis] - extent).min(center[axis] + extent)
                })
            }
        }
    }

    fn curves(&self, curves: &mut Curves<F>) {
        match self.region {
            Region::Disc { center, radius } => curves.circles.push(Circle { center, radius }),
            Region::Rectangle { center, size } => {
                let [x, y] = size.map(half);
                for (point, direction) in [
                    ([center[0] - x, center[1]], [F::zero(), F::one()]),
                    ([center[0] + x, center[1]], [F::zero(), F::one()]),
                    ([center[0], center[1] - y], [F::one(), F::zero()]),
                    ([center[0], center[1] + y], [F::one(), F::zero()]),
                ] {
                    curves.lines.push(Line { point, direction, apex: false });
                }
            }
        }
    }

    fn meets_line(&self, line: &Line<F>, tolerance: F) -> bool {
        cross(line.direction, sub(self.center, line.point)).abs() <= self.radius + tolerance
    }

    fn meets_circle(&self, circle: &Circle<F>, tolerance: F) -> bool {
        let distance = norm(sub(circle.center, self.center));
        distance <= self.radius + circle.radius + tolerance
            && distance + self.radius + tolerance >= circle.radius
    }
}

/// Orders two values, taking incomparable ones as equal.
fn compare<F: Float>(left: F, right: F) -> Ordering {
    left.partial_cmp(&right).unwrap_or(Ordering::Equal)
}

fn half<F: Float>(value: F) -> F {
    value / (F::one() + F::one())
}

/// The corners of the axis-aligned box of half extents `extent` around
/// `center`.
fn box_corners<F: Float>(center: Point<F>, extent: [F; 2]) -> [Point<F>; 4] {
    core::array::from_fn(|slot| {
        let x = if slot & 1 == 0 { -extent[0] } else { extent[0] };
        let y = if slot & 2 == 0 { -extent[1] } else { extent[1] };
        [center[0] + x, center[1] + y]
    })
}

fn point_segment_distance<F: Float>(point: Point<F>, start: Point<F>, end: Point<F>) -> F {
    let along = sub(end, start);
    let length = squared_norm(along);
    let fraction = if length > F::zero() {
        (dot(sub(point, start), along) / length).max(F::zero()).min(F::one())
    } else {
        F::zero()
    };
    norm(sub(point, add(start, scale(along, fraction))))
}

fn orientation<F: Float>(first: Point<F>, second: Point<F>, third: Point<F>) -> i8 {
    let value = cross(sub(second, first), sub(third, first));
    if value > F::zero() {
        1
    } else if value < F::zero() {
        -1
    } else {
        0
    }
}

/// Whether `point` lies in the bounding box of `start` and `end`.
fn within_bounds<F: Float>(start: Point<F>, end: Point<F>, point: Point<F>) -> bool {
    (0..2).all(|axis| {
        point[axis] >= start[axis].min(end[axis]) && point[axis] <= start[axis].max(end[axis])
    })
}

/// Whether the closed segments `p`, `q` and `r`, `s` share a point.
fn segments_meet<F: Float>(p: Point<F>, q: Point<F>, r: Point<F>, s: Point<F>) -> bool {
    let [first, second] = [orientation(p, q, r), orientation(p, q, s)];
    let [third, fourth] = [orientation(r, s, p), orientation(r, s, q)];
    if first * second < 0 && third * fourth < 0 {
        return true;
    }
    (first == 0 && within_bounds(p, q, r))
        || (second == 0 && within_bounds(p, q, s))
        || (third == 0 && within_bounds(r, s, p))
        || (fourth == 0 && within_bounds(r, s, q))
}

#[cfg(test)]
mod tests {
    use alloc::{collections::BinaryHeap, vec, vec::Vec};

    use super::Candidate;

    fn candidate(estimate: f64, distance: f64, order: usize) -> Candidate<f64> {
        Candidate { estimate, distance, point: [0.0, 0.0], order }
    }

    #[test]
    fn heap_pops_least_estimate_then_closest_then_earliest() {
        let mut heap = BinaryHeap::from(vec![
            candidate(2.0, 0.0, 0),
            candidate(1.0, 3.0, 1),
            candidate(1.0, 1.0, 3),
            candidate(1.0, 1.0, 2),
        ]);
        let popped: Vec<usize> =
            core::iter::from_fn(|| heap.pop()).map(|candidate| candidate.order).collect();
        assert_eq!(popped, [2, 3, 1, 0]);
    }

    #[test]
    fn candidates_are_equal_only_when_every_key_is() {
        assert_eq!(candidate(1.0, 1.0, 0), candidate(1.0, 1.0, 0));
        assert_ne!(candidate(1.0, 1.0, 0), candidate(1.0, 1.0, 1));
        assert_ne!(candidate(1.0, 1.0, 0), candidate(2.0, 1.0, 0));
    }
}
