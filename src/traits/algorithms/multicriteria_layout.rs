//! Radial stress majorization with the SPX crossing force.
//!
//! Each step is one Jacobi majorization sweep of `(1 - t) * stress + t *
//! radial` after Brandes and Pich, More Flexible Radial Layout (JGAA 2011).
//! Sweeps at the final blend also push crossing edges apart with the
//! Stress-Plus-X force of Devkota, Ahmed, De Luca, Isaacs and Kobourov (GD
//! 2019), and with `avoid_overlaps` every sweep ends in the VPSC projection of
//! IPSep-CoLa (Dwyer, Koren and Marriott, TVCG 2006).
//!
//! In those sweeps a node held by stress takes the radial term's Hessian,
//! clamped to be positive semidefinite, in place of its majorant, so turning
//! around the centre costs only what it costs the radial stress.
//!
//! # Example
//!
//! ```
//! use geometric_traits::traits::algorithms::{
//!     constrained_stress::LayoutNode,
//!     multicriteria_layout::{MulticriteriaLayout, MulticriteriaProblem, RadialTerm},
//! };
//!
//! let node = |x: f64, y: f64| LayoutNode { center: [x, y], size: [0.0, 0.0] };
//! let ring =
//!     |node, radius| RadialTerm { node, center: [0.0, 0.0], radius, aspect: 1.0, weight: 1.0 };
//! let problem = MulticriteriaProblem {
//!     nodes: vec![node(0.5, 0.5), node(1.0, 1.0), node(0.0, 1.0), node(3.0, 0.0)],
//!     radial: vec![ring(0, 0.0), ring(1, 1.0), ring(2, 2.0), ring(3, 2.0)],
//!     ..MulticriteriaProblem::default()
//! };
//! let mut layout = MulticriteriaLayout::new(problem).unwrap();
//! for _ in 0..10 {
//!     layout.step();
//! }
//! let [x, y] = layout.position(2);
//! assert!((x.hypot(y) - 2.0).abs() < 1e-12);
//! ```

use alloc::vec::Vec;

use num_traits::Float;

use super::{
    constrained_stress::{Axis, LayoutNode, StressTerm},
    separation::{
        scan::{self, NeighbourRule, Pair, ScanRect, ScanScratch},
        vpsc::Vpsc,
    },
};

/// A criterion of the layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Criterion {
    /// Weighted stress of the [`StressTerm`]s.
    Stress,
    /// Weighted radial stress of the [`RadialTerm`]s.
    Radial,
    /// Weight of the [`CrossingTerm`]s whose edges cross.
    Crossing,
    /// Total overlap area of the node rectangles.
    Overlap,
}

/// The term `weight * (sqrt(((x - cx) / aspect)^2 + (y - cy)^2) - radius)^2`
/// keeping `node` on an ellipse around `center`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RadialTerm<F> {
    /// Node kept on the ring.
    pub node: usize,
    /// Centre of the ring as `[x, y]`.
    pub center: [F; 2],
    /// Vertical semi-axis of the ring.
    pub radius: F,
    /// Horizontal semi-axis over vertical semi-axis.
    pub aspect: F,
    /// Weight of the term, usually `radius^-2`.
    pub weight: F,
}

/// Two edges with four distinct endpoints, pushed apart with `weight` while
/// they cross.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrossingTerm<F> {
    /// Endpoints of the first edge.
    pub first: [usize; 2],
    /// Endpoints of the second edge.
    pub second: [usize; 2],
    /// Weight of the term.
    pub weight: F,
}

/// Sweeps of each [`Phase`].
///
/// The defaults reproduce graphlayouts' `layout_with_centrality`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Schedule<F> {
    /// Relative stress decrease that ends the stress phase.
    pub stress_tolerance: F,
    /// Largest number of stress sweeps.
    pub stress_sweeps: usize,
    /// Increments of the blend from `0` to `blend`, zero to skip the ramp.
    pub ramp_steps: usize,
    /// Weight `t` of the radial stress in the ramp's last sweep and after it,
    /// in `[0, 1]`.
    pub blend: F,
}

impl<F: Float> Default for Schedule<F> {
    fn default() -> Self {
        Self {
            stress_tolerance: constant(1e-4),
            stress_sweeps: 500,
            ramp_steps: 5,
            blend: F::one(),
        }
    }
}

/// Input of [`MulticriteriaLayout::new`].
#[derive(Debug, Clone, PartialEq)]
pub struct MulticriteriaProblem<F> {
    /// Nodes with their starting centres and sizes.
    pub nodes: Vec<LayoutNode<F>>,
    /// Stress terms.
    pub stress: Vec<StressTerm<F>>,
    /// Radial terms.
    pub radial: Vec<RadialTerm<F>>,
    /// Crossing terms.
    pub crossings: Vec<CrossingTerm<F>>,
    /// Whether node rectangles are kept from overlapping.
    pub avoid_overlaps: bool,
    /// Sweeps of each phase.
    pub schedule: Schedule<F>,
}

impl<F: Float> Default for MulticriteriaProblem<F> {
    fn default() -> Self {
        Self {
            nodes: Vec::new(),
            stress: Vec::new(),
            radial: Vec::new(),
            crossings: Vec::new(),
            avoid_overlaps: false,
            schedule: Schedule::default(),
        }
    }
}

/// Phase of a [`MulticriteriaLayout`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Phase {
    /// Stress alone, until it converges.
    Stress,
    /// Blend raised step by step to its final value.
    Ramp,
    /// Final blend with the crossing force.
    Refinement,
}

/// Errors returned by [`MulticriteriaLayout::new`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum MulticriteriaLayoutError {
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
    /// A term names a node that does not exist.
    #[error("{criterion:?} term {term} names a node out of range.")]
    NodeOutOfRange {
        /// Criterion of the term.
        criterion: Criterion,
        /// Index of the term.
        term: usize,
    },
    /// A term names the same node twice.
    #[error("{criterion:?} term {term} names a node twice.")]
    RepeatedNode {
        /// Criterion of the term.
        criterion: Criterion,
        /// Index of the term.
        term: usize,
    },
    /// A term has a negative or non-finite weight, distance or radius, a
    /// non-finite centre, or a non-positive aspect.
    #[error("{criterion:?} term {term} has an invalid value.")]
    InvalidTerm {
        /// Criterion of the term.
        criterion: Criterion,
        /// Index of the term.
        term: usize,
    },
    /// The stress tolerance is negative or not finite, or the blend is outside
    /// `[0, 1]`.
    #[error("The schedule has a value out of its range.")]
    InvalidSchedule,
}

fn constant<F: Float>(value: f64) -> F {
    F::from(value).expect("a float type represents small constants")
}

fn count<F: Float>(value: usize) -> F {
    F::from(value).expect("a float type represents counts")
}

/// Distances at or below this count as coincident points, as in graphlayouts.
fn coincident<F: Float>() -> F {
    constant(1e-10)
}

fn validate<F: Float>(problem: &MulticriteriaProblem<F>) -> Result<(), MulticriteriaLayoutError> {
    use MulticriteriaLayoutError as Error;
    let count = problem.nodes.len();
    let non_negative = |value: F| value.is_finite() && value >= F::zero();
    for (node, LayoutNode { center, size }) in problem.nodes.iter().enumerate() {
        if !center.iter().all(|value| value.is_finite()) {
            return Err(Error::NonFiniteCenter { node });
        }
        if !size.iter().copied().all(non_negative) {
            return Err(Error::InvalidSize { node });
        }
    }
    let check = |criterion: Criterion, term: usize, nodes: &[usize], valid: bool| {
        if nodes.iter().any(|&node| node >= count) {
            return Err(Error::NodeOutOfRange { criterion, term });
        }
        if nodes.iter().enumerate().any(|(index, node)| nodes[..index].contains(node)) {
            return Err(Error::RepeatedNode { criterion, term });
        }
        if !valid {
            return Err(Error::InvalidTerm { criterion, term });
        }
        Ok(())
    };
    for (index, term) in problem.stress.iter().enumerate() {
        let valid = non_negative(term.distance) && non_negative(term.weight);
        check(Criterion::Stress, index, &[term.source, term.destination], valid)?;
    }
    for (index, term) in problem.radial.iter().enumerate() {
        let valid = term.center.iter().all(|value| value.is_finite())
            && non_negative(term.radius)
            && term.aspect.is_finite()
            && term.aspect > F::zero()
            && non_negative(term.weight);
        check(Criterion::Radial, index, &[term.node], valid)?;
    }
    for (index, term) in problem.crossings.iter().enumerate() {
        let [a, b] = term.first;
        let [c, d] = term.second;
        check(Criterion::Crossing, index, &[a, b, c, d], non_negative(term.weight))?;
    }
    let schedule = &problem.schedule;
    if !(non_negative(schedule.stress_tolerance)
        && schedule.blend >= F::zero()
        && schedule.blend <= F::one())
    {
        return Err(Error::InvalidSchedule);
    }
    Ok(())
}

fn endpoints<F>(term: &CrossingTerm<F>, position: impl Fn(usize) -> [F; 2]) -> [[F; 2]; 4] {
    let [a, b] = term.first;
    let [c, d] = term.second;
    [position(a), position(b), position(c), position(d)]
}

fn orientation<F: Float>(a: [F; 2], b: [F; 2], c: [F; 2]) -> F {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// Whether the segments `ab` and `cd` cross at a point interior to both.
fn segments_cross<F: Float>(a: [F; 2], b: [F; 2], c: [F; 2], d: [F; 2]) -> bool {
    // Non-short-circuit operators keep the test free of branches.
    let opposite = |first: F, second: F| {
        (first > F::zero()) & (second < F::zero()) | (first < F::zero()) & (second > F::zero())
    };
    opposite(orientation(a, b, c), orientation(a, b, d))
        & opposite(orientation(c, d, a), orientation(c, d, b))
}

/// The SPX separating direction of crossing segments `ab` and `cd`, scaled by
/// the inverse spread.
///
/// It minimises the overlap over the spread of the projections of `ab` above
/// `cd`, which is monotone between the directions where two projections tie,
/// so the optimum is one of the twelve directions perpendicular to a
/// difference of endpoints. The ratio ignores the length of the direction.
fn separator<F: Float>(points: &[[F; 2]; 4]) -> [F; 2] {
    let mut best: Option<(F, F, [F; 2])> = None;
    for (index, from) in points.iter().enumerate() {
        for to in &points[index + 1..] {
            let normal = [from[1] - to[1], to[0] - from[0]];
            let along = points.map(|point| normal[0] * point[0] + normal[1] * point[1]);
            for (direction, [a, b, c, d]) in
                [(normal, along), (normal.map(|value| -value), along.map(|value| -value))]
            {
                let spread = a.max(b) - c.min(d);
                let overlap = c.max(d) - a.min(b);
                let better = best.is_none_or(|(best_overlap, best_spread, _)| {
                    overlap * best_spread < best_overlap * spread
                });
                if spread > F::zero() && better {
                    best = Some((overlap, spread, direction));
                }
            }
        }
    }
    best.map_or([F::one(), F::zero()], |(_, spread, direction)| {
        direction.map(|value| value / spread)
    })
}

/// Reusable VPSC problem of the overlap projection.
#[derive(Debug, Clone)]
struct Projection<F> {
    vpsc: Vpsc<F>,
    scan: ScanScratch,
    rects: Vec<ScanRect<F>>,
}

impl<F: Float> Projection<F> {
    /// Moves the nodes to the nearest non-overlapping positions, x then y, by
    /// `weights[axis]` or uniformly.
    fn project(
        &mut self,
        coordinates: &mut [Vec<F>; 2],
        sizes: &[Vec<F>; 2],
        weights: Option<&[Vec<F>; 2]>,
    ) {
        let half = |value: F| value / (F::one() + F::one());
        for (axis, rule) in [(0, NeighbourRule::First), (1, NeighbourRule::Second)] {
            let cross = 1 - axis;
            let Self { vpsc, scan, rects } = self;
            vpsc.clear();
            for (node, &position) in coordinates[axis].iter().enumerate() {
                let weight =
                    weights.map_or(F::one(), |weights| weights[axis][node]).max(F::epsilon());
                vpsc.add_variable(position, weight);
            }
            rects.clear();
            rects.extend((0..coordinates[axis].len()).map(|node| {
                let radius = half(sizes[axis][node]);
                let cross_radius = half(sizes[cross][node]);
                ScanRect {
                    low_variable: node,
                    low_offset: -radius,
                    high_variable: node,
                    high_offset: radius,
                    low: coordinates[axis][node] - radius,
                    high: coordinates[axis][node] + radius,
                    open: coordinates[cross][node] - cross_radius,
                    close: coordinates[cross][node] + cross_radius,
                }
            }));
            scan::generate(
                rects,
                rule,
                scan,
                |_, _| Pair::Free,
                |left, right, gap| {
                    vpsc.add_constraint(left, right, gap, false);
                },
            );
            vpsc.solve();
            for (node, position) in coordinates[axis].iter_mut().enumerate() {
                *position = vpsc.position(node);
            }
        }
    }
}

/// Stepwise radial stress majorization with crossing and overlap removal.
#[derive(Debug, Clone)]
pub struct MulticriteriaLayout<F> {
    coordinates: [Vec<F>; 2],
    sizes: [Vec<F>; 2],
    stress: Vec<StressTerm<F>>,
    radial: Vec<RadialTerm<F>>,
    crossings: Vec<CrossingTerm<F>>,
    avoid_overlaps: bool,
    schedule: Schedule<F>,
    phase: Phase,
    /// Sweeps done in the current phase.
    sweeps: usize,
    /// Stress before the previous stress sweep, negative before the first.
    previous_stress: F,
    /// Positions with the fewest weighted crossings, then the lowest
    /// objective, seen in the refinement, and that score.
    best: Option<([Vec<F>; 2], F, F)>,
    stress_weights: Vec<F>,
    numerators: [Vec<F>; 2],
    denominators: [Vec<F>; 2],
    /// Per node, the `xx`, `yy` and `xy` entries of the rank-one parts of the
    /// turning radial Hessians.
    turning: [Vec<F>; 3],
    pushes: Vec<usize>,
    force: [Vec<F>; 2],
    /// Positions as `[x, y]` for the crossing tests.
    points: Vec<[F; 2]>,
    projection: Projection<F>,
}

impl<F: Float> MulticriteriaLayout<F> {
    /// Validates the problem and builds a layout at its starting centres,
    /// projected off overlaps with `avoid_overlaps`.
    ///
    /// # Errors
    ///
    /// Returns a [`MulticriteriaLayoutError`] naming the first invalid node,
    /// term or schedule value.
    pub fn new(problem: MulticriteriaProblem<F>) -> Result<Self, MulticriteriaLayoutError> {
        validate(&problem)?;
        let MulticriteriaProblem { nodes, stress, radial, crossings, avoid_overlaps, schedule } =
            problem;
        let count = nodes.len();
        let center = |axis: usize| nodes.iter().map(|node| node.center[axis]).collect();
        let size = |axis: usize| nodes.iter().map(|node| node.size[axis]).collect();
        let mut stress_weights = alloc::vec![F::zero(); count];
        for term in &stress {
            stress_weights[term.source] = stress_weights[term.source] + term.weight;
            stress_weights[term.destination] = stress_weights[term.destination] + term.weight;
        }
        let phase = if schedule.stress_sweeps > 0 {
            Phase::Stress
        } else if schedule.ramp_steps > 0 {
            Phase::Ramp
        } else {
            Phase::Refinement
        };
        let zeros = || alloc::vec![F::zero(); count];
        let mut layout = Self {
            coordinates: [center(0), center(1)],
            sizes: [size(0), size(1)],
            stress,
            radial,
            crossings,
            avoid_overlaps,
            schedule,
            phase,
            sweeps: 0,
            previous_stress: -F::one(),
            best: None,
            stress_weights,
            numerators: [zeros(), zeros()],
            denominators: [zeros(), zeros()],
            turning: [zeros(), zeros(), zeros()],
            pushes: alloc::vec![0; count],
            force: [zeros(), zeros()],
            points: Vec::with_capacity(count),
            projection: Projection {
                vpsc: Vpsc::new(),
                scan: ScanScratch::default(),
                rects: Vec::new(),
            },
        };
        if avoid_overlaps {
            layout.projection.project(&mut layout.coordinates, &layout.sizes, None);
        }
        Ok(layout)
    }

    /// Returns the number of nodes.
    #[must_use]
    pub fn number_of_nodes(&self) -> usize {
        self.coordinates[0].len()
    }

    /// Returns the centre of `node` as `[x, y]`.
    ///
    /// # Panics
    ///
    /// Panics if `node` is out of range.
    #[must_use]
    pub fn position(&self, node: usize) -> [F; 2] {
        [self.coordinates[0][node], self.coordinates[1][node]]
    }

    /// Returns the coordinate of every node on `axis`.
    #[must_use]
    pub fn coordinates(&self, axis: Axis) -> &[F] {
        &self.coordinates[axis.index()]
    }

    /// Returns the current phase.
    #[must_use]
    pub fn phase(&self) -> Phase {
        self.phase
    }

    /// Weight `t` of the radial stress in the next sweep.
    fn blend(&self) -> F {
        match self.phase {
            Phase::Stress => F::zero(),
            Phase::Ramp => {
                self.schedule.blend * count(self.sweeps) / count(self.schedule.ramp_steps)
            }
            Phase::Refinement => self.schedule.blend,
        }
    }

    /// Returns the value of `criterion` at the current positions.
    #[must_use]
    pub fn evaluate(&self, criterion: Criterion) -> F {
        match criterion {
            Criterion::Stress => self.stress_value(),
            Criterion::Radial => self.radial_value(),
            Criterion::Crossing => self.crossing_value(),
            Criterion::Overlap => self.overlap_value(),
        }
    }

    fn stress_value(&self) -> F {
        let [xs, ys] = &self.coordinates;
        self.stress.iter().fold(F::zero(), |sum, term| {
            let (source, destination) = (term.source, term.destination);
            let residual =
                (xs[source] - xs[destination]).hypot(ys[source] - ys[destination]) - term.distance;
            sum + term.weight * residual * residual
        })
    }

    fn radial_value(&self) -> F {
        let [xs, ys] = &self.coordinates;
        self.radial.iter().fold(F::zero(), |sum, term| {
            let x = (xs[term.node] - term.center[0]) / term.aspect;
            let residual = x.hypot(ys[term.node] - term.center[1]) - term.radius;
            sum + term.weight * residual * residual
        })
    }

    fn crossing_value(&self) -> F {
        self.crossings.iter().fold(F::zero(), |sum, term| {
            let [a, b, c, d] = endpoints(term, |node| self.position(node));
            if segments_cross(a, b, c, d) { sum + term.weight } else { sum }
        })
    }

    fn overlap_value(&self) -> F {
        let [xs, ys] = &self.coordinates;
        let [widths, heights] = &self.sizes;
        let half = |value: F| value / (F::one() + F::one());
        let mut total = F::zero();
        for first in 0..xs.len() {
            for second in first + 1..xs.len() {
                let overlap = |centers: &[F], sizes: &[F]| {
                    (half(sizes[first] + sizes[second]) - (centers[first] - centers[second]).abs())
                        .max(F::zero())
                };
                total = total + overlap(xs, widths) * overlap(ys, heights);
            }
        }
        total
    }

    /// Objective of the refinement at the current positions.
    fn refinement_objective(&self) -> F {
        let blend = self.schedule.blend;
        (F::one() - blend) * self.stress_value() + blend * self.radial_value()
    }

    /// Records the current positions as the best when their weighted
    /// crossings, then objective, are lower.
    fn record(&mut self, crossings: F, objective: F) {
        let better = self.best.as_ref().is_none_or(|&(_, best_crossings, best_objective)| {
            crossings < best_crossings
                || (crossings == best_crossings && objective < best_objective)
        });
        if better {
            match &mut self.best {
                Some((positions, best_crossings, best_objective)) => {
                    for (best, current) in positions.iter_mut().zip(&self.coordinates) {
                        best.copy_from_slice(current);
                    }
                    *best_crossings = crossings;
                    *best_objective = objective;
                }
                None => self.best = Some((self.coordinates.clone(), crossings, objective)),
            }
        }
    }

    /// Moves every node to the best positions seen in the refinement, the
    /// current ones included.
    ///
    /// Positions with fewer weighted crossings are better, and among those the
    /// ones with the lower blended objective.
    pub fn restore_best(&mut self) {
        if self.phase != Phase::Refinement {
            return;
        }
        let (crossings, objective) = (self.crossing_value(), self.refinement_objective());
        self.record(crossings, objective);
        if let Some((positions, _, _)) = &self.best {
            for (current, best) in self.coordinates.iter_mut().zip(positions) {
                current.copy_from_slice(best);
            }
        }
    }

    /// Adds the stress majorant of every term to the numerators and returns
    /// the stress.
    fn accumulate_stress(&mut self) -> F {
        let [xs, ys] = &self.coordinates;
        let [numerator_x, numerator_y] = &mut self.numerators;
        numerator_x.fill(F::zero());
        numerator_y.fill(F::zero());
        let mut stress = F::zero();
        for term in &self.stress {
            let (source, destination) = (term.source, term.destination);
            let dx = xs[source] - xs[destination];
            let dy = ys[source] - ys[destination];
            let distance = (dx * dx + dy * dy).sqrt();
            let pull = if distance > coincident() {
                term.weight * term.distance / distance
            } else {
                F::zero()
            };
            numerator_x[source] = numerator_x[source] + term.weight * xs[destination] + pull * dx;
            numerator_y[source] = numerator_y[source] + term.weight * ys[destination] + pull * dy;
            numerator_x[destination] =
                numerator_x[destination] + term.weight * xs[source] - pull * dx;
            numerator_y[destination] =
                numerator_y[destination] + term.weight * ys[source] - pull * dy;
            let residual = distance - term.distance;
            stress = stress + term.weight * residual * residual;
        }
        stress
    }

    /// Adds `blend` times the radial majorant of every term, or with `turning`
    /// its clamped Hessian on nodes held by stress, and returns the radial
    /// stress.
    fn accumulate_radial(&mut self, blend: F, turning: bool) -> F {
        let [xs, ys] = &self.coordinates;
        let mut radial = F::zero();
        for term in &self.radial {
            let node = term.node;
            let squeeze = term.aspect.recip();
            let (x, y) = (xs[node] - term.center[0], ys[node] - term.center[1]);
            let norm = (squeeze * x).hypot(y);
            let residual = norm - term.radius;
            radial = radial + term.weight * residual * residual;
            let weight = blend * term.weight;
            let diagonal = [squeeze * squeeze, F::one()];
            let held = turning && blend < F::one() && self.stress_weights[node] > F::zero();
            if !held || norm <= coincident() {
                let scale = if norm > coincident() { term.radius / norm } else { F::zero() };
                for (axis, offset) in [x, y].into_iter().enumerate() {
                    self.numerators[axis][node] = self.numerators[axis][node]
                        + weight * diagonal[axis] * (term.center[axis] + scale * offset);
                    self.denominators[axis][node] =
                        self.denominators[axis][node] + weight * diagonal[axis];
                }
                continue;
            }
            // Tangential curvature of the radial stress over its radial one.
            let tangential = (F::one() - term.radius / norm).max(F::zero());
            let radial_only = F::one() - tangential;
            let gradient = [diagonal[0] * x / norm, y / norm];
            let along = gradient[0] * term.center[0] + gradient[1] * term.center[1];
            for axis in 0..2 {
                self.numerators[axis][node] = self.numerators[axis][node]
                    + weight
                        * (term.radius * gradient[axis]
                            + tangential * diagonal[axis] * term.center[axis]
                            + radial_only * gradient[axis] * along);
                self.denominators[axis][node] =
                    self.denominators[axis][node] + weight * tangential * diagonal[axis];
            }
            let rank_one = weight * radial_only;
            let [xx, yy, xy] = &mut self.turning;
            xx[node] = xx[node] + rank_one * gradient[0] * gradient[0];
            yy[node] = yy[node] + rank_one * gradient[1] * gradient[1];
            xy[node] = xy[node] + rank_one * gradient[0] * gradient[1];
        }
        radial
    }

    /// Subtracts the SPX force of every crossing term from the numerators and
    /// returns the weighted crossings.
    fn accumulate_crossings(&mut self) -> F {
        let [force_x, force_y] = &mut self.force;
        force_x.fill(F::zero());
        force_y.fill(F::zero());
        self.pushes.fill(0);
        let [xs, ys] = &self.coordinates;
        self.points.clear();
        self.points.extend(xs.iter().zip(ys).map(|(&x, &y)| [x, y]));
        let mut crossings = F::zero();
        for term in &self.crossings {
            let points = endpoints(term, |node| self.points[node]);
            let [a, b, c, d] = points;
            if !segments_cross(a, b, c, d) {
                continue;
            }
            crossings = crossings + term.weight;
            if term.weight == F::zero() {
                continue;
            }
            let direction = separator(&points);
            let along = |point: [F; 2]| direction[0] * point[0] + direction[1] * point[1];
            let low = if along(a) <= along(b) { term.first[0] } else { term.first[1] };
            let high = if along(c) >= along(d) { term.second[0] } else { term.second[1] };
            for (node, sign) in [(low, F::one()), (high, -F::one())] {
                force_x[node] = force_x[node] + sign * term.weight * direction[0];
                force_y[node] = force_y[node] + sign * term.weight * direction[1];
                self.pushes[node] += 1;
            }
        }
        let half = constant::<F>(0.5);
        for (node, &pushes) in self.pushes.iter().enumerate() {
            if pushes > 0 {
                let scale = half / count(pushes);
                self.numerators[0][node] = self.numerators[0][node] + scale * force_x[node];
                self.numerators[1][node] = self.numerators[1][node] + scale * force_y[node];
            }
        }
        crossings
    }

    /// Performs one sweep and returns the objective of the positions before it.
    ///
    /// The objective is `(1 - t) * stress + t * radial` at the sweep's blend
    /// `t`.
    pub fn step(&mut self) -> F {
        let blend = self.blend();
        let keep = F::one() - blend;
        let stress = self.accumulate_stress();
        for axis in 0..2 {
            for (node, numerator) in self.numerators[axis].iter_mut().enumerate() {
                *numerator = keep * *numerator;
                self.denominators[axis][node] = keep * self.stress_weights[node];
            }
        }
        let refining = self.phase == Phase::Refinement;
        let radial = self.accumulate_radial(blend, refining);
        let objective = keep * stress + blend * radial;
        if refining {
            let crossings = self.accumulate_crossings();
            self.record(crossings, objective);
        }
        self.solve();
        if self.avoid_overlaps {
            self.projection.project(&mut self.coordinates, &self.sizes, Some(&self.denominators));
        }
        self.advance(stress);
        objective
    }

    /// Moves every node to the minimum of its quadratic model, leaving a node
    /// without terms in place.
    ///
    /// The model's matrix is the diagonal `denominators` plus the rank-one
    /// `turning` parts, which join the diagonal for the overlap projection.
    fn solve(&mut self) {
        let [xx, yy, xy] = &mut self.turning;
        for node in 0..xx.len() {
            let [low, high] = [self.denominators[0][node], self.denominators[1][node]];
            let [first, second] = [self.numerators[0][node], self.numerators[1][node]];
            let [x_curvature, y_curvature, coupling] = [xx[node], yy[node], xy[node]];
            if coupling == F::zero() && x_curvature == F::zero() && y_curvature == F::zero() {
                if low > F::zero() {
                    self.coordinates[0][node] = first / low;
                }
                if high > F::zero() {
                    self.coordinates[1][node] = second / high;
                }
                continue;
            }
            // Expanded so that a single rank-one part cannot cancel.
            let determinant = low * high
                + low * y_curvature
                + high * x_curvature
                + (x_curvature * y_curvature - coupling * coupling).max(F::zero());
            let [x_total, y_total] = [low + x_curvature, high + y_curvature];
            self.coordinates[0][node] = (y_total * first - coupling * second) / determinant;
            self.coordinates[1][node] = (x_total * second - coupling * first) / determinant;
            self.denominators[0][node] = x_total;
            self.denominators[1][node] = y_total;
            xx[node] = F::zero();
            yy[node] = F::zero();
            xy[node] = F::zero();
        }
    }

    /// Moves to the next phase once the current one is over.
    fn advance(&mut self, stress: F) {
        self.sweeps += 1;
        match self.phase {
            Phase::Stress => {
                let previous = self.previous_stress;
                let converged = previous >= F::zero()
                    && (previous <= F::zero()
                        || (previous - stress) / previous <= self.schedule.stress_tolerance);
                self.previous_stress = stress;
                if converged || self.sweeps == self.schedule.stress_sweeps {
                    self.phase =
                        if self.schedule.ramp_steps > 0 { Phase::Ramp } else { Phase::Refinement };
                    self.sweeps = 0;
                }
            }
            Phase::Ramp => {
                if self.sweeps > self.schedule.ramp_steps {
                    self.phase = Phase::Refinement;
                    self.sweeps = 0;
                }
            }
            Phase::Refinement => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{segments_cross, separator};

    /// Overlap over spread of the projections of `ab` above `cd` on the unit
    /// `direction`.
    fn separation_ratio(points: &[[f64; 2]; 4], direction: [f64; 2]) -> f64 {
        let [a, b, c, d] = points.map(|point| direction[0] * point[0] + direction[1] * point[1]);
        let spread = a.max(b) - c.min(d);
        if spread > 0.0 { (c.max(d) - a.min(b)) / spread } else { f64::INFINITY }
    }

    /// No sampled direction separates crossing segments with a lower ratio
    /// than the exact separator.
    #[test]
    fn test_exact_separator_beats_every_sampled_direction() {
        let mut state = 5_u64;
        let mut unit = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            f64::from(u32::try_from(state >> 32).unwrap()) / f64::from(u32::MAX) * 2.0 - 1.0
        };
        let mut checked = 0;
        while checked < 2000 {
            let points = [[unit(), unit()], [unit(), unit()], [unit(), unit()], [unit(), unit()]];
            if !segments_cross(points[0], points[1], points[2], points[3]) {
                continue;
            }
            checked += 1;
            let direction = separator(&points);
            let [a, b, c, d] =
                points.map(|point| direction[0] * point[0] + direction[1] * point[1]);
            let spread = a.max(b) - c.min(d);
            assert!((spread - 1.0).abs() < 1e-9, "{points:?}: spread {spread} along {direction:?}");
            let unit_direction = {
                let length = direction[0].hypot(direction[1]);
                [direction[0] / length, direction[1] / length]
            };
            let exact = separation_ratio(&points, unit_direction);
            for step in 0..1024 {
                let angle = core::f64::consts::TAU * f64::from(step) / 1024.0;
                let sampled = separation_ratio(&points, [angle.cos(), angle.sin()]);
                assert!(exact <= sampled + 1e-12, "{points:?}: {exact} > {sampled} at {angle}");
            }
        }
    }
}
