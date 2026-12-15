//! Multicriteria layout by stochastic gradient descent, (SGD)².
//!
//! Minimises the sum of four criteria by stochastic gradient descent, as Ahmed,
//! De Luca, Devkota, Kobourov and Li (2022) do. Each criterion is the mean of
//! its terms' weighted losses:
//!
//! - [`StressTerm`], `weight * (|p[source] - p[destination]| - distance)^2`
//! - [`CrossingTerm`], the separating line surrogate of (GD)² (Ahmed et al.
//!   2020)
//! - [`RadialTerm`], the radial constraint stress of Brandes and Pich (2011)
//! - [`OverlapTerm`], the overlap area of two node rectangles
//!
//! The crossing surrogate asks for a margin of `1` on each side of its line, so
//! it expects coordinates in units of about one ideal edge length.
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
//! for _ in 0..500 {
//!     layout.step();
//! }
//! let [x, y] = layout.position(2);
//! assert!((x.hypot(y) - 2.0).abs() < 1e-6);
//! ```

use alloc::vec::Vec;
use core::ops::Range;

use num_traits::Float;
use rand::{RngExt, SeedableRng, rngs::SmallRng, seq::SliceRandom};

use super::constrained_stress::{LayoutNode, StressTerm};

/// A criterion of the layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Criterion {
    /// [`StressTerm`]s.
    Stress,
    /// [`CrossingTerm`]s.
    Crossing,
    /// [`RadialTerm`]s.
    Radial,
    /// [`OverlapTerm`]s.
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
    /// Weight of the term.
    pub weight: F,
}

/// Two edges with four distinct endpoints, pushed to opposite sides of their
/// [`SeparatingLine`] while they cross.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrossingTerm<F> {
    /// Endpoints of the edge on the positive side.
    pub first: [usize; 2],
    /// Endpoints of the edge on the negative side.
    pub second: [usize; 2],
    /// Weight of the term.
    pub weight: F,
}

/// The line `normal · p + offset = 0` of a [`CrossingTerm`].
///
/// While the edges cross, the term's loss is the sum of `max(0, 1 - side *
/// (normal · p + offset))` over its four endpoints, with `side` `1` for the
/// first edge and `-1` for the second. The line descends on that sum plus
/// `|normal|^2`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SeparatingLine<F> {
    /// Normal of the line.
    pub normal: [F; 2],
    /// Offset of the line.
    pub offset: F,
}

/// The term `weight * max(0, overlap_x) * max(0, overlap_y)`, the overlap area
/// of two node rectangles.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OverlapTerm<F> {
    /// First node.
    pub first: usize,
    /// Second node.
    pub second: usize,
    /// Weight of the term.
    pub weight: F,
}

/// Number of terms of each criterion drawn at every step.
///
/// A size at least the number of terms evaluates every term at every step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SampleSizes {
    /// Stress terms per step.
    pub stress: usize,
    /// Crossing terms per step.
    pub crossing: usize,
    /// Radial terms per step.
    pub radial: usize,
    /// Overlap terms per step.
    pub overlap: usize,
}

impl Default for SampleSizes {
    fn default() -> Self {
        Self { stress: 32, crossing: 128, radial: 32, overlap: 256 }
    }
}

/// Step sizes of the positions and of the separating lines.
///
/// Positions move by gradient descent with Nesterov momentum and each gradient
/// coordinate clamped. The learning rate is multiplied by `decay` once the
/// smoothed loss has not fallen for `patience` steps, down to
/// `minimum_learning_rate`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LearningSchedule<F> {
    /// Starting learning rate of the positions.
    pub learning_rate: F,
    /// Momentum, in `[0, 1)`.
    pub momentum: F,
    /// Largest absolute gradient coordinate.
    pub gradient_clamp: F,
    /// Factor applied to the learning rate on a plateau, in `(0, 1]`.
    pub decay: F,
    /// Steps without improvement before a decay.
    pub patience: usize,
    /// Floor of the learning rate.
    pub minimum_learning_rate: F,
    /// Learning rate of the separating lines.
    pub line_learning_rate: F,
    /// Gradient steps on a crossing term's line each time the term is drawn.
    pub line_steps: usize,
}

impl<F: Float> Default for LearningSchedule<F> {
    fn default() -> Self {
        Self {
            learning_rate: F::one(),
            momentum: constant(0.7),
            gradient_clamp: constant(4.0),
            decay: constant(0.7),
            patience: 100,
            minimum_learning_rate: constant(1e-5),
            line_learning_rate: constant(0.01),
            line_steps: 30,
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
    /// Crossing terms.
    pub crossings: Vec<CrossingTerm<F>>,
    /// Radial terms.
    pub radial: Vec<RadialTerm<F>>,
    /// Overlap terms, read with the node sizes.
    pub overlaps: Vec<OverlapTerm<F>>,
    /// Terms drawn per criterion at every step.
    pub sample_sizes: SampleSizes,
    /// Step sizes.
    pub schedule: LearningSchedule<F>,
    /// Seed of the separating lines and of the term sampling.
    pub seed: u64,
}

impl<F: Float> Default for MulticriteriaProblem<F> {
    fn default() -> Self {
        Self {
            nodes: Vec::new(),
            stress: Vec::new(),
            crossings: Vec::new(),
            radial: Vec::new(),
            overlaps: Vec::new(),
            sample_sizes: SampleSizes::default(),
            schedule: LearningSchedule::default(),
            seed: 0,
        }
    }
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
    /// A sample size is zero.
    #[error("The sample size of {criterion:?} terms is zero.")]
    ZeroSampleSize {
        /// Criterion of the sample size.
        criterion: Criterion,
    },
    /// A learning schedule value is out of its range.
    #[error("The learning schedule has a value out of its range.")]
    InvalidSchedule,
}

/// Loss of one criterion and its gradient.
#[derive(Debug, Clone, PartialEq)]
pub struct CriterionEvaluation<F> {
    /// Mean weighted loss of the criterion's terms, zero without terms.
    pub loss: F,
    /// Gradient of the loss with respect to every node centre.
    pub gradient: Vec<[F; 2]>,
}

fn constant<F: Float>(value: f64) -> F {
    F::from(value).expect("a float type represents small constants")
}

const SMOOTHING_HALF_LIFE: f64 = 100.0;
const PLATEAU_THRESHOLD: f64 = 1e-4;

/// `1 / count`, or `1` without terms.
fn mean_scale<F: Float>(count: usize) -> F {
    F::from(count.max(1)).expect("a float type represents term counts").recip()
}

/// Shuffled order of a criterion's terms, drawn in consecutive batches.
#[derive(Debug, Clone)]
struct Sampler {
    order: Vec<usize>,
    cursor: usize,
    size: usize,
}

impl Sampler {
    fn new(count: usize, size: usize) -> Self {
        Self { order: (0..count).collect(), cursor: count, size }
    }

    /// Range of `order` holding the next batch, reshuffled once drained.
    fn next(&mut self, rng: &mut SmallRng) -> Range<usize> {
        let count = self.order.len();
        if self.size >= count {
            return 0..count;
        }
        if self.cursor == count {
            self.order.shuffle(rng);
            self.cursor = 0;
        }
        let start = self.cursor;
        self.cursor = (start + self.size).min(count);
        start..self.cursor
    }
}

fn add<F: Float>(gradient: &mut [[F; 2]], node: usize, value: [F; 2]) {
    gradient[node][0] = gradient[node][0] + value[0];
    gradient[node][1] = gradient[node][1] + value[1];
}

/// Adds `scale` times the term's gradient and returns `scale` times its loss.
fn stress_term<F: Float>(
    positions: &[[F; 2]],
    term: &StressTerm<F>,
    scale: F,
    gradient: &mut [[F; 2]],
) -> F {
    let [source, destination] = [positions[term.source], positions[term.destination]];
    let delta = [source[0] - destination[0], source[1] - destination[1]];
    let distance = delta[0].hypot(delta[1]);
    let residual = distance - term.distance;
    if distance > F::zero() {
        let factor = scale * (term.weight + term.weight) * residual / distance;
        add(gradient, term.source, [factor * delta[0], factor * delta[1]]);
        add(gradient, term.destination, [-factor * delta[0], -factor * delta[1]]);
    }
    scale * term.weight * residual * residual
}

fn endpoints<F: Float>(term: &CrossingTerm<F>) -> [(usize, F); 4] {
    let [a, b] = term.first;
    let [c, d] = term.second;
    [(a, F::one()), (b, F::one()), (c, -F::one()), (d, -F::one())]
}

/// `1 - side * (normal · point + offset)`.
fn margin<F: Float>(line: &SeparatingLine<F>, point: [F; 2], side: F) -> F {
    F::one() - side * (line.normal[0] * point[0] + line.normal[1] * point[1] + line.offset)
}

/// Gradient descent on the unweighted term loss over the line alone.
fn train_line<F: Float>(
    positions: &[[F; 2]],
    term: &CrossingTerm<F>,
    line: &mut SeparatingLine<F>,
    schedule: &LearningSchedule<F>,
) {
    let rate = schedule.line_learning_rate;
    for _ in 0..schedule.line_steps {
        let mut normal = [line.normal[0] + line.normal[0], line.normal[1] + line.normal[1]];
        let mut offset = F::zero();
        for (node, side) in endpoints(term) {
            let point = positions[node];
            if margin(line, point, side) > F::zero() {
                normal = [normal[0] - side * point[0], normal[1] - side * point[1]];
                offset = offset - side;
            }
        }
        line.normal = [line.normal[0] - rate * normal[0], line.normal[1] - rate * normal[1]];
        line.offset = line.offset - rate * offset;
    }
}

/// `(b - a) × (c - a)`.
fn orientation<F: Float>(a: [F; 2], b: [F; 2], c: [F; 2]) -> F {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// Whether the term's edges cross at a point inside both.
fn crosses<F: Float>(positions: &[[F; 2]], term: &CrossingTerm<F>) -> bool {
    let [a, b] = term.first.map(|node| positions[node]);
    let [c, d] = term.second.map(|node| positions[node]);
    orientation(a, b, c) * orientation(a, b, d) < F::zero()
        && orientation(c, d, a) * orientation(c, d, b) < F::zero()
}

/// Adds `scale` times the term's gradient and returns `scale` times its loss.
fn crossing_term<F: Float>(
    positions: &[[F; 2]],
    term: &CrossingTerm<F>,
    line: &SeparatingLine<F>,
    scale: F,
    gradient: &mut [[F; 2]],
) -> F {
    let [x, y] = line.normal;
    let mut loss = F::zero();
    let factor = scale * term.weight;
    for (node, side) in endpoints(term) {
        let hinge = margin(line, positions[node], side);
        if hinge > F::zero() {
            loss = loss + hinge;
            add(gradient, node, [-factor * side * x, -factor * side * y]);
        }
    }
    factor * loss
}

/// Adds `scale` times the term's gradient and returns `scale` times its loss.
fn radial_term<F: Float>(
    positions: &[[F; 2]],
    term: &RadialTerm<F>,
    scale: F,
    gradient: &mut [[F; 2]],
) -> F {
    let point = positions[term.node];
    let horizontal = (point[0] - term.center[0]) / term.aspect;
    let vertical = point[1] - term.center[1];
    let distance = horizontal.hypot(vertical);
    let residual = distance - term.radius;
    if distance > F::zero() {
        let factor = scale * (term.weight + term.weight) * residual / distance;
        add(gradient, term.node, [factor * horizontal / term.aspect, factor * vertical]);
    }
    scale * term.weight * residual * residual
}

/// Adds `scale` times the term's gradient and returns `scale` times its loss.
fn overlap_term<F: Float>(
    positions: &[[F; 2]],
    sizes: &[[F; 2]],
    term: &OverlapTerm<F>,
    scale: F,
    gradient: &mut [[F; 2]],
) -> F {
    let two = F::one() + F::one();
    let [first, second] = [positions[term.first], positions[term.second]];
    let mut overlap = [F::zero(); 2];
    let mut direction = [F::zero(); 2];
    for axis in 0..2 {
        let delta = first[axis] - second[axis];
        overlap[axis] = (sizes[term.first][axis] + sizes[term.second][axis]) / two - delta.abs();
        if overlap[axis] <= F::zero() {
            return F::zero();
        }
        direction[axis] = if delta < F::zero() { -F::one() } else { F::one() };
    }
    let factor = scale * term.weight;
    let push = [-factor * direction[0] * overlap[1], -factor * direction[1] * overlap[0]];
    add(gradient, term.first, push);
    add(gradient, term.second, [-push[0], -push[1]]);
    factor * overlap[0] * overlap[1]
}

/// Stepwise multicriteria layout by stochastic gradient descent.
#[derive(Debug, Clone)]
pub struct MulticriteriaLayout<F> {
    positions: Vec<[F; 2]>,
    sizes: Vec<[F; 2]>,
    stress: Vec<StressTerm<F>>,
    crossings: Vec<CrossingTerm<F>>,
    lines: Vec<SeparatingLine<F>>,
    radial: Vec<RadialTerm<F>>,
    overlaps: Vec<OverlapTerm<F>>,
    samplers: [Sampler; 4],
    schedule: LearningSchedule<F>,
    learning_rate: F,
    velocity: Vec<[F; 2]>,
    gradient: Vec<[F; 2]>,
    smoothing: F,
    smoothed_sum: F,
    smoothed_weight: F,
    best: F,
    stale_steps: usize,
    rng: SmallRng,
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
    for (index, term) in problem.crossings.iter().enumerate() {
        let [a, b] = term.first;
        let [c, d] = term.second;
        check(Criterion::Crossing, index, &[a, b, c, d], non_negative(term.weight))?;
    }
    for (index, term) in problem.radial.iter().enumerate() {
        let valid = term.center.iter().all(|value| value.is_finite())
            && non_negative(term.radius)
            && term.aspect.is_finite()
            && term.aspect > F::zero()
            && non_negative(term.weight);
        check(Criterion::Radial, index, &[term.node], valid)?;
    }
    for (index, term) in problem.overlaps.iter().enumerate() {
        check(Criterion::Overlap, index, &[term.first, term.second], non_negative(term.weight))?;
    }
    let sizes = problem.sample_sizes;
    for (criterion, size) in [
        (Criterion::Stress, sizes.stress),
        (Criterion::Crossing, sizes.crossing),
        (Criterion::Radial, sizes.radial),
        (Criterion::Overlap, sizes.overlap),
    ] {
        if size == 0 {
            return Err(Error::ZeroSampleSize { criterion });
        }
    }
    let schedule = &problem.schedule;
    let positive = |value: F| value.is_finite() && value > F::zero();
    if !(positive(schedule.learning_rate)
        && non_negative(schedule.momentum)
        && schedule.momentum < F::one()
        && schedule.gradient_clamp > F::zero()
        && positive(schedule.decay)
        && schedule.decay <= F::one()
        && non_negative(schedule.minimum_learning_rate)
        && positive(schedule.line_learning_rate))
    {
        return Err(Error::InvalidSchedule);
    }
    Ok(())
}

impl<F: Float> MulticriteriaLayout<F> {
    /// Validates the problem and builds a layout at its starting centres, with
    /// every separating line drawn uniformly from `[-0.5, 0.5)^3`.
    ///
    /// # Errors
    ///
    /// Returns a [`MulticriteriaLayoutError`] naming the first invalid node,
    /// term, sample size or schedule.
    pub fn new(problem: MulticriteriaProblem<F>) -> Result<Self, MulticriteriaLayoutError> {
        validate(&problem)?;
        let MulticriteriaProblem {
            nodes,
            stress,
            crossings,
            radial,
            overlaps,
            sample_sizes,
            schedule,
            seed,
        } = problem;
        let mut rng = SmallRng::seed_from_u64(seed);
        let mut uniform = || constant::<F>(rng.random_range(-0.5..0.5));
        let lines = crossings
            .iter()
            .map(|_| SeparatingLine { normal: [uniform(), uniform()], offset: uniform() })
            .collect();
        let samplers = [
            Sampler::new(stress.len(), sample_sizes.stress),
            Sampler::new(crossings.len(), sample_sizes.crossing),
            Sampler::new(radial.len(), sample_sizes.radial),
            Sampler::new(overlaps.len(), sample_sizes.overlap),
        ];
        let count = nodes.len();
        Ok(Self {
            positions: nodes.iter().map(|node| node.center).collect(),
            sizes: nodes.iter().map(|node| node.size).collect(),
            stress,
            crossings,
            lines,
            radial,
            overlaps,
            samplers,
            learning_rate: schedule.learning_rate,
            schedule,
            velocity: alloc::vec![[F::zero(); 2]; count],
            gradient: alloc::vec![[F::zero(); 2]; count],
            smoothing: constant::<F>(0.5).powf(constant::<F>(SMOOTHING_HALF_LIFE).recip()),
            smoothed_sum: F::zero(),
            smoothed_weight: F::zero(),
            best: F::infinity(),
            stale_steps: 0,
            rng,
        })
    }

    /// Number of nodes.
    #[must_use]
    pub fn number_of_nodes(&self) -> usize {
        self.positions.len()
    }

    /// Centre of `node` as `[x, y]`.
    ///
    /// # Panics
    ///
    /// If `node` is out of range.
    #[must_use]
    pub fn position(&self, node: usize) -> [F; 2] {
        self.positions[node]
    }

    /// Centres of every node.
    #[must_use]
    pub fn positions(&self) -> &[[F; 2]] {
        &self.positions
    }

    /// Separating line of crossing term `term`.
    ///
    /// # Panics
    ///
    /// If `term` is out of range.
    #[must_use]
    pub fn line(&self, term: usize) -> SeparatingLine<F> {
        self.lines[term]
    }

    /// Replaces the separating line of crossing term `term`.
    ///
    /// # Panics
    ///
    /// If `term` is out of range.
    pub fn set_line(&mut self, term: usize, line: SeparatingLine<F>) {
        self.lines[term] = line;
    }

    /// Current learning rate of the positions.
    #[must_use]
    pub fn learning_rate(&self) -> F {
        self.learning_rate
    }

    /// Loss and gradient of `criterion` over all its terms at the current
    /// positions and separating lines.
    #[must_use]
    pub fn evaluate(&self, criterion: Criterion) -> CriterionEvaluation<F> {
        let positions = &self.positions;
        let mut gradient = alloc::vec![[F::zero(); 2]; positions.len()];
        let loss = match criterion {
            Criterion::Stress => {
                let scale = mean_scale(self.stress.len());
                self.stress.iter().fold(F::zero(), |sum, term| {
                    sum + stress_term(positions, term, scale, &mut gradient)
                })
            }
            Criterion::Crossing => {
                let scale = mean_scale(self.crossings.len());
                self.crossings
                    .iter()
                    .zip(&self.lines)
                    .filter(|(term, _)| crosses(positions, term))
                    .fold(F::zero(), |sum, (term, line)| {
                        sum + crossing_term(positions, term, line, scale, &mut gradient)
                    })
            }
            Criterion::Radial => {
                let scale = mean_scale(self.radial.len());
                self.radial.iter().fold(F::zero(), |sum, term| {
                    sum + radial_term(positions, term, scale, &mut gradient)
                })
            }
            Criterion::Overlap => {
                let scale = mean_scale(self.overlaps.len());
                self.overlaps.iter().fold(F::zero(), |sum, term| {
                    sum + overlap_term(positions, &self.sizes, term, scale, &mut gradient)
                })
            }
        };
        CriterionEvaluation { loss, gradient }
    }

    /// Draws a batch of every criterion's terms, trains the drawn crossing
    /// terms' lines, moves the positions one step down the batch gradient and
    /// returns the batch loss before the move.
    pub fn step(&mut self) -> F {
        self.gradient.fill([F::zero(); 2]);
        let mut loss = F::zero();

        let batch = self.samplers[0].next(&mut self.rng);
        let scale = mean_scale(batch.len());
        for &term in &self.samplers[0].order[batch] {
            loss =
                loss + stress_term(&self.positions, &self.stress[term], scale, &mut self.gradient);
        }

        let batch = self.samplers[1].next(&mut self.rng);
        let scale = mean_scale(batch.len());
        for &term in &self.samplers[1].order[batch] {
            let crossing = &self.crossings[term];
            if !crosses(&self.positions, crossing) {
                continue;
            }
            let line = &mut self.lines[term];
            train_line(&self.positions, crossing, line, &self.schedule);
            loss = loss + crossing_term(&self.positions, crossing, line, scale, &mut self.gradient);
        }

        let batch = self.samplers[2].next(&mut self.rng);
        let scale = mean_scale(batch.len());
        for &term in &self.samplers[2].order[batch] {
            loss =
                loss + radial_term(&self.positions, &self.radial[term], scale, &mut self.gradient);
        }

        let batch = self.samplers[3].next(&mut self.rng);
        let scale = mean_scale(batch.len());
        for &term in &self.samplers[3].order[batch] {
            loss = loss
                + overlap_term(
                    &self.positions,
                    &self.sizes,
                    &self.overlaps[term],
                    scale,
                    &mut self.gradient,
                );
        }

        let LearningSchedule { momentum, gradient_clamp, .. } = self.schedule;
        for ((position, velocity), gradient) in
            self.positions.iter_mut().zip(&mut self.velocity).zip(&self.gradient)
        {
            for axis in 0..2 {
                let clamped = gradient[axis].max(-gradient_clamp).min(gradient_clamp);
                velocity[axis] = momentum * velocity[axis] + clamped;
                position[axis] =
                    position[axis] - self.learning_rate * (clamped + momentum * velocity[axis]);
            }
        }
        self.update_learning_rate(loss);
        loss
    }

    /// Decays the learning rate once the smoothed loss stops falling.
    fn update_learning_rate(&mut self, loss: F) {
        self.smoothed_sum = self.smoothed_sum * self.smoothing + loss;
        self.smoothed_weight = self.smoothed_weight * self.smoothing + F::one();
        let smoothed = self.smoothed_sum / self.smoothed_weight;
        if smoothed < self.best * (F::one() - constant(PLATEAU_THRESHOLD)) {
            self.best = smoothed;
            self.stale_steps = 0;
        } else {
            self.stale_steps += 1;
            if self.stale_steps > self.schedule.patience {
                self.learning_rate = (self.learning_rate * self.schedule.decay)
                    .max(self.schedule.minimum_learning_rate);
                self.stale_steps = 0;
            }
        }
    }
}
