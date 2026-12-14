//! Scan-line generation of non-overlap constraints for one axis, after
//! Dwyer, Marriott and Stuckey (2005) and WebCola's `rectangle.ts`.

use alloc::vec::Vec;
use core::cmp::Ordering;

use num_traits::Float;

/// A rectangle whose sides on the projected axis are bound to solver variables.
#[derive(Debug, Clone, Copy)]
pub(super) struct ScanRect<F> {
    /// The low side sits at `position[low_variable] + low_offset`.
    pub(super) low_variable: usize,
    pub(super) low_offset: F,
    /// The high side sits at `position[high_variable] + high_offset`.
    pub(super) high_variable: usize,
    pub(super) high_offset: F,
    /// Current extent on the projected axis.
    pub(super) low: F,
    pub(super) high: F,
    /// Current extent on the other axis.
    pub(super) open: F,
    pub(super) close: F,
}

impl<F: Float> ScanRect<F> {
    fn centre(&self) -> F {
        (self.low + self.high) / (F::one() + F::one())
    }

    fn cross_centre(&self) -> F {
        (self.open + self.close) / (F::one() + F::one())
    }

    fn overlap(&self, other: &Self) -> F {
        overlap(self.centre(), self.low, self.high, other.centre(), other.low, other.high)
    }

    fn cross_overlap(&self, other: &Self) -> F {
        overlap(
            self.cross_centre(),
            self.open,
            self.close,
            other.cross_centre(),
            other.open,
            other.close,
        )
    }
}

/// Overlap of two intervals, zero when they only touch up to rounding.
fn overlap<F: Float>(
    centre: F,
    low: F,
    high: F,
    other_centre: F,
    other_low: F,
    other_high: F,
) -> F {
    let overlap = if centre <= other_centre { high - other_low } else { other_high - low };
    let magnitude = low.abs().max(high.abs()).max(other_low.abs()).max(other_high.abs());
    if overlap > F::epsilon() * F::from(64.0).expect("float") * (F::one() + magnitude) {
        overlap
    } else {
        F::zero()
    }
}

/// Which neighbours along the scan line receive a constraint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum NeighbourRule {
    /// The first axis of a step: every neighbour cheaper to separate on this
    /// axis, up to the first one that does not overlap on it.
    First,
    /// The second axis of a step: only the adjacent neighbours that overlap
    /// on the other axis.
    Second,
}

/// What the caller's constraints imply for separating two rectangles on the
/// projected axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Pair {
    /// No implication.
    Free,
    /// The first rectangle goes before the second.
    Before,
    /// The first rectangle goes after the second.
    After,
    /// Constraints point both ways on this axis, so no order here is feasible.
    Ignored,
    /// Constraints point both ways on the other axis, so they separate here.
    Required,
}

/// Reusable buffers for [`generate`].
#[derive(Debug, Clone, Default)]
pub(super) struct ScanScratch {
    events: Vec<(usize, bool)>,
    scanline: Vec<usize>,
    previous: Vec<Vec<usize>>,
    next: Vec<Vec<usize>>,
}

fn compare<F: Float>(left: F, right: F) -> Ordering {
    left.partial_cmp(&right).unwrap_or(Ordering::Equal)
}

fn insert_unique(set: &mut Vec<usize>, value: usize) {
    if !set.contains(&value) {
        set.push(value);
    }
}

fn remove_value(set: &mut Vec<usize>, value: usize) {
    if let Some(index) = set.iter().position(|&item| item == value) {
        set.swap_remove(index);
    }
}

/// Emits `(left, right, gap)` for every constraint that keeps neighbouring
/// rectangles apart on the projected axis, in centre order unless `pair`
/// implies otherwise.
pub(super) fn generate<F: Float>(
    rects: &[ScanRect<F>],
    rule: NeighbourRule,
    scratch: &mut ScanScratch,
    pair: impl Fn(usize, usize) -> Pair,
    mut emit: impl FnMut(usize, usize, F),
) {
    let mut separate = |low: usize, high: usize| {
        let (left, right) = if pair(low, high) == Pair::After {
            (&rects[high], &rects[low])
        } else {
            (&rects[low], &rects[high])
        };
        emit(left.high_variable, right.low_variable, left.high_offset - right.low_offset);
    };
    let count = rects.len();
    let by_centre = |left: &usize, right: &usize| {
        compare(rects[*left].centre(), rects[*right].centre()).then(left.cmp(right))
    };
    let mut events = core::mem::take(&mut scratch.events);
    events.clear();
    events.extend((0..count).map(|rect| (rect, true)));
    events.extend((0..count).map(|rect| (rect, false)));
    events.sort_by(|&(left, left_open), &(right, right_open)| {
        let position =
            |rect: usize, open: bool| if open { rects[rect].open } else { rects[rect].close };
        compare(position(left, left_open), position(right, right_open))
            .then(right_open.cmp(&left_open))
            .then(left.cmp(&right))
    });
    scratch.scanline.clear();
    scratch.previous.resize_with(count, Vec::new);
    scratch.next.resize_with(count, Vec::new);
    for rect in 0..count {
        scratch.previous[rect].clear();
        scratch.next[rect].clear();
    }

    for &(rect, open) in &events {
        let index = scratch
            .scanline
            .binary_search_by(|probe| by_centre(probe, &rect))
            .unwrap_or_else(|index| index);
        if open {
            scratch.scanline.insert(index, rect);
            find_neighbours(rects, rule, &pair, rect, index, scratch);
            continue;
        }
        scratch.scanline.remove(index);
        let mut previous = core::mem::take(&mut scratch.previous[rect]);
        previous.sort_unstable_by(by_centre);
        for &other in &previous {
            separate(other, rect);
            remove_value(&mut scratch.next[other], rect);
        }
        previous.clear();
        scratch.previous[rect] = previous;
        let mut next = core::mem::take(&mut scratch.next[rect]);
        next.sort_unstable_by(by_centre);
        for &other in &next {
            separate(rect, other);
            remove_value(&mut scratch.previous[other], rect);
        }
        next.clear();
        scratch.next[rect] = next;
    }
    scratch.events = events;
}

fn find_neighbours<F: Float>(
    rects: &[ScanRect<F>],
    rule: NeighbourRule,
    pair: &impl Fn(usize, usize) -> Pair,
    rect: usize,
    index: usize,
    scratch: &mut ScanScratch,
) {
    let ScanScratch { scanline, previous, next, .. } = scratch;
    let (before, after) = scanline.split_at(index);
    link_side(rects, rule, pair, rect, after[1..].iter(), next, previous);
    link_side(rects, rule, pair, rect, before.iter().rev(), previous, next);
}

/// Links `rect` to its neighbours among `others`, walked away from it.
fn link_side<'a, F: Float>(
    rects: &[ScanRect<F>],
    rule: NeighbourRule,
    pair: &impl Fn(usize, usize) -> Pair,
    rect: usize,
    others: impl Iterator<Item = &'a usize>,
    toward: &mut [Vec<usize>],
    back: &mut [Vec<usize>],
) {
    let current = &rects[rect];
    for &other in others {
        let cross_overlap = rects[other].cross_overlap(current);
        let relation = pair(rect, other);
        // Touching on the scan axis only, so about to close.
        if cross_overlap <= F::zero() || relation == Pair::Ignored {
            continue;
        }
        let overlap = rects[other].overlap(current);
        if rule == NeighbourRule::Second
            || relation == Pair::Required
            || overlap <= F::zero()
            || overlap <= cross_overlap
        {
            insert_unique(&mut toward[rect], other);
            insert_unique(&mut back[other], rect);
        }
        if rule == NeighbourRule::Second || overlap <= F::zero() {
            break;
        }
    }
}
