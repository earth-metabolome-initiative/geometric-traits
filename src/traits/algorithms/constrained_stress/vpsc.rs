//! Variable placement with separation constraints (VPSC).
//!
//! Minimises `sum(weight * (position - desired)^2)` subject to
//! `position[left] + gap <= position[right]` with the block active-set method
//! of Dwyer, Marriott and Stuckey (2005), following WebCola's `vpsc.ts`.

use alloc::vec::Vec;

use num_traits::Float;

const NONE: usize = usize::MAX;

/// A constraint `position[left] + gap <= position[right]`.
#[derive(Debug, Clone, Copy)]
pub(super) struct Separation<F> {
    pub(super) left: usize,
    pub(super) right: usize,
    pub(super) gap: F,
    /// On a cycle that cannot be satisfied, optional constraints are dropped
    /// first.
    pub(super) required: bool,
}

/// Variables whose relative offsets are fixed by a tree of active constraints.
#[derive(Debug, Clone)]
struct Block<F> {
    variables: Vec<usize>,
    position: F,
    weighted_offsets: F,
    weighted_desired: F,
    total_weight: F,
}

impl<F: Float> Block<F> {
    fn empty() -> Self {
        Self {
            variables: Vec::new(),
            position: F::zero(),
            weighted_offsets: F::zero(),
            weighted_desired: F::zero(),
            total_weight: F::zero(),
        }
    }
}

/// Reusable VPSC problem and workspace.
#[derive(Debug, Clone)]
pub(super) struct Vpsc<F> {
    desired: Vec<F>,
    weights: Vec<F>,
    constraints: Vec<Separation<F>>,
    out_start: Vec<usize>,
    out_edges: Vec<usize>,
    in_start: Vec<usize>,
    in_edges: Vec<usize>,
    offsets: Vec<F>,
    block_of: Vec<usize>,
    blocks: Vec<Block<F>>,
    active: Vec<bool>,
    unsatisfiable: Vec<bool>,
    multipliers: Vec<F>,
    inactive: Vec<usize>,
    order: Vec<usize>,
    parent_constraint: Vec<usize>,
    parent_variable: Vec<usize>,
    derivative_sums: Vec<F>,
    stack: Vec<usize>,
    children: Vec<(usize, usize)>,
    splits: Vec<usize>,
    slack_tolerance: F,
    lagrangian_tolerance: F,
}

impl<F: Float> Vpsc<F> {
    pub(super) fn new() -> Self {
        Self {
            desired: Vec::new(),
            weights: Vec::new(),
            constraints: Vec::new(),
            out_start: Vec::new(),
            out_edges: Vec::new(),
            in_start: Vec::new(),
            in_edges: Vec::new(),
            offsets: Vec::new(),
            block_of: Vec::new(),
            blocks: Vec::new(),
            active: Vec::new(),
            unsatisfiable: Vec::new(),
            multipliers: Vec::new(),
            inactive: Vec::new(),
            order: Vec::new(),
            parent_constraint: Vec::new(),
            parent_variable: Vec::new(),
            derivative_sums: Vec::new(),
            stack: Vec::new(),
            children: Vec::new(),
            splits: Vec::new(),
            slack_tolerance: F::zero(),
            lagrangian_tolerance: F::zero(),
        }
    }

    /// Removes every variable and constraint.
    pub(super) fn clear(&mut self) {
        self.desired.clear();
        self.weights.clear();
        self.constraints.clear();
    }

    /// Adds a variable with a strictly positive weight and returns its index.
    pub(super) fn add_variable(&mut self, desired: F, weight: F) -> usize {
        self.desired.push(desired);
        self.weights.push(weight);
        self.desired.len() - 1
    }

    pub(super) fn add_constraint(&mut self, left: usize, right: usize, gap: F, required: bool) {
        self.constraints.push(Separation { left, right, gap, required });
    }

    pub(super) fn set_desired(&mut self, variable: usize, desired: F) {
        self.desired[variable] = desired;
    }

    pub(super) fn constraints(&self) -> &[Separation<F>] {
        &self.constraints
    }

    pub(super) fn is_unsatisfiable(&self, constraint: usize) -> bool {
        self.unsatisfiable[constraint]
    }

    /// Slack below `-tolerance()` counts as a violation.
    pub(super) fn tolerance(&self) -> F {
        -self.slack_tolerance
    }

    pub(super) fn position(&self, variable: usize) -> F {
        self.blocks[self.block_of[variable]].position + self.offsets[variable]
    }

    /// Projects the desired positions onto the constraints.
    pub(super) fn solve(&mut self) {
        self.reset();
        let cap = 4 * (self.constraints.len() + self.desired.len()) + 16;
        self.merge_violated(cap);
        for _ in 0..cap {
            if !self.split_blocks() {
                break;
            }
            self.merge_violated(cap);
        }
    }

    fn reset(&mut self) {
        let variables = self.desired.len();
        let constraints = self.constraints.len();
        self.out_start.clear();
        self.out_start.resize(variables + 1, 0);
        self.in_start.clear();
        self.in_start.resize(variables + 1, 0);
        for constraint in &self.constraints {
            self.out_start[constraint.left + 1] += 1;
            self.in_start[constraint.right + 1] += 1;
        }
        for variable in 0..variables {
            self.out_start[variable + 1] += self.out_start[variable];
            self.in_start[variable + 1] += self.in_start[variable];
        }
        self.out_edges.clear();
        self.out_edges.resize(constraints, 0);
        self.in_edges.clear();
        self.in_edges.resize(constraints, 0);
        self.stack.clear();
        self.stack.extend_from_slice(&self.out_start[..variables]);
        self.order.clear();
        self.order.extend_from_slice(&self.in_start[..variables]);
        for (index, constraint) in self.constraints.iter().enumerate() {
            self.out_edges[self.stack[constraint.left]] = index;
            self.stack[constraint.left] += 1;
            self.in_edges[self.order[constraint.right]] = index;
            self.order[constraint.right] += 1;
        }

        self.offsets.clear();
        self.offsets.resize(variables, F::zero());
        self.block_of.clear();
        self.block_of.extend(0..variables);
        self.blocks.clear();
        for variable in 0..variables {
            let mut block = Block::empty();
            block.variables.push(variable);
            self.blocks.push(block);
            self.update_block_position(variable);
        }
        self.active.clear();
        self.active.resize(constraints, false);
        self.unsatisfiable.clear();
        self.unsatisfiable.resize(constraints, false);
        self.multipliers.clear();
        self.multipliers.resize(constraints, F::zero());
        self.inactive.clear();
        self.inactive.extend(0..constraints);
        self.parent_constraint.clear();
        self.parent_constraint.resize(variables, NONE);
        self.parent_variable.clear();
        self.parent_variable.resize(variables, NONE);
        self.derivative_sums.clear();
        self.derivative_sums.resize(variables, F::zero());

        let mut scale = F::one();
        let mut heaviest = F::zero();
        for (&desired, &weight) in self.desired.iter().zip(&self.weights) {
            scale = scale.max(desired.abs() + F::one());
            heaviest = heaviest.max(weight);
        }
        for constraint in &self.constraints {
            scale = scale.max(constraint.gap.abs() + F::one());
        }
        let epsilon = F::epsilon();
        self.slack_tolerance = -(epsilon * F::from(1024.0).expect("float") * scale);
        self.lagrangian_tolerance = -(epsilon.sqrt() * scale * heaviest);
    }

    fn slack(&self, constraint: usize) -> F {
        let Separation { left, right, gap, .. } = self.constraints[constraint];
        self.position(right) - gap - self.position(left)
    }

    fn update_block_position(&mut self, block: usize) {
        let mut weighted_offsets = F::zero();
        let mut weighted_desired = F::zero();
        let mut total_weight = F::zero();
        for &variable in &self.blocks[block].variables {
            let weight = self.weights[variable];
            weighted_offsets = weighted_offsets + weight * self.offsets[variable];
            weighted_desired = weighted_desired + weight * self.desired[variable];
            total_weight = total_weight + weight;
        }
        let block = &mut self.blocks[block];
        block.weighted_offsets = weighted_offsets;
        block.weighted_desired = weighted_desired;
        block.total_weight = total_weight;
        block.position = (weighted_desired - weighted_offsets) / total_weight;
    }

    /// Visits the active constraints of `variable` as `(constraint,
    /// neighbour)`.
    fn for_each_active_neighbour(&self, variable: usize, mut visit: impl FnMut(usize, usize)) {
        for &constraint in &self.out_edges[self.out_start[variable]..self.out_start[variable + 1]] {
            if self.active[constraint] {
                visit(constraint, self.constraints[constraint].right);
            }
        }
        for &constraint in &self.in_edges[self.in_start[variable]..self.in_start[variable + 1]] {
            if self.active[constraint] {
                visit(constraint, self.constraints[constraint].left);
            }
        }
    }

    /// Fills `order` with the block of `root` in preorder over its active tree.
    fn traverse_from(&mut self, root: usize) {
        self.order.clear();
        self.stack.clear();
        self.stack.push(root);
        self.parent_constraint[root] = NONE;
        self.parent_variable[root] = NONE;
        while let Some(variable) = self.stack.pop() {
            self.order.push(variable);
            let parent = self.parent_variable[variable];
            let mut children = core::mem::take(&mut self.children);
            children.clear();
            self.for_each_active_neighbour(variable, |constraint, next| {
                if next != parent {
                    children.push((constraint, next));
                }
            });
            for &(constraint, next) in &children {
                self.parent_constraint[next] = constraint;
                self.parent_variable[next] = variable;
                self.stack.push(next);
            }
            self.children = children;
        }
    }

    /// Computes the Lagrange multipliers of the active tree rooted at `root`.
    fn compute_multipliers(&mut self, root: usize) {
        self.traverse_from(root);
        let two = F::one() + F::one();
        for &variable in &self.order {
            self.derivative_sums[variable] =
                two * self.weights[variable] * (self.position(variable) - self.desired[variable]);
        }
        for index in (1..self.order.len()).rev() {
            let variable = self.order[index];
            let constraint = self.parent_constraint[variable];
            let sum = self.derivative_sums[variable];
            self.multipliers[constraint] =
                if self.constraints[constraint].right == variable { sum } else { -sum };
            let parent = self.parent_variable[variable];
            self.derivative_sums[parent] = self.derivative_sums[parent] + sum;
        }
    }

    fn minimum_multiplier(&mut self, block: usize) -> Option<usize> {
        let root = self.blocks[block].variables[0];
        self.compute_multipliers(root);
        let mut best: Option<usize> = None;
        for &variable in self.order.iter().skip(1) {
            let constraint = self.parent_constraint[variable];
            if best.is_none_or(|best| self.multipliers[constraint] < self.multipliers[best]) {
                best = Some(constraint);
            }
        }
        best
    }

    /// Splits every block whose most negative multiplier is below tolerance.
    fn split_blocks(&mut self) -> bool {
        let mut splits = core::mem::take(&mut self.splits);
        splits.clear();
        for block in 0..self.blocks.len() {
            self.update_block_position(block);
        }
        for block in 0..self.blocks.len() {
            if let Some(constraint) = self.minimum_multiplier(block)
                && self.multipliers[constraint] < self.lagrangian_tolerance
            {
                splits.push(constraint);
            }
        }
        for &constraint in &splits {
            self.split(constraint);
            self.inactive.push(constraint);
        }
        let any = !splits.is_empty();
        self.splits = splits;
        any
    }

    fn most_violated(&mut self) -> Option<usize> {
        let mut minimum_slack = F::infinity();
        let mut chosen = None;
        for (index, &constraint) in self.inactive.iter().enumerate() {
            if self.unsatisfiable[constraint] {
                continue;
            }
            let slack = self.slack(constraint);
            if slack < minimum_slack {
                minimum_slack = slack;
                chosen = Some(index);
            }
        }
        let index = chosen?;
        let constraint = self.inactive[index];
        if minimum_slack < self.slack_tolerance && !self.active[constraint] {
            self.inactive.swap_remove(index);
            Some(constraint)
        } else {
            None
        }
    }

    fn merge_violated(&mut self, cap: usize) {
        for _ in 0..cap {
            let Some(constraint) = self.most_violated() else {
                return;
            };
            let Separation { left, right, .. } = self.constraints[constraint];
            if self.block_of[left] != self.block_of[right] {
                self.merge(constraint);
                continue;
            }
            if let Some(cycle) = self.active_directed_path(right, left) {
                let optional = if self.constraints[constraint].required {
                    cycle.into_iter().find(|&other| !self.constraints[other].required)
                } else {
                    None
                };
                if let Some(optional) = optional {
                    self.unsatisfiable[optional] = true;
                    self.split(optional);
                    self.inactive.push(constraint);
                } else {
                    self.unsatisfiable[constraint] = true;
                }
                continue;
            }
            let Some(split) = self.minimum_multiplier_between(left, right) else {
                self.unsatisfiable[constraint] = true;
                continue;
            };
            self.split(split);
            self.inactive.push(split);
            if self.slack(constraint) >= F::zero() {
                self.inactive.push(constraint);
            } else {
                self.merge(constraint);
            }
        }
    }

    /// Constraints on the path of active constraints from `from` to `to`, all
    /// pointing towards `to`, when there is one.
    fn active_directed_path(&mut self, from: usize, to: usize) -> Option<Vec<usize>> {
        self.stack.clear();
        self.stack.push(from);
        self.parent_constraint[from] = NONE;
        while let Some(variable) = self.stack.pop() {
            if variable == to {
                let mut path = Vec::new();
                let mut current = to;
                while current != from {
                    let constraint = self.parent_constraint[current];
                    path.push(constraint);
                    current = self.constraints[constraint].left;
                }
                return Some(path);
            }
            for &constraint in
                &self.out_edges[self.out_start[variable]..self.out_start[variable + 1]]
            {
                if self.active[constraint] {
                    let next = self.constraints[constraint].right;
                    self.parent_constraint[next] = constraint;
                    self.stack.push(next);
                }
            }
        }
        None
    }

    /// The forward constraint with the smallest multiplier on the active path
    /// from `left` to `right`.
    fn minimum_multiplier_between(&mut self, left: usize, right: usize) -> Option<usize> {
        self.compute_multipliers(left);
        let mut best: Option<usize> = None;
        let mut variable = right;
        while variable != left {
            let constraint = self.parent_constraint[variable];
            if self.constraints[constraint].right == variable
                && best.is_none_or(|best| self.multipliers[constraint] < self.multipliers[best])
            {
                best = Some(constraint);
            }
            variable = self.parent_variable[variable];
        }
        best
    }

    /// Deactivates `constraint` and replaces its block by the two halves.
    fn split(&mut self, constraint: usize) {
        self.active[constraint] = false;
        let Separation { left, right, .. } = self.constraints[constraint];
        let old = self.block_of[left];
        let reused = core::mem::take(&mut self.blocks[old].variables);
        self.populate_block(old, left, reused);
        let new = self.blocks.len();
        self.blocks.push(Block::empty());
        self.populate_block(new, right, Vec::new());
    }

    fn populate_block(&mut self, block: usize, root: usize, mut variables: Vec<usize>) {
        self.traverse_from(root);
        variables.clear();
        variables.extend_from_slice(&self.order);
        self.offsets[root] = F::zero();
        for &variable in &self.order[1..] {
            let constraint = self.parent_constraint[variable];
            let parent = self.parent_variable[variable];
            let gap = self.constraints[constraint].gap;
            self.offsets[variable] = if self.constraints[constraint].right == variable {
                self.offsets[parent] + gap
            } else {
                self.offsets[parent] - gap
            };
        }
        for &variable in &variables {
            self.block_of[variable] = block;
        }
        self.blocks[block].variables = variables;
        self.update_block_position(block);
    }

    /// Activates `constraint`, moving the smaller block into the larger one.
    fn merge(&mut self, constraint: usize) {
        let Separation { left, right, gap, .. } = self.constraints[constraint];
        self.active[constraint] = true;
        let left_block = self.block_of[left];
        let right_block = self.block_of[right];
        let distance = self.offsets[right] - self.offsets[left] - gap;
        if self.blocks[left_block].variables.len() < self.blocks[right_block].variables.len() {
            self.absorb(right_block, left_block, distance);
        } else {
            self.absorb(left_block, right_block, -distance);
        }
    }

    fn absorb(&mut self, into: usize, from: usize, shift: F) {
        let moved = core::mem::take(&mut self.blocks[from].variables);
        let mut weighted_offsets = self.blocks[into].weighted_offsets;
        let mut weighted_desired = self.blocks[into].weighted_desired;
        let mut total_weight = self.blocks[into].total_weight;
        for &variable in &moved {
            self.offsets[variable] = self.offsets[variable] + shift;
            self.block_of[variable] = into;
            let weight = self.weights[variable];
            weighted_offsets = weighted_offsets + weight * self.offsets[variable];
            weighted_desired = weighted_desired + weight * self.desired[variable];
            total_weight = total_weight + weight;
        }
        let target = &mut self.blocks[into];
        target.variables.extend_from_slice(&moved);
        target.weighted_offsets = weighted_offsets;
        target.weighted_desired = weighted_desired;
        target.total_weight = total_weight;
        target.position = (weighted_desired - weighted_offsets) / total_weight;
        self.blocks.swap_remove(from);
        if from < self.blocks.len() {
            for &variable in &self.blocks[from].variables {
                self.block_of[variable] = from;
            }
        }
    }
}
