//! Arithmetic on points of the plane, shared by the layouts.

use num_traits::Float;

pub(crate) type Point<F> = [F; 2];

pub(crate) fn sub<F: Float>(left: Point<F>, right: Point<F>) -> Point<F> {
    [left[0] - right[0], left[1] - right[1]]
}

pub(crate) fn add<F: Float>(left: Point<F>, right: Point<F>) -> Point<F> {
    [left[0] + right[0], left[1] + right[1]]
}

pub(crate) fn scale<F: Float>(point: Point<F>, factor: F) -> Point<F> {
    [point[0] * factor, point[1] * factor]
}

pub(crate) fn dot<F: Float>(left: Point<F>, right: Point<F>) -> F {
    left[0] * right[0] + left[1] * right[1]
}

pub(crate) fn cross<F: Float>(left: Point<F>, right: Point<F>) -> F {
    left[0] * right[1] - left[1] * right[0]
}

pub(crate) fn squared_norm<F: Float>(point: Point<F>) -> F {
    dot(point, point)
}

pub(crate) fn norm<F: Float>(point: Point<F>) -> F {
    point[0].hypot(point[1])
}

pub(crate) fn unit<F: Float>(point: Point<F>) -> Point<F> {
    scale(point, norm(point).recip())
}
