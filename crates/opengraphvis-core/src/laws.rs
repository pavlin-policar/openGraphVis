//! The force laws the kernels are parameterised by.
//!
//! A kernel here computes a sum over a geometry -- all pairs, a tree's
//! accepted cells, an adjacency row -- and a *law* supplies the coefficient
//! that sum multiplies each displacement by. Splitting them this way is what
//! lets ForceAtlas2 and the spring-electrical models share the Barnes-Hut
//! tree, its blocked descent and its vector summation, which are the parts
//! that took the work to get right and are wholly independent of the formula.
//!
//! Every method is `#[inline(always)]` and every law is a plain `Copy`
//! struct, so a kernel monomorphised over a law compiles to what a kernel
//! written for that law alone would: the coefficient is inlined into the loop
//! and the law's fields become loop-invariant registers. There is no dynamic
//! dispatch on any path here.
//!
//! # Multiplication order is part of the law
//!
//! Two laws that agree as real-valued functions can still disagree in the
//! last bit, and the project pins the exact field its kernels produce. A law
//! therefore states its coefficient once per multiplication order the kernels
//! actually use, rather than deriving one from another:
//!
//! * [`RepulsionLaw::pair_coef`] is what the exact `O(n^2)` kernels form.
//! * [`RepulsionLaw::point_factor`] and [`RepulsionLaw::coef`] are what the
//!   blocked Barnes-Hut summation forms, where the point's contribution is
//!   hoisted out of the cell loop.
//!
//! These are not required to round alike -- the Barnes-Hut kernel is an
//! approximation of the exact one and was never bit-equal to it -- but each
//! must keep rounding the way it does today.

use crate::scalar::Scalar;

/// The vectorised inner loops the f32 block summation provides.
///
/// A repulsion law maps to exactly one of these. Adding a law whose
/// coefficient has a different shape means adding a variant here and a vector
/// body for it in each of `block_sum`'s intrinsic modules.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CoefForm {
    /// `point_factor * m_cell / d_sq`.
    Ratio,
}

/// A repulsion between every pair of nodes, summarised over tree cells.
///
/// Barnes-Hut summarises a cell by its summed mass and mass-weighted
/// centroid, which is exact only for a law whose coefficient is linear in the
/// far body's mass. Every law here is.
pub trait RepulsionLaw<T: Scalar>: Copy + Send + Sync {
    /// Which vectorised inner loop reproduces [`coef`](Self::coef).
    const FORM: CoefForm;

    /// The part of the coefficient that depends only on the point being
    /// pushed, evaluated once per point rather than once per cell.
    fn point_factor(&self, m_i: T) -> T;

    /// The coefficient multiplying `(com - x_i)`; the caller subtracts it.
    fn coef(&self, point_factor: T, m_cell: T, d_sq_clamped: T) -> T;

    /// The coefficient for one ordered pair, as the exact kernels form it.
    fn pair_coef(&self, m_i: T, m_j: T, d_sq_clamped: T) -> T;
}

/// ForceAtlas2: `scaling_ratio * m_i * m_j / d^2`.
#[derive(Clone, Copy, Debug)]
pub struct InverseSquareMass<T> {
    pub scaling_ratio: T,
}

impl<T: Scalar> RepulsionLaw<T> for InverseSquareMass<T> {
    const FORM: CoefForm = CoefForm::Ratio;

    #[inline(always)]
    fn point_factor(&self, m_i: T) -> T {
        self.scaling_ratio * m_i
    }

    #[inline(always)]
    fn coef(&self, point_factor: T, m_cell: T, d_sq_clamped: T) -> T {
        point_factor * m_cell / d_sq_clamped
    }

    #[inline(always)]
    fn pair_coef(&self, m_i: T, m_j: T, d_sq_clamped: T) -> T {
        self.scaling_ratio * m_j * m_i / d_sq_clamped
    }
}

/// Spring-electrical: `strength * m_j / d^2`, with no factor for the node
/// being pushed.
///
/// Fruchterman-Reingold and Yifan Hu both define the repulsion a vertex feels
/// from a group of vertices as proportional to that group's weight alone --
/// `|S| C K^2 / d` in Hu's notation -- so the receiving vertex's own weight
/// does not enter. That is the whole difference from [`InverseSquareMass`],
/// and it is a difference in the model rather than in a constant: on a graph
/// with uniform masses the two coincide, which is exactly why a fixture with
/// uniform masses cannot tell them apart.
///
/// `strength` is `k^2` for Fruchterman-Reingold and `C * K^2` for Yifan Hu.
#[derive(Clone, Copy, Debug)]
pub struct InverseSquare<T> {
    pub strength: T,
}

impl<T: Scalar> RepulsionLaw<T> for InverseSquare<T> {
    const FORM: CoefForm = CoefForm::Ratio;

    #[inline(always)]
    fn point_factor(&self, _m_i: T) -> T {
        self.strength
    }

    #[inline(always)]
    fn coef(&self, point_factor: T, m_cell: T, d_sq_clamped: T) -> T {
        point_factor * m_cell / d_sq_clamped
    }

    #[inline(always)]
    fn pair_coef(&self, _m_i: T, m_j: T, d_sq_clamped: T) -> T {
        self.strength * m_j / d_sq_clamped
    }
}

/// An attraction along the edges of the graph.
pub trait EdgeLaw<T: Scalar>: Copy + Send + Sync {
    /// Whether [`coef`](Self::coef) reads the distance.
    ///
    /// A law that does not lets the row loop skip forming it, which is the
    /// difference between one and two passes over each edge's displacement.
    /// It is an associated const so that the skip is decided when the kernel
    /// is monomorphised and no branch survives into the loop.
    const NEEDS_DISTANCE: bool;

    /// The coefficient multiplying `(x_j - x_i)`; the caller adds it.
    ///
    /// `d` is the unclamped Euclidean distance, and is meaningless unless
    /// [`NEEDS_DISTANCE`](Self::NEEDS_DISTANCE). A law that divides by it
    /// applies its own floor; one that does not should not be given a floored
    /// distance, because that would leave a residual attraction between nodes
    /// closer together than the floor.
    fn coef(&self, w: T, d: T) -> T;

    /// A factor applied to a node's finished attraction row, or `None` to
    /// leave the row alone.
    ///
    /// The compensation applies to the summed vector, not to the individual
    /// terms, so it cannot be folded into [`coef`](Self::coef).
    fn row_scale(&self, mean_mass: T, m_i: T) -> Option<T>;
}

/// Whether a ForceAtlas2 attraction divides each node's row by its own mass.
///
/// Hub dissuasion is a property of the summed row, and both ForceAtlas2
/// attractions carry it, so it is a field rather than a third law.
#[derive(Clone, Copy, Debug)]
pub struct DissuadeHubs(pub bool);

impl DissuadeHubs {
    #[inline(always)]
    fn scale<T: Scalar>(&self, mean_mass: T, m_i: T) -> Option<T> {
        if self.0 {
            Some(mean_mass / m_i)
        } else {
            None
        }
    }
}

/// ForceAtlas2's linear attraction: `w`.
#[derive(Clone, Copy, Debug)]
pub struct Fa2Linear(pub DissuadeHubs);

impl<T: Scalar> EdgeLaw<T> for Fa2Linear {
    const NEEDS_DISTANCE: bool = false;

    #[inline(always)]
    fn coef(&self, w: T, _d: T) -> T {
        w
    }

    #[inline(always)]
    fn row_scale(&self, mean_mass: T, m_i: T) -> Option<T> {
        self.0.scale(mean_mass, m_i)
    }
}

/// ForceAtlas2's lin-log attraction: `w * log(1 + d) / d`.
///
/// The edge weight multiplies the logarithm; the distance inside it is
/// unweighted. `w * log1p(d)` and `log1p(w * d)` coincide at `w = 1`, so an
/// unweighted graph cannot distinguish them.
#[derive(Clone, Copy, Debug)]
pub struct Fa2LinLog(pub DissuadeHubs);

impl<T: Scalar> EdgeLaw<T> for Fa2LinLog {
    const NEEDS_DISTANCE: bool = true;

    #[inline(always)]
    fn coef(&self, w: T, d: T) -> T {
        let d = d.max(T::dist_floor());
        w * (d.ln_1p() / d)
    }

    #[inline(always)]
    fn row_scale(&self, mean_mass: T, m_i: T) -> Option<T> {
        self.0.scale(mean_mass, m_i)
    }
}

/// The spring-electrical attraction: `w * d / k`.
///
/// Fruchterman-Reingold and Yifan Hu both give an edge an attractive force of
/// magnitude `d^2 / k`, which along the unit displacement is a coefficient of
/// `d / k`. The distance is not floored: the coefficient is finite at zero
/// and floors it would only keep a residual attraction alive between nodes
/// that have already met.
#[derive(Clone, Copy, Debug)]
pub struct SpringAttraction<T> {
    /// The natural spring length, `k` for Fruchterman-Reingold and `K` for
    /// Yifan Hu.
    pub k: T,
}

impl<T: Scalar> EdgeLaw<T> for SpringAttraction<T> {
    const NEEDS_DISTANCE: bool = true;

    #[inline(always)]
    fn coef(&self, w: T, d: T) -> T {
        w * d / self.k
    }

    #[inline(always)]
    fn row_scale(&self, _mean_mass: T, _m_i: T) -> Option<T> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_repulsion_laws_differ_in_the_receiving_mass() {
        let fa2 = InverseSquareMass {
            scaling_ratio: 3.0f64,
        };
        let spring = InverseSquare { strength: 3.0f64 };

        assert_eq!(fa2.point_factor(5.0), 15.0);
        assert_eq!(spring.point_factor(5.0), 3.0);
        assert_eq!(fa2.pair_coef(5.0, 2.0, 4.0), 7.5);
        assert_eq!(spring.pair_coef(5.0, 2.0, 4.0), 1.5);

        // With a unit receiving mass the two coincide.
        assert_eq!(
            fa2.pair_coef(1.0, 2.0, 4.0),
            spring.pair_coef(1.0, 2.0, 4.0)
        );
    }

    #[test]
    fn only_the_laws_that_read_a_distance_announce_it() {
        const {
            assert!(!<Fa2Linear as EdgeLaw<f64>>::NEEDS_DISTANCE);
            assert!(<Fa2LinLog as EdgeLaw<f64>>::NEEDS_DISTANCE);
            assert!(<SpringAttraction<f64> as EdgeLaw<f64>>::NEEDS_DISTANCE);
        }
    }

    #[test]
    fn hub_dissuasion_scales_a_row_by_the_mean_over_the_node_mass() {
        let plain = Fa2Linear(DissuadeHubs(false));
        let dissuading = Fa2Linear(DissuadeHubs(true));

        assert_eq!(EdgeLaw::<f64>::row_scale(&plain, 3.0, 1.5), None);
        assert_eq!(EdgeLaw::<f64>::row_scale(&dissuading, 3.0, 1.5), Some(2.0));
    }

    #[test]
    fn the_spring_attraction_vanishes_with_the_distance() {
        let spring = SpringAttraction { k: 2.0f64 };
        assert_eq!(spring.coef(1.0, 0.0), 0.0);
        assert_eq!(spring.coef(3.0, 4.0), 6.0);

        // Lin-log floors the distance because it divides by it; the spring
        // attraction must not, or coincident nodes keep attracting.
        let lin_log = Fa2LinLog(DissuadeHubs(false));
        assert!(EdgeLaw::<f64>::coef(&lin_log, 1.0, 0.0) > 0.0);
    }
}
