//! The force models the update step can be asked for.
//!
//! A model names the combination of laws that make up one published
//! algorithm, plus the parameters that algorithm defines. The laws
//! themselves live in [`crate::laws`]; this is the layer that says which of
//! them go together. A new model is added here and dispatched in
//! [`crate::update`].

use crate::scalar::Scalar;

/// ForceAtlas2 (Jacomy et al. 2014).
///
/// `scaling_ratio` scales the repulsion and strong gravity, but not normal
/// gravity; the asymmetry is in the reference implementation and is
/// deliberate.
#[derive(Clone, Copy, Debug)]
pub struct Fa2Model<T: Scalar> {
    pub scaling_ratio: T,
    pub dissuade_hubs: bool,
    pub lin_log: bool,
    pub gravity: T,
    pub strong_gravity: bool,
}

/// The spring-electrical model, shared by Fruchterman-Reingold (1991) and
/// Yifan Hu (2005).
///
/// Hu's paper presents his model as Fruchterman and Reingold's with a
/// strength coefficient added, so the two are one force model differing in
/// how `k` and the repulsion strength are chosen and in which optimizer
/// drives them:
///
/// | | attraction | repulsion |
/// | --- | --- | --- |
/// | Fruchterman-Reingold | `w d / k` | `k^2 / d^2` |
/// | Yifan Hu | `w d / K` | `C K^2 / d^2` |
///
/// There is no gravity: neither algorithm defines one, and a graph laid out
/// under this model is recentred rather than pulled to the origin.
#[derive(Clone, Copy, Debug)]
pub struct SpringModel<T: Scalar> {
    /// The natural spring length.
    pub k: T,
    /// The repulsion coefficient: `k^2` for Fruchterman-Reingold, `C K^2` for
    /// Yifan Hu. Kept separate from `k` rather than derived from it so that
    /// the caller owns the convention.
    pub repulsion_strength: T,
}

/// Noack's `(a, r)` energy model (Noack 2007).
///
/// The family the other models here are members of. Noack writes the energy
///
/// ```text
/// U(a, r) = sum_E w_ij d^a / a  -  sum_ij g_i g_j d^r / r
/// ```
///
/// with `d^0 / 0` read as `ln d`, which differentiates to an attraction of
/// magnitude `w d^(a - 1)` along each edge and a repulsion of magnitude
/// `g_i g_j d^(r - 1)` between every pair. In those exponents ForceAtlas2 is
/// `(2, 0)`, Fruchterman-Reingold and Yifan Hu are `(3, 0)`, and Noack's own
/// LinLog is `(1, 0)`; a finite layout needs `a > r`.
///
/// `g` is the node weight the kernels call mass, so whether the repulsion
/// sees hubs is a question about the masses handed in and not about this
/// model. There is no gravity: Noack defines none.
#[derive(Clone, Copy, Debug)]
pub struct NoackModel<T: Scalar> {
    /// The attraction's energy exponent.
    pub a: T,
    /// The repulsion's energy exponent.
    pub r: T,
    /// The coefficient the repulsion's power is scaled by.
    pub repulsion_strength: T,
    /// The distance nodes closer than this are treated as being apart.
    ///
    /// Unlike the published models, which keep [`Scalar::dist_floor`], this
    /// one exposes it: at a negative `r` the repulsion between two nodes a
    /// floor apart is what every closer pair feels too, so the floor stops
    /// being a guard against division and becomes part of the model.
    pub dist_floor: T,
}

/// t-FDP (Zhong et al. 2023) under an additive node weight, the model
/// SNAP-tFDP (Chen et al.) lays out.
///
/// An attraction of coefficient `w alpha (1 + beta / (1 + d^2))` along each
/// edge and a repulsion of coefficient `strength (m_i + m_j) / (1 + d^2)^2`
/// between every pair. SNAP-tFDP's linearly normalised degree weight is the
/// masses `d / (2 (|V| - 1))`; the masses are the caller's, as for every
/// model. The weight is a sum, so there is no Barnes-Hut repulsion: see
/// [`TRepulsion`](crate::laws::TRepulsion).
#[derive(Clone, Copy, Debug)]
pub struct TFdpModel<T: Scalar> {
    pub alpha: T,
    pub beta: T,
    pub repulsion_strength: T,
}

/// Which force model an update evaluates.
#[derive(Clone, Copy, Debug)]
pub enum ForceModel<T: Scalar> {
    ForceAtlas2(Fa2Model<T>),
    SpringElectrical(SpringModel<T>),
    Noack(NoackModel<T>),
    TFdp(TFdpModel<T>),
}

/// Which negatives a sampled repulsion draws; see [`crate::sampling`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SamplerKind {
    /// Over the whole graph, weighted by inverse probability.
    Uniform,
    /// From a window of `range` nodes around each node along `direction`,
    /// each draw carrying `scale` times a uniform draw's weight. `direction`
    /// has one entry per layout dimension.
    Projection {
        range: usize,
        scale: f64,
        direction: [f64; MAX_SAMPLING_DIM],
    },
}

/// The most layout dimensions a projection direction can carry.
pub const MAX_SAMPLING_DIM: usize = 16;

/// A negative-sampling repulsion in place of the exact or Barnes-Hut one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    pub kind: SamplerKind,
    /// Negatives drawn per stored edge.
    pub negatives_per_edge: usize,
    pub seed: u64,
    /// Which iteration this update is, so that every iteration draws afresh
    /// and a run in stages draws what one run would.
    pub iteration: u64,
}

/// Everything one update step needs that is not the graph itself.
#[derive(Clone, Copy, Debug)]
pub struct ForceParams<T: Scalar> {
    pub model: ForceModel<T>,
    pub use_bh: bool,
    pub theta: T,
    /// Worker threads the repulsion kernels spread their rows over; 0 means
    /// one per core. The output is bit-identical for every value.
    pub n_jobs: usize,
    /// A sampled repulsion, which replaces the exact one. Asking for this and
    /// for Barnes-Hut at once is an error.
    pub sampling: Option<Sampling>,
}

impl<T: Scalar> ForceParams<T> {
    /// A ForceAtlas2 model with everything else left at exact repulsion on
    /// one thread.
    pub fn force_atlas2(model: Fa2Model<T>) -> Self {
        Self {
            model: ForceModel::ForceAtlas2(model),
            use_bh: false,
            theta: T::from_f64(0.5).unwrap(),
            n_jobs: 1,
            sampling: None,
        }
    }

    /// The ForceAtlas2 model these parameters carry, if they carry one.
    ///
    /// Mostly useful for varying one field of an existing set: the model is
    /// an enum, and functional update syntax does not reach through one.
    pub fn as_fa2(&self) -> Option<Fa2Model<T>> {
        match self.model {
            ForceModel::ForceAtlas2(m) => Some(m),
            _ => None,
        }
    }

    /// The spring-electrical model these parameters carry, if they carry one.
    pub fn as_spring(&self) -> Option<SpringModel<T>> {
        match self.model {
            ForceModel::SpringElectrical(m) => Some(m),
            _ => None,
        }
    }

    /// A spring-electrical model, likewise.
    pub fn spring_electrical(model: SpringModel<T>) -> Self {
        Self {
            model: ForceModel::SpringElectrical(model),
            use_bh: false,
            theta: T::from_f64(0.5).unwrap(),
            n_jobs: 1,
            sampling: None,
        }
    }
}
