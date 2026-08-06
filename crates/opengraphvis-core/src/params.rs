//! The force models the update step can be asked for.
//!
//! A model names the combination of laws that make up one published
//! algorithm, plus the parameters that algorithm defines. The laws
//! themselves live in [`crate::laws`]; this is the layer that says which of
//! them go together, and it is the only place a new algorithm has to be
//! wired in.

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

/// Which force model an update evaluates.
#[derive(Clone, Copy, Debug)]
pub enum ForceModel<T: Scalar> {
    ForceAtlas2(Fa2Model<T>),
    SpringElectrical(SpringModel<T>),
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
        }
    }
}
