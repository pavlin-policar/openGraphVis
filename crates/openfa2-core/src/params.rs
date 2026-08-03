use crate::scalar::Scalar;

/// Force-model parameters, mirroring the Python-side keyword arguments.
#[derive(Clone, Copy, Debug)]
pub struct ForceParams<T: Scalar> {
    pub scaling_ratio: T,
    pub dissuade_hubs: bool,
    pub gravity: T,
    pub strong_gravity: bool,
    pub lin_log: bool,
    pub use_bh: bool,
    pub theta: T,
    /// Worker threads the repulsion kernels spread their rows over; 0 means
    /// one per core. The output is bit-identical for every value.
    pub n_jobs: usize,
}
