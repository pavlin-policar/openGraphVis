use num_traits::{Float, FromPrimitive, NumAssignOps};

/// Floating-point scalar the kernels are generic over (f32 or f64).
pub trait Scalar:
    Float + NumAssignOps + FromPrimitive + Send + Sync + Copy + std::fmt::Debug + 'static
{
    /// Pairwise distances are clamped to this floor before any force uses
    /// them, matching the NumPy reference (`np.clip(dists, 0.01, None)`).
    fn dist_floor() -> Self {
        Self::from_f64(0.01).unwrap()
    }

    /// Two points count as coincident for tree insertion only when EVERY
    /// coordinate differs by less than this.
    fn dup_eps() -> Self;
}

impl Scalar for f32 {
    fn dup_eps() -> Self {
        1e-6
    }
}

impl Scalar for f64 {
    fn dup_eps() -> Self {
        1e-9
    }
}

/// Index type of scipy CSR `indptr`/`indices` arrays (int32 or int64,
/// depending on nnz).
pub trait Idx: Copy + Send + Sync + 'static {
    fn as_usize(self) -> usize;
}

impl Idx for i32 {
    fn as_usize(self) -> usize {
        self as usize
    }
}

impl Idx for i64 {
    fn as_usize(self) -> usize {
        self as usize
    }
}
