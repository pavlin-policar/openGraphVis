//! Force kernels.
//!
//! Every kernel applies its signed contribution into `out`: attraction adds,
//! repulsion and gravity subtract. Running all three over a zeroed buffer
//! yields the full update.
//!
//! Each kernel is an outer loop over output rows with a sequential inner sum in
//! ascending neighbour order. The inner sums may not be reassociated. The
//! repulsion kernels, which dominate the step at `O(n^2)`, distribute their
//! outer loop over the installed rayon pool; attraction runs in `O(nnz)` and
//! gravity in `O(n)`, too little work to repay the fan-out.

mod attraction;
mod dyn_d;
mod gravity;
mod repulsion;

pub use attraction::{attraction_csr, attraction_dense};
pub use dyn_d::{
    attraction_csr_dyn, attraction_dense_dyn, gravity_dyn, repulsion_bh_dyn, repulsion_exact_dyn,
};
pub use gravity::gravity;
pub use repulsion::repulsion_exact;

#[cfg(test)]
pub(crate) mod testutil {
    use approx::relative_eq;

    /// Deterministic xorshift64* generator for test fixtures.
    pub struct Xorshift(u64);

    impl Xorshift {
        pub fn new(seed: u64) -> Self {
            Xorshift(seed | 1)
        }

        pub fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }

        /// Uniform draw from [-1, 1).
        pub fn uniform(&mut self) -> f64 {
            let u = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
            2.0 * u - 1.0
        }
    }

    pub fn assert_rows_close<const D: usize>(got: &[[f64; D]], want: &[[f64; D]], tol: f64) {
        assert_eq!(got.len(), want.len(), "row count");
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            for k in 0..D {
                assert!(
                    relative_eq!(g[k], w[k], epsilon = tol, max_relative = tol),
                    "row {i} component {k}: got {}, want {}",
                    g[k],
                    w[k]
                );
            }
        }
    }
}
