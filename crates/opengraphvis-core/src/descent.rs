//! Per-node terms of the adaptive-speed step.
//!
//! The driver needs three quantities each iteration: how far each node's
//! update swung from the previous one, that swing weighted by the node's mass,
//! and the traction term. Written as NumPy expressions each is a separate pass
//! over the same two `(n, D)` arrays, and the two vector norms alone cost about
//! two thirds of the driver's time. Here they are one pass.
//!
//! The reductions stay in NumPy. This returns the per-node terms rather than
//! their sums, so the driver's `np.sum` sees exactly the values it saw before
//! and its pairwise summation order is untouched.

use crate::scalar::Scalar;

/// Fill the three per-node terms of one descent step.
///
/// * `swing[i]` is `‖previous[i] − update[i]‖`
/// * `swing_term[i]` is `mass[i] · swing[i]`
/// * `traction_term[i]` is `half_mass[i] · ‖previous[i] + update[i]‖`
///
/// `half_mass` is passed in rather than halved here because the driver holds it
/// across iterations; `0.5 · mass` does not change.
///
/// Each output element depends only on its own row, so the loop order is free
/// and the result does not depend on it. It is left sequential: the work is
/// `O(n·D)` with no reduction in it, and the pool this would run on costs more
/// to enter than the loop costs to run.
pub fn descent_terms<T: Scalar, const D: usize>(
    previous: &[[T; D]],
    update: &[[T; D]],
    mass: &[T],
    half_mass: &[T],
    swing: &mut [T],
    swing_term: &mut [T],
    traction_term: &mut [T],
) {
    let n = mass.len();
    assert_eq!(previous.len(), n, "previous must have one row per node");
    assert_eq!(update.len(), n, "update must have one row per node");
    assert_eq!(half_mass.len(), n, "half_mass must have one entry per node");
    assert_eq!(swing.len(), n, "swing must have one entry per node");
    assert_eq!(
        swing_term.len(),
        n,
        "swing_term must have one entry per node"
    );
    assert_eq!(
        traction_term.len(),
        n,
        "traction_term must have one entry per node"
    );

    for i in 0..n {
        let p = &previous[i];
        let u = &update[i];

        // The component sums run in ascending dimension, matching the order
        // NumPy's row-wise norm reduces in, so both norms round as they did.
        let mut diff_sq = T::zero();
        let mut sum_sq = T::zero();
        for d in 0..D {
            let diff = p[d] - u[d];
            diff_sq += diff * diff;
            let sum = p[d] + u[d];
            sum_sq += sum * sum;
        }

        let s = diff_sq.sqrt();
        swing[i] = s;
        swing_term[i] = mass[i] * s;
        traction_term[i] = half_mass[i] * sum_sq.sqrt();
    }
}

/// [`descent_terms`] over a dimension fixed at runtime.
///
/// `previous` and `update` are flat row-major `(n * dim,)` slices. Every
/// arithmetic step, and the ascending order of the two component sums, matches
/// the const-generic original, so for `dim` 1, 2 and 3 both paths produce the
/// same bits.
// The const kernel's seven slices plus the dimension; bundling them into a
// struct would only rename them.
#[allow(clippy::too_many_arguments)]
pub fn descent_terms_dyn<T: Scalar>(
    previous: &[T],
    update: &[T],
    dim: usize,
    mass: &[T],
    half_mass: &[T],
    swing: &mut [T],
    swing_term: &mut [T],
    traction_term: &mut [T],
) {
    let n = mass.len();
    assert!(dim >= 1, "dimension must be positive");
    assert_eq!(
        previous.len(),
        n * dim,
        "previous must hold n * dim coordinates"
    );
    assert_eq!(
        update.len(),
        n * dim,
        "update must hold n * dim coordinates"
    );
    assert_eq!(half_mass.len(), n, "half_mass must have one entry per node");
    assert_eq!(swing.len(), n, "swing must have one entry per node");
    assert_eq!(
        swing_term.len(),
        n,
        "swing_term must have one entry per node"
    );
    assert_eq!(
        traction_term.len(),
        n,
        "traction_term must have one entry per node"
    );

    for (i, (p, u)) in previous
        .chunks_exact(dim)
        .zip(update.chunks_exact(dim))
        .enumerate()
    {
        let mut diff_sq = T::zero();
        let mut sum_sq = T::zero();
        for (&pd, &ud) in p.iter().zip(u) {
            let diff = pd - ud;
            diff_sq += diff * diff;
            let sum = pd + ud;
            sum_sq += sum * sum;
        }

        let s = diff_sq.sqrt();
        swing[i] = s;
        swing_term[i] = mass[i] * s;
        traction_term[i] = half_mass[i] * sum_sq.sqrt();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forces::testutil::Xorshift;

    fn run<const D: usize>(
        previous: &[[f64; D]],
        update: &[[f64; D]],
        mass: &[f64],
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let n = mass.len();
        let half: Vec<f64> = mass.iter().map(|m| 0.5 * m).collect();
        let (mut s, mut st, mut tt) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        descent_terms(previous, update, mass, &half, &mut s, &mut st, &mut tt);
        (s, st, tt)
    }

    #[test]
    fn the_terms_match_their_definitions() {
        let prev = [[3.0f64, 4.0], [-1.0, 2.0]];
        let upd = [[0.0f64, 0.0], [1.0, -2.0]];
        let mass = [2.0f64, 5.0];
        let (s, st, tt) = run(&prev, &upd, &mass);

        // Node 0: difference (3, 4) -> 5; sum (3, 4) -> 5.
        assert_eq!(s[0], 5.0);
        assert_eq!(st[0], 10.0);
        assert_eq!(tt[0], 5.0);
        // Node 1: difference (-2, 4) -> sqrt(20); sum (0, 0) -> 0.
        assert_eq!(s[1], 20.0f64.sqrt());
        assert_eq!(st[1], 5.0 * 20.0f64.sqrt());
        assert_eq!(tt[1], 0.0);
    }

    #[test]
    fn a_zero_previous_update_makes_both_norms_equal() {
        // The first iteration resumes from a zero update, where the swing and
        // the traction norm are the same vector length.
        let prev = [[0.0f64, 0.0], [0.0, 0.0]];
        let upd = [[3.0f64, -4.0], [1.0, 1.0]];
        let mass = [1.0f64, 4.0];
        let (s, _, tt) = run(&prev, &upd, &mass);
        assert_eq!(s[0], 5.0);
        assert_eq!(tt[0], 0.5 * 5.0);
        assert_eq!(s[1], tt[1] / 2.0);
    }

    #[test]
    fn it_works_in_one_and_three_dimensions() {
        let (s, _, _) = run(&[[5.0f64]], &[[1.0]], &[1.0]);
        assert_eq!(s[0], 4.0);
        let (s3, _, _) = run(&[[1.0f64, 2.0, 2.0]], &[[0.0, 0.0, 0.0]], &[1.0]);
        assert_eq!(s3[0], 3.0);
    }

    type Terms = (Vec<f64>, Vec<f64>, Vec<f64>);

    fn run_dyn(previous: &[f64], update: &[f64], dim: usize, mass: &[f64]) -> Terms {
        let n = mass.len();
        let half: Vec<f64> = mass.iter().map(|m| 0.5 * m).collect();
        let (mut s, mut st, mut tt) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        descent_terms_dyn(previous, update, dim, mass, &half, &mut s, &mut st, &mut tt);
        (s, st, tt)
    }

    /// Flat `(n * dim,)` previous and update rows and non-uniform masses.
    fn fixture(n: usize, dim: usize, seed: u64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut rng = Xorshift::new(seed);
        let previous = (0..n * dim).map(|_| 10.0 * rng.uniform()).collect();
        let update = (0..n * dim).map(|_| 10.0 * rng.uniform()).collect();
        let mass = (0..n).map(|_| 1.5 + rng.uniform()).collect();
        (previous, update, mass)
    }

    fn assert_const_and_dyn_agree<const D: usize>() {
        let n = 37;
        let (previous, update, mass) = fixture(n, D, 0x5eed + D as u64);
        let (p, _) = previous.as_chunks::<D>();
        let (u, _) = update.as_chunks::<D>();
        let want = run(p, u, &mass);
        let got = run_dyn(&previous, &update, D, &mass);
        for (name, w, g) in [
            ("swing", &want.0, &got.0),
            ("swing_term", &want.1, &got.1),
            ("traction_term", &want.2, &got.2),
        ] {
            let wb: Vec<u64> = w.iter().map(|x| x.to_bits()).collect();
            let gb: Vec<u64> = g.iter().map(|x| x.to_bits()).collect();
            assert_eq!(wb, gb, "{name} differs between const and dyn at D = {D}");
        }
    }

    #[test]
    fn the_runtime_dimension_twin_is_bit_equal_to_the_const_kernel() {
        assert_const_and_dyn_agree::<1>();
        assert_const_and_dyn_agree::<2>();
        assert_const_and_dyn_agree::<3>();
    }

    #[test]
    fn the_runtime_dimension_twin_matches_the_definitions_beyond_three() {
        // Four components: difference (2, 2, 2, 2) -> 4; sum zero -> 0.
        let (s, st, tt) = run_dyn(&[1.0, 1.0, 1.0, 1.0], &[-1.0; 4], 4, &[3.0]);
        assert_eq!((s[0], st[0], tt[0]), (4.0, 12.0, 0.0));

        // Eight components against a zero update: both norms are sqrt(8).
        let (s, st, tt) = run_dyn(&[1.0; 8], &[0.0; 8], 8, &[2.0]);
        let root8 = 8.0f64.sqrt();
        assert_eq!((s[0], st[0], tt[0]), (root8, 2.0 * root8, root8));

        // Random rows against the norms written out per row.
        for dim in [4, 5, 8] {
            let n = 23;
            let (previous, update, mass) = fixture(n, dim, 0xd1 + dim as u64);
            let (s, st, tt) = run_dyn(&previous, &update, dim, &mass);
            for i in 0..n {
                let row = i * dim..(i + 1) * dim;
                let (p, u) = (&previous[row.clone()], &update[row]);
                let diff: f64 = p.iter().zip(u).map(|(a, b)| (a - b) * (a - b)).sum();
                let sum: f64 = p.iter().zip(u).map(|(a, b)| (a + b) * (a + b)).sum();
                approx::assert_relative_eq!(s[i], diff.sqrt(), max_relative = 1e-15);
                approx::assert_relative_eq!(st[i], mass[i] * diff.sqrt(), max_relative = 1e-15);
                approx::assert_relative_eq!(
                    tt[i],
                    0.5 * mass[i] * sum.sqrt(),
                    max_relative = 1e-15
                );
            }
        }
    }
}
