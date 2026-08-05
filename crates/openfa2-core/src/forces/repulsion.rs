use rayon::prelude::*;

use crate::laws::RepulsionLaw;
use crate::scalar::Scalar;

/// Subtract the exact all-pairs repulsion from `out`.
///
/// Row `i` accumulates `sum_{j != i} law.pair_coef(m_i, m_j, d^2) * (x_j - x_i)`
/// with `d` the clamped pairwise distance, and the result is subtracted, so the
/// applied force points away from every other node.
///
/// Rows are spread over the installed rayon pool, one task owning each row
/// outright. The inner sum runs sequentially in ascending `j`; the
/// accumulation order is part of the contract with the NumPy reference and is
/// unaffected by the pool's width.
pub fn repulsion_exact<T: Scalar, K: RepulsionLaw<T>, const D: usize>(
    pos: &[[T; D]],
    mass: &[T],
    law: K,
    out: &mut [[T; D]],
) {
    let n = pos.len();
    assert_eq!(mass.len(), n, "mass length must match node count");
    assert_eq!(out.len(), n, "out length must match node count");

    let floor = T::dist_floor();

    out.par_iter_mut().enumerate().for_each(|(i, out_i)| {
        let xi = pos[i];
        let mi = mass[i];
        let mut acc = [T::zero(); D];

        for j in 0..n {
            if j == i {
                continue;
            }
            let xj = pos[j];

            let mut delta = [T::zero(); D];
            let mut d2 = T::zero();
            for k in 0..D {
                let dk = xj[k] - xi[k];
                delta[k] = dk;
                d2 += dk * dk;
            }

            // sqrt first, then clamp: the floor applies to the distance, never
            // to its square and never to the delta vector.
            let d = d2.sqrt().max(floor);
            let coef = law.pair_coef(mi, mass[j], d * d);

            for k in 0..D {
                acc[k] += coef * delta[k];
            }
        }

        for k in 0..D {
            out_i[k] -= acc[k];
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forces::testutil::{assert_rows_close, Xorshift};
    use crate::laws::InverseSquareMass;

    /// The ForceAtlas2 law, which every case here was written against.
    fn fa2<T: Scalar>(scaling_ratio: T) -> InverseSquareMass<T> {
        InverseSquareMass { scaling_ratio }
    }

    #[test]
    fn two_points_2d() {
        // pos (0,0) and (3,4): d = 5, coef = s*m_j*m_i/d^2.
        // i=0: 5*3*2/25 = 1.2 -> acc = (3.6, 4.8), out = (-3.6, -4.8).
        let pos = [[0.0f64, 0.0], [3.0, 4.0]];
        let mass = [2.0f64, 3.0];
        let mut out = [[0.0f64; 2]; 2];
        repulsion_exact(&pos, &mass, fa2(5.0), &mut out);

        assert_rows_close(&out, &[[-3.6, -4.8], [3.6, 4.8]], 1e-15);
    }

    #[test]
    fn three_points_2d() {
        // pos (0,0), (1,0), (0,2); mass 1, 2, 3; s = 2.
        // i=0: j=1 coef 2*2*1/1   = 4   -> (4, 0)
        //      j=2 coef 2*3*1/4   = 1.5 -> (0, 3)      out = (-4, -3)
        // i=1: j=0 coef 2*1*2/1   = 4   -> (-4, 0)
        //      j=2 coef 2*3*2/5   = 2.4 -> (-2.4, 4.8) out = (6.4, -4.8)
        // i=2: j=0 coef 2*1*3/4   = 1.5 -> (0, -3)
        //      j=1 coef 2*2*3/5   = 2.4 -> (2.4, -4.8) out = (-2.4, 7.8)
        let pos = [[0.0f64, 0.0], [1.0, 0.0], [0.0, 2.0]];
        let mass = [1.0f64, 2.0, 3.0];
        let mut out = [[0.0f64; 2]; 3];
        repulsion_exact(&pos, &mass, fa2(2.0), &mut out);

        assert_rows_close(&out, &[[-4.0, -3.0], [6.4, -4.8], [-2.4, 7.8]], 1e-15);
    }

    #[test]
    fn one_dimension() {
        // pos 0 and 2 on a line; mass 3, 5; s = 4.
        // coef = 4*5*3/4 = 15, delta = 2 -> acc = 30, out[0] = -30.
        let pos = [[0.0f64], [2.0]];
        let mass = [3.0f64, 5.0];
        let mut out = [[0.0f64]; 2];
        repulsion_exact(&pos, &mass, fa2(4.0), &mut out);

        assert_rows_close(&out, &[[-30.0], [30.0]], 1e-15);
    }

    #[test]
    fn three_dimensions() {
        // pos (0,0,0) and (1,2,2): d = 3, mass 2, 4, s = 9.
        // coef = 9*4*2/9 = 8 -> acc = (8, 16, 16).
        let pos = [[0.0f64, 0.0, 0.0], [1.0, 2.0, 2.0]];
        let mass = [2.0f64, 4.0];
        let mut out = [[0.0f64; 3]; 2];
        repulsion_exact(&pos, &mass, fa2(9.0), &mut out);

        assert_rows_close(&out, &[[-8.0, -16.0, -16.0], [8.0, 16.0, 16.0]], 1e-15);
    }

    #[test]
    fn distance_below_floor_uses_clamped_denominator() {
        // Separation 0.001 is below the 0.01 floor, so the denominator freezes
        // at 0.01^2 while the delta stays at its true length: the force is
        // linear in the separation inside the floor.
        let mass = [2.0f64, 3.0];
        let s = 5.0f64;

        let mut near = [[0.0f64; 2]; 2];
        repulsion_exact(&[[0.0, 0.0], [0.001, 0.0]], &mass, fa2(s), &mut near);

        let mut at_floor = [[0.0f64; 2]; 2];
        repulsion_exact(&[[0.0, 0.0], [0.01, 0.0]], &mass, fa2(s), &mut at_floor);

        // s*m*m/0.0001 * 0.001 = 5*6*10 = 300; at the floor it is 3000.
        assert_rows_close(&near, &[[-300.0, 0.0], [300.0, 0.0]], 1e-13);
        assert_rows_close(&at_floor, &[[-3000.0, 0.0], [3000.0, 0.0]], 1e-13);

        // Unclamped, the 0.001 pair would give s*m*m/1e-6 * 0.001 = 30000.
        assert!(near[1][0] < 3.0e4 * 0.5);
    }

    #[test]
    fn coincident_points_get_zero_repulsion() {
        let pos = [[1.5f64, -2.0], [1.5, -2.0]];
        let mass = [2.0f64, 3.0];
        let mut out = [[0.0f64; 2]; 2];
        repulsion_exact(&pos, &mass, fa2(5.0), &mut out);

        assert_rows_close(&out, &[[0.0, 0.0], [0.0, 0.0]], 1e-300);
    }

    #[test]
    fn linear_in_scaling_ratio() {
        let mut rng = Xorshift::new(0x5eed_1234);
        let pos: Vec<[f64; 2]> = (0..9).map(|_| [rng.uniform(), rng.uniform()]).collect();
        let mass: Vec<f64> = (0..9).map(|_| 0.5 + rng.uniform().abs()).collect();

        let mut one = vec![[0.0f64; 2]; 9];
        repulsion_exact(&pos, &mass, fa2(1.0), &mut one);
        let mut seven = vec![[0.0f64; 2]; 9];
        repulsion_exact(&pos, &mass, fa2(7.0), &mut seven);

        let scaled: Vec<[f64; 2]> = one.iter().map(|r| [r[0] * 7.0, r[1] * 7.0]).collect();
        assert_rows_close(&seven, &scaled, 1e-13);
    }

    #[test]
    fn f32_smoke() {
        let pos = [[0.0f32, 0.0], [3.0, 4.0]];
        let mass = [2.0f32, 3.0];
        let mut out = [[0.0f32; 2]; 2];
        repulsion_exact(&pos, &mass, fa2(5.0), &mut out);

        assert!((out[0][0] + 3.6).abs() < 1e-4 * 3.6);
        assert!((out[0][1] + 4.8).abs() < 1e-4 * 4.8);
    }
}
