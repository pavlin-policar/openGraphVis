use crate::scalar::Scalar;

/// Subtract the pull towards the origin from `out`.
///
/// Strong gravity carries `scaling_ratio` and normal gravity does not; the
/// asymmetry is part of the force model.
pub fn gravity<T: Scalar, const D: usize>(
    pos: &[[T; D]],
    mass: &[T],
    scaling_ratio: T,
    gravity: T,
    strong: bool,
    out: &mut [[T; D]],
) {
    let n = pos.len();
    assert_eq!(mass.len(), n, "mass length must match node count");
    assert_eq!(out.len(), n, "out length must match node count");

    let floor = T::dist_floor();

    for i in 0..n {
        let xi = pos[i];

        let coef = if strong {
            scaling_ratio * gravity * mass[i]
        } else {
            let mut norm2 = T::zero();
            for xk in xi {
                norm2 += xk * xk;
            }
            let norm = norm2.sqrt().max(floor);
            gravity * mass[i] / norm
        };

        for k in 0..D {
            out[i][k] -= coef * xi[k];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forces::testutil::assert_rows_close;

    #[test]
    fn normal_gravity_2d() {
        // norm = 5, coef = 0.5 * 2 / 5 = 0.2 -> out = -(0.6, 0.8).
        let pos = [[3.0f64, 4.0]];
        let mass = [2.0f64];
        let mut out = [[0.0f64; 2]; 1];
        gravity(&pos, &mass, 3.0, 0.5, false, &mut out);

        assert_rows_close(&out, &[[-0.6, -0.8]], 1e-15);
    }

    #[test]
    fn strong_gravity_carries_scaling_ratio() {
        // coef = 3 * 0.5 * 2 = 3 -> out = -(9, 12).
        let pos = [[3.0f64, 4.0]];
        let mass = [2.0f64];
        let mut out = [[0.0f64; 2]; 1];
        gravity(&pos, &mass, 3.0, 0.5, true, &mut out);

        assert_rows_close(&out, &[[-9.0, -12.0]], 1e-15);
    }

    #[test]
    fn node_at_origin_feels_nothing() {
        // The clamped norm keeps the coefficient finite and the position is
        // zero, so both modes leave the row untouched.
        let pos = [[0.0f64, 0.0]];
        let mass = [2.0f64];

        for &strong in &[false, true] {
            let mut out = [[0.0f64; 2]; 1];
            gravity(&pos, &mass, 3.0, 0.5, strong, &mut out);
            assert_rows_close(&out, &[[0.0, 0.0]], 1e-300);
        }
    }

    #[test]
    fn inside_the_distance_floor_the_norm_is_clamped() {
        // norm 0.001 clamps to 0.01: coef = 0.5 * 2 / 0.01 = 100.
        let pos = [[0.001f64, 0.0]];
        let mass = [2.0f64];
        let mut out = [[0.0f64; 2]; 1];
        gravity(&pos, &mass, 3.0, 0.5, false, &mut out);

        assert_rows_close(&out, &[[-0.1, 0.0]], 1e-14);
    }

    #[test]
    fn one_and_three_dimensions() {
        // 1D at x = -4, mass 3, g = 2: coef = 2*3/4 = 1.5 -> out = 6.
        let mut out1 = [[0.0f64]; 1];
        gravity(&[[-4.0f64]], &[3.0], 1.0, 2.0, false, &mut out1);
        assert_rows_close(&out1, &[[6.0]], 1e-15);

        // 3D at (1,2,2), norm 3, mass 3, g = 2: coef = 2 -> out = -(2,4,4).
        let mut out3 = [[0.0f64; 3]; 1];
        gravity(&[[1.0f64, 2.0, 2.0]], &[3.0], 1.0, 2.0, false, &mut out3);
        assert_rows_close(&out3, &[[-2.0, -4.0, -4.0]], 1e-15);
    }

    #[test]
    fn accumulates_into_existing_values() {
        let pos = [[3.0f64, 4.0]];
        let mass = [2.0f64];
        let mut out = [[1.0f64, 1.0]];
        gravity(&pos, &mass, 3.0, 0.5, false, &mut out);

        assert_rows_close(&out, &[[0.4, 0.2]], 1e-15);
    }

    #[test]
    fn f32_smoke() {
        let pos = [[3.0f32, 4.0]];
        let mass = [2.0f32];
        let mut out = [[0.0f32; 2]; 1];
        gravity(&pos, &mass, 3.0, 0.5, false, &mut out);

        assert!((out[0][0] + 0.6).abs() < 1e-4 * 0.6);
        assert!((out[0][1] + 0.8).abs() < 1e-4 * 0.8);
    }
}
