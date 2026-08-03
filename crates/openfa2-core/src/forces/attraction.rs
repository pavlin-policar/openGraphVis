use crate::scalar::{Idx, Scalar};

/// Summed attraction of one node over its neighbours, in the order the
/// iterator yields them.
///
/// A self-loop yields a zero delta and therefore contributes nothing, in both
/// plain and lin-log mode.
fn attraction_row<T, It, const D: usize>(
    pos: &[[T; D]],
    i: usize,
    neighbors: It,
    lin_log: bool,
) -> [T; D]
where
    T: Scalar,
    It: Iterator<Item = (usize, T)>,
{
    let xi = pos[i];
    let floor = T::dist_floor();
    let mut acc = [T::zero(); D];

    for (j, w) in neighbors {
        let xj = pos[j];

        let mut delta = [T::zero(); D];
        for k in 0..D {
            delta[k] = xj[k] - xi[k];
        }

        let coef = if lin_log {
            let mut d2 = T::zero();
            for dk in delta {
                d2 += dk * dk;
            }
            // The edge weight multiplies log1p(d); the distance inside the
            // logarithm is unweighted.
            let d = d2.sqrt().max(floor);
            w * (d.ln_1p() / d)
        } else {
            w
        };

        for k in 0..D {
            acc[k] += coef * delta[k];
        }
    }

    acc
}

/// Scale a finished attraction row by `mean_mass / m_i`.
///
/// The compensation applies to the summed vector, not to individual terms.
fn dissuade<T: Scalar, const D: usize>(acc: &mut [T; D], mean_mass: T, mi: T) {
    let scale = mean_mass / mi;
    for a in acc.iter_mut() {
        *a *= scale;
    }
}

/// Add the attraction of a CSR adjacency into `out`.
///
/// The adjacency must be symmetric; that is an API contract, not something the
/// kernel checks.
// The parameter list mirrors the force model; bundling it into a struct would
// only move the same fields behind another name.
#[allow(clippy::too_many_arguments)]
pub fn attraction_csr<T: Scalar, I: Idx, const D: usize>(
    indptr: &[I],
    indices: &[I],
    data: &[T],
    pos: &[[T; D]],
    mass: &[T],
    mean_mass: T,
    lin_log: bool,
    dissuade_hubs: bool,
    out: &mut [[T; D]],
) {
    let n = pos.len();
    assert_eq!(mass.len(), n, "mass length must match node count");
    assert_eq!(out.len(), n, "out length must match node count");
    assert_eq!(indptr.len(), n + 1, "indptr length must be n + 1");
    assert_eq!(
        indices.len(),
        data.len(),
        "indices and data must be equal length"
    );

    for i in 0..n {
        let start = indptr[i].as_usize();
        let end = indptr[i + 1].as_usize();
        let neighbors = indices[start..end]
            .iter()
            .zip(data[start..end].iter())
            .map(|(j, w)| (j.as_usize(), *w));

        let mut acc = attraction_row(pos, i, neighbors, lin_log);
        if dissuade_hubs {
            dissuade(&mut acc, mean_mass, mass[i]);
        }
        for k in 0..D {
            out[i][k] += acc[k];
        }
    }
}

/// Add the attraction of a row-major dense `n x n` adjacency into `out`.
///
/// The adjacency must be symmetric; that is an API contract, not something the
/// kernel checks.
#[allow(clippy::too_many_arguments)]
pub fn attraction_dense<T: Scalar, const D: usize>(
    adj: &[T],
    pos: &[[T; D]],
    mass: &[T],
    mean_mass: T,
    lin_log: bool,
    dissuade_hubs: bool,
    out: &mut [[T; D]],
) {
    let n = pos.len();
    assert_eq!(mass.len(), n, "mass length must match node count");
    assert_eq!(out.len(), n, "out length must match node count");
    assert_eq!(adj.len(), n * n, "dense adjacency must be n x n");

    for i in 0..n {
        let row = &adj[i * n..(i + 1) * n];
        let neighbors = row.iter().enumerate().map(|(j, w)| (j, *w));

        let mut acc = attraction_row(pos, i, neighbors, lin_log);
        if dissuade_hubs {
            dissuade(&mut acc, mean_mass, mass[i]);
        }
        for k in 0..D {
            out[i][k] += acc[k];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forces::testutil::{assert_rows_close, Xorshift};

    /// Two nodes joined by one weighted edge, in CSR form.
    fn two_node_csr() -> (Vec<i32>, Vec<i32>, Vec<f64>) {
        (vec![0, 1, 2], vec![1, 0], vec![0.5, 0.5])
    }

    #[test]
    fn plain_two_points() {
        // w = 0.5, delta from 0 to 1 is (3, 4) -> out[0] = (1.5, 2.0).
        let (indptr, indices, data) = two_node_csr();
        let pos = [[0.0f64, 0.0], [3.0, 4.0]];
        let mass = [2.0f64, 8.0];
        let mut out = [[0.0f64; 2]; 2];
        attraction_csr(
            &indptr, &indices, &data, &pos, &mass, 5.0, false, false, &mut out,
        );

        assert_rows_close(&out, &[[1.5, 2.0], [-1.5, -2.0]], 1e-15);
    }

    #[test]
    fn lin_log_two_points() {
        // d = 5, coef = 0.5 * ln(6)/5 = 0.1 * ln(6).
        let (indptr, indices, data) = two_node_csr();
        let pos = [[0.0f64, 0.0], [3.0, 4.0]];
        let mass = [2.0f64, 8.0];
        let mut out = [[0.0f64; 2]; 2];
        attraction_csr(
            &indptr, &indices, &data, &pos, &mass, 5.0, true, false, &mut out,
        );

        let c = 0.1 * 6.0f64.ln();
        assert_rows_close(&out, &[[3.0 * c, 4.0 * c], [-3.0 * c, -4.0 * c]], 1e-14);
    }

    #[test]
    fn dissuade_hubs_scales_the_summed_row() {
        // mean mass = 5; row 0 by 5/2 = 2.5, row 1 by 5/8 = 0.625.
        let (indptr, indices, data) = two_node_csr();
        let pos = [[0.0f64, 0.0], [3.0, 4.0]];
        let mass = [2.0f64, 8.0];
        let mut out = [[0.0f64; 2]; 2];
        attraction_csr(
            &indptr, &indices, &data, &pos, &mass, 5.0, false, true, &mut out,
        );

        assert_rows_close(&out, &[[3.75, 5.0], [-0.9375, -1.25]], 1e-15);
    }

    #[test]
    fn three_points_2d() {
        // Path 0-1-2 with weights w01 = 2, w12 = 0.25.
        // pos (0,0), (1,0), (1,3).
        // i=0: 2*(1,0)                     = (2, 0)
        // i=1: 2*(-1,0) + 0.25*(0,3)       = (-2, 0.75)
        // i=2: 0.25*(0,-3)                 = (0, -0.75)
        let indptr = vec![0i32, 1, 3, 4];
        let indices = vec![1i32, 0, 2, 1];
        let data = vec![2.0f64, 2.0, 0.25, 0.25];
        let pos = [[0.0f64, 0.0], [1.0, 0.0], [1.0, 3.0]];
        let mass = [1.5f64, 2.5, 3.5];
        let mut out = [[0.0f64; 2]; 3];
        attraction_csr(
            &indptr, &indices, &data, &pos, &mass, 2.5, false, false, &mut out,
        );

        assert_rows_close(&out, &[[2.0, 0.0], [-2.0, 0.75], [0.0, -0.75]], 1e-15);
    }

    #[test]
    fn self_loop_contributes_nothing() {
        // Node 0 carries a self-loop of weight 3 on top of the 0-1 edge.
        let indptr = vec![0i32, 2, 3];
        let indices = vec![0i32, 1, 0];
        let data = vec![3.0f64, 0.5, 0.5];
        let pos = [[0.0f64, 0.0], [3.0, 4.0]];
        let mass = [2.0f64, 8.0];

        let mut with_loop = [[0.0f64; 2]; 2];
        attraction_csr(
            &indptr,
            &indices,
            &data,
            &pos,
            &mass,
            5.0,
            true,
            false,
            &mut with_loop,
        );

        let (p, i, d) = two_node_csr();
        let mut without_loop = [[0.0f64; 2]; 2];
        attraction_csr(&p, &i, &d, &pos, &mass, 5.0, true, false, &mut without_loop);

        assert_rows_close(&with_loop, &without_loop, 1e-15);
    }

    #[test]
    fn csr_matches_dense() {
        // Triangle 0-1-2 with weights w01 = 2, w02 = 0.25, w12 = 1.75.
        let indptr = vec![0i64, 2, 4, 6];
        let indices = vec![1i64, 2, 0, 2, 0, 1];
        let data = vec![2.0f64, 0.25, 2.0, 1.75, 0.25, 1.75];
        #[rustfmt::skip]
        let dense = vec![
            0.0f64, 2.0,  0.25,
            2.0,    0.0,  1.75,
            0.25,   1.75, 0.0,
        ];
        let pos = [[0.0f64, 0.5], [1.0, -2.0], [-3.0, 4.0]];
        let mass = [1.5f64, 2.5, 3.5];
        let mean = (1.5 + 2.5 + 3.5) / 3.0;

        for &lin_log in &[false, true] {
            for &hubs in &[false, true] {
                let mut a = [[0.0f64; 2]; 3];
                attraction_csr(
                    &indptr, &indices, &data, &pos, &mass, mean, lin_log, hubs, &mut a,
                );
                let mut b = [[0.0f64; 2]; 3];
                attraction_dense(&dense, &pos, &mass, mean, lin_log, hubs, &mut b);

                assert_rows_close(&a, &b, 1e-15);
            }
        }
    }

    #[test]
    fn one_and_three_dimensions() {
        let (indptr, indices, data) = two_node_csr();
        let mass = [2.0f64, 8.0];

        // 1D: delta = 4, w = 0.5 -> 2.0.
        let mut out1 = [[0.0f64]; 2];
        attraction_csr(
            &indptr,
            &indices,
            &data,
            &[[1.0f64], [5.0]],
            &mass,
            5.0,
            false,
            false,
            &mut out1,
        );
        assert_rows_close(&out1, &[[2.0], [-2.0]], 1e-15);

        // 3D lin-log: d = 3, coef = 0.5 * ln(4)/3.
        let mut out3 = [[0.0f64; 3]; 2];
        attraction_csr(
            &indptr,
            &indices,
            &data,
            &[[0.0f64, 0.0, 0.0], [1.0, 2.0, 2.0]],
            &mass,
            5.0,
            true,
            false,
            &mut out3,
        );
        let c = 0.5 * 4.0f64.ln() / 3.0;
        assert_rows_close(
            &out3,
            &[[c, 2.0 * c, 2.0 * c], [-c, -2.0 * c, -2.0 * c]],
            1e-14,
        );
    }

    #[test]
    fn dense_random_graph_is_symmetric_in_total() {
        // Without hub dissuasion every edge term appears twice with opposite
        // sign, so the rows of the result cancel.
        let mut rng = Xorshift::new(0xabc_def1);
        let n = 7;
        let pos: Vec<[f64; 3]> = (0..n)
            .map(|_| [rng.uniform(), rng.uniform(), rng.uniform()])
            .collect();
        let mass: Vec<f64> = (0..n).map(|_| 0.5 + rng.uniform().abs()).collect();

        let mut dense = vec![0.0f64; n * n];
        for i in 0..n {
            for j in (i + 1)..n {
                let w = 0.25 + rng.uniform().abs();
                dense[i * n + j] = w;
                dense[j * n + i] = w;
            }
        }

        let mut out = vec![[0.0f64; 3]; n];
        attraction_dense(&dense, &pos, &mass, 1.0, true, false, &mut out);

        let mut total = [0.0f64; 3];
        let mut scale = 0.0f64;
        for row in &out {
            for k in 0..3 {
                total[k] += row[k];
                scale += row[k].abs();
            }
        }
        for t in total {
            assert!(t.abs() <= 1e-12 * scale, "residual {t} vs scale {scale}");
        }
    }

    #[test]
    fn f32_smoke() {
        let indptr = [0i32, 1, 2];
        let indices = [1i32, 0];
        let data = [0.5f32, 0.5];
        let pos = [[0.0f32, 0.0], [3.0, 4.0]];
        let mass = [2.0f32, 8.0];
        let mut out = [[0.0f32; 2]; 2];
        attraction_csr(
            &indptr, &indices, &data, &pos, &mass, 5.0, true, true, &mut out,
        );

        let c = 0.1 * 6.0f32.ln();
        let want = 3.0 * c * 2.5;
        assert!((out[0][0] - want).abs() < 1e-4 * want);
    }
}
