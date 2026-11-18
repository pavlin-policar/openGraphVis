//! Force kernels over a dimension fixed at runtime.
//!
//! Twins of the `const D` kernels, reading and writing flat row-major
//! `(n * dim,)` slices. Every arithmetic step, and above all the order of the
//! inner sums, matches the const-generic original, so both paths round
//! identically.

use rayon::prelude::*;

use crate::bh::GROUP;
use crate::laws::{EdgeLaw, PairLaw, RepulsionLaw};
use crate::scalar::{Idx, Scalar};
use crate::tree_dyn::BhTreeDyn;

/// Subtract the exact all-pairs repulsion from `out`.
///
/// Rows are spread over the installed rayon pool as `dim`-wide chunks of
/// `out`, one task owning each chunk outright, with per-task scratch vectors.
/// The inner sum runs sequentially in ascending `j`; the accumulation order is
/// part of the contract with the NumPy reference and is unaffected by the
/// pool's width.
pub fn repulsion_exact_dyn<T: Scalar, K: PairLaw<T>>(
    pos: &[T],
    dim: usize,
    mass: &[T],
    law: K,
    out: &mut [T],
) {
    let n = mass.len();
    assert_eq!(pos.len(), n * dim, "pos must hold n * dim coordinates");
    assert_eq!(out.len(), n * dim, "out must hold n * dim coordinates");

    let floor = law.floor();

    out.par_chunks_mut(dim).enumerate().for_each_init(
        || (vec![T::zero(); dim], vec![T::zero(); dim]),
        |(delta, acc), (i, out_i)| {
            let ib = i * dim;
            let mi = mass[i];
            acc.fill(T::zero());

            for (j, mj) in mass.iter().enumerate() {
                if j == i {
                    continue;
                }
                let jb = j * dim;

                let mut d2 = T::zero();
                for (k, dk) in delta.iter_mut().enumerate() {
                    *dk = pos[jb + k] - pos[ib + k];
                    d2 += *dk * *dk;
                }

                // sqrt first, then clamp: the floor applies to the distance,
                // never to its square and never to the delta vector.
                let d = d2.sqrt().max(floor);
                let coef = law.pair_coef(mi, *mj, d * d);

                for (a, dk) in acc.iter_mut().zip(delta.iter()) {
                    *a += coef * *dk;
                }
            }

            for (k, a) in acc.iter().enumerate() {
                out_i[k] -= *a;
            }
        },
    );
}

/// Summed attraction of one node over its neighbours, in the order the
/// iterator yields them, left in `acc`.
///
/// A self-loop yields a zero delta and therefore contributes nothing, under
/// every law.
fn attraction_row_dyn<T, K, It>(
    pos: &[T],
    dim: usize,
    i: usize,
    neighbors: It,
    law: &K,
    delta: &mut [T],
    acc: &mut [T],
) where
    T: Scalar,
    K: EdgeLaw<T>,
    It: Iterator<Item = (usize, T)>,
{
    let ib = i * dim;
    acc.fill(T::zero());

    for (j, w) in neighbors {
        let jb = j * dim;
        for (k, dk) in delta.iter_mut().enumerate() {
            *dk = pos[jb + k] - pos[ib + k];
        }

        let coef = if K::NEEDS_DISTANCE {
            let mut d2 = T::zero();
            for dk in delta.iter() {
                d2 += *dk * *dk;
            }
            law.coef(w, d2.sqrt())
        } else {
            law.coef(w, T::zero())
        };

        for (a, dk) in acc.iter_mut().zip(delta.iter()) {
            *a += coef * *dk;
        }
    }
}

/// Scale a finished attraction row.
///
/// The compensation applies to the summed vector, not to individual terms.
fn apply_row_scale<T: Scalar>(acc: &mut [T], scale: T) {
    for a in acc.iter_mut() {
        *a *= scale;
    }
}

/// Add the attraction of a CSR adjacency into `out`.
///
/// The adjacency must be symmetric; that is an API contract, not something the
/// kernel checks.
#[allow(clippy::too_many_arguments)]
pub fn attraction_csr_dyn<T: Scalar, I: Idx, K: EdgeLaw<T>>(
    indptr: &[I],
    indices: &[I],
    data: &[T],
    pos: &[T],
    dim: usize,
    mass: &[T],
    mean_mass: T,
    law: K,
    out: &mut [T],
) {
    let n = mass.len();
    assert_eq!(pos.len(), n * dim, "pos must hold n * dim coordinates");
    assert_eq!(out.len(), n * dim, "out must hold n * dim coordinates");
    assert_eq!(indptr.len(), n + 1, "indptr length must be n + 1");
    assert_eq!(
        indices.len(),
        data.len(),
        "indices and data must be equal length"
    );

    let mut delta = vec![T::zero(); dim];
    let mut acc = vec![T::zero(); dim];

    for i in 0..n {
        let start = indptr[i].as_usize();
        let end = indptr[i + 1].as_usize();
        let neighbors = indices[start..end]
            .iter()
            .zip(data[start..end].iter())
            .map(|(j, w)| (j.as_usize(), *w));

        attraction_row_dyn(pos, dim, i, neighbors, &law, &mut delta, &mut acc);
        if let Some(scale) = law.row_scale(mean_mass, mass[i]) {
            apply_row_scale(&mut acc, scale);
        }
        for (k, a) in acc.iter().enumerate() {
            out[i * dim + k] += *a;
        }
    }
}

/// Add the attraction of a row-major dense `n x n` adjacency into `out`.
///
/// The adjacency must be symmetric; that is an API contract, not something the
/// kernel checks.
pub fn attraction_dense_dyn<T: Scalar, K: EdgeLaw<T>>(
    adj: &[T],
    pos: &[T],
    dim: usize,
    mass: &[T],
    mean_mass: T,
    law: K,
    out: &mut [T],
) {
    let n = mass.len();
    assert_eq!(pos.len(), n * dim, "pos must hold n * dim coordinates");
    assert_eq!(out.len(), n * dim, "out must hold n * dim coordinates");
    assert_eq!(adj.len(), n * n, "dense adjacency must be n x n");

    let mut delta = vec![T::zero(); dim];
    let mut acc = vec![T::zero(); dim];

    for i in 0..n {
        let row = &adj[i * n..(i + 1) * n];
        let neighbors = row.iter().enumerate().map(|(j, w)| (j, *w));

        attraction_row_dyn(pos, dim, i, neighbors, &law, &mut delta, &mut acc);
        if let Some(scale) = law.row_scale(mean_mass, mass[i]) {
            apply_row_scale(&mut acc, scale);
        }
        for (k, a) in acc.iter().enumerate() {
            out[i * dim + k] += *a;
        }
    }
}

/// Subtract the pull towards the origin from `out`.
///
/// Strong gravity carries `scaling_ratio` and normal gravity does not; the
/// asymmetry is part of the force model.
pub fn gravity_dyn<T: Scalar>(
    pos: &[T],
    dim: usize,
    mass: &[T],
    scaling_ratio: T,
    gravity: T,
    strong: bool,
    out: &mut [T],
) {
    let n = mass.len();
    assert_eq!(pos.len(), n * dim, "pos must hold n * dim coordinates");
    assert_eq!(out.len(), n * dim, "out must hold n * dim coordinates");

    let floor = T::dist_floor();

    for (i, mi) in mass.iter().enumerate() {
        let ib = i * dim;
        let xi = &pos[ib..ib + dim];

        let coef = if strong {
            scaling_ratio * gravity * *mi
        } else {
            let mut norm2 = T::zero();
            for xk in xi {
                norm2 += *xk * *xk;
            }
            let norm = norm2.sqrt().max(floor);
            gravity * *mi / norm
        };

        for (k, xk) in xi.iter().enumerate() {
            out[ib + k] -= coef * *xk;
        }
    }
}

/// Accumulate the Barnes–Hut repulsion of every point into `out`.
///
/// A cell is accepted as a single body when `length / d < theta`, where `d`
/// is the unclamped distance from the point to the cell's center of mass.
/// The distance entering the force is clamped to `Scalar::dist_floor()`
/// after the square root, matching the exact kernel.
///
/// Points are spread over the installed rayon pool as `dim`-wide chunks of
/// `out`. The tree is shared immutably and each task carries its own traversal
/// stack and scratch vectors, so a point's visiting order — and with it the
/// order of its accumulation — is fixed whatever the pool's width.
///
/// `out` is added to, so a caller combining several force terms zeroes it
/// once and calls each kernel in turn.
pub fn repulsion_bh_dyn<T: Scalar, K: RepulsionLaw<T>>(
    tree: &BhTreeDyn<T>,
    pos: &[T],
    mass: &[T],
    law: K,
    theta: T,
    out: &mut [T],
) {
    let dim = tree.dim();
    let n = mass.len();
    assert_eq!(pos.len(), n * dim, "pos must hold n * dim coordinates");
    assert_eq!(out.len(), n * dim, "out must hold n * dim coordinates");
    if tree.nodes.is_empty() {
        return;
    }

    let floor = law.floor();
    let floor_sq = floor * floor;
    let theta_sq = if theta > T::zero() {
        theta * theta
    } else {
        T::zero()
    };
    let n_children = tree.children_per_node() as u32;

    // Morton order, blocking and acceptance all follow the const-generic twin;
    // the two are pinned bit-equal, so the arithmetic must match operand for
    // operand and the cells must arrive in the same sequence. Pushing the
    // children of an opened cell in ascending slot order and popping from the
    // end walks them descending, which is the order the twin's pre-order pool
    // stores them in.
    let order = &tree.order;
    let mut pts = vec![T::zero(); n * dim];
    let mut ms = vec![T::zero(); n];
    for (i, &p) in order.iter().enumerate() {
        let p = p as usize;
        ms[i] = mass[p];
        pts[i * dim..(i + 1) * dim].copy_from_slice(&pos[p * dim..(p + 1) * dim]);
    }
    let mut acc_buf = vec![T::zero(); n * dim];

    acc_buf
        .par_chunks_mut(GROUP * dim)
        .enumerate()
        .for_each_init(
            || BlockScratch::new(dim),
            |s, (g, slots)| {
                let base = g * GROUP;
                let count = slots.len() / dim;
                let block = &pts[base * dim..(base + count) * dim];

                s.enclose(block, dim);
                let radius = s.radius;

                s.stack.clear();
                s.stack.push(0);
                s.coms.clear();
                s.masses.clear();
                while let Some(node_idx) = s.stack.pop() {
                    let node = &tree.nodes[node_idx as usize];
                    if node.count == 0 {
                        continue;
                    }

                    let com = tree.com(node_idx as usize);
                    let mut d_sq = T::zero();
                    for (k, c) in s.center.iter().enumerate() {
                        let e = com[k] - *c;
                        d_sq += e * e;
                    }

                    let accept = if node.is_leaf() {
                        true
                    } else {
                        let near = d_sq.sqrt() - radius;
                        near > T::zero() && node.length * node.length < theta_sq * (near * near)
                    };

                    if accept {
                        s.coms.extend_from_slice(com);
                        s.masses.push(node.mass);
                    } else {
                        for q in 0..n_children {
                            s.stack.push(node.first_child + q);
                        }
                    }
                }

                for (j, slot) in slots.chunks_mut(dim).enumerate() {
                    let x = &block[j * dim..(j + 1) * dim];
                    // Hoisted out of the cell loop, matching the const-generic
                    // twin's `point_factors`.
                    let pf = law.point_factor(ms[base + j]);
                    s.acc.fill(T::zero());

                    for (p, &pull_mass) in s.masses.iter().enumerate() {
                        let com = &s.coms[p * dim..(p + 1) * dim];
                        let mut d_sq = T::zero();
                        for (k, dk) in s.delta.iter_mut().enumerate() {
                            *dk = com[k] - x[k];
                            d_sq += *dk * *dk;
                        }

                        let d_c_sq = if d_sq < floor_sq { floor_sq } else { d_sq };
                        let f = law.coef(pf, pull_mass, d_c_sq);
                        for (a, dk) in s.acc.iter_mut().zip(s.delta.iter()) {
                            *a -= f * *dk;
                        }
                    }

                    slot.copy_from_slice(&s.acc);
                }
            },
        );

    for (i, &p) in order.iter().enumerate() {
        let p = p as usize;
        for k in 0..dim {
            out[p * dim + k] += acc_buf[i * dim + k];
        }
    }
}

/// Per-thread buffers the runtime-dimension walk reuses from block to block.
struct BlockScratch<T> {
    stack: Vec<u32>,
    coms: Vec<T>,
    masses: Vec<T>,
    center: Vec<T>,
    delta: Vec<T>,
    acc: Vec<T>,
    radius: T,
}

impl<T: Scalar> BlockScratch<T> {
    fn new(dim: usize) -> Self {
        Self {
            stack: Vec::with_capacity(64),
            coms: Vec::with_capacity(1024 * dim),
            masses: Vec::with_capacity(1024),
            center: vec![T::zero(); dim],
            delta: vec![T::zero(); dim],
            acc: vec![T::zero(); dim],
            radius: T::zero(),
        }
    }

    /// Centre the block's bounding box and measure its farthest corner.
    fn enclose(&mut self, block: &[T], dim: usize) {
        let half = T::from_f64(0.5).unwrap();
        let mut radius_sq = T::zero();
        for k in 0..dim {
            let mut lo = block[k];
            let mut hi = block[k];
            for p in block.chunks(dim).skip(1) {
                if p[k] < lo {
                    lo = p[k];
                }
                if p[k] > hi {
                    hi = p[k];
                }
            }
            self.center[k] = (lo + hi) * half;
            let h = (hi - lo) * half;
            radius_sq += h * h;
        }
        self.radius = radius_sq.sqrt();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bh::repulsion_bh;
    use crate::forces::testutil::Xorshift;
    use crate::forces::{attraction_csr, attraction_dense, gravity, repulsion_exact};
    use crate::laws::{
        DissuadeHubs, Fa2LinLog, Fa2Linear, InverseSquare, InverseSquareMass, SpringAttraction,
    };
    use crate::params::{Fa2Model, ForceModel, ForceParams};
    use crate::tree::BhTree;
    use crate::update::{update_dispatch, update_dyn, Adjacency, LayoutError};

    /// A weighted graph fixture shared by every kernel comparison.
    struct Fixture {
        n: usize,
        dim: usize,
        pos: Vec<f64>,
        mass: Vec<f64>,
        dense: Vec<f64>,
        indptr: Vec<i32>,
        indices: Vec<i32>,
        data: Vec<f64>,
    }

    impl Fixture {
        fn new(n: usize, dim: usize, seed: u64) -> Self {
            let mut rng = Xorshift::new(seed);
            let pos: Vec<f64> = (0..n * dim).map(|_| rng.uniform() * 6.0).collect();
            // uniform() spans [-1, 1), so masses land in [0.5, 4).
            let mass: Vec<f64> = (0..n).map(|_| 2.25 + 1.75 * rng.uniform()).collect();

            let mut dense = vec![0.0f64; n * n];
            for i in 0..n {
                for j in (i + 1)..n {
                    // Weights land in [0.1, 10); a third of the pairs stay
                    // unlinked so the CSR rows differ in length.
                    let w = if rng.uniform() < -0.33 {
                        0.0
                    } else {
                        5.05 + 4.95 * rng.uniform()
                    };
                    dense[i * n + j] = w;
                    dense[j * n + i] = w;
                }
            }

            let mut indptr = vec![0i32];
            let mut indices = Vec::new();
            let mut data = Vec::new();
            for i in 0..n {
                for j in 0..n {
                    let w = dense[i * n + j];
                    if w != 0.0 {
                        indices.push(j as i32);
                        data.push(w);
                    }
                }
                indptr.push(indices.len() as i32);
            }

            Self {
                n,
                dim,
                pos,
                mass,
                dense,
                indptr,
                indices,
                data,
            }
        }

        fn rows<const D: usize>(&self) -> Vec<[f64; D]> {
            assert_eq!(D, self.dim);
            self.pos.as_chunks::<D>().0.to_vec()
        }

        fn mean_mass(&self) -> f64 {
            let mut sum = 0.0;
            for m in &self.mass {
                sum += *m;
            }
            sum / self.n as f64
        }
    }

    /// The twins must not merely agree numerically; a differing rounding step
    /// would show up here as a differing bit pattern.
    fn assert_bit_equal<const D: usize>(got: &[f64], want: &[[f64; D]]) {
        assert_eq!(got.len(), want.len() * D, "length");
        for (i, row) in want.iter().enumerate() {
            for k in 0..D {
                assert_eq!(
                    got[i * D + k].to_bits(),
                    row[k].to_bits(),
                    "row {i} component {k}: got {}, want {}",
                    got[i * D + k],
                    row[k]
                );
            }
        }
    }

    fn repulsion_matches<const D: usize>(seed: u64) {
        let f = Fixture::new(60, D, seed);
        let rows = f.rows::<D>();

        let law = InverseSquareMass { scaling_ratio: 2.5 };
        let mut want = vec![[0.0f64; D]; f.n];
        repulsion_exact(&rows, &f.mass, law, &mut want);

        let mut got = vec![0.0f64; f.n * D];
        repulsion_exact_dyn(&f.pos, D, &f.mass, law, &mut got);

        assert_bit_equal(&got, &want);
    }

    #[test]
    fn exact_repulsion_matches_the_const_kernel() {
        repulsion_matches::<1>(0x1e9_0001);
        repulsion_matches::<2>(0x1e9_0002);
        repulsion_matches::<3>(0x1e9_0003);
    }

    fn attraction_matches<K: EdgeLaw<f64>, const D: usize>(seed: u64, law: K) {
        let f = Fixture::new(50, D, seed);
        let rows = f.rows::<D>();
        let mean = f.mean_mass();

        let mut want_dense = vec![[0.0f64; D]; f.n];
        attraction_dense(&f.dense, &rows, &f.mass, mean, law, &mut want_dense);
        let mut got_dense = vec![0.0f64; f.n * D];
        attraction_dense_dyn(&f.dense, &f.pos, D, &f.mass, mean, law, &mut got_dense);
        assert_bit_equal(&got_dense, &want_dense);

        let mut want_csr = vec![[0.0f64; D]; f.n];
        attraction_csr(
            &f.indptr,
            &f.indices,
            &f.data,
            &rows,
            &f.mass,
            mean,
            law,
            &mut want_csr,
        );
        let mut got_csr = vec![0.0f64; f.n * D];
        attraction_csr_dyn(
            &f.indptr,
            &f.indices,
            &f.data,
            &f.pos,
            D,
            &f.mass,
            mean,
            law,
            &mut got_csr,
        );
        assert_bit_equal(&got_csr, &want_csr);
    }

    #[test]
    fn attraction_matches_the_const_kernels() {
        for &hubs in &[false, true] {
            let linear = Fa2Linear(DissuadeHubs(hubs));
            let lin_log = Fa2LinLog(DissuadeHubs(hubs));
            attraction_matches::<_, 1>(0xa71_0001, linear);
            attraction_matches::<_, 2>(0xa71_0002, linear);
            attraction_matches::<_, 3>(0xa71_0003, linear);
            attraction_matches::<_, 1>(0xa71_0001, lin_log);
            attraction_matches::<_, 2>(0xa71_0002, lin_log);
            attraction_matches::<_, 3>(0xa71_0003, lin_log);
        }
    }

    /// The spring-electrical laws must cross the const/dyn boundary too.
    #[test]
    fn the_spring_kernels_match_the_const_kernels() {
        let attraction = SpringAttraction { k: 1.75f64 };
        attraction_matches::<_, 1>(0x5b1_0001, attraction);
        attraction_matches::<_, 2>(0x5b1_0002, attraction);
        attraction_matches::<_, 3>(0x5b1_0003, attraction);

        fn repulsion<const D: usize>(seed: u64) {
            let f = Fixture::new(60, D, seed);
            let rows = f.rows::<D>();
            let law = InverseSquare { strength: 2.5 };

            let mut want = vec![[0.0f64; D]; f.n];
            repulsion_exact(&rows, &f.mass, law, &mut want);
            let mut got = vec![0.0f64; f.n * D];
            repulsion_exact_dyn(&f.pos, D, &f.mass, law, &mut got);
            assert_bit_equal(&got, &want);

            let tree = BhTree::build(&rows, &f.mass);
            let mut want_bh = vec![[0.0f64; D]; f.n];
            repulsion_bh(&tree, &rows, &f.mass, law, 0.5, &mut want_bh);
            let tree_dyn = BhTreeDyn::build(&f.pos, D, &f.mass);
            let mut got_bh = vec![0.0f64; f.n * D];
            repulsion_bh_dyn(&tree_dyn, &f.pos, &f.mass, law, 0.5, &mut got_bh);
            assert_bit_equal(&got_bh, &want_bh);
        }

        repulsion::<1>(0x5b2_0001);
        repulsion::<2>(0x5b2_0002);
        repulsion::<3>(0x5b2_0003);
    }

    fn gravity_matches<const D: usize>(seed: u64, strong: bool) {
        let f = Fixture::new(40, D, seed);
        let rows = f.rows::<D>();

        let mut want = vec![[0.0f64; D]; f.n];
        gravity(&rows, &f.mass, 2.5, 0.75, strong, &mut want);

        let mut got = vec![0.0f64; f.n * D];
        gravity_dyn(&f.pos, D, &f.mass, 2.5, 0.75, strong, &mut got);

        assert_bit_equal(&got, &want);
    }

    #[test]
    fn gravity_matches_the_const_kernel() {
        for &strong in &[false, true] {
            gravity_matches::<1>(0x9_0001, strong);
            gravity_matches::<2>(0x9_0002, strong);
            gravity_matches::<3>(0x9_0003, strong);
        }
    }

    fn bh_matches<const D: usize>(seed: u64, theta: f64) {
        let f = Fixture::new(150, D, seed);
        let rows = f.rows::<D>();

        let want_tree = BhTree::<f64, D>::build(&rows, &f.mass);
        let mut want = vec![[0.0f64; D]; f.n];
        repulsion_bh(
            &want_tree,
            &rows,
            &f.mass,
            InverseSquareMass { scaling_ratio: 2.5 },
            theta,
            &mut want,
        );

        let got_tree = BhTreeDyn::build(&f.pos, D, &f.mass);
        let mut got = vec![0.0f64; f.n * D];
        repulsion_bh_dyn(
            &got_tree,
            &f.pos,
            &f.mass,
            InverseSquareMass { scaling_ratio: 2.5 },
            theta,
            &mut got,
        );

        assert_bit_equal(&got, &want);
    }

    #[test]
    fn barnes_hut_matches_the_const_kernel() {
        for &theta in &[0.0, 0.5, 1.2] {
            bh_matches::<1>(0xb4_0001, theta);
            bh_matches::<2>(0xb4_0002, theta);
            bh_matches::<3>(0xb4_0003, theta);
        }
    }

    #[test]
    fn every_kernel_accumulates_into_out() {
        let f = Fixture::new(20, 3, 0xacc_1234);
        let seed_out = vec![1.5f64; f.n * 3];

        let mut combined = seed_out.clone();
        repulsion_exact_dyn(
            &f.pos,
            3,
            &f.mass,
            InverseSquareMass { scaling_ratio: 2.5 },
            &mut combined,
        );
        gravity_dyn(&f.pos, 3, &f.mass, 2.5, 0.75, false, &mut combined);

        let mut alone = vec![0.0f64; f.n * 3];
        repulsion_exact_dyn(
            &f.pos,
            3,
            &f.mass,
            InverseSquareMass { scaling_ratio: 2.5 },
            &mut alone,
        );
        gravity_dyn(&f.pos, 3, &f.mass, 2.5, 0.75, false, &mut alone);

        for (c, a) in combined.iter().zip(&alone) {
            assert!((c - (a + 1.5)).abs() < 1e-12 * (1.0 + a.abs()));
        }
    }

    /// Worst per-component relative deviation between two flat force fields.
    fn max_rel_dev(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len(), "length");
        let mut worst = 0.0f64;
        for (x, y) in a.iter().zip(b) {
            let scale = x.abs().max(y.abs());
            let rel = if scale > 0.0 {
                (x - y).abs() / scale
            } else {
                0.0
            };
            worst = worst.max(rel);
        }
        worst
    }

    /// Worst per-row relative deviation, measured on the force vector rather
    /// than its components: opposing terms cancel component-wise, and the
    /// residue of a cancellation carries no relative accuracy of its own.
    fn max_row_rel_dev(a: &[f64], b: &[f64], dim: usize) -> f64 {
        assert_eq!(a.len(), b.len(), "length");
        let norm = |row: &[f64]| row.iter().map(|v| v * v).sum::<f64>().sqrt();
        let mut worst = 0.0f64;
        for (ra, rb) in a.chunks_exact(dim).zip(b.chunks_exact(dim)) {
            let diff: Vec<f64> = ra.iter().zip(rb).map(|(x, y)| x - y).collect();
            let scale = norm(ra).max(norm(rb));
            let rel = if scale > 0.0 {
                norm(&diff) / scale
            } else {
                norm(&diff)
            };
            worst = worst.max(rel);
        }
        worst
    }

    fn all_flag_combinations() -> Vec<ForceParams<f64>> {
        let mut out = Vec::new();
        for &lin_log in &[false, true] {
            for &dissuade_hubs in &[false, true] {
                for &strong_gravity in &[false, true] {
                    for &(use_bh, theta) in &[(false, 0.0), (true, 0.0), (true, 0.5)] {
                        out.push(ForceParams {
                            model: ForceModel::ForceAtlas2(Fa2Model {
                                scaling_ratio: 2.5,
                                dissuade_hubs,
                                gravity: 0.75,
                                strong_gravity,
                                lin_log,
                            }),
                            use_bh,
                            theta,
                            n_jobs: 1,
                            sampling: None,
                        });
                    }
                }
            }
        }
        out
    }

    /// Worst deviation between the const dispatch and the dynamic update over
    /// every flag combination, in both adjacency formats.
    fn cross_check<const D: usize>(seed: u64) -> f64 {
        let f = Fixture::new(80, D, seed);
        let mut worst = 0.0f64;

        for p in all_flag_combinations() {
            let mut want = vec![0.0f64; f.n * D];
            let mut got = vec![0.0f64; f.n * D];

            update_dispatch::<f64, i32>(
                Adjacency::Dense(&f.dense),
                &f.pos,
                D,
                &f.mass,
                &p,
                &mut want,
            )
            .unwrap();
            update_dyn::<f64, i32>(Adjacency::Dense(&f.dense), &f.pos, D, &f.mass, &p, &mut got)
                .unwrap();
            worst = worst.max(max_rel_dev(&got, &want));

            let csr = || Adjacency::Csr {
                indptr: &f.indptr,
                indices: &f.indices,
                data: &f.data,
            };
            update_dispatch::<f64, i32>(csr(), &f.pos, D, &f.mass, &p, &mut want).unwrap();
            update_dyn::<f64, i32>(csr(), &f.pos, D, &f.mass, &p, &mut got).unwrap();
            worst = worst.max(max_rel_dev(&got, &want));
        }

        assert!(worst < 1e-14, "D = {D}: relative deviation {worst:e}");
        worst
    }

    #[test]
    fn the_dynamic_update_tracks_the_const_dispatch() {
        let worst = cross_check::<1>(0xc0_0001)
            .max(cross_check::<2>(0xc0_0002))
            .max(cross_check::<3>(0xc0_0003));
        println!("worst const-vs-dyn relative deviation: {worst:e}");
    }

    fn params_for(dim: usize) -> (Fixture, ForceParams<f64>) {
        (
            Fixture::new(60, dim, 0xd1_0000 + dim as u64),
            ForceParams {
                model: ForceModel::ForceAtlas2(Fa2Model {
                    scaling_ratio: 2.5,
                    dissuade_hubs: false,
                    gravity: 0.0,
                    strong_gravity: false,
                    lin_log: true,
                }),
                use_bh: false,
                theta: 0.5,
                n_jobs: 1,
                sampling: None,
            },
        )
    }

    /// Attraction and repulsion are equal and opposite pairwise, so with
    /// gravity off and hub dissuasion off the forces must cancel.
    fn momentum_is_conserved(dim: usize) {
        let (f, p) = params_for(dim);
        let mut out = vec![0.0f64; f.n * dim];
        update_dispatch::<f64, i32>(
            Adjacency::Dense(&f.dense),
            &f.pos,
            dim,
            &f.mass,
            &p,
            &mut out,
        )
        .unwrap();

        for k in 0..dim {
            let mut total = 0.0f64;
            let mut scale = 0.0f64;
            for i in 0..f.n {
                total += out[i * dim + k];
                scale += out[i * dim + k].abs();
            }
            assert!(scale > 1.0, "dim {dim} component {k} is trivial: {scale}");
            assert!(
                total.abs() <= 1e-12 * scale,
                "dim {dim} component {k}: residual {total} vs scale {scale}"
            );
        }
    }

    #[test]
    fn momentum_is_conserved_in_five_and_eight_dimensions() {
        momentum_is_conserved(5);
        momentum_is_conserved(8);
    }

    /// With no edges and strong gravity, every surviving term carries
    /// `scaling_ratio`, so the whole field scales with it.
    fn scales_with_scaling_ratio(dim: usize) {
        let f = Fixture::new(40, dim, 0x5ca1e + dim as u64);
        let empty = vec![0.0f64; f.n * f.n];
        let base = ForceParams {
            model: ForceModel::ForceAtlas2(Fa2Model {
                scaling_ratio: 1.0,
                dissuade_hubs: false,
                gravity: 0.75,
                strong_gravity: true,
                lin_log: false,
            }),
            use_bh: false,
            theta: 0.5,
            n_jobs: 1,
            sampling: None,
        };

        let mut one = vec![0.0f64; f.n * dim];
        update_dispatch::<f64, i32>(
            Adjacency::Dense(&empty),
            &f.pos,
            dim,
            &f.mass,
            &base,
            &mut one,
        )
        .unwrap();

        let scaled_params = ForceParams {
            model: ForceModel::ForceAtlas2(Fa2Model {
                scaling_ratio: 7.0,
                ..base.as_fa2().unwrap()
            }),
            ..base
        };
        let mut seven = vec![0.0f64; f.n * dim];
        update_dispatch::<f64, i32>(
            Adjacency::Dense(&empty),
            &f.pos,
            dim,
            &f.mass,
            &scaled_params,
            &mut seven,
        )
        .unwrap();

        let want: Vec<f64> = one.iter().map(|v| v * 7.0).collect();
        let dev = max_row_rel_dev(&seven, &want, dim);
        assert!(dev < 1e-13, "dim {dim}: relative deviation {dev:e}");
    }

    #[test]
    fn the_field_is_linear_in_scaling_ratio_in_five_and_eight_dimensions() {
        scales_with_scaling_ratio(5);
        scales_with_scaling_ratio(8);
    }

    #[test]
    fn theta_zero_matches_exact_repulsion_in_five_dimensions() {
        let dim = 5;
        let f = Fixture::new(120, dim, 0x7e7a_0005);
        let empty = vec![0.0f64; f.n * f.n];
        let exact = ForceParams {
            model: ForceModel::ForceAtlas2(Fa2Model {
                scaling_ratio: 2.5,
                dissuade_hubs: false,
                gravity: 0.0,
                strong_gravity: false,
                lin_log: false,
            }),
            use_bh: false,
            theta: 0.0,
            n_jobs: 1,
            sampling: None,
        };
        let bh = ForceParams {
            use_bh: true,
            ..exact
        };

        let mut want = vec![0.0f64; f.n * dim];
        let mut got = vec![0.0f64; f.n * dim];
        update_dispatch::<f64, i32>(
            Adjacency::Dense(&empty),
            &f.pos,
            dim,
            &f.mass,
            &exact,
            &mut want,
        )
        .unwrap();
        update_dispatch::<f64, i32>(
            Adjacency::Dense(&empty),
            &f.pos,
            dim,
            &f.mass,
            &bh,
            &mut got,
        )
        .unwrap();

        let dev = max_row_rel_dev(&got, &want, dim);
        assert!(dev < 1e-12, "relative deviation {dev:e}");
    }

    #[test]
    fn barnes_hut_is_capped_but_exact_repulsion_is_not() {
        let dim = 9;
        let n = 6;
        let f = Fixture::new(n, dim, 0xca9_0009);
        let exact = ForceParams {
            model: ForceModel::ForceAtlas2(Fa2Model {
                scaling_ratio: 2.5,
                dissuade_hubs: true,
                gravity: 0.75,
                strong_gravity: false,
                lin_log: true,
            }),
            use_bh: false,
            theta: 0.5,
            n_jobs: 1,
            sampling: None,
        };

        let mut out = vec![0.0f64; n * dim];
        update_dispatch::<f64, i32>(
            Adjacency::Dense(&f.dense),
            &f.pos,
            dim,
            &f.mass,
            &exact,
            &mut out,
        )
        .unwrap();
        assert!(out.iter().all(|v| v.is_finite()));
        assert!(out.iter().any(|v| *v != 0.0));

        let bh = ForceParams {
            use_bh: true,
            ..exact
        };
        let err = update_dispatch::<f64, i32>(
            Adjacency::Dense(&f.dense),
            &f.pos,
            dim,
            &f.mass,
            &bh,
            &mut out,
        )
        .unwrap_err();
        assert!(
            matches!(err, LayoutError::BhDimTooLarge { dim: 9, max: 8 }),
            "unexpected error {err:?}"
        );
        assert!(err.to_string().contains("Barnes-Hut"), "{err}");
    }

    #[test]
    fn f32_kernels_run_in_high_dimension() {
        let dim = 7;
        let pos: Vec<f32> = (0..5 * dim).map(|k| (k as f32) * 0.37 - 3.0).collect();
        let mass = vec![1.25f32, 2.0, 0.5, 3.0, 1.0];

        let mut out = vec![0.0f32; 5 * dim];
        repulsion_exact_dyn(
            &pos,
            dim,
            &mass,
            InverseSquareMass {
                scaling_ratio: 2.0f32,
            },
            &mut out,
        );
        gravity_dyn(&pos, dim, &mass, 2.0f32, 0.5f32, false, &mut out);
        assert!(out.iter().all(|v| v.is_finite()));
    }
}
