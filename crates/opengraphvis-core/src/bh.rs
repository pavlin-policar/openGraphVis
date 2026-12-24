//! Barnes–Hut repulsion kernel.

use rayon::prelude::*;

pub use crate::block_sum::GROUP;
use crate::block_sum::{Block, BlockSum, Pull};
use crate::laws::RepulsionLaw;
use crate::scalar::Scalar;
use crate::tree::BhTree;

/// One cell, in the layout the walk reads it in.
///
/// The pool is in pre-order: a node is immediately followed by its own subtree,
/// and `escape` is the index one past that subtree. The two moves a
/// Barnes–Hut descent can make are then index arithmetic — descend to
/// `i + 1`, or summarise and jump to `escape` — and the traversal needs no
/// stack.
///
/// A leaf is exactly a node whose escape is `i + 1`, so no flag records it.
/// Empty cells are never emitted, so no count is needed to skip them, and
/// [`BhNode`](crate::tree::BhNode)'s cell center and depth are left behind
/// because only the build reads them.
///
/// Padded to a power of two. The fields occupy 20 bytes at `D = 2, f32`, and a
/// stride that is not a power of two makes `nodes[i]` an integer multiply
/// rather than a shift; the walk does too little per node to hide that. The
/// padding measured faster than the tighter record it replaced.
#[repr(align(32))]
#[derive(Clone, Copy)]
struct TravNode<T, const D: usize> {
    com: [T; D],
    mass: T,
    /// The cell's edge length squared. The acceptance test compares squares, so
    /// the square is what the walk wants, and a cell is tested once per point
    /// that reaches it but squared once in total.
    length_sq: T,
    /// Index one past this node's subtree.
    escape: u32,
}

/// Append `idx` and its subtree to `out` in pre-order, and return nothing but
/// the side effect: `out` grows by the whole subtree.
///
/// Children are emitted in descending slot order. That is the order the stack
/// this replaced popped them in — it pushed slots ascending and popped from
/// the end — so a linear walk of the finished pool visits cells in exactly the
/// sequence the stack produced, and every point accumulates its cells in the
/// order it always did.
///
/// Recursion is bounded by the tree's depth cap.
fn flatten_into<T: Scalar, const D: usize>(
    tree: &BhTree<T, D>,
    idx: u32,
    out: &mut Vec<TravNode<T, D>>,
) {
    let node = &tree.nodes[idx as usize];
    let slot = out.len();
    out.push(TravNode {
        com: node.com,
        mass: node.mass,
        length_sq: node.length * node.length,
        escape: 0,
    });

    if !node.is_leaf() {
        let first = node.first_child;
        for q in (0..(1u32 << D)).rev() {
            let child = first + q;
            if tree.nodes[child as usize].count != 0 {
                flatten_into(tree, child, out);
            }
        }
    }

    out[slot].escape = out.len() as u32;
}

/// Re-lay the arena into the pre-order pool the walk reads.
///
/// One pass over the nodes, the same cost as the projection it replaces. It
/// cannot run on the pool: pre-order is inherently sequential, since a node's
/// index depends on how many nodes precede it. That is a fixed serial cost of
/// roughly a millisecond at n = 50 000, which the walk it accelerates is worth
/// many times over.
fn flatten<T: Scalar, const D: usize>(tree: &BhTree<T, D>) -> Vec<TravNode<T, D>> {
    let mut out = Vec::with_capacity(tree.nodes.len());
    if !tree.nodes.is_empty() && tree.nodes[0].count != 0 {
        flatten_into(tree, 0, &mut out);
    }
    out
}

// Points along the Morton curve this close together accept very nearly the
// same cells, so the tree is walked once for a block of GROUP of them against
// a criterion strict enough for every point in it, and the resulting list of
// cells is then summed per point. Barnes introduced this in 1990 to vectorize
// a treecode: it moves the work out of a branch-heavy descent and into a flat
// summation, and it makes the approximation finer rather than coarser, because
// a list good for the whole block opens cells that a single point would have
// accepted. `block_sum` is where that summation happens.

/// The centre of a block's bounding box, and the distance from that centre to
/// the box's farthest corner.
fn enclose<T: Scalar, const D: usize>(block: &[[T; D]]) -> ([T; D], T) {
    let mut lo = block[0];
    let mut hi = block[0];
    for p in &block[1..] {
        for d in 0..D {
            if p[d] < lo[d] {
                lo[d] = p[d];
            }
            if p[d] > hi[d] {
                hi[d] = p[d];
            }
        }
    }

    let half = T::from_f64(0.5).unwrap();
    let mut center = [T::zero(); D];
    let mut radius_sq = T::zero();
    for d in 0..D {
        center[d] = (lo[d] + hi[d]) * half;
        let h = (hi[d] - lo[d]) * half;
        radius_sq += h * h;
    }
    (center, radius_sq.sqrt())
}

/// Collect the cells a whole block may treat as single bodies, in pre-order.
///
/// A cell is accepted when `length / d_near < theta`, where `d_near` is the
/// distance from the cell's centre of mass to the nearest point the block's
/// bounding sphere can hold. Every point in the block is at least `d_near`
/// from that centre of mass, so acceptance here implies acceptance for each of
/// them individually, and the list is a refinement of what per-point descent
/// would have produced.
///
/// A cell whose sphere reaches the block has no positive `d_near` and is
/// always opened. Leaves have no children to open and are accepted whatever
/// the criterion says, which is what terminates the walk.
fn build_list<T: Scalar, const D: usize>(
    nodes: &[TravNode<T, D>],
    center: [T; D],
    radius: T,
    theta_sq: T,
    list: &mut Vec<Pull<T, D>>,
) {
    list.clear();
    let end = nodes.len() as u32;
    let mut idx = 0u32;
    while idx < end {
        let node = &nodes[idx as usize];

        let mut d_sq = T::zero();
        for (c, com) in center.iter().zip(node.com.iter()) {
            let e = *com - *c;
            d_sq += e * e;
        }

        let accept = if node.escape == idx + 1 {
            true
        } else {
            let near = d_sq.sqrt() - radius;
            near > T::zero() && node.length_sq < theta_sq * (near * near)
        };

        if accept {
            list.push(Pull {
                com: node.com,
                mass: node.mass,
            });
            idx = node.escape;
        } else {
            idx += 1;
        }
    }
}

/// Accumulate the Barnes–Hut repulsion of every point into `out`.
///
/// Acceptance is decided per block of [`GROUP`] points rather than per point,
/// by [`build_list`]. A `theta` of zero or below squares to zero and accepts
/// nothing but leaves, which is what an unsquared comparison against a
/// non-positive `theta` also does.
///
/// The distance entering the force is clamped to `Scalar::dist_floor()`,
/// matching the exact kernel. The clamp applies to the distance, so it enters
/// here as that floor squared.
///
/// Points are spread over the installed rayon pool. The pool of cells is shared
/// immutably and read-only, and a point's position in it is a single local
/// index, so a point's visiting order — and with it the order of its
/// accumulation — is fixed whatever the pool's width.
///
/// `out` is added to, so a caller combining several force terms zeroes it
/// once and calls each kernel in turn.
///
/// `law` is the repulsion the accepted cells are summed under; the descent
/// and the acceptance test are purely geometric and do not depend on it.
pub fn repulsion_bh<T: Scalar + BlockSum, K: RepulsionLaw<T>, const D: usize>(
    tree: &BhTree<T, D>,
    pos: &[[T; D]],
    mass: &[T],
    law: K,
    theta: T,
    out: &mut [[T; D]],
) {
    assert_eq!(pos.len(), mass.len(), "positions and masses must agree");
    assert_eq!(pos.len(), out.len(), "output buffer must match point count");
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
    let nodes = flatten(tree);

    // Points are visited along a Morton curve rather than in graph order.
    // Nothing in the kernel requires an order -- a point's repulsion is
    // independent of every other point's -- and graph order is the worst
    // available, because consecutive points sit nowhere near each other and
    // every descent starts cold. Neighbouring points share all but the last
    // level or two of their descent.
    //
    // The build already sorted the points to partition them, so the order is
    // taken from the tree rather than derived a second time.
    //
    // The walk reads the gathered copies, so it also reads its points
    // sequentially; the results are scattered back to graph order afterwards.
    let order = &tree.order;
    let pts: Vec<[T; D]> = order.iter().map(|&p| pos[p as usize]).collect();
    let ms: Vec<T> = order.iter().map(|&p| mass[p as usize]).collect();
    let mut acc_buf: Vec<[T; D]> = vec![[T::zero(); D]; pos.len()];

    acc_buf.par_chunks_mut(GROUP).enumerate().for_each_init(
        || Vec::<Pull<T, D>>::with_capacity(1024),
        |list, (g, slots)| {
            let base = g * GROUP;
            let block = &pts[base..base + slots.len()];
            let (center, radius) = enclose(block);
            build_list(&nodes, center, radius, theta_sq, list);

            let lanes = Block::new(block, &ms[base..base + slots.len()]);
            let mut acc = [[T::zero(); GROUP]; D];
            T::block_sum(&law, list, &lanes, floor_sq, &mut acc);

            for (j, slot) in slots.iter_mut().enumerate() {
                for d in 0..D {
                    slot[d] = acc[d][j];
                }
            }
        },
    );

    // Back to graph order. The addition into `out` is the one a point always
    // performed, so the result is bit-identical to visiting in graph order.
    for (i, &p) in order.iter().enumerate() {
        let out_p = &mut out[p as usize];
        for d in 0..D {
            out_p[d] += acc_buf[i][d];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::laws::InverseSquareMass;

    /// Deterministic xorshift64, so tests do not depend on an RNG crate.
    struct XorShift64(u64);

    impl XorShift64 {
        fn new(seed: u64) -> Self {
            Self(seed | 1)
        }

        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        /// Uniform in `[0, 1)`.
        fn next_f64(&mut self) -> f64 {
            (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
        }

        fn range(&mut self, lo: f64, hi: f64) -> f64 {
            lo + (hi - lo) * self.next_f64()
        }
    }

    /// All-pairs repulsion, the same formula the frozen NumPy oracle uses.
    fn naive<const D: usize>(pos: &[[f64; D]], mass: &[f64], scaling_ratio: f64) -> Vec<[f64; D]> {
        let mut out = vec![[0.0; D]; pos.len()];
        for i in 0..pos.len() {
            for j in 0..pos.len() {
                if i == j {
                    continue;
                }
                let mut delta = [0.0; D];
                let mut d_sq = 0.0;
                for d in 0..D {
                    delta[d] = pos[j][d] - pos[i][d];
                    d_sq += delta[d] * delta[d];
                }
                let dist = d_sq.sqrt().max(0.01);
                let f = scaling_ratio * mass[i] * mass[j] / (dist * dist);
                for d in 0..D {
                    out[i][d] -= f * delta[d];
                }
            }
        }
        out
    }

    /// Largest per-point relative error between two force fields.
    fn max_rel_err<const D: usize>(got: &[[f64; D]], want: &[[f64; D]]) -> f64 {
        let norm = |v: &[f64; D]| v.iter().map(|c| c * c).sum::<f64>().sqrt();
        let mut worst: f64 = 0.0;
        for (g, w) in got.iter().zip(want) {
            let mut diff = [0.0; D];
            for d in 0..D {
                diff[d] = g[d] - w[d];
            }
            let scale = norm(w);
            let rel = if scale > 0.0 {
                norm(&diff) / scale
            } else {
                norm(&diff)
            };
            worst = worst.max(rel);
        }
        worst
    }

    fn random_cloud<const D: usize>(n: usize, seed: u64) -> (Vec<[f64; D]>, Vec<f64>) {
        let mut rng = XorShift64::new(seed);
        let mut pos = Vec::with_capacity(n);
        let mut mass = Vec::with_capacity(n);
        for _ in 0..n {
            let mut p = [0.0; D];
            for c in p.iter_mut() {
                *c = rng.range(-50.0, 50.0);
            }
            pos.push(p);
            mass.push(rng.range(0.5, 4.0));
        }
        (pos, mass)
    }

    fn run_bh<const D: usize>(
        pos: &[[f64; D]],
        mass: &[f64],
        scaling_ratio: f64,
        theta: f64,
    ) -> Vec<[f64; D]> {
        let tree = BhTree::build(pos, mass);
        let mut out = vec![[0.0; D]; pos.len()];
        repulsion_bh(
            &tree,
            pos,
            mass,
            InverseSquareMass { scaling_ratio },
            theta,
            &mut out,
        );
        out
    }

    fn theta_zero_matches_naive<const D: usize>(seed: u64) {
        let (pos, mass) = random_cloud::<D>(200, seed);
        let want = naive(&pos, &mass, 2.5);
        let got = run_bh(&pos, &mass, 2.5, 0.0);
        let err = max_rel_err(&got, &want);
        assert!(err < 1e-12, "D = {D}: relative error {err:e}");
    }

    #[test]
    fn theta_zero_matches_naive_1d() {
        theta_zero_matches_naive::<1>(0x5eed_0001);
    }

    #[test]
    fn theta_zero_matches_naive_2d() {
        theta_zero_matches_naive::<2>(0x5eed_0002);
    }

    #[test]
    fn theta_zero_matches_naive_3d() {
        theta_zero_matches_naive::<3>(0x5eed_0003);
    }

    /// Tight clusters far apart: from five dimensions up a key cannot tell a
    /// cluster's points apart.
    fn clustered<const D: usize>(n: usize, seed: u64) -> (Vec<[f64; D]>, Vec<f64>) {
        let (centres, _) = random_cloud::<D>(8, seed);
        let (mut pos, mass) = random_cloud::<D>(n, seed + 1);
        for (i, p) in pos.iter_mut().enumerate() {
            for (d, c) in p.iter_mut().enumerate() {
                *c = 20.0 * centres[i % 8][d] + *c / 200.0;
            }
        }
        (pos, mass)
    }

    fn theta_zero_matches_naive_where_keys_run_out<const D: usize>() {
        let (mut pos, mass) = clustered::<D>(200, 0xc1);
        for outlier in [None, Some(1e9), Some(1e30)] {
            if let Some(far) = outlier {
                pos[0] = [far; D];
            }
            let err = max_rel_err(&run_bh(&pos, &mass, 2.5, 0.0), &naive(&pos, &mass, 2.5));
            assert!(err < 1e-12, "D = {D}, outlier {outlier:?}: {err:e}");
        }

        // Spacing that halves from point to point drives the tree as deep as
        // the number of points.
        let pos: Vec<[f64; D]> = (0..900).map(|i| [0.5f64.powi(i); D]).collect();
        let mass = vec![1.5; pos.len()];
        let err = max_rel_err(&run_bh(&pos, &mass, 2.5, 0.0), &naive(&pos, &mass, 2.5));
        assert!(err < 1e-12, "D = {D}, exponential spacing: {err:e}");
    }

    #[test]
    fn theta_zero_is_exact_for_points_closer_than_the_key_resolves() {
        theta_zero_matches_naive_where_keys_run_out::<1>();
        theta_zero_matches_naive_where_keys_run_out::<2>();
        theta_zero_matches_naive_where_keys_run_out::<3>();
        theta_zero_matches_naive_where_keys_run_out::<4>();
        theta_zero_matches_naive_where_keys_run_out::<5>();
        theta_zero_matches_naive_where_keys_run_out::<6>();
        theta_zero_matches_naive_where_keys_run_out::<7>();
        theta_zero_matches_naive_where_keys_run_out::<8>();
    }

    #[test]
    fn error_shrinks_as_theta_shrinks() {
        let (pos, mass) = random_cloud::<2>(200, 0xabcd_ef01);
        let want = naive(&pos, &mass, 2.0);

        let thetas = [0.8, 0.4, 0.2, 0.1];
        let errs: Vec<f64> = thetas
            .iter()
            .map(|&theta| max_rel_err(&run_bh(&pos, &mass, 2.0, theta), &want))
            .collect();

        assert!(errs[0].is_finite(), "theta 0.8 error is not finite");
        assert!(
            errs[0] > 1e-6,
            "theta 0.8 approximates nothing: {:e}",
            errs[0]
        );
        for k in 1..errs.len() {
            assert!(
                errs[k] <= errs[k - 1],
                "theta {}: error {:e} exceeds theta {}'s {:e}",
                thetas[k],
                errs[k],
                thetas[k - 1],
                errs[k - 1]
            );
        }
    }

    #[test]
    fn far_cell_force_follows_summed_mass_not_point_count() {
        // A tight cluster of five, one of them fifty times heavier, seen from
        // a probe point far enough away that the cluster is a single cell.
        let mut pos = vec![[0.0, 0.0]];
        let mut mass = vec![1.0];
        let mut rng = XorShift64::new(0x0bad_babe);
        for k in 0..5 {
            pos.push([1000.0 + rng.range(-0.5, 0.5), 200.0 + rng.range(-0.5, 0.5)]);
            mass.push(if k == 0 { 50.0 } else { 1.0 });
        }

        let want = naive(&pos, &mass, 1.0);
        let got = run_bh(&pos, &mass, 1.0, 0.5);

        let probe_err = max_rel_err(&got[..1], &want[..1]);
        assert!(probe_err < 1e-3, "probe relative error {probe_err:e}");

        // The cell summarising the cluster weighs 54, not its count of 5.
        let tree = BhTree::build(&pos, &mass);
        let cell = tree
            .nodes
            .iter()
            .find(|n| n.count == 5)
            .expect("the cluster occupies one cell");
        assert!((cell.mass - 54.0).abs() < 1e-12, "cell mass {}", cell.mass);

        // Unit masses reproduce the force a count-weighted cell would give;
        // it is an order of magnitude short.
        let counted = vec![1.0; mass.len()];
        let count_based = naive(&pos, &counted, 1.0);
        let wrong_err = max_rel_err(&got[..1], &count_based[..1]);
        assert!(
            wrong_err > 1.0,
            "count-based force is indistinguishable, error {wrong_err:e}"
        );
    }

    #[test]
    fn f32_agrees_with_the_naive_reference() {
        let (pos64, mass64) = random_cloud::<2>(150, 0xf00d_1234);
        let want = naive(&pos64, &mass64, 2.0);

        let pos: Vec<[f32; 2]> = pos64.iter().map(|p| [p[0] as f32, p[1] as f32]).collect();
        let mass: Vec<f32> = mass64.iter().map(|&m| m as f32).collect();
        let tree = BhTree::build(&pos, &mass);
        let mut out = vec![[0.0f32; 2]; pos.len()];
        repulsion_bh(
            &tree,
            &pos,
            &mass,
            InverseSquareMass {
                scaling_ratio: 2.0f32,
            },
            0.1f32,
            &mut out,
        );

        let got: Vec<[f64; 2]> = out.iter().map(|f| [f[0] as f64, f[1] as f64]).collect();
        let err = max_rel_err(&got, &want);
        assert!(err < 1e-3, "f32 relative error {err:e}");
    }

    #[test]
    fn a_single_point_feels_no_repulsion() {
        let got = run_bh::<2>(&[[3.0, -2.0]], &[7.0], 1.0, 0.5);
        assert_eq!(got, vec![[0.0, 0.0]]);
    }

    #[test]
    fn coincident_points_contribute_nothing() {
        let pos = [[0.0, 0.0], [0.0, 0.0], [5.0, 0.0]];
        let mass = [1.0, 1.0, 1.0];
        let want = naive(&pos, &mass, 1.0);
        let got = run_bh(&pos, &mass, 1.0, 0.5);
        assert!(max_rel_err(&got, &want) < 1e-12);
    }

    #[test]
    fn the_output_buffer_is_accumulated_into() {
        let (pos, mass) = random_cloud::<2>(64, 0x1111_2222);
        let tree = BhTree::build(&pos, &mass);
        let mut out = vec![[1.5, -0.25]; pos.len()];
        repulsion_bh(
            &tree,
            &pos,
            &mass,
            InverseSquareMass { scaling_ratio: 1.0 },
            0.5,
            &mut out,
        );

        let alone = run_bh(&pos, &mass, 1.0, 0.5);
        for (combined, only) in out.iter().zip(&alone) {
            assert!((combined[0] - (only[0] + 1.5)).abs() < 1e-12);
            assert!((combined[1] - (only[1] - 0.25)).abs() < 1e-12);
        }
    }
}
