//! Barnes–Hut repulsion kernel.

use rayon::prelude::*;

use crate::scalar::Scalar;
use crate::tree::{BhTree, MAX_DEPTH, NO_CHILD};

/// The subset of a cell the traversal reads.
///
/// [`BhNode`](crate::tree::BhNode) additionally stores the cell's geometric
/// center and its depth, both of which the build needs to place points and the
/// walk never looks at. Dropping them takes a node from 36 bytes to 24 at
/// `D = 2, f32`, and from 64 to 40 at `f64`. The walk's access pattern is close
/// to random over an arena of a few megabytes, so what it costs is set by how
/// many cache lines the visited nodes span.
#[derive(Clone, Copy)]
struct BhHot<T, const D: usize> {
    com: [T; D],
    mass: T,
    /// The cell's edge length squared. The acceptance test compares squares, so
    /// the square is what the walk wants, and a cell is tested once per point
    /// that reaches it but squared once in total.
    length_sq: T,
    count: u32,
    first_child: u32,
}

impl<T: Scalar, const D: usize> BhHot<T, D> {
    fn is_leaf(&self) -> bool {
        self.first_child == NO_CHILD
    }
}

/// Project the arena onto the fields the walk uses, preserving indices.
///
/// Runs on the installed pool. The projection is an order-preserving map over
/// independent nodes, so nothing about the result depends on how it is split;
/// left sequential it is a fixed cost the parallel traversal cannot amortise,
/// and it decided the sign of the previous commit at `n = 50 000`.
fn compact<T: Scalar, const D: usize>(tree: &BhTree<T, D>) -> Vec<BhHot<T, D>> {
    tree.nodes
        .par_iter()
        .map(|n| BhHot {
            com: n.com,
            mass: n.mass,
            length_sq: n.length * n.length,
            count: n.count,
            first_child: n.first_child,
        })
        .collect()
}

/// Accumulate the Barnes–Hut repulsion of every point into `out`.
///
/// A cell is accepted as a single body when `length / d < theta`, where `d`
/// is the unclamped distance from the point to the cell's center of mass.
/// Both sides are non-negative, so the test is applied in its squared form,
/// `length² < theta²·d²`, and the distance itself is never formed: the force
/// divides by the clamped `d²`, which the traversal already has. A `theta` of
/// zero or below squares to zero and accepts nothing, which is what an
/// unsquared comparison against a non-positive `theta` also does.
///
/// The distance entering the force is clamped to `Scalar::dist_floor()`,
/// matching the exact kernel. The clamp applies to the distance, so it enters
/// here as that floor squared.
///
/// Points are spread over the installed rayon pool. The tree is shared
/// immutably and each task carries its own traversal stack, so a point's
/// visiting order — and with it the order of its accumulation — is fixed
/// whatever the pool's width.
///
/// `out` is added to, so a caller combining several force terms zeroes it
/// once and calls each kernel in turn.
pub fn repulsion_bh<T: Scalar, const D: usize>(
    tree: &BhTree<T, D>,
    pos: &[[T; D]],
    mass: &[T],
    scaling_ratio: T,
    theta: T,
    out: &mut [[T; D]],
) {
    assert_eq!(pos.len(), mass.len(), "positions and masses must agree");
    assert_eq!(pos.len(), out.len(), "output buffer must match point count");
    if tree.nodes.is_empty() {
        return;
    }

    let floor = T::dist_floor();
    let floor_sq = floor * floor;
    let theta_sq = if theta > T::zero() {
        theta * theta
    } else {
        T::zero()
    };
    let n_children = 1u32 << D;
    let nodes = compact(tree);

    // A node expands into at most `n_children` entries and the tree is depth
    // capped, so this bound holds for the whole walk and the stack never
    // reallocates mid-traversal.
    let stack_cap = MAX_DEPTH as usize * n_children as usize;

    out.par_iter_mut().enumerate().for_each_init(
        || Vec::<u32>::with_capacity(stack_cap),
        |stack, (i, out_i)| {
            let x = pos[i];
            let m_i = mass[i];
            let mut acc = [T::zero(); D];

            stack.clear();
            if nodes[0].count != 0 {
                stack.push(0);
            }
            while let Some(node_idx) = stack.pop() {
                let node = &nodes[node_idx as usize];

                let mut delta = [T::zero(); D];
                let mut d_sq = T::zero();
                for d in 0..D {
                    delta[d] = node.com[d] - x[d];
                    d_sq += delta[d] * delta[d];
                }
                if node.is_leaf() || node.length_sq < theta_sq * d_sq {
                    let d_c_sq = if d_sq < floor_sq { floor_sq } else { d_sq };
                    let f = scaling_ratio * m_i * node.mass / d_c_sq;
                    for d in 0..D {
                        acc[d] -= f * delta[d];
                    }
                } else {
                    // Empty cells contribute nothing, so they are filtered here
                    // rather than after the pop. The surviving children keep
                    // their relative order, which fixes the order a point
                    // accumulates in.
                    //
                    // The children are contiguous, so taking them as one slice
                    // bounds-checks the block once instead of once per child.
                    let first = node.first_child as usize;
                    for (q, child) in nodes[first..first + n_children as usize].iter().enumerate() {
                        if child.count != 0 {
                            stack.push((first + q) as u32);
                        }
                    }
                }
            }

            for d in 0..D {
                out_i[d] += acc[d];
            }
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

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
        repulsion_bh(&tree, pos, mass, scaling_ratio, theta, &mut out);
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
        repulsion_bh(&tree, &pos, &mass, 2.0f32, 0.1f32, &mut out);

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
        repulsion_bh(&tree, &pos, &mass, 1.0, 0.5, &mut out);

        let alone = run_bh(&pos, &mass, 1.0, 0.5);
        for (combined, only) in out.iter().zip(&alone) {
            assert!((combined[0] - (only[0] + 1.5)).abs() < 1e-12);
            assert!((combined[1] - (only[1] - 0.25)).abs() < 1e-12);
        }
    }
}
