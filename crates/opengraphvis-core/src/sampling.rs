//! Negative-sampling estimates of the all-pairs repulsion.
//!
//! The exact repulsion sums over every pair and Barnes-Hut over a tree's
//! accepted cells; the kernel here sums over a few pairs drawn at random per
//! node, each weighted so that the sum estimates the exact one. It is the
//! repulsion of UMAP and of SNAP-tFDP (Chen et al.), restated so that it
//! keeps the guarantees every other kernel here keeps.
//!
//! # Determinism
//!
//! Both of those apply each sampled force the moment it is drawn, to both
//! nodes of the pair, from whichever thread drew it. That makes the result
//! depend on the thread schedule. Here a row owns its output, as in every
//! other kernel: node `i` draws its own negatives and adds their push to row
//! `i` alone, in the order it drew them, and the pushed-back half of a pair
//! is recovered from the other side by drawing in proportion to the pair
//! weight instead (see [`PairLaw::uniform_share`]). Every draw is a pure
//! function of `(seed, iteration, row, draw)` -- a counter-based hash rather
//! than a generator whose state the threads would share -- so the output is
//! bit-identical for every thread count, and a layout run in stages draws
//! exactly what one run of the same length would.
//!
//! # Budget
//!
//! Node `i` draws `k * nnz_i + ceil(k * nnz / n)` negatives per call, where
//! `nnz_i` is its number of stored edges. That is how many repulsive
//! interactions SNAP-tFDP gives a node per epoch: `k` along each of its own
//! edges, and on average `k nnz / n` as somebody else's negative. It also
//! means an isolated node still feels a repulsion.
//!
//! # The two samplers
//!
//! * [`Plan::Uniform`] draws from the whole graph, uniformly or in
//!   proportion to mass in the share the law asks for, and weights each draw
//!   by the inverse of its probability. The estimate is unbiased.
//! * [`Plan::Projection`] is UMAP 0.6's hard-negative mining. Nodes are
//!   ordered along a random direction, and a node draws uniformly from the
//!   `range` nodes nearest it in that order, which in the layout is a slab
//!   through it. Each draw carries one constant `scale` rather than its
//!   probability, which UMAP calibrates against uniform draws as the layout
//!   evolves. The estimate is biased toward near pairs, deliberately: those
//!   are the ones whose repulsion is not negligible.

use rayon::prelude::*;

use crate::laws::PairLaw;
use crate::scalar::Scalar;

/// The golden-ratio increment of SplitMix64.
const GOLDEN: u64 = 0x9e37_79b9_7f4a_7c15;

/// The SplitMix64 finaliser: a bijection on `u64` that scrambles every input
/// bit into every output bit.
#[inline(always)]
pub fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// The key of the draws one row makes in one iteration.
#[inline(always)]
pub fn stream(seed: u64, iteration: u64, row: u64) -> u64 {
    mix(mix(seed.wrapping_add(GOLDEN.wrapping_mul(iteration.wrapping_add(1)))) ^ row)
}

/// Draw `t` of a stream, uniform on `[0, 1)` with 53 random bits.
#[inline(always)]
pub fn uniform(key: u64, t: u64) -> f64 {
    (mix(key ^ t.wrapping_mul(GOLDEN)) >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

/// How many negatives each node draws: `k` per stored edge, plus `k` times
/// the mean number of stored edges, rounded up.
pub fn budgets(row_nnz: impl Iterator<Item = usize>, n: usize, nnz: usize, k: usize) -> Vec<usize> {
    let extra = if n == 0 { 0 } else { (k * nnz).div_ceil(n) };
    row_nnz.map(|deg| k * deg + extra).collect()
}

/// The running sum of the masses, in `f64` and in index order, and its
/// total: what drawing in proportion to mass searches.
pub fn mass_prefix<T: Scalar>(mass: &[T]) -> (Vec<f64>, f64) {
    let mut total = 0.0f64;
    let prefix = mass
        .iter()
        .map(|m| {
            total += m.to_f64().unwrap();
            total
        })
        .collect();
    (prefix, total)
}

/// The nodes in order of their projection onto `direction`, and each node's
/// position in that order.
///
/// Ties in the projection are broken by index, so the order is a function of
/// the layout alone and the parallel sort cannot reorder it. Zero is
/// normalised first, so `-0.0` and `0.0` tie as the NumPy reference has them.
pub fn projection_order<T: Scalar>(
    pos: &[T],
    dim: usize,
    direction: &[f64],
) -> (Vec<usize>, Vec<usize>) {
    let n = pos.len().checked_div(dim).unwrap_or(0);
    let projection: Vec<f64> = (0..n)
        .into_par_iter()
        .map(|i| {
            let mut p = 0.0f64;
            for (k, u) in direction.iter().enumerate() {
                p += pos[i * dim + k].to_f64().unwrap() * u;
            }
            p + 0.0
        })
        .collect();

    let mut order: Vec<usize> = (0..n).collect();
    order.par_sort_unstable_by(|&a, &b| projection[a].total_cmp(&projection[b]).then(a.cmp(&b)));

    let mut rank = vec![0usize; n];
    for (r, &i) in order.iter().enumerate() {
        rank[i] = r;
    }
    (order, rank)
}

/// Where a node's negatives come from.
#[derive(Clone, Copy, Debug)]
pub enum Plan<'a> {
    /// Uniformly or by mass over the whole graph, weighted by inverse
    /// probability. `prefix` and `total` are [`mass_prefix`].
    Uniform {
        seed: u64,
        iteration: u64,
        prefix: &'a [f64],
        total: f64,
    },
    /// Uniformly from a window of `range` nodes around the node's own
    /// position in `order`, each draw carrying `scale` times what a uniform
    /// draw over the whole graph would. `order` and `rank` are
    /// [`projection_order`].
    Projection {
        seed: u64,
        iteration: u64,
        order: &'a [usize],
        rank: &'a [usize],
        range: usize,
        scale: f64,
    },
}

/// Subtract the sampled repulsion from `out`.
///
/// Row `i` accumulates `w_t * law.pair_coef(m_i, m_s, d^2) * (x_s - x_i)`
/// over its draws `s`, in the order drawn, and the result is subtracted --
/// the same convention, clamp and coefficient as [`repulsion_exact`]. A draw
/// of `i` itself contributes nothing, which leaves the estimate unbiased,
/// since the exact sum has no `i = j` term either.
///
/// One implementation serves every dimensionality: the const-generic path
/// hands over its rows flattened, so the two paths are bit-equal by
/// construction rather than by mirroring.
///
/// [`repulsion_exact`]: crate::forces::repulsion_exact
pub fn repulsion_sampled<T: Scalar, K: PairLaw<T>>(
    pos: &[T],
    dim: usize,
    mass: &[T],
    budget: &[usize],
    plan: Plan<'_>,
    law: K,
    out: &mut [T],
) {
    let n = mass.len();
    assert_eq!(pos.len(), n * dim, "pos must hold n * dim coordinates");
    assert_eq!(out.len(), n * dim, "out must hold n * dim coordinates");
    assert_eq!(budget.len(), n, "budget must hold one count per node");
    if n < 2 {
        return;
    }

    let floor = law.floor();
    let n_f = n as f64;

    out.par_chunks_mut(dim).enumerate().for_each_init(
        || (vec![T::zero(); dim], vec![T::zero(); dim]),
        |(delta, acc), (i, out_i)| {
            let m = budget[i];
            if m == 0 {
                return;
            }
            let ib = i * dim;
            let mi = mass[i];
            acc.fill(T::zero());

            match plan {
                Plan::Uniform {
                    seed,
                    iteration,
                    prefix,
                    total,
                } => {
                    let key = stream(seed, iteration, i as u64);
                    let share = if total > 0.0 {
                        law.uniform_share(mi.to_f64().unwrap(), total / n_f)
                    } else {
                        1.0
                    };
                    let per_draw = 1.0 / m as f64;

                    for t in 0..m as u64 {
                        let pick = uniform(key, 2 * t);
                        let u = uniform(key, 2 * t + 1);
                        let s = if pick < share {
                            ((u * n_f) as usize).min(n - 1)
                        } else {
                            let target = u * total;
                            prefix.partition_point(|&p| p <= target).min(n - 1)
                        };
                        if s == i {
                            continue;
                        }

                        let ms = mass[s];
                        let mut probability = share / n_f;
                        if total > 0.0 {
                            probability += (1.0 - share) * ms.to_f64().unwrap() / total;
                        }
                        let weight = T::from_f64(per_draw / probability).unwrap();

                        accumulate(pos, dim, ib, s, mi, ms, weight, floor, law, delta, acc);
                    }
                }
                Plan::Projection {
                    seed,
                    iteration,
                    order,
                    rank,
                    range,
                    scale,
                } => {
                    let key = stream(seed, iteration, i as u64);
                    let range = range.clamp(1, n);
                    let start = rank[i].saturating_sub(range / 2).min(n - range);
                    let weight = T::from_f64(scale * n_f / m as f64).unwrap();

                    for t in 0..m as u64 {
                        let u = uniform(key, t);
                        let offset = ((u * range as f64) as usize).min(range - 1);
                        let s = order[start + offset];
                        if s == i {
                            continue;
                        }
                        accumulate(pos, dim, ib, s, mi, mass[s], weight, floor, law, delta, acc);
                    }
                }
            }

            for (o, a) in out_i.iter_mut().zip(acc.iter()) {
                *o -= *a;
            }
        },
    );
}

/// Add one drawn pair's weighted push to a row's accumulator.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn accumulate<T: Scalar, K: PairLaw<T>>(
    pos: &[T],
    dim: usize,
    ib: usize,
    s: usize,
    mi: T,
    ms: T,
    weight: T,
    floor: T,
    law: K,
    delta: &mut [T],
    acc: &mut [T],
) {
    let sb = s * dim;
    let mut d2 = T::zero();
    for (k, dk) in delta.iter_mut().enumerate() {
        *dk = pos[sb + k] - pos[ib + k];
        d2 += *dk * *dk;
    }

    // sqrt first, then clamp, exactly as the exact kernels do.
    let d = d2.sqrt().max(floor);
    let coef = law.pair_coef(mi, ms, d * d) * weight;

    for (a, dk) in acc.iter_mut().zip(delta.iter()) {
        *a += coef * *dk;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forces::repulsion_exact_dyn;
    use crate::forces::testutil::Xorshift;
    use crate::laws::{InverseSquare, InverseSquareMass, TRepulsion};

    /// A jittered grid with non-uniform masses. Every pair is at least about
    /// half a cell apart, so no single draw dominates a row's estimate and a
    /// few hundred seeds pin the mean down.
    fn cloud(n: usize, dim: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
        let mut rng = Xorshift::new(seed);
        let side = (n as f64).powf(1.0 / dim as f64).ceil() as usize;
        let pos = (0..n)
            .flat_map(|i| {
                let mut cell = i;
                (0..dim)
                    .map(|_| {
                        let c = (cell % side) as f64;
                        cell /= side;
                        c + 0.2 * rng.uniform()
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        let mass = (0..n).map(|_| 0.5 + rng.uniform().abs()).collect();
        (pos, mass)
    }

    #[test]
    fn draws_are_uniform_on_the_unit_interval_and_distinct_per_stream() {
        let key = stream(7, 3, 11);
        let draws: Vec<f64> = (0..10_000).map(|t| uniform(key, t)).collect();
        assert!(draws.iter().all(|u| (0.0..1.0).contains(u)));
        let mean = draws.iter().sum::<f64>() / draws.len() as f64;
        assert!((mean - 0.5).abs() < 0.01, "{mean}");

        assert_ne!(stream(7, 3, 11), stream(7, 4, 11));
        assert_ne!(stream(7, 3, 11), stream(7, 3, 12));
        assert_ne!(stream(7, 3, 11), stream(8, 3, 11));
    }

    #[test]
    fn the_budget_is_k_per_edge_plus_k_per_mean_edge() {
        // Degrees 0, 1, 2 over 3 nodes: nnz 3, so every node gets
        // ceil(2 * 3 / 3) = 2 on top of 2 per edge.
        assert_eq!(budgets([0, 1, 2].into_iter(), 3, 3, 2), vec![2, 4, 6]);
        assert_eq!(budgets([1, 1].into_iter(), 2, 2, 3), vec![6, 6]);
    }

    /// Averaged over many seeds, the uniform sampler converges on the exact
    /// sum, for a mass product, a one-sided mass and an additive weight.
    #[test]
    fn the_uniform_sampler_is_unbiased() {
        let (n, dim) = (40, 2);
        let (pos, mass) = cloud(n, dim, 0x51ab);
        let (prefix, total) = mass_prefix(&mass);
        let budget = vec![30usize; n];

        fn check<K: PairLaw<f64>>(
            law: K,
            pos: &[f64],
            mass: &[f64],
            budget: &[usize],
            prefix: &[f64],
            total: f64,
        ) {
            let (n, dim) = (mass.len(), 2);
            let mut exact = vec![0.0f64; n * dim];
            repulsion_exact_dyn(pos, dim, mass, law, &mut exact);

            let seeds = 1600;
            let mut mean = vec![0.0f64; n * dim];
            for seed in 0..seeds {
                let mut got = vec![0.0f64; n * dim];
                let plan = Plan::Uniform {
                    seed,
                    iteration: 0,
                    prefix,
                    total,
                };
                repulsion_sampled(pos, dim, mass, budget, plan, law, &mut got);
                for (m, g) in mean.iter_mut().zip(&got) {
                    *m += g / seeds as f64;
                }
            }

            let scale = exact.iter().fold(0.0f64, |a, x| a.max(x.abs()));
            let worst = mean
                .iter()
                .zip(&exact)
                .fold(0.0f64, |a, (m, e)| a.max((m - e).abs()));
            assert!(worst < 0.05 * scale, "worst {worst} against scale {scale}");
        }

        check(
            InverseSquareMass { scaling_ratio: 1.5 },
            &pos,
            &mass,
            &budget,
            &prefix,
            total,
        );
        check(
            InverseSquare { strength: 0.7 },
            &pos,
            &mass,
            &budget,
            &prefix,
            total,
        );
        check(
            TRepulsion { strength: 2.0 },
            &pos,
            &mass,
            &budget,
            &prefix,
            total,
        );
    }

    /// The same draws come out of every pool width.
    #[test]
    fn the_result_does_not_depend_on_the_thread_count() {
        let (n, dim) = (300, 3);
        let (pos, mass) = cloud(n, dim, 0xd00d);
        let (prefix, total) = mass_prefix(&mass);
        let budget: Vec<usize> = (0..n).map(|i| 3 + i % 7).collect();
        let direction = [0.6, -0.8, 0.0];
        let (order, rank) = projection_order(&pos, dim, &direction);

        let plans = [
            Plan::Uniform {
                seed: 5,
                iteration: 9,
                prefix: &prefix,
                total,
            },
            Plan::Projection {
                seed: 5,
                iteration: 9,
                order: &order,
                rank: &rank,
                range: 50,
                scale: 0.3,
            },
        ];
        for plan in plans {
            let run = |jobs| {
                crate::parallel::run_with_n_jobs(jobs, || {
                    let mut out = vec![0.0f64; n * dim];
                    let law = TRepulsion { strength: 1.0 };
                    repulsion_sampled(&pos, dim, &mass, &budget, plan, law, &mut out);
                    out
                })
            };
            let one = run(1);
            for jobs in [2, 3, 8] {
                assert_eq!(one, run(jobs), "{plan:?} at {jobs} threads");
            }
        }
    }

    #[test]
    fn the_projection_order_sorts_and_breaks_ties_by_index() {
        // x-projection with a tie between nodes 1 and 3, and a signed zero.
        let pos = [2.0, 0.0, -0.0, 0.0, 1.0, 5.0, -0.0, 7.0];
        let (order, rank) = projection_order(&pos, 2, &[1.0, 0.0]);
        assert_eq!(order, vec![1, 3, 2, 0]);
        assert_eq!(rank, vec![3, 0, 2, 1]);
    }

    /// With a window covering the whole graph and a unit scale, every draw
    /// is a uniform draw over the graph weighted by `n / m`, so the
    /// projection sampler converges on the exact sum too.
    #[test]
    fn a_whole_graph_window_at_unit_scale_is_unbiased() {
        let (n, dim) = (30, 2);
        let (pos, mass) = cloud(n, dim, 0xa11);
        let law = InverseSquareMass { scaling_ratio: 1.0 };
        let mut exact = vec![0.0f64; n * dim];
        repulsion_exact_dyn(&pos, dim, &mass, law, &mut exact);

        let budget = vec![40usize; n];
        let (order, rank) = projection_order(&pos, dim, &[0.0, 1.0]);
        let seeds = 600;
        let mut mean = vec![0.0f64; n * dim];
        for seed in 0..seeds {
            let mut got = vec![0.0f64; n * dim];
            let plan = Plan::Projection {
                seed,
                iteration: 0,
                order: &order,
                rank: &rank,
                range: n,
                scale: 1.0,
            };
            repulsion_sampled(&pos, dim, &mass, &budget, plan, law, &mut got);
            for (m, g) in mean.iter_mut().zip(&got) {
                *m += g / seeds as f64;
            }
        }
        let scale = exact.iter().fold(0.0f64, |a, x| a.max(x.abs()));
        let worst = mean
            .iter()
            .zip(&exact)
            .fold(0.0f64, |a, (m, e)| a.max((m - e).abs()));
        assert!(worst < 0.05 * scale, "worst {worst} against scale {scale}");
    }

    /// A narrow window only ever draws nodes near the source in the order.
    #[test]
    fn a_narrow_window_draws_from_the_neighbourhood_in_the_order() {
        let n = 100;
        // Nodes on a line at x = i, so the order is the identity.
        let pos: Vec<f64> = (0..n).flat_map(|i| [i as f64, 0.0]).collect();
        let mass = vec![1.0f64; n];
        let (order, rank) = projection_order(&pos, 2, &[1.0, 0.0]);
        assert_eq!(order, (0..n).collect::<Vec<_>>());

        // A single node with budget, far from the far end of the line: its
        // push must come only from nodes within the window of 10 around it.
        let mut budget = vec![0usize; n];
        budget[50] = 200;
        let law = InverseSquare { strength: 1.0 };
        let mut out = vec![0.0f64; n * 2];
        let plan = Plan::Projection {
            seed: 1,
            iteration: 0,
            order: &order,
            rank: &rank,
            range: 10,
            scale: 1.0,
        };
        repulsion_sampled(&pos, 2, &mass, &budget, plan, law, &mut out);

        // Row 50 alone is touched, and since the window [45, 55) is
        // nearly balanced around it, the push is small next to what a
        // one-sided window would give.
        assert!(out
            .iter()
            .enumerate()
            .all(|(k, v)| k / 2 == 50 || *v == 0.0));
        assert!(out[100] != 0.0);

        // The window ends at the line's end for a node near it, so every
        // draw is on one side and the push points the other way.
        let mut budget = vec![0usize; n];
        budget[98] = 200;
        let mut out = vec![0.0f64; n * 2];
        repulsion_sampled(&pos, 2, &mass, &budget, plan, law, &mut out);
        assert!(out[196] > 0.0, "{}", out[196]);
    }
}
