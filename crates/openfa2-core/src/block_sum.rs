//! The Barnes--Hut summation over one block's interaction list.
//!
//! A block of `GROUP` points shares one descent, so the same list of accepted
//! cells is summed once per point. Putting those points in the lanes of a
//! vector register and broadcasting each cell across them is the one axis of
//! this loop that vectorizes for free: every lane performs the same operations
//! in the same order the scalar loop performs for its point, so each point's
//! coordinate is still accumulated over the list sequentially and in ascending
//! index order.
//!
//! That property is what a vector kernel for a scalar type has to preserve,
//! and `vector_path_matches_the_scalar_path` holds it to bit equality rather
//! than to a tolerance. Vectorizing across the *list* instead would
//! reassociate, and no kernel here does it.

use crate::scalar::Scalar;

/// How many consecutive points along the Morton curve share one descent.
pub const GROUP: usize = 8;

/// One accepted cell, reduced to what the summation reads.
#[derive(Clone, Copy)]
pub struct Pull<T, const D: usize> {
    pub com: [T; D],
    pub mass: T,
}

/// A block, transposed: `px[d][j]` is point `j`'s `d`-th coordinate.
///
/// Short blocks are padded to `GROUP` with zero-mass copies of the first
/// point, so a padded lane contributes nothing and the loop length is a
/// constant the compiler knows.
pub struct Block<T, const D: usize> {
    pub px: [[T; GROUP]; D],
    pub pm: [T; GROUP],
}

impl<T: Scalar, const D: usize> Block<T, D> {
    pub fn new(points: &[[T; D]], mass: &[T]) -> Self {
        let mut px = [[T::zero(); GROUP]; D];
        let mut pm = [T::zero(); GROUP];
        for j in 0..GROUP {
            let src = if j < points.len() { j } else { 0 };
            for d in 0..D {
                px[d][j] = points[src][d];
            }
            if j < mass.len() {
                pm[j] = mass[j];
            }
        }
        Self { px, pm }
    }
}

/// The summation, dispatched on the scalar type.
///
/// The type decides which register width applies, so the choice belongs to the
/// type rather than to a runtime test on a generic parameter. `f64` has no
/// vector kernel here and takes the scalar path.
pub trait BlockSum: Scalar {
    fn block_sum<const D: usize>(
        list: &[Pull<Self, D>],
        block: &Block<Self, D>,
        scaling_ratio: Self,
        floor_sq: Self,
        acc: &mut [[Self; GROUP]; D],
    );
}

/// The reference summation. Every vector kernel reproduces this exactly.
pub fn scalar_block_sum<T: Scalar, const D: usize>(
    list: &[Pull<T, D>],
    block: &Block<T, D>,
    scaling_ratio: T,
    floor_sq: T,
    acc: &mut [[T; GROUP]; D],
) {
    for pull in list.iter() {
        let mut delta = [[T::zero(); GROUP]; D];
        let mut d_sq = [T::zero(); GROUP];
        for d in 0..D {
            for j in 0..GROUP {
                let e = pull.com[d] - block.px[d][j];
                delta[d][j] = e;
                d_sq[j] += e * e;
            }
        }

        let mut f = [T::zero(); GROUP];
        for j in 0..GROUP {
            let d_c_sq = if d_sq[j] < floor_sq { floor_sq } else { d_sq[j] };
            f[j] = scaling_ratio * block.pm[j] * pull.mass / d_c_sq;
        }

        for d in 0..D {
            for j in 0..GROUP {
                acc[d][j] -= f[j] * delta[d][j];
            }
        }
    }
}

impl BlockSum for f64 {
    fn block_sum<const D: usize>(
        list: &[Pull<f64, D>],
        block: &Block<f64, D>,
        scaling_ratio: f64,
        floor_sq: f64,
        acc: &mut [[f64; GROUP]; D],
    ) {
        scalar_block_sum(list, block, scaling_ratio, floor_sq, acc)
    }
}

impl BlockSum for f32 {
    fn block_sum<const D: usize>(
        list: &[Pull<f32, D>],
        block: &Block<f32, D>,
        scaling_ratio: f32,
        floor_sq: f32,
        acc: &mut [[f32; GROUP]; D],
    ) {
        scalar_block_sum(list, block, scaling_ratio, floor_sq, acc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic xorshift64, so the test depends on no RNG crate.
    struct XorShift64(u64);

    impl XorShift64 {
        fn next_f32(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 40) as f32 / 16777216.0) * 4.0 - 2.0
        }
    }

    fn case<const D: usize>(seed: u64, n_pulls: usize, n_points: usize) {
        let mut rng = XorShift64(seed);

        let mut points = Vec::new();
        let mut mass = Vec::new();
        for _ in 0..n_points {
            let mut p = [0.0f32; D];
            for c in p.iter_mut() {
                *c = rng.next_f32();
            }
            points.push(p);
            mass.push(rng.next_f32().abs() + 0.5);
        }

        let mut list = Vec::new();
        for _ in 0..n_pulls {
            let mut com = [0.0f32; D];
            for c in com.iter_mut() {
                *c = rng.next_f32();
            }
            list.push(Pull {
                com,
                mass: rng.next_f32().abs() + 0.5,
            });
        }

        let block = Block::<f32, D>::new(&points, &mass);
        let floor_sq = 0.01f32 * 0.01;

        let mut want = [[0.0f32; GROUP]; D];
        scalar_block_sum(&list, &block, 2.0, floor_sq, &mut want);

        let mut got = [[0.0f32; GROUP]; D];
        f32::block_sum(&list, &block, 2.0, floor_sq, &mut got);

        for d in 0..D {
            for j in 0..n_points {
                assert_eq!(
                    got[d][j].to_bits(),
                    want[d][j].to_bits(),
                    "D={D} seed={seed} pulls={n_pulls} points={n_points} d={d} j={j}"
                );
            }
        }
    }

    /// The vector kernel must reproduce the scalar sum bit for bit.
    ///
    /// Not "to within a tolerance": the whole reason to vectorize across the
    /// block rather than across the list is that it changes nothing about the
    /// arithmetic, and a tolerance would hide the day that stops being true.
    #[test]
    fn vector_path_matches_the_scalar_path() {
        for seed in 1..6 {
            // Short blocks exercise the padded lanes; long lists exercise the
            // accumulation the padding must not disturb.
            for &pulls in &[0usize, 1, 3, 17, 260] {
                for &points in &[1usize, 5, GROUP] {
                    case::<1>(seed, pulls, points);
                    case::<2>(seed, pulls, points);
                    case::<3>(seed, pulls, points);
                }
            }
        }
    }

    /// A padded lane carries zero mass, so it can never reach an accumulator.
    #[test]
    fn padding_does_not_reach_the_result() {
        let points = [[0.5f32, -0.25]];
        let mass = [1.5f32];
        let block = Block::<f32, 2>::new(&points, &mass);

        for j in 1..GROUP {
            assert_eq!(block.pm[j], 0.0);
            assert_eq!(block.px[0][j], points[0][0]);
        }

        let list = vec![Pull {
            com: [3.0f32, 4.0],
            mass: 2.0,
        }];
        let mut acc = [[0.0f32; GROUP]; 2];
        f32::block_sum(&list, &block, 2.0, 0.0001, &mut acc);

        for j in 1..GROUP {
            assert_eq!(acc[0][j], 0.0);
            assert_eq!(acc[1][j], 0.0);
        }
        assert!(acc[0][0] != 0.0);
    }
}
