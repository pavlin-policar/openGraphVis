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
//! That is what makes the vector kernels here bit-for-bit equal to the scalar
//! one, and it is checked rather than assumed -- see
//! `vector_path_matches_the_scalar_path`. Vectorizing across the *list*
//! instead would reassociate, and no kernel here does it.
//!
//! Every intrinsic used is IEEE-754 correctly rounded and none is a fused
//! multiply-add.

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
        for (d, delta_d) in delta.iter_mut().enumerate() {
            for (j, e_out) in delta_d.iter_mut().enumerate() {
                let e = pull.com[d] - block.px[d][j];
                *e_out = e;
                d_sq[j] += e * e;
            }
        }

        let mut f = [T::zero(); GROUP];
        for j in 0..GROUP {
            let d_c_sq = if d_sq[j] < floor_sq {
                floor_sq
            } else {
                d_sq[j]
            };
            f[j] = scaling_ratio * block.pm[j] * pull.mass / d_c_sq;
        }

        for (acc_d, delta_d) in acc.iter_mut().zip(delta.iter()) {
            for (j, a) in acc_d.iter_mut().enumerate() {
                *a -= f[j] * delta_d[j];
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
        // NEON is part of the aarch64 baseline, so there is nothing to
        // detect at run time.
        #[cfg(target_arch = "aarch64")]
        unsafe {
            neon::block_sum(list, block, scaling_ratio, floor_sq, acc)
        }

        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") {
                unsafe { avx2::block_sum(list, block, scaling_ratio, floor_sq, acc) };
                return;
            }
            scalar_block_sum(list, block, scaling_ratio, floor_sq, acc)
        }

        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        scalar_block_sum(list, block, scaling_ratio, floor_sq, acc)
    }
}

/// GROUP points in four-wide lanes: two vectors per coordinate.
#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{Block, Pull, GROUP};
    use core::arch::aarch64::*;

    /// # Safety
    /// NEON is baseline on aarch64; the loads and stores stay inside the
    /// fixed-size arrays of `block` and `acc`.
    pub unsafe fn block_sum<const D: usize>(
        list: &[Pull<f32, D>],
        block: &Block<f32, D>,
        scaling_ratio: f32,
        floor_sq: f32,
        acc: &mut [[f32; GROUP]; D],
    ) {
        const HALVES: usize = GROUP / 4;

        let mut x = [[vdupq_n_f32(0.0); HALVES]; D];
        for (d, x_d) in x.iter_mut().enumerate() {
            for (h, x_dh) in x_d.iter_mut().enumerate() {
                *x_dh = vld1q_f32(block.px[d].as_ptr().add(4 * h));
            }
        }

        let floor = vdupq_n_f32(floor_sq);
        let ratio = vdupq_n_f32(scaling_ratio);
        let mut rm = [vdupq_n_f32(0.0); HALVES];
        let mut a = [[vdupq_n_f32(0.0); HALVES]; D];
        for (h, rm_h) in rm.iter_mut().enumerate() {
            *rm_h = vmulq_f32(ratio, vld1q_f32(block.pm.as_ptr().add(4 * h)));
            for (d, a_d) in a.iter_mut().enumerate() {
                a_d[h] = vld1q_f32(acc[d].as_ptr().add(4 * h));
            }
        }

        for pull in list.iter() {
            let cm = vdupq_n_f32(pull.mass);
            for h in 0..HALVES {
                let mut delta = [vdupq_n_f32(0.0); D];
                let mut d_sq = vdupq_n_f32(0.0);
                for (d, delta_d) in delta.iter_mut().enumerate() {
                    let e = vsubq_f32(vdupq_n_f32(pull.com[d]), x[d][h]);
                    *delta_d = e;
                    d_sq = vaddq_f32(d_sq, vmulq_f32(e, e));
                }

                let d_c_sq = vbslq_f32(vcltq_f32(d_sq, floor), floor, d_sq);
                let f = vdivq_f32(vmulq_f32(rm[h], cm), d_c_sq);

                for (a_d, delta_d) in a.iter_mut().zip(delta.iter()) {
                    a_d[h] = vsubq_f32(a_d[h], vmulq_f32(f, *delta_d));
                }
            }
        }

        for (d, a_d) in a.iter().enumerate() {
            for (h, a_dh) in a_d.iter().enumerate() {
                vst1q_f32(acc[d].as_mut_ptr().add(4 * h), *a_dh);
            }
        }
    }
}

/// GROUP points in one eight-wide lane per coordinate.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{Block, Pull, GROUP};
    use core::arch::x86_64::*;

    /// # Safety
    /// The caller must have checked for AVX2. The loads and stores stay
    /// inside the fixed-size arrays of `block` and `acc`.
    #[target_feature(enable = "avx2")]
    pub unsafe fn block_sum<const D: usize>(
        list: &[Pull<f32, D>],
        block: &Block<f32, D>,
        scaling_ratio: f32,
        floor_sq: f32,
        acc: &mut [[f32; GROUP]; D],
    ) {
        // One 256-bit register holds the whole block.
        let mut x = [_mm256_setzero_ps(); D];
        let mut a = [_mm256_setzero_ps(); D];
        for (d, (x_d, a_d)) in x.iter_mut().zip(a.iter_mut()).enumerate() {
            *x_d = _mm256_loadu_ps(block.px[d].as_ptr());
            *a_d = _mm256_loadu_ps(acc[d].as_ptr());
        }

        let floor = _mm256_set1_ps(floor_sq);
        let rm = _mm256_mul_ps(
            _mm256_set1_ps(scaling_ratio),
            _mm256_loadu_ps(block.pm.as_ptr()),
        );

        for pull in list.iter() {
            let cm = _mm256_set1_ps(pull.mass);

            let mut delta = [_mm256_setzero_ps(); D];
            let mut d_sq = _mm256_setzero_ps();
            for (d, delta_d) in delta.iter_mut().enumerate() {
                let e = _mm256_sub_ps(_mm256_set1_ps(pull.com[d]), x[d]);
                *delta_d = e;
                d_sq = _mm256_add_ps(d_sq, _mm256_mul_ps(e, e));
            }

            // `d_sq < floor` selects the floor, matching `if d_sq < floor_sq`:
            // an unordered compare is false, so a NaN keeps `d_sq` in both.
            let below = _mm256_cmp_ps::<_CMP_LT_OQ>(d_sq, floor);
            let d_c_sq = _mm256_blendv_ps(d_sq, floor, below);
            let f = _mm256_div_ps(_mm256_mul_ps(rm, cm), d_c_sq);

            for (a_d, delta_d) in a.iter_mut().zip(delta.iter()) {
                *a_d = _mm256_sub_ps(*a_d, _mm256_mul_ps(f, *delta_d));
            }
        }

        for (acc_d, a_d) in acc.iter_mut().zip(a.iter()) {
            _mm256_storeu_ps(acc_d.as_mut_ptr(), *a_d);
        }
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

        for (x, y) in acc[0][1..].iter().zip(acc[1][1..].iter()) {
            assert_eq!(*x, 0.0);
            assert_eq!(*y, 0.0);
        }
        assert!(acc[0][0] != 0.0);
    }
}
