//! Morton (Z-order) keys, and the radix sort that orders points by them.
//!
//! Interleaving the bits of the quantized coordinates gives a point a key whose
//! leading `D·k` bits name the cell it occupies at depth `k`. Two consequences
//! are used here: points sorted by the key are grouped so that spatial
//! neighbours are adjacent, and every cell of the tree is one contiguous run of
//! the sorted order.

use rayon::prelude::*;

use crate::scalar::Scalar;

/// Bits of each coordinate that fit in a 64-bit key at dimension `dim`.
///
/// Capped at 32 so that a one-dimensional key does not ask for a 64-bit shift,
/// which is undefined. The cap also bounds the depth the key can distinguish:
/// 32 levels at `dim = 1` or `2`, 21 at `3`, 8 at `8`. That is below the tree's
/// depth cap of 48, so points closer together than the key can separate are
/// treated as one — which is the same outcome the depth cap already produces.
pub fn bits_per_dim(dim: usize) -> u32 {
    ((64 / dim.max(1)) as u32).min(32)
}

/// Spread `v`'s low `bits` bits so that each occupies every `dim`-th position.
///
/// The two- and three-dimensional cases use the standard shift-and-mask
/// doubling rather than a loop over bits, because this runs once per point per
/// dimension and a bit loop costs more than the tree build it feeds.
fn spread(v: u64, dim: usize, bits: u32) -> u64 {
    match dim {
        2 => {
            let mut x = v & 0x0000_0000_ffff_ffff;
            x = (x | (x << 16)) & 0x0000_ffff_0000_ffff;
            x = (x | (x << 8)) & 0x00ff_00ff_00ff_00ff;
            x = (x | (x << 4)) & 0x0f0f_0f0f_0f0f_0f0f;
            x = (x | (x << 2)) & 0x3333_3333_3333_3333;
            x = (x | (x << 1)) & 0x5555_5555_5555_5555;
            x
        }
        3 => {
            let mut x = v & 0x0000_0000_001f_ffff;
            x = (x | (x << 32)) & 0x001f_0000_0000_ffff;
            x = (x | (x << 16)) & 0x001f_0000_ff00_00ff;
            x = (x | (x << 8)) & 0x100f_00f0_0f00_f00f;
            x = (x | (x << 4)) & 0x10c3_0c30_c30c_30c3;
            x = (x | (x << 2)) & 0x1249_2492_4924_9249;
            x
        }
        _ => {
            let mut out = 0u64;
            for b in 0..bits {
                out |= ((v >> b) & 1) << (b as usize * dim);
            }
            out
        }
    }
}

/// Morton keys for `pos` over an explicit cube.
///
/// `lo` is the cube's low corner and `extent` its side, the same on every axis.
/// The cube must be the one the tree subdivides, or the key's cells and the
/// tree's cells do not coincide and the key names nothing useful.
///
/// A cube of zero extent — every point identical, or a single point — gives
/// every point the key zero, which leaves the sort an identity and the tree a
/// single cell.
pub fn keys_in_cube<T: Scalar>(pos: &[T], dim: usize, lo: &[T], extent: T) -> Vec<u64> {
    let bits = bits_per_dim(dim);
    let scale = ((1u64 << bits) - 1) as f64;
    let extent = extent.to_f64().unwrap_or(0.0);
    let inv = if extent > 0.0 && extent.is_finite() {
        scale / extent
    } else {
        0.0
    };

    // A key depends on its own point and nothing else, so the map is spread
    // over the installed pool. `collect` into a `Vec` keeps the order, and each
    // key is computed by exactly the arithmetic the sequential form used, so
    // the result does not depend on the worker count.
    pos.par_chunks_exact(dim.max(1))
        .map(|p| {
            let mut key = 0u64;
            for (d, c) in p.iter().enumerate() {
                let v = c.to_f64().unwrap_or(0.0);
                let base = lo[d].to_f64().unwrap_or(0.0);
                let q = ((v - base) * inv).clamp(0.0, scale) as u64;
                key |= spread(q, dim, bits) << d;
            }
            key
        })
        .collect()
}

/// The child slot a key selects at `depth`, i.e. its `dim` bits at that level.
///
/// Depth 0 is the root's own subdivision, so the slot comes from the key's
/// most significant `dim` bits.
pub fn slot_at(key: u64, dim: usize, depth: u32) -> u32 {
    let bits = bits_per_dim(dim);
    if depth >= bits {
        return 0;
    }
    let shift = (bits - 1 - depth) as usize * dim;
    ((key >> shift) & ((1u64 << dim) - 1)) as u32
}

/// Morton keys over the point cloud's own per-axis bounding box.
///
/// Used where only a spatial grouping is wanted and the cells need not line up
/// with any tree.
pub fn keys<T: Scalar>(pos: &[T], dim: usize) -> Vec<u64> {
    let n = pos.len().checked_div(dim).unwrap_or(0);
    let bits = bits_per_dim(dim);
    let scale = ((1u64 << bits) - 1) as f64;

    let mut lo = vec![f64::INFINITY; dim];
    let mut hi = vec![f64::NEG_INFINITY; dim];
    for i in 0..n {
        for d in 0..dim {
            let v = pos[i * dim + d].to_f64().unwrap_or(0.0);
            if v < lo[d] {
                lo[d] = v;
            }
            if v > hi[d] {
                hi[d] = v;
            }
        }
    }

    let inv: Vec<f64> = (0..dim)
        .map(|d| {
            let extent = hi[d] - lo[d];
            if extent > 0.0 && extent.is_finite() {
                scale / extent
            } else {
                0.0
            }
        })
        .collect();

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut key = 0u64;
        for d in 0..dim {
            let v = pos[i * dim + d].to_f64().unwrap_or(0.0);
            let q = ((v - lo[d]) * inv[d]).clamp(0.0, scale) as u64;
            key |= spread(q, dim, bits) << d;
        }
        out.push(key);
    }
    out
}

/// Indices `0..keys.len()`, ordered by key ascending.
///
/// A least-significant-digit radix sort over 16-bit digits: four passes, and
/// the 65 536 counters stay small enough to live in cache. A pass whose digit
/// is identical for every key would only copy the buffers, so it is skipped —
/// on clustered data, which is what a layout produces, that is most of them.
///
/// All four histograms are taken in one sweep of the keys. The keys are the
/// larger array by far and reading them once rather than four times is most of
/// what this costs; it also decides which passes can be skipped before any of
/// them runs.
///
/// The sort is stable, so points sharing a key keep their original relative
/// order and the result is a deterministic function of the input alone.
pub fn order_by_key(keys: &[u64]) -> Vec<u32> {
    const PASSES: usize = 4;
    const RADIX: usize = 1 << 16;

    let n = keys.len();
    let mut src: Vec<u32> = (0..n as u32).collect();
    if n < 2 {
        return src;
    }

    let mut counts = vec![0u32; PASSES * RADIX];
    for &k in keys {
        for (pass, chunk) in counts.as_chunks_mut::<RADIX>().0.iter_mut().enumerate() {
            chunk[((k >> (pass * 16)) & 0xffff) as usize] += 1;
        }
    }

    let mut dst: Vec<u32> = vec![0; n];
    for (pass, counts) in counts.as_chunks_mut::<RADIX>().0.iter_mut().enumerate() {
        let shift = pass * 16;
        // Every key agreeing on this digit means the pass is a copy.
        if counts.iter().any(|&c| c as usize == n) {
            continue;
        }

        let mut total = 0u32;
        for c in counts.iter_mut() {
            let this = *c;
            *c = total;
            total += this;
        }
        for &i in &src {
            let digit = ((keys[i as usize] >> shift) & 0xffff) as usize;
            dst[counts[digit] as usize] = i;
            counts[digit] += 1;
        }
        std::mem::swap(&mut src, &mut dst);
    }
    src
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_key_orders_points_by_cell_at_every_depth() {
        // Two points in the same quadrant of the root share their leading two
        // bits; a point in another quadrant does not.
        let pos = vec![0.1f64, 0.1, 0.2, 0.2, 0.9, 0.9];
        let k = keys(&pos, 2);
        let bits = bits_per_dim(2);
        let top = |v: u64| v >> (2 * (bits - 1));
        assert_eq!(top(k[0]), top(k[1]), "same quadrant");
        assert_ne!(top(k[0]), top(k[2]), "different quadrant");
    }

    #[test]
    fn the_order_is_ascending_by_key() {
        let pos: Vec<f64> = (0..400).map(|i| ((i * 37) % 101) as f64).collect();
        let k = keys(&pos, 2);
        let order = order_by_key(&k);
        assert_eq!(order.len(), k.len());
        for w in order.windows(2) {
            assert!(k[w[0] as usize] <= k[w[1] as usize], "not sorted");
        }
        let mut seen = order.clone();
        seen.sort_unstable();
        let all: Vec<u32> = (0..k.len() as u32).collect();
        assert_eq!(seen, all, "the order must be a permutation");
    }

    #[test]
    fn equal_keys_keep_their_original_order() {
        // Every point coincident: one key, so the sort must be the identity.
        let pos = vec![1.0f64; 64];
        let k = keys(&pos, 2);
        assert!(k.iter().all(|&x| x == k[0]));
        let order = order_by_key(&k);
        assert_eq!(order, (0..32u32).collect::<Vec<_>>());
    }

    #[test]
    fn a_degenerate_axis_does_not_divide_by_zero() {
        // Every y identical; x varies. Keys must stay finite and distinct in x.
        let pos = vec![0.0f64, 5.0, 1.0, 5.0, 2.0, 5.0];
        let k = keys(&pos, 2);
        assert_ne!(k[0], k[1]);
        assert_ne!(k[1], k[2]);
    }

    #[test]
    fn three_dimensional_keys_interleave_three_ways() {
        let pos = vec![0.0f64, 0.0, 0.0, 1.0, 1.0, 1.0];
        let k = keys(&pos, 3);
        assert_eq!(k[0], 0);
        // All three coordinates at the top of the range sets every bit the
        // three spreads can reach.
        let bits = bits_per_dim(3);
        let mut want = 0u64;
        for b in 0..bits {
            for d in 0..3 {
                want |= 1 << (b as usize * 3 + d);
            }
        }
        assert_eq!(k[1], want);
    }
}
