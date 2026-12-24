//! Flat-arena Barnes–Hut tree over a dimension fixed at runtime.
//!
//! The twin of [`crate::tree::BhTree`]: same geometry, same centre-of-mass
//! recurrence, same coincidence rule and depth cap. Per-node vectors live in
//! flat `Vec<T>` buffers indexed `node_idx * dim + d`.

use crate::morton;
use crate::scalar::Scalar;
use crate::tree::{MAX_DEPTH, NO_CHILD};

/// Largest dimension a Barnes–Hut tree may be built in; a split allocates
/// `2^dim` children.
pub const MAX_BH_DIM: usize = 8;

/// A single cell of the tree. Its `center` and `com` live in the owning
/// [`BhTreeDyn`].
#[derive(Clone, Copy, Debug)]
pub struct BhNodeDyn<T> {
    /// Full edge length of the cell, equal along every dimension.
    pub length: T,
    /// Summed mass of the contained points.
    pub mass: T,
    /// Number of contained points.
    pub count: u32,
    /// Arena index of child 0; the `2^dim` children are contiguous from there.
    pub first_child: u32,
    pub depth: u16,
}

impl<T> BhNodeDyn<T> {
    pub fn is_leaf(&self) -> bool {
        self.first_child == NO_CHILD
    }

    /// Arena index of child `q`, or `None` for a leaf.
    pub fn child(&self, q: usize) -> Option<u32> {
        if self.is_leaf() {
            None
        } else {
            Some(self.first_child + q as u32)
        }
    }
}

/// Barnes–Hut tree stored as a flat arena; `nodes[0]` is the root.
#[derive(Clone, Debug)]
pub struct BhTreeDyn<T> {
    pub nodes: Vec<BhNodeDyn<T>>,
    /// Point indices in Morton order, as in the const-generic twin.
    pub order: Vec<u32>,
    dim: usize,
    children_per_node: usize,
    center: Vec<T>,
    com: Vec<T>,
}

impl<T: Scalar> BhTreeDyn<T> {
    /// Build over a flat row-major `(n * dim,)` coordinate slice.
    pub fn build(pos: &[T], dim: usize, mass: &[T]) -> Self {
        debug_assert!(dim >= 1, "dimension must be positive");
        debug_assert!(
            dim <= MAX_BH_DIM,
            "a split allocates 2^dim children; dim must not exceed {MAX_BH_DIM}"
        );
        assert_eq!(
            pos.len(),
            mass.len() * dim,
            "positions and masses must agree on the node count"
        );

        let n = mass.len();
        let mut center = vec![T::zero(); dim];
        let mut length = T::zero();
        if n > 0 {
            let mut lo = pos[..dim].to_vec();
            let mut hi = lo.clone();
            for i in 1..n {
                let base = i * dim;
                for d in 0..dim {
                    let v = pos[base + d];
                    if v < lo[d] {
                        lo[d] = v;
                    }
                    if v > hi[d] {
                        hi[d] = v;
                    }
                }
            }
            let half = T::from_f64(0.5).unwrap();
            for d in 0..dim {
                center[d] = (lo[d] + hi[d]) * half;
                let extent = hi[d] - lo[d];
                if extent > length {
                    length = extent;
                }
            }
        }

        let mut tree = Self {
            order: Vec::new(),
            nodes: vec![BhNodeDyn {
                length,
                mass: T::zero(),
                count: 0,
                first_child: NO_CHILD,
                depth: 0,
            }],
            dim,
            children_per_node: 1usize << dim,
            center,
            com: vec![T::zero(); dim],
        };

        // The Morton key quantizes the cell the tree subdivides, not the
        // point cloud's per-axis extent, so the key's cells and the tree's
        // cells coincide. Mirrors the const-generic twin operand for operand;
        // the two are held bit-equal at dim 1, 2 and 3.
        let half = T::from_f64(0.5).unwrap();
        let cube_lo: Vec<T> = (0..dim).map(|d| tree.center[d] - length * half).collect();
        let mut keys = morton::keys_in_cube(pos, dim, &cube_lo, length);
        tree.order = morton::order_by_key(&keys);

        if n > 0 {
            tree.partition(0, 0, n, 0, 0, pos, mass, &mut keys);
        }
        tree
    }

    /// Fill node `idx` from the points at `order[lo..hi)`, splitting unless
    /// they all coincide. Mirrors `BhTree::partition`.
    // The recursion carries the node, its range, its depth and the three
    // inputs; bundling them into a struct would only rename them.
    #[allow(clippy::too_many_arguments)]
    fn partition(
        &mut self,
        idx: usize,
        lo: usize,
        hi: usize,
        depth: u16,
        mut key_depth: u16,
        pos: &[T],
        mass: &[T],
        keys: &mut [u64],
    ) {
        let dim = self.dim;
        let mut separable = hi - lo > 1 && depth < MAX_DEPTH;

        if separable && keys[self.order[lo] as usize] == keys[self.order[hi - 1] as usize] {
            separable = self.rekey(idx, lo, hi, pos, keys);
            key_depth = depth;
        }

        if !separable {
            self.accumulate_points(idx, lo, hi, pos, mass);
            return;
        }

        let base = self.split(idx);
        let child_depth = depth + 1;

        let mut start = lo;
        while start < hi {
            let slot = morton::slot_at(
                keys[self.order[start] as usize],
                dim,
                (depth - key_depth) as u32,
            );
            let mut stop = start + 1;
            while stop < hi
                && morton::slot_at(
                    keys[self.order[stop] as usize],
                    dim,
                    (depth - key_depth) as u32,
                ) == slot
            {
                stop += 1;
            }
            self.partition(
                base as usize + slot as usize,
                start,
                stop,
                child_depth,
                key_depth,
                pos,
                mass,
                keys,
            );
            start = stop;
        }

        self.accumulate_children(idx, base);
    }

    /// Mirrors `BhTree::rekey`.
    fn rekey(&mut self, idx: usize, lo: usize, hi: usize, pos: &[T], keys: &mut [u64]) -> bool {
        let dim = self.dim;
        let range = &mut self.order[lo..hi];
        let row = |p: u32| &pos[p as usize * dim..(p as usize + 1) * dim];

        let mut low = row(range[0]).to_vec();
        let mut high = low.clone();
        for &p in &range[1..] {
            for (d, &v) in row(p).iter().enumerate() {
                if v < low[d] {
                    low[d] = v;
                }
                if v > high[d] {
                    high[d] = v;
                }
            }
        }

        let mut length = T::zero();
        for d in 0..dim {
            let extent = high[d] - low[d];
            if extent > length {
                length = extent;
            }
        }
        if length <= T::zero() {
            return false;
        }

        let half = T::from_f64(0.5).unwrap();
        self.nodes[idx].length = length;
        for d in 0..dim {
            self.center[idx * dim + d] = low[d] + length * half;
        }

        let own: Vec<T> = range.iter().flat_map(|&p| row(p)).copied().collect();
        let new = morton::keys_in_cube(&own, dim, &low, length);
        for (&p, key) in range.iter().zip(new) {
            keys[p as usize] = key;
        }
        range.sort_by_key(|&p| keys[p as usize]);
        keys[range[0] as usize] != keys[range[range.len() - 1] as usize]
    }

    /// Summarise a leaf from its own points, in sorted order.
    fn accumulate_points(&mut self, idx: usize, lo: usize, hi: usize, pos: &[T], mass: &[T]) {
        let dim = self.dim;
        let mut com = vec![T::zero(); dim];
        let mut total = T::zero();
        for &slot in &self.order[lo..hi] {
            let p = slot as usize;
            let m = mass[p];
            let new_mass = total + m;
            let weight = if new_mass > T::zero() {
                m / new_mass
            } else {
                T::zero()
            };
            for (d, c) in com.iter_mut().enumerate() {
                *c = *c + (pos[p * dim + d] - *c) * weight;
            }
            total = new_mass;
        }
        let base = idx * dim;
        self.com[base..base + dim].copy_from_slice(&com);
        self.nodes[idx].mass = total;
        self.nodes[idx].count = (hi - lo) as u32;
    }

    /// Summarise a split node from its children, in slot order.
    fn accumulate_children(&mut self, idx: usize, base: u32) {
        let dim = self.dim;
        let mut com = vec![T::zero(); dim];
        let mut total = T::zero();
        let mut count = 0u32;
        for q in 0..self.children_per_node {
            let child = base as usize + q;
            let m = self.nodes[child].mass;
            count += self.nodes[child].count;
            if self.nodes[child].count == 0 {
                continue;
            }
            let new_mass = total + m;
            let weight = if new_mass > T::zero() {
                m / new_mass
            } else {
                T::zero()
            };
            let cb = child * dim;
            for (d, c) in com.iter_mut().enumerate() {
                *c = *c + (self.com[cb + d] - *c) * weight;
            }
            total = new_mass;
        }
        let b = idx * dim;
        self.com[b..b + dim].copy_from_slice(&com);
        self.nodes[idx].mass = total;
        self.nodes[idx].count = count;
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Number of children a split node allocates.
    pub fn children_per_node(&self) -> usize {
        self.children_per_node
    }

    pub fn root(&self) -> &BhNodeDyn<T> {
        &self.nodes[0]
    }

    /// Geometric center of node `i`.
    pub fn center(&self, i: usize) -> &[T] {
        &self.center[i * self.dim..(i + 1) * self.dim]
    }

    /// Mass-weighted centroid of node `i`.
    pub fn com(&self, i: usize) -> &[T] {
        &self.com[i * self.dim..(i + 1) * self.dim]
    }

    /// Allocate the `2^dim` children of `idx` as one contiguous block and
    /// return its start index.
    fn split(&mut self, idx: usize) -> u32 {
        let dim = self.dim;
        let parent = self.nodes[idx];
        let base = self.nodes.len() as u32;
        let half = parent.length * T::from_f64(0.5).unwrap();
        let quarter = parent.length * T::from_f64(0.25).unwrap();
        let parent_center = idx * dim;

        self.nodes.reserve(self.children_per_node);
        self.center.reserve(self.children_per_node * dim);
        self.com.reserve(self.children_per_node * dim);
        for q in 0..self.children_per_node {
            for d in 0..dim {
                let c = self.center[parent_center + d];
                self.center.push(if q & (1 << d) != 0 {
                    c + quarter
                } else {
                    c - quarter
                });
                self.com.push(T::zero());
            }
            self.nodes.push(BhNodeDyn {
                length: half,
                mass: T::zero(),
                count: 0,
                first_child: NO_CHILD,
                depth: parent.depth + 1,
            });
        }

        self.nodes[idx].first_child = base;
        base
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tree::BhTree;
    use approx::assert_relative_eq;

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

        fn range(&mut self, lo: f64, hi: f64) -> f64 {
            let u = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
            lo + (hi - lo) * u
        }
    }

    fn random_cloud(n: usize, dim: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
        let mut rng = XorShift64::new(seed);
        let mut pos = Vec::with_capacity(n * dim);
        let mut mass = Vec::with_capacity(n);
        for _ in 0..n {
            for _ in 0..dim {
                pos.push(rng.range(-10.0, 10.0));
            }
            mass.push(rng.range(0.5, 4.0));
        }
        (pos, mass)
    }

    fn internal_nodes(tree: &BhTreeDyn<f64>) -> Vec<usize> {
        (0..tree.nodes.len())
            .filter(|&i| !tree.nodes[i].is_leaf())
            .collect()
    }

    #[test]
    fn root_mass_and_count_sum_the_input() {
        let (pos, mass) = random_cloud(300, 3, 12345);
        let tree = BhTreeDyn::build(&pos, 3, &mass);

        let mut expected = 0.0;
        for &m in &mass {
            expected += m;
        }
        assert_eq!(tree.root().count, 300);
        assert_relative_eq!(tree.root().mass, expected, max_relative = 1e-12);
    }

    #[test]
    fn internal_nodes_aggregate_their_children() {
        let (pos, mass) = random_cloud(400, 3, 777);
        let tree = BhTreeDyn::build(&pos, 3, &mass);

        for i in internal_nodes(&tree) {
            let mut mass_sum = 0.0;
            let mut count_sum = 0u32;
            for q in 0..tree.children_per_node() {
                let c = &tree.nodes[tree.nodes[i].child(q).unwrap() as usize];
                mass_sum += c.mass;
                count_sum += c.count;
            }
            assert_eq!(tree.nodes[i].count, count_sum, "count mismatch at node {i}");
            assert_relative_eq!(tree.nodes[i].mass, mass_sum, max_relative = 1e-12);
        }
    }

    #[test]
    fn com_of_every_internal_node_matches_its_children() {
        let dim = 5;
        let (pos, mass) = random_cloud(500, dim, 99);
        let tree = BhTreeDyn::build(&pos, dim, &mass);

        for i in internal_nodes(&tree) {
            let mut weighted = vec![0.0f64; dim];
            let mut mass_sum = 0.0;
            for q in 0..tree.children_per_node() {
                let child = tree.nodes[i].child(q).unwrap() as usize;
                let com = tree.com(child);
                let m = tree.nodes[child].mass;
                for (d, w) in weighted.iter_mut().enumerate() {
                    *w += com[d] * m;
                }
                mass_sum += m;
            }
            for (d, w) in weighted.iter().enumerate() {
                assert!(
                    (tree.com(i)[d] - w / mass_sum).abs() < 1e-12,
                    "com mismatch at node {i}, dim {d}"
                );
            }
        }
    }

    #[test]
    fn root_com_is_the_mass_weighted_centroid() {
        // Masses 1 and 3 put the centroid three quarters of the way to the
        // heavier point: (0 + 3·4) / 4 = 3.
        let tree = BhTreeDyn::build(&[0.0, 0.0, 4.0, 8.0], 2, &[1.0, 3.0]);

        assert_relative_eq!(tree.com(0)[0], 3.0, max_relative = 1e-15);
        assert_relative_eq!(tree.com(0)[1], 6.0, max_relative = 1e-15);
        assert_relative_eq!(tree.root().mass, 4.0, max_relative = 1e-15);
    }

    #[test]
    fn a_shared_coordinate_does_not_make_points_coincident() {
        // Both points sit at x = 0 but differ in y, so they must occupy
        // distinct leaves.
        let tree = BhTreeDyn::build(&[0.0, 0.0, 0.0, 1.0], 2, &[1.0, 2.0]);

        assert!(!tree.root().is_leaf());
        let occupied: Vec<_> = tree.nodes.iter().skip(1).filter(|n| n.count > 0).collect();
        assert_eq!(occupied.len(), 2);
        for leaf in occupied {
            assert_eq!(leaf.count, 1);
            assert!(leaf.is_leaf());
        }
    }

    #[test]
    fn a_single_differing_coordinate_splits_in_high_dimension() {
        // Seven of eight coordinates agree; the eighth must still separate the
        // pair, because coincidence needs ALL dimensions within dup_eps.
        let dim = 8;
        let mut pos = vec![0.5f64; 2 * dim];
        pos[dim + 7] = 3.0;
        let tree = BhTreeDyn::build(&pos, dim, &[1.0, 2.0]);

        assert!(!tree.root().is_leaf());
        let occupied = tree.nodes.iter().skip(1).filter(|n| n.count > 0).count();
        assert_eq!(occupied, 2);
    }

    #[test]
    fn coincident_points_share_one_leaf() {
        let pos = [1.0, 2.0, 1.0, 2.0, 1.0, 2.0, -5.0, -5.0];
        let tree = BhTreeDyn::build(&pos, 2, &[1.0, 2.0, 3.0, 4.0]);

        let cluster = (0..tree.nodes.len())
            .find(|&i| tree.nodes[i].is_leaf() && tree.nodes[i].count == 3)
            .expect("the three coincident points share a leaf");
        assert_relative_eq!(tree.nodes[cluster].mass, 6.0, max_relative = 1e-15);
        assert_relative_eq!(tree.com(cluster)[0], 1.0, max_relative = 1e-15);
        assert_relative_eq!(tree.com(cluster)[1], 2.0, max_relative = 1e-15);
    }

    #[test]
    fn many_identical_points_terminate() {
        let pos: Vec<f64> = [3.0f64, -1.0, 0.25].repeat(200);
        let mass = vec![0.75f64; 200];
        let tree = BhTreeDyn::build(&pos, 3, &mass);

        assert_eq!(tree.root().count, 200);
        assert_relative_eq!(tree.root().mass, 200.0 * 0.75, max_relative = 1e-12);
        // All 200 are coincident, so they accumulate without ever splitting.
        assert_eq!(tree.nodes.len(), 1);
    }

    #[test]
    fn barely_separable_points_get_their_own_leaves() {
        let far = 1e9;
        let pos = [-far, -far, far, far, 0.0, 0.0, 2e-9, 2e-9, 4e-9, 4e-9];
        let tree = BhTreeDyn::build(&pos, 2, &[1.0, 2.0, 3.0, 4.0, 5.0]);

        assert_eq!(tree.root().count, 5);
        assert_relative_eq!(tree.root().mass, 15.0, max_relative = 1e-12);
        let deepest = tree.nodes.iter().map(|n| n.depth).max().unwrap();
        assert!(deepest <= MAX_DEPTH, "depth {deepest} exceeds the cap");
        assert!(
            tree.nodes.iter().all(|n| !n.is_leaf() || n.count <= 1),
            "distinct points share a leaf"
        );
    }

    #[test]
    fn root_geometry_comes_from_the_bounding_box() {
        // Bounding box [0, 2] x [0, 1]: midpoint (1, 0.5), widest extent 2.
        let tree = BhTreeDyn::build(&[0.0, 0.0, 2.0, 0.0, 0.0, 1.0], 2, &[1.0, 1.0, 1.0]);

        assert_relative_eq!(tree.center(0)[0], 1.0, max_relative = 1e-15);
        assert_relative_eq!(tree.center(0)[1], 0.5, max_relative = 1e-15);
        assert_relative_eq!(tree.root().length, 2.0, max_relative = 1e-15);
    }

    #[test]
    fn children_subdivide_the_parent_cell() {
        let tree = BhTreeDyn::build(&[0.0, 0.0, 2.0, 2.0], 2, &[1.0, 1.0]);

        assert!(!tree.root().is_leaf());
        assert_eq!(tree.root().length, 2.0);

        for q in 0..tree.children_per_node() {
            let child = tree.nodes[0].child(q).unwrap() as usize;
            assert_relative_eq!(tree.nodes[child].length, 1.0, max_relative = 1e-15);
            assert_eq!(tree.nodes[child].depth, 1);
            for d in 0..2 {
                let sign = if q & (1 << d) != 0 { 1.0 } else { -1.0 };
                assert_relative_eq!(
                    tree.center(child)[d],
                    tree.center(0)[d] + sign * 0.5,
                    max_relative = 1e-15
                );
            }
        }

        // Bit d is set iff the coordinate exceeds the center, so the lower
        // corner lands in slot 0 and the upper corner in slot 3.
        assert_eq!(
            tree.nodes[tree.nodes[0].child(0).unwrap() as usize].count,
            1
        );
        assert_eq!(
            tree.nodes[tree.nodes[0].child(3).unwrap() as usize].count,
            1
        );
    }

    #[test]
    fn empty_input_yields_a_bare_root() {
        let tree = BhTreeDyn::<f64>::build(&[], 2, &[]);
        assert_eq!(tree.nodes.len(), 1);
        assert_eq!(tree.root().count, 0);
        assert!(tree.root().is_leaf());
    }

    #[test]
    fn eight_dimensional_arena_stays_small() {
        // A 2^8-way split is only affordable if the arena splits once per
        // occupied cell; 50 points must not blow it up.
        let n = 50;
        let (pos, mass) = random_cloud(n, 8, 0x8d_8d_8d);
        let tree = BhTreeDyn::build(&pos, 8, &mass);

        assert_eq!(tree.root().count, n as u32);
        let splits = tree.nodes.iter().filter(|node| !node.is_leaf()).count();
        assert!(splits <= n, "{splits} splits for {n} points");
        assert!(
            tree.nodes.len() <= 256 * n + 1,
            "arena of {} nodes for {n} points",
            tree.nodes.len()
        );
    }

    /// The dynamic tree must reproduce the const-generic arena node for node.
    fn matches_const_tree<const D: usize>(n: usize, seed: u64) {
        let (flat, mass) = random_cloud(n, D, seed);
        assert_same_arena::<D>(&flat, &mass);

        // Tight clusters and a far point, so cells are keyed a second time.
        let mut tight: Vec<f64> = flat
            .iter()
            .enumerate()
            .map(|(i, c)| ((i / D) % 3) as f64 * 100.0 + c * 1e-3)
            .collect();
        tight[..D].fill(1e9);
        assert_same_arena::<D>(&tight, &mass);
    }

    fn assert_same_arena<const D: usize>(flat: &[f64], mass: &[f64]) {
        let rows: Vec<[f64; D]> = flat.as_chunks::<D>().0.to_vec();

        let want = BhTree::<f64, D>::build(&rows, mass);
        let got = BhTreeDyn::build(flat, D, mass);
        assert_eq!(got.order, want.order, "order");

        assert_eq!(got.nodes.len(), want.nodes.len(), "arena size");
        for (i, node) in want.nodes.iter().enumerate() {
            assert_eq!(got.nodes[i].count, node.count, "count at {i}");
            assert_eq!(got.nodes[i].first_child, node.first_child, "child at {i}");
            assert_eq!(got.nodes[i].depth, node.depth, "depth at {i}");
            assert_eq!(got.nodes[i].mass.to_bits(), node.mass.to_bits(), "mass {i}");
            assert_eq!(got.nodes[i].length.to_bits(), node.length.to_bits());
            for d in 0..D {
                assert_eq!(
                    got.com(i)[d].to_bits(),
                    node.com[d].to_bits(),
                    "com {i}/{d}"
                );
                assert_eq!(got.center(i)[d].to_bits(), node.center[d].to_bits());
            }
        }
    }

    #[test]
    fn matches_the_const_tree_bit_for_bit() {
        matches_const_tree::<1>(150, 0xa1);
        matches_const_tree::<2>(150, 0xa2);
        matches_const_tree::<3>(150, 0xa3);
        matches_const_tree::<4>(150, 0xa4);
        matches_const_tree::<5>(150, 0xa5);
        matches_const_tree::<6>(150, 0xa6);
        matches_const_tree::<7>(150, 0xa7);
        matches_const_tree::<8>(150, 0xa8);
    }
}
