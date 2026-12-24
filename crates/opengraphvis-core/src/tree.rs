//! Flat-arena Barnes–Hut tree, generic over dimension `D`.

use rayon::prelude::*;

use crate::morton;
use crate::scalar::Scalar;

/// The summaries still owed once the arena's shape exists, grouped so that
/// everything in a group is independent of everything else in it.
///
/// A leaf's summary reads only its own points; a split node's reads only its
/// children. So once the structure is built, every leaf can be summarised at
/// once, and then every split node at one depth at once, deepest first. The
/// arithmetic and its order inside a node are untouched — only when it runs
/// moves — so the tree's values are exactly those the interleaved recursion
/// produced.
#[derive(Default)]
struct Pending {
    /// `(node, lo, hi)` over the sorted order.
    leaves: Vec<(u32, u32, u32)>,
    /// Split nodes, indexed by their depth.
    internal: Vec<Vec<u32>>,
}

impl Pending {
    fn push_internal(&mut self, depth: u16, idx: u32) {
        let depth = depth as usize;
        if self.internal.len() <= depth {
            self.internal.resize_with(depth + 1, Vec::new);
        }
        self.internal[depth].push(idx);
    }
}

/// `first_child` value marking a leaf.
pub const NO_CHILD: u32 = u32::MAX;

/// Nodes at this depth accumulate points without splitting.
///
/// A leaf is summed as one body, so it may only hold coincident points: the cap
/// is a backstop that no finite input should reach. Every split halves the cell
/// or shrinks it onto its points, and `f64` spans about 2100 halvings.
pub const MAX_DEPTH: u16 = 2200;

/// A single cell of the tree.
///
/// `com`/`mass`/`count` summarise every point in the subtree rooted here.
#[derive(Clone, Copy, Debug)]
pub struct BhNode<T, const D: usize> {
    /// Geometric center of the cell.
    pub center: [T; D],
    /// Full edge length of the cell, equal along every dimension.
    pub length: T,
    /// Mass-weighted centroid, `Σ(m_i · x_i) / Σ m_i`.
    pub com: [T; D],
    /// Summed mass of the contained points.
    pub mass: T,
    /// Number of contained points.
    pub count: u32,
    /// Arena index of the first child; the `n_children` occupied children are
    /// contiguous from there, in slot order. Empty children are not stored.
    pub first_child: u32,
    pub n_children: u16,
    pub depth: u16,
}

impl<T: Scalar, const D: usize> BhNode<T, D> {
    /// A leaf of `count` points, its summary not yet computed.
    fn new(center: [T; D], length: T, count: u32, depth: u16) -> Self {
        Self {
            center,
            length,
            com: [T::zero(); D],
            mass: T::zero(),
            count,
            first_child: NO_CHILD,
            n_children: 0,
            depth,
        }
    }

    pub fn is_leaf(&self) -> bool {
        self.first_child == NO_CHILD
    }

    /// Arena indices of the occupied children, in slot order; empty for a leaf.
    pub fn children(&self) -> std::ops::Range<u32> {
        self.first_child..self.first_child + self.n_children as u32
    }
}

/// Barnes–Hut tree stored as a flat arena; `nodes[0]` is the root.
#[derive(Clone, Debug)]
pub struct BhTree<T, const D: usize> {
    pub nodes: Vec<BhNode<T, D>>,
    /// Point indices in Morton order, which the build sorts into and the
    /// traversal reuses rather than sorting again.
    pub order: Vec<u32>,
}

impl<T: Scalar, const D: usize> BhTree<T, D> {
    pub fn build(pos: &[[T; D]], mass: &[T]) -> Self {
        assert_eq!(
            pos.len(),
            mass.len(),
            "positions and masses must have equal length"
        );

        let mut center = [T::zero(); D];
        let mut length = T::zero();
        if !pos.is_empty() {
            let mut lo = pos[0];
            let mut hi = pos[0];
            for p in &pos[1..] {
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
            for d in 0..D {
                center[d] = (lo[d] + hi[d]) * half;
                let extent = hi[d] - lo[d];
                if extent > length {
                    length = extent;
                }
            }
        }

        // The Morton key must quantize the cell the tree subdivides, not the
        // point cloud's per-axis extent, or the key's cells and the tree's
        // cells do not coincide.
        let half = T::from_f64(0.5).unwrap();
        let mut cube_lo = [T::zero(); D];
        for d in 0..D {
            cube_lo[d] = center[d] - length * half;
        }

        let flat = pos.as_flattened();
        let mut keys = morton::keys_in_cube(flat, D, &cube_lo, length);
        let order = morton::order_by_key(&keys);

        // Uniform and clustered layouts end up just under two nodes per point
        // in two dimensions, and fewer in more. Sizing the arena once up front is
        // the difference between one allocation and a doubling sequence that
        // copies the whole arena log(n) times over. The figure is a hint: a
        // deeper tree grows the `Vec`, and a shallower one holds an arena it
        // never fills.
        let mut nodes = Vec::with_capacity(pos.len().saturating_mul(2).max(1));
        nodes.push(BhNode::new(center, length, pos.len() as u32, 0));

        let mut tree = Self { nodes, order };
        if !pos.is_empty() {
            let n = tree.order.len();
            let mut pending = Pending::default();
            tree.partition(0, 0, n, 0, 0, pos, &mut keys, &mut pending);
            tree.summarise(&pending, pos, mass);
        }
        tree
    }

    /// Fill in every node's centroid and mass, deepest first.
    ///
    /// Leaves come first because they are the only nodes whose summary comes
    /// from points rather than from other nodes; after them each depth reads
    /// children that are already final. Within a group the nodes are
    /// independent, so the group is spread over the installed pool, and the
    /// results are written back in the group's own order. Nothing here depends
    /// on how the pool splits the work.
    fn summarise(&mut self, pending: &Pending, pos: &[[T; D]], mass: &[T]) {
        let Self { nodes, order } = self;

        let sums: Vec<([T; D], T)> = pending
            .leaves
            .par_iter()
            .map(|&(_, lo, hi)| Self::leaf_summary(order, lo as usize, hi as usize, pos, mass))
            .collect();
        for (&(idx, _, _), (com, total)) in pending.leaves.iter().zip(sums) {
            let node = &mut nodes[idx as usize];
            node.com = com;
            node.mass = total;
        }

        for level in pending.internal.iter().rev() {
            let sums: Vec<([T; D], T)> = level
                .par_iter()
                .map(|&idx| Self::children_summary(nodes, idx))
                .collect();
            for (&idx, (com, total)) in level.iter().zip(sums) {
                let node = &mut nodes[idx as usize];
                node.com = com;
                node.mass = total;
            }
        }
    }

    /// Fill node `idx` from the points at `order[lo..hi)`, splitting it unless
    /// they all coincide.
    ///
    /// The points are sorted by Morton key, so each child of this node is one
    /// contiguous run of that order and the split is a scan rather than a
    /// descent. Only the children that hold points are stored.
    ///
    /// The recursion builds the shape only. Each node's summary is recorded in
    /// `pending` and computed afterwards, which is what lets the summaries at
    /// one depth run together.
    // As in the runtime-dimension twin: a struct would only rename them.
    #[allow(clippy::too_many_arguments)]
    fn partition(
        &mut self,
        idx: usize,
        lo: usize,
        hi: usize,
        depth: u16,
        mut key_depth: u16,
        pos: &[[T; D]],
        keys: &mut [u64],
        pending: &mut Pending,
    ) {
        let mut separable = hi - lo > 1 && depth < MAX_DEPTH;

        // One key for the whole range means the keys have run out of bits, not
        // that the points coincide. New keys are read from this depth down.
        if separable && keys[self.order[lo] as usize] == keys[self.order[hi - 1] as usize] {
            separable = self.rekey(idx, lo, hi, pos, keys);
            key_depth = depth;
        }

        if !separable {
            pending.leaves.push((idx as u32, lo as u32, hi as u32));
            return;
        }

        // Children are contiguous runs of the sorted order, so one scan finds
        // every boundary. All of them are stored before any is split, which is
        // what keeps siblings contiguous.
        let base = self.nodes.len();
        let mut start = lo;
        while start < hi {
            let slot = morton::slot_at(
                keys[self.order[start] as usize],
                D,
                (depth - key_depth) as u32,
            );
            let mut stop = start + 1;
            while stop < hi
                && morton::slot_at(
                    keys[self.order[stop] as usize],
                    D,
                    (depth - key_depth) as u32,
                ) == slot
            {
                stop += 1;
            }
            self.push_child(idx, slot, (stop - start) as u32);
            start = stop;
        }
        let end = self.nodes.len();
        self.nodes[idx].first_child = base as u32;
        self.nodes[idx].n_children = (end - base) as u16;

        let mut start = lo;
        for child in base..end {
            let stop = start + self.nodes[child].count as usize;
            self.partition(child, start, stop, depth + 1, key_depth, pos, keys, pending);
            start = stop;
        }

        pending.push_internal(depth, idx as u32);
    }

    /// Shrink node `idx` onto the bounding box of `order[lo..hi]`, key those
    /// points over it and sort them. False if they all coincide.
    ///
    /// The box, unlike the node's nominal cell, puts its two extreme points in
    /// different children, so the split that follows always makes progress.
    fn rekey(
        &mut self,
        idx: usize,
        lo: usize,
        hi: usize,
        pos: &[[T; D]],
        keys: &mut [u64],
    ) -> bool {
        let range = &mut self.order[lo..hi];
        let mut low = pos[range[0] as usize];
        let mut high = low;
        for &p in &range[1..] {
            for d in 0..D {
                let v = pos[p as usize][d];
                if v < low[d] {
                    low[d] = v;
                }
                if v > high[d] {
                    high[d] = v;
                }
            }
        }

        let mut length = T::zero();
        for d in 0..D {
            let extent = high[d] - low[d];
            if extent > length {
                length = extent;
            }
        }
        if length <= T::zero() {
            return false;
        }

        let half = T::from_f64(0.5).unwrap();
        let node = &mut self.nodes[idx];
        node.length = length;
        for (d, c) in node.center.iter_mut().enumerate() {
            *c = low[d] + length * half;
        }

        let own: Vec<[T; D]> = range.iter().map(|&p| pos[p as usize]).collect();
        let new = morton::keys_in_cube(own.as_flattened(), D, &low, length);
        for (&p, key) in range.iter().zip(new) {
            keys[p as usize] = key;
        }
        range.sort_by_key(|&p| keys[p as usize]);
        keys[range[0] as usize] != keys[range[range.len() - 1] as usize]
    }

    /// Summarise a leaf from its own points, in sorted order.
    ///
    /// `com + (x - com)·m/(mass + m)` is the mass-weighted mean written so that
    /// a cell's first point leaves `com` bit-exact, and so that a cell of
    /// coincident points does too. The Barnes-Hut kernel divides by a floored
    /// distance, which would amplify an ulp of drift here into a spurious
    /// self-force.
    fn leaf_summary(
        order: &[u32],
        lo: usize,
        hi: usize,
        pos: &[[T; D]],
        mass: &[T],
    ) -> ([T; D], T) {
        let mut com = [T::zero(); D];
        let mut total = T::zero();
        for &slot in &order[lo..hi] {
            let p = slot as usize;
            let m = mass[p];
            let new_mass = total + m;
            let weight = if new_mass > T::zero() {
                m / new_mass
            } else {
                T::zero()
            };
            for (d, c) in com.iter_mut().enumerate() {
                *c = *c + (pos[p][d] - *c) * weight;
            }
            total = new_mass;
        }
        (com, total)
    }

    /// Summarise split node `idx` from its children, in slot order.
    ///
    /// The same incremental form as [`Self::leaf_summary`], so a node with one
    /// child takes that child's centroid exactly.
    fn children_summary(nodes: &[BhNode<T, D>], idx: u32) -> ([T; D], T) {
        let mut com = [T::zero(); D];
        let mut total = T::zero();
        for child in nodes[idx as usize].children() {
            let child = &nodes[child as usize];
            let m = child.mass;
            let c_com = child.com;
            let new_mass = total + m;
            let weight = if new_mass > T::zero() {
                m / new_mass
            } else {
                T::zero()
            };
            for (d, c) in com.iter_mut().enumerate() {
                *c = *c + (c_com[d] - *c) * weight;
            }
            total = new_mass;
        }
        (com, total)
    }

    pub fn root(&self) -> &BhNode<T, D> {
        &self.nodes[0]
    }

    /// Store the child of `idx` in `slot`, which holds `count` points.
    fn push_child(&mut self, idx: usize, slot: u32, count: u32) {
        let parent = self.nodes[idx];
        let half = parent.length * T::from_f64(0.5).unwrap();
        let quarter = parent.length * T::from_f64(0.25).unwrap();

        let mut center = parent.center;
        for (d, c) in center.iter_mut().enumerate() {
            if slot & (1 << d) != 0 {
                *c += quarter;
            } else {
                *c -= quarter;
            }
        }
        self.nodes
            .push(BhNode::new(center, half, count, parent.depth + 1));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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

        /// Uniform in `[0, 1)`.
        fn next_f64(&mut self) -> f64 {
            (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
        }

        fn range(&mut self, lo: f64, hi: f64) -> f64 {
            lo + (hi - lo) * self.next_f64()
        }
    }

    fn random_cloud<const D: usize>(n: usize, seed: u64) -> (Vec<[f64; D]>, Vec<f64>) {
        let mut rng = XorShift64::new(seed);
        let mut pos = Vec::with_capacity(n);
        let mut mass = Vec::with_capacity(n);
        for _ in 0..n {
            let mut p = [0.0; D];
            for c in p.iter_mut() {
                *c = rng.range(-10.0, 10.0);
            }
            pos.push(p);
            mass.push(rng.range(0.5, 4.0));
        }
        (pos, mass)
    }

    fn internal_nodes<const D: usize>(tree: &BhTree<f64, D>) -> Vec<usize> {
        (0..tree.nodes.len())
            .filter(|&i| !tree.nodes[i].is_leaf())
            .collect()
    }

    #[test]
    fn root_mass_and_count_sum_the_input() {
        let (pos, mass) = random_cloud::<2>(300, 12345);
        let tree = BhTree::build(&pos, &mass);

        let mut expected = 0.0;
        for &m in &mass {
            expected += m;
        }
        assert_eq!(tree.root().count, 300);
        assert_relative_eq!(tree.root().mass, expected, max_relative = 1e-12);
    }

    #[test]
    fn internal_nodes_aggregate_their_children() {
        let (pos, mass) = random_cloud::<3>(400, 777);
        let tree = BhTree::build(&pos, &mass);

        for i in internal_nodes(&tree) {
            let node = &tree.nodes[i];
            let mut mass_sum = 0.0;
            let mut count_sum = 0u32;
            for child in node.children() {
                let c = &tree.nodes[child as usize];
                mass_sum += c.mass;
                count_sum += c.count;
            }
            assert_eq!(node.count, count_sum, "count mismatch at node {i}");
            assert_relative_eq!(node.mass, mass_sum, max_relative = 1e-12);
        }
    }

    #[test]
    fn root_com_is_the_mass_weighted_centroid() {
        // Masses 1 and 3 put the centroid three quarters of the way to the
        // heavier point: (0 + 3·4) / 4 = 3.
        let pos = [[0.0, 0.0], [4.0, 8.0]];
        let mass = [1.0, 3.0];
        let tree = BhTree::build(&pos, &mass);

        assert_relative_eq!(tree.root().com[0], 3.0, max_relative = 1e-15);
        assert_relative_eq!(tree.root().com[1], 6.0, max_relative = 1e-15);
        assert_relative_eq!(tree.root().mass, 4.0, max_relative = 1e-15);
    }

    #[test]
    fn com_of_every_internal_node_matches_its_children() {
        let (pos, mass) = random_cloud::<2>(500, 99);
        let tree = BhTree::build(&pos, &mass);

        for i in internal_nodes(&tree) {
            let node = &tree.nodes[i];
            let mut weighted = [0.0f64; 2];
            let mut mass_sum = 0.0;
            for child in node.children() {
                let c = &tree.nodes[child as usize];
                for (d, w) in weighted.iter_mut().enumerate() {
                    *w += c.com[d] * c.mass;
                }
                mass_sum += c.mass;
            }
            for (d, w) in weighted.iter().enumerate() {
                assert!(
                    (node.com[d] - w / mass_sum).abs() < 1e-12,
                    "com mismatch at node {i}, dim {d}"
                );
            }
        }
    }

    #[test]
    fn a_shared_coordinate_does_not_make_points_coincident() {
        // Both points sit at x = 0 but differ in y, so they must occupy
        // distinct leaves.
        let pos = [[0.0, 0.0], [0.0, 1.0]];
        let mass = [1.0, 2.0];
        let tree = BhTree::build(&pos, &mass);

        assert!(!tree.root().is_leaf());
        let leaves: Vec<_> = tree.nodes.iter().skip(1).filter(|n| n.count > 0).collect();
        assert_eq!(leaves.len(), 2);
        for leaf in leaves {
            assert_eq!(leaf.count, 1);
            assert!(leaf.is_leaf());
        }
    }

    #[test]
    fn coincident_points_share_one_leaf() {
        let pos = [[1.0, 2.0], [1.0, 2.0], [1.0, 2.0], [-5.0, -5.0]];
        let mass = [1.0, 2.0, 3.0, 4.0];
        let tree = BhTree::build(&pos, &mass);

        let cluster = tree
            .nodes
            .iter()
            .find(|n| n.is_leaf() && n.count == 3)
            .expect("the three coincident points share a leaf");
        assert_relative_eq!(cluster.mass, 6.0, max_relative = 1e-15);
        assert_relative_eq!(cluster.com[0], 1.0, max_relative = 1e-15);
        assert_relative_eq!(cluster.com[1], 2.0, max_relative = 1e-15);
    }

    #[test]
    fn many_identical_points_terminate() {
        let pos = vec![[3.0, -1.0]; 200];
        let mass = vec![0.75; 200];
        let tree = BhTree::build(&pos, &mass);

        assert_eq!(tree.root().count, 200);
        assert_relative_eq!(tree.root().mass, 200.0 * 0.75, max_relative = 1e-12);
        // All 200 are coincident, so they accumulate without ever splitting.
        assert_eq!(tree.nodes.len(), 1);
    }

    #[test]
    fn barely_separable_points_get_their_own_leaves() {
        // Points a few billionths apart inside a bounding box 1e9 wide, far
        // below what one key resolves.
        let far = 1e9;
        let pos = [
            [-far, -far],
            [far, far],
            [0.0, 0.0],
            [2e-9, 2e-9],
            [4e-9, 4e-9],
        ];
        let mass = [1.0, 2.0, 3.0, 4.0, 5.0];
        let tree = BhTree::build(&pos, &mass);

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
    fn single_point_leaves_the_root_a_leaf() {
        let pos = [[2.0, -3.0]];
        let mass = [1.5];
        let tree = BhTree::build(&pos, &mass);

        assert_eq!(tree.nodes.len(), 1);
        assert!(tree.root().is_leaf());
        assert_eq!(tree.root().count, 1);
        assert_relative_eq!(tree.root().mass, 1.5, max_relative = 1e-15);
        assert_relative_eq!(tree.root().com[0], 2.0, max_relative = 1e-15);
    }

    #[test]
    fn root_geometry_comes_from_the_bounding_box() {
        // Bounding box [0, 2] x [0, 1]: midpoint (1, 0.5), widest extent 2.
        let pos = [[0.0, 0.0], [2.0, 0.0], [0.0, 1.0]];
        let mass = [1.0, 1.0, 1.0];
        let tree = BhTree::build(&pos, &mass);

        assert_relative_eq!(tree.root().center[0], 1.0, max_relative = 1e-15);
        assert_relative_eq!(tree.root().center[1], 0.5, max_relative = 1e-15);
        assert_relative_eq!(tree.root().length, 2.0, max_relative = 1e-15);
    }

    #[test]
    fn children_subdivide_the_parent_cell() {
        // One point per quadrant, listed out of slot order.
        let pos = [[2.0, 2.0], [0.0, 2.0], [2.0, 0.0], [0.0, 0.0]];
        let mass = [1.0; 4];
        let tree = BhTree::build(&pos, &mass);

        let root = *tree.root();
        assert!(!root.is_leaf());
        assert_eq!(root.length, 2.0);
        assert_eq!(root.center, [1.0, 1.0]);

        assert_eq!(root.children().len(), 4);
        for (q, child) in root.children().enumerate() {
            let child = &tree.nodes[child as usize];
            assert_eq!(child.count, 1);
            assert_relative_eq!(child.length, 1.0, max_relative = 1e-15);
            assert_eq!(child.depth, 1);
            for d in 0..2 {
                let sign = if q & (1 << d) != 0 { 1.0 } else { -1.0 };
                assert_relative_eq!(
                    child.center[d],
                    root.center[d] + sign * 0.5,
                    max_relative = 1e-15
                );
            }
        }
    }

    #[test]
    fn only_occupied_children_are_stored() {
        // Opposite corners: slots 0 and 3 of four.
        let tree = BhTree::build(&[[2.0, 2.0], [0.0, 0.0]], &[1.0, 1.0]);

        assert_eq!(tree.nodes.len(), 3);
        assert_eq!(tree.root().children(), 1..3);
        assert_eq!(tree.nodes[1].center, [0.5, 0.5]);
        assert_eq!(tree.nodes[1].com, [0.0, 0.0]);
        assert_eq!(tree.nodes[2].center, [1.5, 1.5]);
        assert_eq!(tree.nodes[2].com, [2.0, 2.0]);

        let (pos, mass) = random_cloud::<8>(500, 4242);
        let tree = BhTree::build(&pos, &mass);
        assert!(tree.nodes.iter().all(|n| n.count > 0));
    }

    #[test]
    fn empty_input_yields_a_bare_root() {
        let tree = BhTree::<f64, 2>::build(&[], &[]);
        assert_eq!(tree.nodes.len(), 1);
        assert_eq!(tree.root().count, 0);
        assert!(tree.root().is_leaf());
    }
}
