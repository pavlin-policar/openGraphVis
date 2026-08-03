//! Flat-arena Barnes–Hut tree, generic over dimension `D`.

use crate::scalar::Scalar;

/// `first_child` value marking a leaf.
pub const NO_CHILD: u32 = u32::MAX;

/// Nodes at this depth accumulate points without splitting, which bounds the
/// arena for inputs floating point cannot separate.
pub const MAX_DEPTH: u16 = 48;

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
    /// Arena index of child 0; the `2^D` children are contiguous from there.
    pub first_child: u32,
    pub depth: u16,
}

impl<T: Scalar, const D: usize> BhNode<T, D> {
    fn empty(center: [T; D], length: T, depth: u16) -> Self {
        Self {
            center,
            length,
            com: [T::zero(); D],
            mass: T::zero(),
            count: 0,
            first_child: NO_CHILD,
            depth,
        }
    }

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
pub struct BhTree<T, const D: usize> {
    pub nodes: Vec<BhNode<T, D>>,
}

/// Two points are coincident only when EVERY coordinate agrees within
/// `dup_eps`.
fn coincident<T: Scalar, const D: usize>(a: &[T; D], b: &[T; D]) -> bool {
    let eps = T::dup_eps();
    (0..D).all(|d| (a[d] - b[d]).abs() < eps)
}

/// Child slot of `x` within a cell centered at `center`: bit `d` is set iff
/// `x[d] > center[d]`.
fn child_index<T: Scalar, const D: usize>(x: &[T; D], center: &[T; D]) -> u32 {
    let mut q = 0u32;
    for d in 0..D {
        if x[d] > center[d] {
            q |= 1 << d;
        }
    }
    q
}

impl<T: Scalar, const D: usize> BhTree<T, D> {
    /// Number of children a split node allocates.
    pub const N_CHILDREN: usize = 1 << D;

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

        // Clustered two-dimensional inputs settle at roughly three nodes per
        // point, so the arena is asked for that much rather than doubling its
        // way there from one. It is a hint: a deeper tree still grows the Vec.
        let mut nodes = Vec::with_capacity(3 * pos.len() + 1);
        nodes.push(BhNode::empty(center, length, 0));

        let mut tree = Self { nodes };
        for (x, &m) in pos.iter().zip(mass) {
            tree.insert(*x, m);
        }
        tree
    }

    pub fn root(&self) -> &BhNode<T, D> {
        &self.nodes[0]
    }

    /// Allocate the `2^D` children of `idx` as one contiguous block and return
    /// its start index.
    fn split(&mut self, idx: usize) -> u32 {
        let parent = self.nodes[idx];
        let base = self.nodes.len() as u32;
        let half = parent.length * T::from_f64(0.5).unwrap();
        let quarter = parent.length * T::from_f64(0.25).unwrap();

        self.nodes.reserve(Self::N_CHILDREN);
        for q in 0..Self::N_CHILDREN {
            let mut center = parent.center;
            for (d, c) in center.iter_mut().enumerate() {
                if q & (1 << d) != 0 {
                    *c += quarter;
                } else {
                    *c -= quarter;
                }
            }
            self.nodes
                .push(BhNode::empty(center, half, parent.depth + 1));
        }

        self.nodes[idx].first_child = base;
        base
    }

    fn insert(&mut self, x: [T; D], m: T) {
        let mut idx = 0usize;
        loop {
            let node = &mut self.nodes[idx];
            let old_com = node.com;
            let old_mass = node.mass;
            let old_count = node.count;

            // `com + (x - com)·m/(mass + m)` is the mass-weighted mean written
            // so that the first point of a cell and any point coincident with
            // the cell's com both leave `com` bit-exact. The BH kernel divides
            // by a floored distance, which would amplify an ulp of drift here
            // into a spurious self-force.
            let new_mass = old_mass + m;
            let weight = if new_mass > T::zero() {
                m / new_mass
            } else {
                T::zero()
            };
            for (d, c) in node.com.iter_mut().enumerate() {
                *c = *c + (x[d] - *c) * weight;
            }
            node.mass = new_mass;
            node.count = old_count + 1;

            let center = node.center;
            let depth = node.depth;

            if let Some(child) = node.child(child_index(&x, &center) as usize) {
                idx = child as usize;
                continue;
            }

            // The cell was empty, or already holds points coincident with `x`.
            if old_count == 0 || coincident(&old_com, &x) {
                return;
            }
            if depth >= MAX_DEPTH {
                return;
            }

            // The previous occupants share the position `old_com`, so the
            // cluster descends as one body.
            let base = self.split(idx);
            let occupant = &mut self.nodes[(base + child_index(&old_com, &center)) as usize];
            occupant.com = old_com;
            occupant.mass = old_mass;
            occupant.count = old_count;

            idx = (base + child_index(&x, &center)) as usize;
        }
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
            for q in 0..BhTree::<f64, 3>::N_CHILDREN {
                let c = &tree.nodes[node.child(q).unwrap() as usize];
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
            for q in 0..BhTree::<f64, 2>::N_CHILDREN {
                let c = &tree.nodes[node.child(q).unwrap() as usize];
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
    fn barely_separable_points_stop_at_the_depth_cap() {
        // A pair one dup_eps apart inside a bounding box wide enough that 48
        // halvings cannot resolve them.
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
        let pos = [[0.0, 0.0], [2.0, 2.0]];
        let mass = [1.0, 1.0];
        let tree = BhTree::build(&pos, &mass);

        let root = *tree.root();
        assert!(!root.is_leaf());
        assert_eq!(root.length, 2.0);
        assert_eq!(root.center, [1.0, 1.0]);

        for q in 0..BhTree::<f64, 2>::N_CHILDREN {
            let child = &tree.nodes[root.child(q).unwrap() as usize];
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

        // Bit d is set iff the coordinate exceeds the center, so the lower
        // corner lands in slot 0 and the upper corner in slot 3.
        assert_eq!(tree.nodes[root.child(0).unwrap() as usize].count, 1);
        assert_eq!(tree.nodes[root.child(3).unwrap() as usize].count, 1);
        assert_eq!(tree.nodes[root.child(1).unwrap() as usize].count, 0);
        assert_eq!(tree.nodes[root.child(2).unwrap() as usize].count, 0);
    }

    #[test]
    fn child_index_sets_one_bit_per_dimension() {
        let center = [0.0, 0.0, 0.0];
        assert_eq!(child_index(&[-1.0, -1.0, -1.0], &center), 0);
        assert_eq!(child_index(&[1.0, -1.0, -1.0], &center), 1);
        assert_eq!(child_index(&[-1.0, 1.0, -1.0], &center), 2);
        assert_eq!(child_index(&[-1.0, -1.0, 1.0], &center), 4);
        assert_eq!(child_index(&[1.0, 1.0, 1.0], &center), 7);
    }

    #[test]
    fn empty_input_yields_a_bare_root() {
        let tree = BhTree::<f64, 2>::build(&[], &[]);
        assert_eq!(tree.nodes.len(), 1);
        assert_eq!(tree.root().count, 0);
        assert!(tree.root().is_leaf());
    }
}
