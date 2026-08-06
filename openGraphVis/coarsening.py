"""Graph coarsening: build a smaller graph that keeps the larger one's shape.

Coarsening is the machinery behind :mod:`~openGraphVis.multilevel`. Each scheme
here partitions the nodes into groups and returns that partition; the
multilevel driver turns it into a coarse graph, lays that out, and pushes the
result back down.

Every scheme returns a :class:`Coarsening`, which carries two sparse
operators:

* the **aggregation** ``S``, an ``n x n_coarse`` 0/1 matrix with one entry per
  fine node. The coarse graph is ``S.T @ A @ S`` with its diagonal cleared,
  which sums the weights of every edge collapsed into one, and the coarse
  node weights are ``S.T @ w``, which counts how many original nodes each
  coarse node stands for.
* the **prolongation** ``P``, used as ``x_fine = P @ x_coarse`` to push a
  coarse layout back down. It is usually ``S`` -- every node in a group
  starts where its group ended up -- but a scheme is free to interpolate
  instead.

Which scheme to use
-------------------

======================= ============================ ======================
scheme                  groups                       typical reduction
======================= ============================ ======================
``matching``            pairs of adjacent nodes      just under 2x
``mivs``                a node and its followers     2-4x
``hybrid``              matching, mivs when it stalls just under 2x
``algebraic``           pairs, by random-walk affinity just under 2x
``landmark``            Voronoi cells around landmarks 3-10x
======================= ============================ ======================

``matching`` is the default. It is the slowest per level -- it can never
remove more than half the nodes, and on a star graph, whose maximal matching
is one edge, it removes exactly one -- but it is the scheme that keeps
going. ``mivs`` shrinks a level faster and then plateaus, and ``hybrid``,
Yifan Hu's default, inherits that plateau: it redoes any level where
matching underperforms with ``mivs``, and once it has done so the hierarchy
stops descending. On the four SNAP graphs, ``matching`` coarsens between 7x
and 10x further than ``hybrid`` does -- `com-dblp.ungraph` to 0.97% of its
nodes against ``hybrid``'s 9.90%.

``algebraic`` and ``landmark`` are not from Hu's paper. Both replace the
question "which nodes are joined by a heavy edge" with "which nodes does a
random walk treat as the same place", which is a better question on graphs
whose edge weights do not mean distance.

A note on cost: the matching and independent-set loops are Python loops over
the adjacency's non-zeros. That is fine at the sizes coarsening is normally
run at and is not fine at several million edges; moving them into the Rust
core is a known and deliberately deferred piece of work.
"""

import numpy as np
import scipy.sparse as sp

from openGraphVis.utils import check_random_state

#: Coarsening stops when a level fails to remove this fraction of the nodes.
DEFAULT_MIN_REDUCTION = 0.75


class Coarsening:
    """One level of coarsening: how fine nodes group into coarse ones.

    Attributes
    ----------
    assignment: np.ndarray
        ``assignment[i]`` is the coarse node fine node ``i`` belongs to.

    n_coarse: int
        How many coarse nodes there are.

    """

    def __init__(self, assignment, n_coarse, prolongation=None):
        self.assignment = np.asarray(assignment, dtype=np.int64)
        self.n_coarse = int(n_coarse)
        self._prolongation = prolongation

    @property
    def n_fine(self):
        return self.assignment.shape[0]

    @property
    def reduction(self):
        """The fraction of nodes surviving into the coarse graph."""
        return self.n_coarse / max(self.n_fine, 1)

    def aggregation(self):
        """The 0/1 matrix ``S`` mapping fine nodes to their coarse node."""
        rows = np.arange(self.n_fine)
        data = np.ones(self.n_fine)
        return sp.csr_matrix(
            (data, (rows, self.assignment)), shape=(self.n_fine, self.n_coarse)
        )

    def prolongation(self):
        """The matrix ``P`` taking a coarse layout to a fine one."""
        if self._prolongation is not None:
            return self._prolongation
        return self.aggregation()

    def coarsen(self, adj, weights):
        """The coarse graph and its node weights.

        The triple product sums the weights of every edge collapsed into one,
        which is the rule Hu specifies. It also produces a self-loop wherever
        two grouped nodes were adjacent; those carry no displacement and are
        cleared so they cannot be mistaken for structure.
        """
        S = self.aggregation()
        coarse = (S.T @ adj @ S).tocsr()
        coarse.setdiag(0)
        coarse.eliminate_zeros()
        return coarse, S.T @ weights

    def __repr__(self):
        return (
            f"Coarsening({self.n_fine} -> {self.n_coarse}, "
            f"reduction={self.reduction:.2f})"
        )


def _group_by_pairs(partner):
    """Turn a symmetric pairing into a contiguous assignment."""
    n = partner.shape[0]
    assignment = np.full(n, -1, dtype=np.int64)
    n_coarse = 0
    for v in range(n):
        if assignment[v] != -1:
            continue
        assignment[v] = n_coarse
        u = partner[v]
        if u != v and assignment[u] == -1:
            assignment[u] = n_coarse
        n_coarse += 1
    return assignment, n_coarse


def heavy_edge_matching(adj, weights=None, affinity=None, random_state=None):
    """Collapse pairs of adjacent nodes joined by the heaviest edge available.

    A maximal matching, computed greedily over the nodes in random order: each
    unmatched node takes its heaviest-affinity unmatched neighbour. Hu calls
    this edge collapsing and reports it giving slightly better layouts than
    the independent-set scheme, at the cost of coarsening more slowly.

    ``affinity`` replaces the edge weights in the choice of partner, without
    changing the weights that end up in the coarse graph. It is how
    :func:`algebraic_coarsening` reuses this function.
    """
    rng = check_random_state(random_state)
    n = adj.shape[0]
    indptr, indices = adj.indptr, adj.indices
    data = adj.data if affinity is None else affinity

    partner = np.full(n, -1, dtype=np.int64)
    for v in rng.permutation(n):
        if partner[v] != -1:
            continue
        best, best_weight = -1, -np.inf
        for p in range(indptr[v], indptr[v + 1]):
            u = indices[p]
            if u == v or partner[u] != -1:
                continue
            if data[p] > best_weight:
                best, best_weight = u, data[p]
        if best == -1:
            # No unmatched neighbour: the node survives into the coarse graph
            # on its own.
            partner[v] = v
        else:
            partner[v] = best
            partner[best] = v

    assignment, n_coarse = _group_by_pairs(partner)
    return Coarsening(assignment, n_coarse)


def maximal_independent_set(adj, random_state=None, order=None):
    """A maximal set of nodes, no two of which are adjacent.

    Returned as a boolean mask. ``order`` fixes the greedy visiting order;
    the default is random, and :func:`landmark_coarsening` passes an order
    that prefers heavily-visited nodes instead.
    """
    rng = check_random_state(random_state)
    n = adj.shape[0]
    indptr, indices = adj.indptr, adj.indices
    if order is None:
        order = rng.permutation(n)

    in_set = np.zeros(n, dtype=bool)
    blocked = np.zeros(n, dtype=bool)
    for v in order:
        if blocked[v]:
            continue
        in_set[v] = True
        for p in range(indptr[v], indptr[v + 1]):
            blocked[indices[p]] = True
        blocked[v] = True
    return in_set


def mivs_coarsening(adj, weights=None, random_state=None):
    """Coarsen onto a maximal independent vertex set.

    The set members become the coarse nodes and every other node joins one of
    its neighbours in the set. Coarsens faster than matching -- a group can
    hold a node and all of its followers rather than just a pair -- which is
    exactly why Hu keeps it as the fallback for graphs where matching stalls.

    Prolongation averages: a node outside the set starts at the mean of the
    positions of the set members it is adjacent to, rather than on top of the
    one it was aggregated with. That is Hu's rule, and it means far fewer
    nodes start out exactly coincident.
    """
    n = adj.shape[0]
    indptr, indices = adj.indptr, adj.indices
    in_set = maximal_independent_set(adj, random_state=random_state)

    coarse_index = np.full(n, -1, dtype=np.int64)
    coarse_index[in_set] = np.arange(int(in_set.sum()))
    n_coarse = int(in_set.sum())

    assignment = np.full(n, -1, dtype=np.int64)
    assignment[in_set] = coarse_index[in_set]

    # Rows of the averaging prolongation, one list of coarse neighbours per
    # fine node.
    rows, cols, vals = [], [], []
    for v in range(n):
        if in_set[v]:
            rows.append(v)
            cols.append(coarse_index[v])
            vals.append(1.0)
            continue

        neighbours = [
            coarse_index[indices[p]]
            for p in range(indptr[v], indptr[v + 1])
            if in_set[indices[p]]
        ]
        if not neighbours:
            # The set is maximal, so this only happens for an isolated node,
            # which becomes a coarse node of its own.
            assignment[v] = n_coarse
            rows.append(v)
            cols.append(n_coarse)
            vals.append(1.0)
            n_coarse += 1
            continue

        assignment[v] = neighbours[0]
        share = 1.0 / len(neighbours)
        for c in neighbours:
            rows.append(v)
            cols.append(c)
            vals.append(share)

    prolongation = sp.csr_matrix((vals, (rows, cols)), shape=(n, n_coarse))
    return Coarsening(assignment, n_coarse, prolongation=prolongation)


def hybrid_coarsening(
    adj, weights=None, random_state=None, min_reduction=DEFAULT_MIN_REDUCTION
):
    """Matching, falling back to the independent set when it stalls.

    Yifan Hu's default, and not this package's: matching cannot remove more
    than half the nodes and often removes far fewer, so when a level fails to
    get below ``min_reduction`` of the node count it is redone with
    :func:`mivs_coarsening`. The fallback buys one good level and costs the
    rest, because ``mivs`` is the scheme that plateaus; see the module
    docstring.
    """
    matched = heavy_edge_matching(adj, weights, random_state=random_state)
    if matched.reduction <= min_reduction:
        return matched
    return mivs_coarsening(adj, weights, random_state=random_state)


def algebraic_affinity(adj, n_vectors=4, n_sweeps=5, omega=0.5, random_state=None):
    """How alike two adjacent nodes look to a slow random walk.

    Draws a few random vectors and relaxes each with a lazy random walk,
    ``x <- (1 - omega) x + omega D^-1 A x``. Nodes a walk mixes between
    quickly converge to similar values, nodes separated by a bottleneck do
    not, so the spread between two adjacent nodes' values measures how
    strongly the graph connects them. The affinity returned is the reciprocal
    of that spread, in the same CSR order as ``adj.data``.

    This is the algebraic distance of algebraic multigrid, and it answers a
    different question from the raw edge weight: a heavy edge into a dense
    cluster couples much less than a light edge that is a region's only exit.
    """
    rng = check_random_state(random_state)
    n = adj.shape[0]

    degree = np.asarray(adj.sum(axis=1)).ravel()
    inverse_degree = np.where(degree > 0, 1.0 / np.where(degree > 0, degree, 1.0), 0.0)

    x = rng.uniform(-1.0, 1.0, size=(n, n_vectors))
    for _ in range(n_sweeps):
        x = (1 - omega) * x + omega * (inverse_degree[:, None] * (adj @ x))
        # Rescale so the vectors do not decay towards the constant, which
        # carries no information about the partition.
        spread = x.max(axis=0) - x.min(axis=0)
        x = x / np.where(spread > 0, spread, 1.0)

    rows = np.repeat(np.arange(n), np.diff(adj.indptr))
    difference = np.linalg.norm(x[rows] - x[adj.indices], axis=1)
    return 1.0 / np.maximum(difference, 1e-12)


def algebraic_coarsening(adj, weights=None, random_state=None, **kwargs):
    """Matching, with partners chosen by random-walk affinity.

    Heavy-edge matching asks which edge is heaviest; this asks which
    neighbour a random walk is least able to distinguish the node from. On a
    graph whose weights are similarities rather than distances the two
    disagree, and the second is the one that tracks the structure a layout
    should preserve.
    """
    affinity = algebraic_affinity(adj, random_state=random_state, **kwargs)
    return heavy_edge_matching(
        adj, weights, affinity=affinity, random_state=random_state
    )


def landmark_coarsening(adj, weights=None, random_state=None):
    """Voronoi cells grown around landmark nodes.

    Landmarks are chosen greedily in descending order of weighted degree,
    subject to no two being adjacent. Weighted degree is the stationary
    distribution of the random walk on an undirected graph, so this picks the
    nodes a long walk spends the most time at, spread out enough not to
    duplicate each other. Every remaining node then joins its nearest
    landmark by a multi-source breadth-first search -- the landmark a walk
    from it is most likely to reach first.

    Unlike matching, a group here can be any size, so this coarsens several
    times faster and produces far fewer levels. That is a real trade: fewer
    levels means less of the gradual refinement the multilevel scheme relies
    on, and a group large enough to span two clusters coarsens away the
    distinction between them.
    """
    n = adj.shape[0]
    indptr, indices = adj.indptr, adj.indices

    # The random walk's stationary measure, up to normalisation.
    stationary = np.asarray(adj.sum(axis=1)).ravel()
    order = np.argsort(-stationary, kind="stable")
    is_landmark = maximal_independent_set(adj, order=order)

    landmarks = np.flatnonzero(is_landmark)
    assignment = np.full(n, -1, dtype=np.int64)
    assignment[landmarks] = np.arange(landmarks.shape[0])
    n_coarse = landmarks.shape[0]

    # Multi-source BFS: every node joins the landmark that reaches it first.
    frontier = list(landmarks)
    while frontier:
        following = []
        for v in frontier:
            for p in range(indptr[v], indptr[v + 1]):
                u = indices[p]
                if assignment[u] == -1:
                    assignment[u] = assignment[v]
                    following.append(u)
        frontier = following

    # A component with no landmark cannot happen -- the set is maximal, so
    # every component holds at least one -- but an isolated node with no
    # edges is its own landmark already.
    unreached = np.flatnonzero(assignment == -1)
    for v in unreached:
        assignment[v] = n_coarse
        n_coarse += 1

    return Coarsening(assignment, n_coarse)


#: The schemes :mod:`openGraphVis.multilevel` accepts by name.
SCHEMES = {
    "matching": heavy_edge_matching,
    "mivs": mivs_coarsening,
    "hybrid": hybrid_coarsening,
    "algebraic": algebraic_coarsening,
    "landmark": landmark_coarsening,
}


def coarsen(adj, weights, scheme="matching", random_state=None):
    """Apply a named coarsening scheme."""
    try:
        function = SCHEMES[scheme]
    except KeyError:
        raise ValueError(
            f"Unrecognized coarsening scheme {scheme!r}; expected one of "
            f"{sorted(SCHEMES)}."
        ) from None
    return function(adj, weights, random_state=random_state)
