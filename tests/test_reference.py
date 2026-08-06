"""Validation of the N-dimensional reference gradient.

``exact_gradient`` is the canonical specification of the force model. Its
generalization from two to N dimensions is itself a spec change, so this
module pins it from three sides:

1. ``exact_gradient_2d`` below is a frozen, verbatim copy of the
   two-dimensional implementation. The N-D version must reproduce it at
   D=2 to near machine precision across every parameter combination.
2. ``naive_gradient`` transcribes the same force law as nested loops over
   node pairs, which extends the first check to every dimension. Where the
   frozen copy shares the vectorized implementation's broadcasting, the
   loops share nothing with it.
3. Implementation-independent anchors (momentum conservation, linearity
   in ``scaling_ratio``, closed-form gravity) that hold in any dimension.

Both references are deliberately duplicated code: neither may ever be
refactored to share logic with the implementation it validates.
"""

import itertools
import math
import unittest
from typing import Union

import numpy as np
import scipy.sparse as sp

from openGraphVis.forceatlas2 import exact_gradient

SparseMatrix = Union[sp.csr_matrix, sp.csc_matrix, sp.coo_matrix]
DenseMatrix = Union[np.ndarray]


def exact_gradient_2d(
    adj: Union[SparseMatrix, DenseMatrix],
    embedding: np.ndarray,
    mass: np.ndarray,
    scaling_ratio: float = 2,
    dissuade_hubs: bool = False,
    gravity: float = 1,
    use_strong_gravity: bool = False,
    lin_log: bool = False,
    prevent_overlap: bool = False,
    point_sizes: np.ndarray = None,
) -> np.ndarray:
    """Calculate the update step."""
    dx = embedding[:, 0, np.newaxis] - embedding[:, 0]
    dy = embedding[:, 1, np.newaxis] - embedding[:, 1]
    delta = np.stack((dx, dy), axis=0)
    dists = np.linalg.norm(delta, axis=0)
    if prevent_overlap:
        if point_sizes is None:
            raise ValueError(
                "If `prevent_overlap=True`, then `point_sizes` must be specified."
            )
        dists = dists - point_sizes - point_sizes[:, None]
        overlap_mask = dists < 0
    else:
        overlap_mask = np.zeros((embedding.shape[0],) * 2, dtype=bool)
    np.clip(dists, 0.01, None, out=dists)

    # Repulsive forces
    F_rep = np.where(
        overlap_mask,
        100 * scaling_ratio * mass * mass[:, None],
        scaling_ratio * mass * mass[:, None] / dists ** 2,
    )
    np.fill_diagonal(F_rep, 0)  # Nodes don't interact with themseleves
    F_rep = np.sum(F_rep * delta, axis=1).T

    # Attractive forces. In lin-log mode the edge weight multiplies
    # log(1 + d), not the distance inside the logarithm.
    if lin_log:
        log_factor = np.log1p(dists) / dists
        if sp.issparse(adj):
            F_attr = adj.multiply(log_factor).multiply(delta)
        else:
            F_attr = adj * log_factor * delta
        # If points overlapping, their attraction is zero
        F_attr = np.where(overlap_mask, 0, F_attr)
    else:
        F_attr = np.where(
            overlap_mask, 0, adj.multiply(delta) if sp.issparse(adj) else adj * delta,
        )
    F_attr = np.sum(F_attr, axis=1).T
    if dissuade_hubs:
        # Attraction is compensated by the mean mass so that dissuading hubs
        # rescales the attraction/repulsion balance rather than weakening
        # attraction outright.
        F_attr = F_attr * (np.mean(mass) / mass[:, None])

    # Gravitational forces. Strong gravity is scaled by `scaling_ratio` and
    # normal gravity is not; the asymmetry is intentional.
    if use_strong_gravity:
        F_gravity = scaling_ratio * gravity * mass[:, None] * embedding
    else:
        norms = np.linalg.norm(embedding, axis=1)
        np.clip(norms, 0.01, None, out=norms)
        F_gravity = (gravity * mass / norms)[:, None] * embedding

    return F_attr - F_rep - F_gravity


def naive_gradient(
    adj,
    embedding,
    mass,
    scaling_ratio=2,
    dissuade_hubs=False,
    gravity=1,
    use_strong_gravity=False,
    lin_log=False,
    prevent_overlap=False,
    point_sizes=None,
):
    """The ForceAtlas2 force, transcribed as loops over node pairs.

    Plain Python arithmetic throughout: no broadcasting, no ``np.where``, no
    ``(n, n)`` intermediates. Slow by construction, and independent of the
    implementation it checks in every respect but the formula itself.
    """
    if sp.issparse(adj):
        adj = adj.toarray()

    n, dim = embedding.shape
    force = np.zeros((n, dim))

    for j in range(n):
        attraction = np.zeros(dim)
        repulsion = np.zeros(dim)

        for i in range(n):
            if i == j:
                continue

            delta = [embedding[i, c] - embedding[j, c] for c in range(dim)]
            dist = math.sqrt(sum(component * component for component in delta))

            overlapping = False
            if prevent_overlap:
                dist = dist - point_sizes[i] - point_sizes[j]
                overlapping = dist < 0
            dist = max(dist, 0.01)

            if overlapping:
                repulsion_coef = 100 * scaling_ratio * mass[i] * mass[j]
                attraction_coef = 0.0
            else:
                repulsion_coef = scaling_ratio * mass[i] * mass[j] / (dist * dist)
                if lin_log:
                    attraction_coef = adj[i, j] * math.log1p(dist) / dist
                else:
                    attraction_coef = adj[i, j]

            for c in range(dim):
                attraction[c] += attraction_coef * delta[c]
                repulsion[c] += repulsion_coef * delta[c]

        if dissuade_hubs:
            attraction = attraction * (np.mean(mass) / mass[j])

        if use_strong_gravity:
            pull = scaling_ratio * gravity * mass[j]
        else:
            norm = max(math.sqrt(sum(embedding[j] ** 2)), 0.01)
            pull = gravity * mass[j] / norm

        for c in range(dim):
            force[j, c] = attraction[c] - repulsion[c] - pull * embedding[j, c]

    return force


def random_weighted_graph(n, n_components, seed, density=0.15):
    """A symmetric weighted adjacency, non-uniform masses, and an embedding.

    Edge weights are lognormal (roughly 0.1-10) and masses are non-unit:
    uniform weights and unit masses form a degenerate input on which
    several distinct force formulas coincide, so they are banned from
    every fixture here.
    """
    rng = np.random.default_rng(seed)
    adj = sp.random(n, n, density=density, random_state=rng, format="csr")
    adj.data = rng.lognormal(0.0, 1.0, size=adj.data.shape)
    adj = adj + adj.T
    mass = np.ravel(adj.sum(axis=0)) + 1
    embedding = rng.normal(size=(n, n_components))
    return adj, embedding, mass


FLAG_GRID = list(
    itertools.product([False, True], [False, True], [False, True])
)  # lin_log x dissuade_hubs x use_strong_gravity


class TestNDMatchesFrozen2D(unittest.TestCase):
    """The N-D gradient reproduces the frozen 2D implementation at D=2."""

    def test_all_flag_combinations_dense_and_sparse(self):
        for seed in range(6):
            adj, embedding, mass = random_weighted_graph(50, 2, seed=seed)
            for lin_log, dissuade, strong in FLAG_GRID:
                for a in (adj, adj.toarray()):
                    expected = exact_gradient_2d(
                        a, embedding, mass,
                        scaling_ratio=2.3, gravity=1.7,
                        lin_log=lin_log, dissuade_hubs=dissuade,
                        use_strong_gravity=strong,
                    )
                    actual = exact_gradient(
                        a, embedding, mass,
                        scaling_ratio=2.3, gravity=1.7,
                        lin_log=lin_log, dissuade_hubs=dissuade,
                        use_strong_gravity=strong,
                    )
                    kind = "sparse" if sp.issparse(a) else "dense"
                    np.testing.assert_allclose(
                        actual, expected, rtol=1e-14, atol=1e-14,
                        err_msg=f"seed={seed} lin_log={lin_log} "
                                f"dissuade={dissuade} strong={strong} {kind}",
                    )

    def test_prevent_overlap_matches(self):
        adj, embedding, mass = random_weighted_graph(40, 2, seed=11)
        rng = np.random.default_rng(11)
        point_sizes = rng.uniform(0.05, 0.5, size=embedding.shape[0])
        expected = exact_gradient_2d(
            adj.toarray(), embedding, mass,
            prevent_overlap=True, point_sizes=point_sizes,
        )
        actual = exact_gradient(
            adj.toarray(), embedding, mass,
            prevent_overlap=True, point_sizes=point_sizes,
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-14)


class TestMatchesLoopTranscription(unittest.TestCase):
    """The vectorized gradient reproduces the loop transcription in every
    dimension, for every flag combination."""

    def test_all_flag_combinations_in_every_dimension(self):
        for n_components in (1, 2, 3, 5):
            adj, embedding, mass = random_weighted_graph(
                22, n_components, seed=n_components
            )
            for lin_log, dissuade, strong in FLAG_GRID:
                expected = naive_gradient(
                    adj, embedding, mass,
                    scaling_ratio=2.3, gravity=1.7,
                    lin_log=lin_log, dissuade_hubs=dissuade,
                    use_strong_gravity=strong,
                )
                actual = exact_gradient(
                    adj, embedding, mass,
                    scaling_ratio=2.3, gravity=1.7,
                    lin_log=lin_log, dissuade_hubs=dissuade,
                    use_strong_gravity=strong,
                )
                np.testing.assert_allclose(
                    actual, expected, rtol=1e-13, atol=1e-13,
                    err_msg=f"dim={n_components} lin_log={lin_log} "
                            f"dissuade={dissuade} strong={strong}",
                )

    def test_prevent_overlap_in_every_dimension(self):
        for n_components in (1, 2, 3, 5):
            adj, embedding, mass = random_weighted_graph(
                22, n_components, seed=100 + n_components
            )
            rng = np.random.default_rng(n_components)
            # Sizes large enough that a good fraction of the pairs overlap,
            # which is the branch this exists to reach.
            point_sizes = rng.uniform(0.2, 1.2, size=embedding.shape[0])
            for lin_log in (False, True):
                expected = naive_gradient(
                    adj.toarray(), embedding, mass, lin_log=lin_log,
                    prevent_overlap=True, point_sizes=point_sizes,
                )
                actual = exact_gradient(
                    adj.toarray(), embedding, mass, lin_log=lin_log,
                    prevent_overlap=True, point_sizes=point_sizes,
                )
                np.testing.assert_allclose(
                    actual, expected, rtol=1e-13, atol=1e-13,
                    err_msg=f"dim={n_components} lin_log={lin_log}",
                )

    def test_near_coincident_points_take_the_distance_floor(self):
        """Pairs inside the clamp, where the reference and the loops could
        disagree about which distance is floored."""
        rng = np.random.default_rng(9)
        base = rng.normal(size=(8, 3))
        embedding = np.vstack([base, base + rng.uniform(-1e-3, 1e-3, size=(8, 3))])
        embedding[8] = embedding[0]
        embedding[1] = 0.0

        adj = sp.random(16, 16, density=0.3, random_state=rng, format="csr")
        adj.data = rng.lognormal(0.0, 1.0, size=adj.data.shape)
        adj = (adj + adj.T).tocsr()
        mass = np.ravel(adj.sum(axis=0)) + 1

        for lin_log in (False, True):
            expected = naive_gradient(adj, embedding, mass, lin_log=lin_log)
            actual = exact_gradient(adj, embedding, mass, lin_log=lin_log)
            np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)


class TestDimensionIndependentAnchors(unittest.TestCase):
    """Properties that must hold in every dimension, independent of any
    other implementation."""

    def test_momentum_conservation(self):
        # Attraction and repulsion are pairwise antisymmetric, so with
        # gravity off and no hub dissuasion the total force vanishes.
        for n_components in (1, 2, 3, 5):
            adj, embedding, mass = random_weighted_graph(
                60, n_components, seed=n_components
            )
            for lin_log in (False, True):
                update = exact_gradient(
                    adj, embedding, mass, gravity=0, lin_log=lin_log
                )
                scale = np.abs(update).sum()
                total = np.abs(update.sum(axis=0)).max()
                self.assertLess(total, 1e-12 * scale)

    def test_repulsion_linear_in_scaling_ratio(self):
        for n_components in (1, 3, 5):
            adj, embedding, mass = random_weighted_graph(
                40, n_components, seed=n_components
            )
            zero_adj = np.zeros(adj.shape)
            base = exact_gradient(
                zero_adj, embedding, mass, gravity=0, scaling_ratio=1.0
            )
            scaled = exact_gradient(
                zero_adj, embedding, mass, gravity=0, scaling_ratio=3.5
            )
            np.testing.assert_allclose(scaled, 3.5 * base, rtol=1e-12)

    def test_gravity_closed_form(self):
        # With an empty adjacency and a single point there is no pairwise
        # interaction; the update is exactly the negative gravity term.
        for n_components in (1, 2, 3, 5):
            rng = np.random.default_rng(7)
            embedding = rng.normal(size=(1, n_components))
            mass = np.array([2.5])
            adj = np.zeros((1, 1))

            update = exact_gradient(adj, embedding, mass, gravity=1.3)
            # Normal gravity clamps the norm exactly as pairwise distances
            # are clamped.
            norm = max(np.linalg.norm(embedding[0]), 0.01)
            expected = -(1.3 * 2.5 / norm) * embedding
            np.testing.assert_allclose(update, expected, rtol=1e-14)

            update = exact_gradient(
                adj, embedding, mass, gravity=1.3, scaling_ratio=2.0,
                use_strong_gravity=True,
            )
            expected = -(2.0 * 1.3 * 2.5) * embedding
            np.testing.assert_allclose(update, expected, rtol=1e-14)


if __name__ == "__main__":
    unittest.main()
