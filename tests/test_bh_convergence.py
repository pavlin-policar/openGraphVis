"""Convergence of the Barnes-Hut repulsion towards the exact sum.

Every case isolates repulsion: the adjacency is empty and ``gravity=0``,
so the update is the repulsion term alone and the Barnes-Hut result can be
compared against the exact all-pairs result on the same points. Masses are
non-uniform throughout, since a tree that ignores cell mass reproduces the
exact sum whenever all masses are equal.

All comparisons are in float64: the approximation error of the tree is the
quantity under test, and float32 rounding would sit on top of it.
"""

import numpy as np
import pytest
import scipy.sparse as sp

from openGraphVis import _backend

THETAS = [0.8, 0.4, 0.2, 0.1, 0.0]

SCALING_RATIO = 2.3


def repulsion(adj, embedding, mass, *, use_bh, theta=0.5):
    return _backend.update(adj, embedding, mass, gravity=0.0,
                           scaling_ratio=SCALING_RATIO, use_bh=use_bh, theta=theta)


def max_relative_error(actual, expected):
    """Largest per-row error, relative to that row's force magnitude."""
    return np.max(np.linalg.norm(actual - expected, axis=1)
                  / np.linalg.norm(expected, axis=1))


@pytest.mark.parametrize("dim", [2, 3])
class TestThetaSweep:
    def test_error_decreases_with_theta(self, repulsion_only_graph, dim):
        g = repulsion_only_graph(n=200, dim=dim, seed=17)
        exact = repulsion(g.adj, g.embedding, g.mass, use_bh=False)
        errors = [max_relative_error(
            repulsion(g.adj, g.embedding, g.mass, use_bh=True, theta=t), exact)
            for t in THETAS]

        assert all(np.isfinite(errors))
        # A coarse opening angle must actually approximate: without a
        # measurable error here the sweep would also pass if `use_bh` were
        # silently ignored.
        assert errors[0] > 1e-3
        for coarse, fine in zip(errors, errors[1:]):
            assert fine <= coarse, f"errors not monotone: {errors}"

    def test_theta_zero_matches_the_exact_sum(self, repulsion_only_graph, dim):
        # theta = 0 opens every cell, so the tree walk visits each point
        # individually and differs from the exact sum by reassociation only.
        g = repulsion_only_graph(n=200, dim=dim, seed=17)
        exact = repulsion(g.adj, g.embedding, g.mass, use_bh=False)
        approx = repulsion(g.adj, g.embedding, g.mass, use_bh=True, theta=0.0)

        np.testing.assert_allclose(approx, exact, rtol=1e-10,
                                   atol=1e-12 * np.median(np.abs(exact)))


@pytest.mark.parametrize("dim", [2, 3])
class TestHubMass:
    """One node carries 50x the mass of the rest.

    A heavy node makes its cell's centre of mass a poor stand-in for the
    cell's contents, which is where a tree that mishandles mass weighting
    diverges from the exact sum.
    """

    # Measured at theta=0.5 on this fixture: 6.0e-2 in 2D and 4.2e-2 in 3D,
    # against 4.2e-2 (2D) and 2.5e-2 (3D) worst-case over a dozen other
    # seeds without the hub. The bound leaves roughly 2.5x headroom over the
    # worst measurement, which is well below the ~5e-1 error a tree that
    # dropped the hub's mass from its cell would produce.
    ERROR_BOUND = 0.15

    def test_tracks_the_exact_sum(self, repulsion_only_graph, dim):
        g = repulsion_only_graph(n=200, dim=dim, seed=23, mass_scale=50.0)
        exact = repulsion(g.adj, g.embedding, g.mass, use_bh=False)
        approx = repulsion(g.adj, g.embedding, g.mass, use_bh=True, theta=0.5)

        assert max_relative_error(approx, exact) < self.ERROR_BOUND

    def test_refining_theta_recovers_the_exact_sum(self, repulsion_only_graph, dim):
        g = repulsion_only_graph(n=200, dim=dim, seed=23, mass_scale=50.0)
        exact = repulsion(g.adj, g.embedding, g.mass, use_bh=False)
        approx = repulsion(g.adj, g.embedding, g.mass, use_bh=True, theta=0.0)

        np.testing.assert_allclose(approx, exact, rtol=1e-10,
                                   atol=1e-12 * np.median(np.abs(exact)))


def shared_x_cloud(n=96, seed=3, collinear=False):
    """Points that share an exact x-coordinate but differ in y.

    Equal coordinates are the degenerate case for a tree that splits on
    coordinate comparisons: a cell whose points all sit on one side of
    every split never shrinks. `collinear` puts every point on the shared
    line; otherwise half the cloud stays generic.
    """
    rng = np.random.default_rng(seed)
    embedding = rng.normal(size=(n, 2)) * 4.0
    if collinear:
        embedding[:, 0] = 1.25
        embedding[:, 1] = np.linspace(-3.0, 3.0, n)
    else:
        embedding[::2, 0] = 1.25
    mass = rng.uniform(0.5, 4.0, size=n)
    return sp.csr_matrix((n, n), dtype=np.float64), embedding, mass


@pytest.mark.parametrize("collinear", [False, True])
class TestSharedCoordinate:
    def test_points_still_repel(self, collinear):
        adj, embedding, mass = shared_x_cloud(collinear=collinear)
        exact = repulsion(adj, embedding, mass, use_bh=False)
        approx = repulsion(adj, embedding, mass, use_bh=True, theta=0.5)

        assert np.all(np.isfinite(approx))
        # Every point feels a force: a tree that stalled on the shared
        # coordinate would drop the contributions of the points sharing it.
        assert np.all(np.linalg.norm(approx, axis=1) > 0)

        # And it pushes the same way the exact sum does, wherever the exact
        # force is a meaningful fraction of a typical one. Points near the
        # centre of the cloud sit at a near-cancellation of much larger
        # terms, so their direction is not determined at the accuracy any
        # theta > 0 provides.
        magnitude = np.linalg.norm(exact, axis=1)
        resolved = magnitude > 0.01 * np.median(magnitude)
        assert np.array_equal(np.sign(approx[resolved]), np.sign(exact[resolved]))

    def test_theta_zero_matches_the_exact_sum(self, collinear):
        adj, embedding, mass = shared_x_cloud(collinear=collinear)
        exact = repulsion(adj, embedding, mass, use_bh=False)
        approx = repulsion(adj, embedding, mass, use_bh=True, theta=0.0)

        np.testing.assert_allclose(approx, exact, rtol=1e-10,
                                   atol=1e-12 * np.median(np.abs(exact)))

    def test_refining_theta_reduces_the_error(self, collinear):
        adj, embedding, mass = shared_x_cloud(collinear=collinear)
        exact = repulsion(adj, embedding, mass, use_bh=False)
        coarse = max_relative_error(
            repulsion(adj, embedding, mass, use_bh=True, theta=0.5), exact)
        fine = max_relative_error(
            repulsion(adj, embedding, mass, use_bh=True, theta=0.2), exact)

        assert fine < coarse
