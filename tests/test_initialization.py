"""The initialization schemes that seed an optimization."""

import warnings

import numpy as np
import pytest
import scipy.sparse as sp
from sklearn import datasets, neighbors

from openGraphVis import initialization

N_COMPONENTS = [1, 2, 3]


@pytest.fixture(scope="module")
def iris_graph():
    """The symmetrized 30-neighbour graph of the iris data set."""
    graph = neighbors.kneighbors_graph(datasets.load_iris().data, n_neighbors=30)
    return ((graph + graph.T) > 0).astype(np.float64)


@pytest.fixture
def mesh_graph():
    """A 12x12 square lattice.

    Its symmetry makes the spectrum degenerate -- the two leading non-trivial
    eigenvalues coincide -- so any basis of that eigenspace is a valid answer
    and the solver's choice among them is what has to stay pinned to the seed.
    """
    side = 12
    idx = np.arange(side * side).reshape(side, side)
    rows, cols = [], []
    for head, tail in ((idx[:, :-1], idx[:, 1:]), (idx[:-1], idx[1:])):
        rows.extend(head.ravel())
        cols.extend(tail.ravel())
    n_nodes = side * side
    adj = sp.coo_matrix(
        (np.ones(len(rows)), (rows, cols)), shape=(n_nodes, n_nodes)
    ).tocsr()
    return adj.maximum(adj.T)


@pytest.fixture
def disconnected_graph():
    """Two disjoint cliques.

    A disconnected graph carries one leading eigenvector per component, so the
    eigenvalue the constant vector belongs to is degenerate here too.
    """
    first, second = 20, 15
    adj = sp.lil_matrix((first + second, first + second))
    adj[:first, :first] = 1
    adj[first:, first:] = 1
    adj.setdiag(0)
    return sp.csr_matrix(adj)


@pytest.fixture
def six_clique_graph():
    """Six well-separated cliques, so the leading eigenvalue is six-fold."""
    rng = np.random.default_rng(11)
    blocks = []
    for _ in range(6):
        block = rng.lognormal(0.0, 1.0, size=(20, 20))
        blocks.append(sp.csr_matrix(np.triu(block, 1) + np.triu(block, 1).T))
    return sp.block_diag(blocks, format="csr")


@pytest.fixture
def weighted_graph():
    """A connected, symmetric graph with lognormal edge weights."""
    rng = np.random.default_rng(3)
    matrix = sp.random(50, 50, density=0.1, random_state=rng, format="csr")
    matrix.data = rng.lognormal(0.0, 1.0, size=matrix.data.shape)
    ring = sp.diags([np.ones(49)], [1], shape=(50, 50), format="csr")
    return (matrix + matrix.T + ring + ring.T).tocsr()


class TestRandom:
    @pytest.mark.parametrize("n_components", N_COMPONENTS)
    def test_shape(self, n_components):
        embedding = initialization.random(50, n_components=n_components, random_state=0)

        assert embedding.shape == (50, n_components)
        assert embedding.flags["C_CONTIGUOUS"]
        assert np.all(np.isfinite(embedding))

    def test_is_reproducible(self):
        first = initialization.random(50, random_state=42)
        second = initialization.random(50, random_state=42)

        np.testing.assert_array_equal(first, second)

    def test_different_seeds_disagree(self):
        first = initialization.random(50, random_state=0)
        second = initialization.random(50, random_state=1)

        assert not np.allclose(first, second)

    def test_accepts_a_generator(self):
        first = initialization.random(50, random_state=np.random.default_rng(7))
        second = initialization.random(50, random_state=np.random.default_rng(7))

        np.testing.assert_array_equal(first, second)

    def test_accepts_a_random_state(self):
        first = initialization.random(50, random_state=np.random.RandomState(7))
        second = initialization.random(50, random_state=np.random.RandomState(7))

        np.testing.assert_array_equal(first, second)


class TestRescale:
    def test_scales_the_first_component_to_the_target(self):
        rng = np.random.default_rng(0)
        x = rng.normal(0, 17.0, (40, 3))

        rescaled = initialization.rescale(x, target_std=0.25)

        assert np.std(rescaled[:, 0]) == pytest.approx(0.25)

    def test_defaults_to_unit_scale(self):
        rng = np.random.default_rng(0)
        x = rng.normal(0, 17.0, (40, 3))

        assert np.std(initialization.rescale(x)[:, 0]) == pytest.approx(1.0)

    def test_preserves_the_relative_geometry(self):
        rng = np.random.default_rng(0)
        x = rng.normal(0, 17.0, (40, 3))

        rescaled = initialization.rescale(x, target_std=0.25)

        # A uniform rescaling leaves every pairwise ratio of distances alone
        ratio = rescaled / x
        np.testing.assert_allclose(ratio, ratio[0, 0])

    def test_copies_unless_inplace(self):
        rng = np.random.default_rng(0)
        x = rng.normal(0, 17.0, (40, 3))
        before = np.copy(x)

        initialization.rescale(x)
        np.testing.assert_array_equal(x, before)

        returned = initialization.rescale(x, inplace=True)
        assert returned is x
        assert not np.allclose(x, before)


class TestJitter:
    def test_perturbs_by_a_fraction_of_the_spread(self):
        rng = np.random.default_rng(0)
        x = rng.normal(0, 4.0, (5000, 2))

        jittered = initialization.jitter(x, scale=0.01, random_state=0)

        displacement = jittered - x
        assert np.std(displacement) == pytest.approx(0.01 * np.std(x[:, 0]), rel=0.05)

    def test_separates_coincident_points(self):
        x = np.zeros((10, 2))
        x[:, 0] = np.arange(10.0)

        jittered = initialization.jitter(x, random_state=0)

        # The duplicated second component is what the jitter has to break up
        assert len(np.unique(jittered[:, 1])) == 10

    def test_is_reproducible(self):
        x = np.arange(40.0).reshape(20, 2)

        first = initialization.jitter(x, random_state=3)
        second = initialization.jitter(x, random_state=3)

        np.testing.assert_array_equal(first, second)

    def test_copies_unless_inplace(self):
        x = np.arange(40.0).reshape(20, 2)
        before = np.copy(x)

        initialization.jitter(x, random_state=0)
        np.testing.assert_array_equal(x, before)

        returned = initialization.jitter(x, inplace=True, random_state=0)
        assert returned is x
        assert not np.allclose(x, before)


class TestSpectral:
    @pytest.mark.parametrize("n_components", N_COMPONENTS)
    def test_shape(self, weighted_graph, n_components):
        embedding = initialization.spectral(
            weighted_graph, n_components=n_components
        )

        assert embedding.shape == (weighted_graph.shape[0], n_components)
        assert embedding.flags["C_CONTIGUOUS"]
        assert np.all(np.isfinite(embedding))

    @pytest.mark.parametrize("n_components", N_COMPONENTS)
    def test_iris(self, iris_graph, n_components):
        embedding = initialization.spectral(iris_graph, n_components=n_components)

        assert embedding.shape == (iris_graph.shape[0], n_components)
        assert np.all(np.isfinite(embedding))
        # The leading eigenvector is constant and dropped, so what remains
        # must actually separate the nodes
        assert np.std(embedding[:, 0]) > 0

    def test_is_deterministic(self, weighted_graph):
        first = initialization.spectral(weighted_graph, random_state=0)
        second = initialization.spectral(weighted_graph, random_state=0)

        np.testing.assert_allclose(first, second)

    @pytest.mark.parametrize("graph", ["mesh_graph", "disconnected_graph"])
    def test_a_degenerate_spectrum_is_reproducible(self, graph, request):
        """A repeated seed must pin the basis chosen within a degenerate
        eigenspace, which the eigensolver would otherwise pick at random."""
        adj = request.getfixturevalue(graph)

        first = initialization.spectral(adj, 2, random_state=0)
        second = initialization.spectral(adj, 2, random_state=0)

        np.testing.assert_array_equal(first, second)

    @pytest.mark.parametrize("graph", ["mesh_graph", "disconnected_graph"])
    def test_different_seeds_disagree(self, graph, request):
        """The seed reaches the eigensolver, rather than being accepted and
        ignored."""
        adj = request.getfixturevalue(graph)

        first = initialization.spectral(adj, 2, random_state=0)
        second = initialization.spectral(adj, 2, random_state=1)

        assert not np.allclose(first, second)

    def test_a_bipartite_graph_lands_neighbours_together(self, mesh_graph):
        """A lattice is bipartite, so its spectrum reaches -1, and that
        eigenvector alternates across every edge. Selecting eigenvalues by
        magnitude puts it first, ahead of every coordinate that carries the
        lattice, and neighbours come out further apart than strangers."""
        embedding = initialization.spectral(mesh_graph, 2, random_state=0)

        edges = sp.triu(mesh_graph).tocoo()
        neighbours = np.sum(
            (embedding[edges.row] - embedding[edges.col]) ** 2, axis=1
        ).mean()

        rng = np.random.default_rng(0)
        n_nodes = embedding.shape[0]
        left, right = rng.integers(0, n_nodes, 20000), rng.integers(0, n_nodes, 20000)
        strangers = np.sum((embedding[left] - embedding[right]) ** 2, axis=1).mean()

        # The alternating mode puts neighbours at ~2x the distance of a random
        # pair; a mode that carries the lattice puts them at ~0.03x
        assert neighbours / strangers < 0.1

    def test_a_disconnected_graph_keeps_its_scale(self, disconnected_graph):
        """Every component's leading eigenvector shares one eigenvalue, so the
        first component can come back near-constant; rescaling by its spread
        then inflates the whole embedding."""
        embedding = initialization.spectral(disconnected_graph, 2, random_state=0)

        assert np.all(np.isfinite(embedding))
        assert np.std(embedding[:, 0]) == pytest.approx(1.0)
        assert np.abs(embedding).max() < 100

    def test_rejects_non_square_graphs(self):
        with pytest.raises(ValueError, match="square"):
            initialization.spectral(sp.csr_matrix((4, 5)))

    def test_rejects_graphs_smaller_than_the_embedding(self):
        with pytest.raises(ValueError, match="more than 3 nodes"):
            initialization.spectral(sp.csr_matrix(np.ones((3, 3))), n_components=2)

    def test_rejects_isolated_nodes(self):
        adj = sp.csr_matrix(np.diag(np.ones(4), k=1) + np.diag(np.ones(4), k=-1))
        adj[0, 1] = adj[1, 0] = 0
        adj.eliminate_zeros()

        with pytest.raises(ValueError, match="isolated node"):
            initialization.spectral(adj, n_components=2)

    def test_first_column_is_unit_scaled(self, iris_graph):
        embedding = initialization.spectral(iris_graph)

        assert np.std(embedding[:, 0]) == pytest.approx(1.0)

    @pytest.mark.parametrize("n_components", N_COMPONENTS)
    def test_disconnected_graph_stays_on_scale(
        self, six_clique_graph, n_components
    ):
        """The leading eigenspace is c-dimensional when the graph has c parts.

        Its members arrive in an arbitrary order, so identifying the constant
        eigenvector by eigenvalue rank can drop an informative one and leave
        the constant one to divide by. Its standard deviation is around 1e-10,
        which puts the embedding seven orders of magnitude off scale.
        """
        with pytest.warns(UserWarning, match="connected components"):
            embedding = initialization.spectral(
                six_clique_graph, n_components=n_components
            )

        assert np.all(np.isfinite(embedding))
        assert np.std(embedding[:, 0]) == pytest.approx(1.0)
        assert np.abs(embedding).max() < 100.0

    def test_warns_only_when_the_graph_is_disconnected(self, weighted_graph):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            initialization.spectral(weighted_graph)

    def test_rescale_rejects_a_constant_column(self):
        with pytest.raises(ValueError, match="constant"):
            initialization.rescale(np.ones((10, 2)))
