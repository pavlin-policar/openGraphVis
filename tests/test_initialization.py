"""The initialization schemes that seed an optimization."""

import warnings

import numpy as np
import pytest
import scipy.sparse as sp
from sklearn import datasets, neighbors

from openFA2 import initialization

N_COMPONENTS = [1, 2, 3]


@pytest.fixture(scope="module")
def iris_graph():
    """The symmetrized 30-neighbour graph of the iris data set."""
    graph = neighbors.kneighbors_graph(datasets.load_iris().data, n_neighbors=30)
    return ((graph + graph.T) > 0).astype(np.float64)


@pytest.fixture
def disconnected_graph():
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
    def test_shape(self, weighted_graph, n_components):
        embedding = initialization.random(
            weighted_graph, n_components=n_components, random_state=0
        )

        assert embedding.shape == (weighted_graph.shape[0], n_components)
        assert embedding.flags["C_CONTIGUOUS"]
        assert np.all(np.isfinite(embedding))

    def test_is_reproducible(self, weighted_graph):
        first = initialization.random(weighted_graph, random_state=42)
        second = initialization.random(weighted_graph, random_state=42)

        np.testing.assert_array_equal(first, second)

    def test_different_seeds_disagree(self, weighted_graph):
        first = initialization.random(weighted_graph, random_state=0)
        second = initialization.random(weighted_graph, random_state=1)

        assert not np.allclose(first, second)

    def test_accepts_a_generator(self, weighted_graph):
        first = initialization.random(
            weighted_graph, random_state=np.random.default_rng(7)
        )
        second = initialization.random(
            weighted_graph, random_state=np.random.default_rng(7)
        )

        np.testing.assert_array_equal(first, second)

    def test_accepts_a_random_state(self, weighted_graph):
        first = initialization.random(
            weighted_graph, random_state=np.random.RandomState(7)
        )
        second = initialization.random(
            weighted_graph, random_state=np.random.RandomState(7)
        )

        np.testing.assert_array_equal(first, second)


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
        first = initialization.spectral(weighted_graph)
        second = initialization.spectral(weighted_graph)

        np.testing.assert_allclose(first, second)

    def test_rejects_non_square_graphs(self):
        with pytest.raises(ValueError, match="square"):
            initialization.spectral(sp.csr_matrix((4, 5)))

    def test_first_column_is_unit_scaled(self, iris_graph):
        embedding = initialization.spectral(iris_graph)

        assert np.std(embedding[:, 0]) == pytest.approx(1.0)

    @pytest.mark.parametrize("n_components", N_COMPONENTS)
    def test_disconnected_graph_stays_on_scale(
        self, disconnected_graph, n_components
    ):
        """The leading eigenspace is c-dimensional when the graph has c parts.

        Its members arrive in an arbitrary order, so identifying the constant
        eigenvector by eigenvalue rank can drop an informative one and leave
        the constant one to divide by. Its standard deviation is around 1e-10,
        which puts the embedding seven orders of magnitude off scale.
        """
        with pytest.warns(UserWarning, match="connected components"):
            embedding = initialization.spectral(
                disconnected_graph, n_components=n_components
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
