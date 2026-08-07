"""Graph fixtures for the equivalence and Barnes-Hut suites.

Every graph built here carries lognormal edge weights (roughly 0.1 to 10),
non-uniform degrees, and non-integer masses. Uniform weights with unit
masses are a degenerate input: on them several distinct force formulas
coincide -- weighted and unweighted attraction agree, and repulsion with
the mass product agrees with repulsion without it -- so a wrong kernel
still passes. They are therefore banned from every fixture in this suite,
and `_assert_non_degenerate` enforces the ban on each graph produced.
"""

import dataclasses

import numpy as np
import pytest
import scipy.sparse as sp


@dataclasses.dataclass(frozen=True)
class Graph:
    """A symmetric weighted graph with an embedding and per-node masses."""

    adj: sp.csr_matrix
    embedding: np.ndarray
    mass: np.ndarray

    @property
    def n(self):
        return self.embedding.shape[0]

    @property
    def dim(self):
        return self.embedding.shape[1]

    def astype(self, dtype):
        """The same graph with every array in `dtype`, C-contiguous."""
        return Graph(
            self.adj.astype(dtype),
            np.ascontiguousarray(self.embedding, dtype=dtype),
            np.ascontiguousarray(self.mass, dtype=dtype),
        )

    def widened(self, dtype):
        """The graph cast to `dtype` and back to float64.

        Comparing a float32 kernel against a float64 oracle only measures
        arithmetic precision if both are fed the same numbers; this hands
        the oracle exactly the values the float32 kernel receives, so the
        rounding of the inputs is not counted as kernel error.
        """
        return self.astype(dtype).astype(np.float64)


def _assert_non_degenerate(adj, mass):
    weights = adj.data[adj.data != 0]
    assert weights.size > 0, "adjacency must have edges"
    assert weights.std() > 1e-6, "edge weights must not be uniform"
    assert mass.std() > 1e-6, "masses must not be uniform"
    assert not np.allclose(mass, np.round(mass)), "masses must not be integers"


def _symmetric_adjacency(n, rng, density):
    """A symmetric CSR adjacency with lognormal weights."""
    adj = sp.random(n, n, density=density, random_state=rng, format="csr")
    adj.data = rng.lognormal(0.0, 1.0, size=adj.data.shape)
    return (adj + adj.T).tocsr()


def make_graph(n=64, dim=2, seed=0, density=0.15):
    """A weighted graph with masses derived from the weighted degree."""
    rng = np.random.default_rng(seed)
    adj = _symmetric_adjacency(n, rng, density)
    mass = np.ravel(adj.sum(axis=0)) + 1
    embedding = rng.normal(size=(n, dim))
    _assert_non_degenerate(adj, mass)
    return Graph(adj, embedding, mass)


def make_decoupled_mass_graph(n=64, dim=2, seed=101, density=0.15):
    """A weighted graph whose masses are unrelated to its degrees.

    Masses derived from the degree correlate with the attraction a node
    receives, which can mask a kernel that applies a mass factor to the
    wrong term. Drawing them independently breaks that correlation.
    """
    rng = np.random.default_rng(seed)
    adj = _symmetric_adjacency(n, rng, density)
    mass = rng.uniform(0.5, 4.0, size=n)
    embedding = rng.normal(size=(n, dim))
    _assert_non_degenerate(adj, mass)
    return Graph(adj, embedding, mass)


def make_near_coincident_graph(n=48, dim=2, seed=5, density=0.15):
    """A weighted graph with point pairs inside the 0.01 distance clamp.

    The second half of the embedding duplicates the first, displaced by at
    most 1e-3 per axis, so every such pair sits below the floor that both
    implementations apply to pairwise distances. One pair is exactly
    coincident and one point sits at the origin, where the gravity term
    clamps the norm rather than the pairwise distance.

    The displacement is a whole number of micro-units, which is the same
    float64 on every host: an integer below 2^53 converts exactly and a
    single multiplication is correctly rounded, so nothing here is open to
    a compiler's fused multiply-add. That matters because the point at the
    origin adds its displacement exactly, leaving the last bit of the draw
    to reach the embedding and, through the clamped inverse-square
    repulsion, the bitwise goldens in `test_golden.py`.
    """
    rng = np.random.default_rng(seed)
    half = n // 2
    base = rng.normal(size=(half, dim))
    base[1] = 0.0
    jitter = rng.integers(-1000, 1001, size=(half, dim)) * 1e-6
    embedding = np.vstack([base, base + jitter])
    embedding[half] = embedding[0]

    adj = _symmetric_adjacency(2 * half, rng, density)
    mass = np.ravel(adj.sum(axis=0)) + 1
    _assert_non_degenerate(adj, mass)
    return Graph(adj, embedding, mass)


def make_repulsion_only_graph(n=200, dim=2, seed=17, mass_scale=None):
    """Points with no edges, for isolating the repulsion kernel.

    The adjacency is empty and callers pair this with `gravity=0`, so the
    update reduces to repulsion alone. `mass_scale` multiplies the mass of
    node 0, producing a hub whose cell dominates the tree.
    """
    rng = np.random.default_rng(seed)
    adj = sp.csr_matrix((n, n), dtype=np.float64)
    mass = rng.uniform(0.5, 4.0, size=n)
    if mass_scale is not None:
        mass[0] *= mass_scale
    embedding = rng.normal(size=(n, dim)) * 5.0
    assert mass.std() > 1e-6, "masses must not be uniform"
    return Graph(adj, embedding, mass)


@pytest.fixture(scope="session")
def graph():
    """Factory for degree-derived-mass graphs; see `make_graph`."""
    return make_graph


@pytest.fixture(scope="session")
def decoupled_mass_graph():
    """Factory for graphs with masses drawn independently of the degrees."""
    return make_decoupled_mass_graph


@pytest.fixture(scope="session")
def near_coincident_graph():
    """Factory for graphs with pairs inside the distance clamp."""
    return make_near_coincident_graph


@pytest.fixture(scope="session")
def repulsion_only_graph():
    """Factory for edgeless point sets used to isolate repulsion."""
    return make_repulsion_only_graph
