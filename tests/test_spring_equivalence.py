"""The compiled spring-electrical kernels against their NumPy specification.

The ForceAtlas2 equivalence suite in ``test_equivalence.py`` establishes the
pattern; this is the same discipline applied to the second force model. The
specification is :func:`openGraphVis.models.spring_exact_gradient` and the kernels
are checked against it, never the reverse.

The fixtures deliberately use non-uniform masses. The spring-electrical
repulsion is weighted by the pushing node's mass alone, where ForceAtlas2's
carries the product of both; with uniform masses the two formulas coincide
exactly, so a fixture with ``mass = ones`` would pass under either kernel.
"""

import numpy as np
import pytest

from openGraphVis.models import SpringElectrical, spring_exact_gradient

from .conftest import (
    make_decoupled_mass_graph,
    make_graph,
    make_near_coincident_graph,
    make_repulsion_only_graph,
)
from .test_equivalence import assert_matches_oracle

DIMS = [1, 2, 3, 5]
K_VALUES = [0.25, 1.0, 3.5]


def _oracle(graph, k, strength):
    return spring_exact_gradient(
        graph.adj, graph.embedding, graph.mass, k=k, repulsion_strength=strength
    )


def _kernel(graph, k, strength, **kwargs):
    model = SpringElectrical(k=k, repulsion_strength=strength, **kwargs)
    return model.gradient(graph.adj, graph.embedding, graph.mass)


@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("builder", [make_graph, make_decoupled_mass_graph])
def test_exact_kernel_matches_the_specification(dim, builder):
    graph = builder(n=48, dim=dim)
    got = _kernel(graph, 1.7, 0.9)
    want = _oracle(graph, 1.7, 0.9)
    np.testing.assert_allclose(got, want, rtol=1e-10, atol=0)


@pytest.mark.parametrize("k", K_VALUES)
def test_the_spring_length_scales_the_attraction(k):
    """Halving `k` doubles the attraction and leaves the repulsion alone."""
    graph = make_decoupled_mass_graph(n=40, dim=2, seed=21)

    # With no repulsion the whole field is attraction, which goes as 1/k.
    a = _kernel(graph, k, 0.0)
    b = _kernel(graph, 2 * k, 0.0)
    np.testing.assert_allclose(a, 2 * b, rtol=1e-12)


def test_the_repulsion_uses_the_pushing_mass_only():
    """The receiving node's mass must not enter the repulsion.

    Scaling one node's mass changes how hard *it* pushes everyone else, but
    not how hard it is itself pushed. Under ForceAtlas2's product form both
    would change, so this is the case that separates the two models.
    """
    graph = make_repulsion_only_graph(n=6, dim=2, seed=4)
    heavy = graph.mass.copy()
    heavy[0] *= 10.0

    base = spring_exact_gradient(graph.adj, graph.embedding, graph.mass, k=1.0)
    bumped = spring_exact_gradient(graph.adj, graph.embedding, heavy, k=1.0)

    # Node 0 pushes harder, so every other node moves more...
    assert np.abs(bumped[1:] - base[1:]).max() > 1e-6
    # ...but node 0 itself feels exactly what it felt before.
    np.testing.assert_allclose(bumped[0], base[0], rtol=1e-12)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_barnes_hut_converges_to_the_exact_kernel(dim):
    graph = make_decoupled_mass_graph(n=300, dim=dim, seed=31)
    want = _oracle(graph, 1.7, 0.9)

    errors = []
    for theta in (0.8, 0.4, 0.2, 0.1):
        got = _kernel(graph, 1.7, 0.9, use_bh=True, theta=theta)
        errors.append(np.abs(got - want).max() / np.abs(want).max())

    assert errors[0] > 1e-6, "theta = 0.8 approximates nothing"
    for coarse, fine in zip(errors, errors[1:]):
        assert fine <= coarse, f"error grew as theta shrank: {errors}"


@pytest.mark.parametrize("dim", DIMS)
def test_barnes_hut_at_theta_zero_is_the_exact_kernel(dim):
    graph = make_decoupled_mass_graph(n=120, dim=dim, seed=41)
    got = _kernel(graph, 1.7, 0.9, use_bh=True, theta=0.0)
    want = _oracle(graph, 1.7, 0.9)
    np.testing.assert_allclose(got, want, rtol=1e-10, atol=0)


@pytest.mark.parametrize("use_bh", [False, True])
@pytest.mark.parametrize("n_jobs", [2, 4, -1])
def test_the_worker_count_does_not_perturb_a_bit(use_bh, n_jobs):
    graph = make_decoupled_mass_graph(n=200, dim=2, seed=51)
    model = SpringElectrical(k=1.7, repulsion_strength=0.9, use_bh=use_bh, theta=0.5)

    one = model.gradient(graph.adj, graph.embedding, graph.mass, n_jobs=1)
    many = model.gradient(graph.adj, graph.embedding, graph.mass, n_jobs=n_jobs)
    assert one.tobytes() == many.tobytes()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_both_dtypes_reach_their_precision(dtype):
    graph = make_decoupled_mass_graph(n=64, dim=2, seed=61)
    typed = graph.astype(dtype)
    got = _kernel(typed, 1.7, 0.9)

    # The oracle is fed exactly the values the kernel receives, so the
    # comparison measures the kernel and not the rounding of its inputs.
    want = _oracle(graph.widened(dtype), 1.7, 0.9)
    assert_matches_oracle(got, want, dtype)


def test_near_coincident_nodes_stay_finite():
    """Inside the distance floor the repulsion is bounded and attraction dies."""
    graph = make_near_coincident_graph(n=48, dim=2)
    got = _kernel(graph, 1.7, 0.9)
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, _oracle(graph, 1.7, 0.9), rtol=1e-10)


def test_coincident_nodes_feel_no_attraction():
    """The attraction distance is unfloored, so a met pair stops pulling.

    Flooring it, as the lin-log attraction must because it divides by the
    distance, would leave a residual pull between nodes already on top of
    each other.
    """
    embedding = np.zeros((2, 2))
    adj = np.array([[0.0, 1.0], [1.0, 0.0]])
    mass = np.array([1.0, 1.0])

    # No repulsion, so any force at all would have to be attraction.
    got = spring_exact_gradient(adj, embedding, mass, k=1.0, repulsion_strength=0.0)
    np.testing.assert_array_equal(got, np.zeros((2, 2)))


def test_the_dense_and_sparse_layouts_agree():
    graph = make_decoupled_mass_graph(n=40, dim=2, seed=71)
    model = SpringElectrical(k=1.7, repulsion_strength=0.9)

    sparse = model.gradient(graph.adj, graph.embedding, graph.mass)
    dense = model.gradient(graph.adj.toarray(), graph.embedding, graph.mass)
    np.testing.assert_allclose(sparse, dense, rtol=1e-12)
