"""t-FDP under SNAP-tFDP's additive weight: specification, kernels, estimator.

1. :func:`naive_tfdp_forces` transcribes the force law as nested loops over
   node pairs, sharing no code with the vectorized specification it
   validates. As in the other reference suites it is deliberately slow and
   deliberately duplicated, and must never be refactored to share anything
   with what it measures.
2. The compiled kernels are checked against
   :func:`openGraphVis.models.tfdp_exact_forces`, never the reverse.
3. The estimator is checked end to end: it lays a clustered graph out, it
   is reproducible from its seed for any thread count, and it refuses the
   Barnes-Hut repulsion its weight has no form for.
"""

import math
import pickle

import numpy as np
import pytest
import scipy.sparse as sp

from openGraphVis import SnapTFDP, SnapTFDPLayout, UniformSampler, snap_tfdp
from openGraphVis.models import TFDPModel, tfdp_exact_forces
from openGraphVis.optimizers import Adam

from .conftest import make_decoupled_mass_graph, make_graph, make_near_coincident_graph
from .test_equivalence import assert_matches_oracle

DIMS = [1, 2, 3, 5]
DTYPES = [np.float32, np.float64]

#: The paper's constants, the attraction dominating, and each term alone.
PARAMS = [
    pytest.param(0.1, 8.0, 3.0, id="snap_defaults"),
    pytest.param(1.3, 2.5, 0.4, id="strong_attraction"),
    pytest.param(0.7, 4.0, 0.0, id="attraction_only"),
    pytest.param(0.0, 8.0, 2.0, id="repulsion_only"),
]


def naive_tfdp_forces(adj, embedding, mass, alpha, beta, repulsion_strength):
    """The t-force, transcribed as loops over node pairs.

    Every edge pulls along the unit displacement with magnitude
    ``w alpha (d + beta d / (1 + d^2))``, and every pair pushes apart with
    ``C (m_i + m_j) d / (1 + d^2)^2``. Neither distance is floored.
    """
    if sp.issparse(adj):
        adj = adj.toarray()

    n, dim = embedding.shape
    force = np.zeros((n, dim))

    for j in range(n):
        for i in range(n):
            if i == j:
                continue

            delta = [embedding[i, c] - embedding[j, c] for c in range(dim)]
            dist = math.sqrt(sum(component * component for component in delta))

            pull = adj[i, j] * alpha * (dist + beta * dist / (1 + dist**2))
            push = repulsion_strength * (mass[i] + mass[j]) * dist / (1 + dist**2) ** 2

            for c in range(dim):
                unit = delta[c] / dist if dist > 0 else 0.0
                force[j, c] += (pull - push) * unit

    return force


def _kernel(graph, alpha, beta, strength, **kwargs):
    model = TFDPModel(alpha=alpha, beta=beta, repulsion_strength=strength, **kwargs)
    return model.forces(graph.adj, graph.embedding, graph.mass)


def _oracle(graph, alpha, beta, strength):
    return tfdp_exact_forces(
        graph.adj,
        graph.embedding,
        graph.mass,
        alpha=alpha,
        beta=beta,
        repulsion_strength=strength,
    )


def _blobs(n=600, centers=4, seed=0):
    from sklearn.datasets import make_blobs
    from sklearn.neighbors import kneighbors_graph

    x, labels = make_blobs(n_samples=n, centers=centers, n_features=8, random_state=seed)
    adj = kneighbors_graph(x, 10)
    return adj.maximum(adj.T).tocsr(), labels


def _knn_accuracy(layout, labels, k=10):
    from sklearn.model_selection import cross_val_score
    from sklearn.neighbors import KNeighborsClassifier

    return cross_val_score(KNeighborsClassifier(k), np.asarray(layout), labels, cv=3).mean()


# -- the specification --------------------------------------------------------


@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("alpha,beta,strength", PARAMS)
def test_the_specification_matches_a_loop_transcription(dim, alpha, beta, strength):
    graph = make_decoupled_mass_graph(n=25, dim=dim, seed=dim)

    for adj in (graph.adj, graph.adj.toarray()):
        expected = naive_tfdp_forces(adj, graph.embedding, graph.mass, alpha, beta, strength)
        actual = tfdp_exact_forces(
            adj,
            graph.embedding,
            graph.mass,
            alpha=alpha,
            beta=beta,
            repulsion_strength=strength,
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)


def test_the_specification_needs_no_floor():
    """Both coefficients are finite at zero distance: two coincident nodes
    exert no force on each other at all, joined by an edge or not."""
    embedding = np.array([[0.5, -1.0], [0.5, -1.0], [3.0, 2.0]])
    adj = sp.csr_matrix(np.array([[0.0, 2.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))
    mass = np.array([0.6, 0.6, 1.1])
    forces = tfdp_exact_forces(adj, embedding, mass)

    # Nodes 0 and 1 coincide and weigh the same, so each feels only node 2,
    # and identically: their edge and their mutual push both vanish.
    np.testing.assert_allclose(forces[0], forces[1], rtol=1e-15)
    assert np.isfinite(forces).all()


def test_the_repulsion_weight_is_a_sum_of_masses():
    """Doubling one node's mass adds to every pair weight it is in, rather
    than doubling them: the pair weight is ``m_i + m_j``."""
    embedding = np.array([[0.0, 0.0], [1.0, 0.0]])
    adj = sp.csr_matrix((2, 2))
    base = tfdp_exact_forces(adj, embedding, np.array([0.25, 0.75]), repulsion_strength=1.0)
    heavier = tfdp_exact_forces(adj, embedding, np.array([0.5, 0.75]), repulsion_strength=1.0)
    # d = 1: coefficient (m_0 + m_1) / 4, so 1/4 against 1.25/4.
    np.testing.assert_allclose(base[0], [-0.25, 0.0])
    np.testing.assert_allclose(heavier[0], [-0.3125, 0.0])


# -- the kernels ----------------------------------------------------------------


@pytest.mark.parametrize("layout", ["csr", "dense"])
@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("alpha,beta,strength", PARAMS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "builder", [make_graph, make_decoupled_mass_graph, make_near_coincident_graph]
)
def test_the_kernels_match_the_specification(builder, dtype, alpha, beta, strength, dim, layout):
    base = builder(dim=dim)
    graph = base.astype(dtype)
    if layout == "dense":
        graph = type(graph)(graph.adj.toarray(), graph.embedding, graph.mass)
    actual = _kernel(graph, alpha, beta, strength)
    expected = _oracle(base.widened(dtype), alpha, beta, strength)
    assert_matches_oracle(actual, expected, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_the_field_is_bitwise_independent_of_the_worker_count(dtype):
    graph = make_graph(n=160, dim=2, seed=31).astype(dtype)
    model = TFDPModel()
    one = model.forces(graph.adj, graph.embedding, graph.mass, n_jobs=1)
    many = model.forces(graph.adj, graph.embedding, graph.mass, n_jobs=4)
    np.testing.assert_array_equal(one.view(np.uint8), many.view(np.uint8))


@pytest.mark.parametrize("dtype", DTYPES)
def test_the_monomorphised_and_runtime_dimension_paths_agree(dtype):
    graph = make_graph(n=64, dim=3, seed=37).astype(dtype)
    padded = np.ascontiguousarray(
        np.hstack([graph.embedding, np.zeros((graph.n, 2), dtype=dtype)])
    )
    model = TFDPModel(alpha=0.3, beta=5.0, repulsion_strength=1.5)
    const = model.forces(graph.adj, graph.embedding, graph.mass)
    dyn = model.forces(graph.adj, padded, graph.mass)
    np.testing.assert_array_equal(
        const.view(np.uint8), np.ascontiguousarray(dyn[:, :3]).view(np.uint8)
    )


def test_the_backend_refuses_a_tree_for_an_additive_weight():
    from openGraphVis import _backend

    graph = make_graph(n=20, dim=2)
    with pytest.raises(ValueError, match="no Barnes-Hut form"):
        _backend.update(graph.adj, graph.embedding, graph.mass, model="tfdp", use_bh=True)


# -- the model ------------------------------------------------------------------


def test_the_degree_weighting_is_snaps_normalised_degree():
    """With degree weighting a pair weighs ``(d_i + d_j) / (2 (|V| - 1))``;
    without it, one."""
    graph = make_graph(n=30, dim=2)
    degree = np.ravel(graph.adj.sum(axis=0))

    weighted = TFDPModel().node_weights(graph.adj)
    np.testing.assert_allclose(weighted[:, None] + weighted[None, :],
                               (degree[:, None] + degree[None, :]) / (2 * 29))

    plain = TFDPModel(degree_weighting=False).node_weights(graph.adj)
    np.testing.assert_array_equal(plain[:, None] + plain[None, :], np.ones((30, 30)))


def test_the_weighting_flag_never_reaches_the_backend():
    model = TFDPModel(degree_weighting=False)
    assert "degree_weighting" in model.knobs()
    assert "degree_weighting" not in model.backend_knobs()


def test_the_pair_coefficient_matches_the_specification():
    """``repulsion_coefficient`` is the NumPy statement of the kernel's
    ``pair_coef``; summed over every pair it has to give the specification's
    repulsion."""
    graph = make_decoupled_mass_graph(n=40, dim=3, seed=3)
    model = TFDPModel(alpha=0.0, repulsion_strength=1.7)
    x, m = graph.embedding, graph.mass
    delta = x[None, :, :] - x[:, None, :]
    d_sq = np.sqrt(np.sum(delta * delta, axis=-1)) ** 2
    coefs = model.repulsion_coefficient(m[:, None], m[None, :], d_sq)
    np.fill_diagonal(coefs, 0)
    expected = model.exact_forces(graph.adj, x, m)
    np.testing.assert_allclose(-np.sum(coefs[:, :, None] * delta, axis=1), expected, rtol=1e-12)


# -- the estimator --------------------------------------------------------------


def test_an_optimize_override_of_the_weighting_reweights_the_call():
    """The weighting flag only shapes the masses, so an override has to
    replace them for the call or it changes nothing at all."""
    adj, _ = _blobs(n=200)
    fitted = SnapTFDP(n_iter=20, random_state=0).fit(adj)
    stored = fitted.mass.copy()

    overridden = fitted.optimize(20, degree_weighting=False)

    by_hand = fitted.copy()
    by_hand.model = fitted.model.with_overrides(degree_weighting=False)
    by_hand.mass = np.full(adj.shape[0], 0.5, dtype=fitted.dtype)
    np.testing.assert_array_equal(
        np.asarray(overridden), np.asarray(by_hand.optimize(20))
    )
    assert not np.allclose(np.asarray(overridden), np.asarray(fitted.optimize(20)))

    # The override lasts for the call: the layout's own masses are untouched.
    np.testing.assert_array_equal(fitted.mass, stored)
    np.testing.assert_array_equal(overridden.mass, stored)


def test_an_override_that_leaves_the_weights_keeps_an_assigned_mass():
    adj, _ = _blobs(n=200)
    staged = SnapTFDP(n_iter=20, random_state=0).prepare_initial(adj)
    rng = np.random.default_rng(0)
    staged.mass = rng.uniform(0.01, 0.1, size=adj.shape[0]).astype(staged.dtype)

    overridden = staged.optimize(20, repulsion_strength=1.0)

    by_hand = staged.copy()
    by_hand.model = staged.model.with_overrides(repulsion_strength=1.0)
    np.testing.assert_array_equal(
        np.asarray(overridden), np.asarray(by_hand.optimize(20))
    )
    # The assigned masses are doing work: the model's own give another layout.
    by_hand.mass = by_hand.model.node_weights(staged.adj)
    assert not np.allclose(np.asarray(overridden), np.asarray(by_hand.optimize(20)))


def test_snap_tfdp_separates_clusters():
    adj, labels = _blobs()
    layout = SnapTFDP(random_state=0).fit(adj)
    assert isinstance(layout, SnapTFDPLayout)
    assert np.isfinite(layout).all()
    assert _knn_accuracy(layout, labels) > 0.95


def test_the_sampled_layout_resembles_the_exact_one():
    """The sampler estimates the exact field without bias, so the two runs
    separate the clusters equally well and settle at a similar size."""
    adj, labels = _blobs()
    exact = SnapTFDP(repulsion_method="exact", random_state=0).fit(adj)
    sampled = SnapTFDP(repulsion_method="sampled", random_state=0).fit(adj)
    assert _knn_accuracy(sampled, labels) >= _knn_accuracy(exact, labels) - 0.02
    assert np.std(sampled) == pytest.approx(np.std(exact), rel=0.2)


def test_a_fit_is_reproducible_for_any_thread_count():
    adj, _ = _blobs(n=400)
    one = SnapTFDP(random_state=3, n_jobs=1, n_iter=20).fit(adj)
    many = SnapTFDP(random_state=3, n_jobs=4, n_iter=20).fit(adj)
    np.testing.assert_array_equal(np.asarray(one), np.asarray(many))


def test_the_seed_changes_the_draws():
    """From one fixed start, so that only the draws can differ."""
    adj, _ = _blobs(n=300)
    start = np.random.default_rng(0).normal(size=(300, 2))
    a = SnapTFDP(random_state=3, n_iter=5, initialization=start).fit(adj)
    b = SnapTFDP(random_state=4, n_iter=5, initialization=start).fit(adj)
    c = SnapTFDP(random_state=3, n_iter=5, initialization=start).fit(adj)
    assert not np.array_equal(np.asarray(a), np.asarray(b))
    np.testing.assert_array_equal(np.asarray(a), np.asarray(c))


def test_the_default_step_rule_is_adam():
    adj, _ = _blobs(n=200)
    layout = SnapTFDP(n_iter=2, random_state=0).fit(adj)
    assert isinstance(layout.optimizer, Adam)


def test_negative_samples_sets_both_the_draws_and_the_strength():
    """In the paper ``k`` is both: drawing ``k`` per edge makes the expected
    repulsion ``k`` times the weighted sum. ``repulsion_strength`` separates
    them."""
    adj, _ = _blobs(n=200)
    layout = SnapTFDP(negative_samples=5, n_iter=1, random_state=0).fit(adj)
    assert layout.model.repulsion_strength == 5
    assert layout.model.sampler.negative_samples == 5

    layout = SnapTFDP(negative_samples=5, repulsion_strength=2.0, n_iter=1, random_state=0).fit(adj)
    assert layout.model.repulsion_strength == 2.0
    assert layout.model.sampler.negative_samples == 5


def test_a_sampler_instance_keeps_its_own_draw_count():
    adj, _ = _blobs(n=200)
    sampler = UniformSampler(negative_samples=7)
    layout = SnapTFDP(repulsion_method=sampler, n_iter=1, random_state=0).fit(adj)
    assert layout.model.sampler.negative_samples == 7
    assert layout.model.sampler is not sampler, "the estimator's own is left alone"


def test_barnes_hut_is_refused():
    adj, _ = _blobs(n=200)
    with pytest.raises(ValueError, match="Barnes-Hut"):
        SnapTFDP(repulsion_method="bh").fit(adj)


def test_the_layout_pickles_with_its_sampler():
    adj, _ = _blobs(n=200)
    layout = SnapTFDP(n_iter=3, random_state=0).fit(adj)
    restored = pickle.loads(pickle.dumps(layout))
    assert isinstance(restored, SnapTFDPLayout)
    assert restored.model.sampler.seed == layout.model.sampler.seed
    np.testing.assert_array_equal(
        np.asarray(restored.optimize(2)), np.asarray(layout.optimize(2))
    )


def test_the_functional_wrapper():
    adj, _ = _blobs(n=200)
    layout = snap_tfdp(adj, n_iter=3, random_state=0)
    assert isinstance(layout, SnapTFDPLayout)
