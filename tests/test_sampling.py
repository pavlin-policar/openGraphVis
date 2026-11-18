"""Sampled repulsion: the kernel, its transcription, and its guarantees.

A sampler is a third way of computing a model's repulsion, so it is pinned
from the same directions the exact and Barnes-Hut kernels are, plus the one
that only a random method needs:

1. Draw for draw. Every draw is a hash of ``(seed, iteration, node, draw)``,
   so the sampled field is a deterministic function and
   :func:`openGraphVis.sampling.sampled_repulsion` transcribes it in NumPy.
   The compiled kernel has to match it to rounding, for every model, both
   samplers, both dtypes and both dimension paths.
2. In expectation. Averaged over seeds, the uniform sampler has to converge
   on each model's frozen specification -- that is what makes it an estimate
   of the same force rather than a different one.
3. Bit for bit across threads, dimension paths and staged runs, which is the
   guarantee UMAP and SNAP-tFDP give up and this package keeps.
"""

import pickle

import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.base import clone

import openGraphVis
from openGraphVis import (
    ForceAtlas2,
    FruchtermanReingold,
    Noack,
    ProjectionSampler,
    SnapTFDP,
    UniformSampler,
    YifanHu,
)
from openGraphVis.models import ForceAtlas2Model, NoackModel, SpringElectrical, TFDPModel
from openGraphVis.optimizers import Momentum
from openGraphVis.sampling import (
    MIN_SELECTION_RANGE,
    budgets,
    derive_seed,
    projection_order,
    sampled_repulsion,
)

from .conftest import Graph, make_decoupled_mass_graph, make_graph
from .test_equivalence import assert_matches_oracle

DIMS = [1, 2, 3, 5]
DTYPES = [np.float32, np.float64]

MODELS = [
    pytest.param(ForceAtlas2Model(scaling_ratio=2.0, gravity=0.5), id="fa2"),
    pytest.param(ForceAtlas2Model(lin_log=True, dissuade_hubs=True), id="fa2_linlog"),
    pytest.param(SpringElectrical(k=0.4, repulsion_strength=0.3), id="spring"),
    pytest.param(NoackModel(a=0.5, r=-1.5, dist_floor=0.02), id="noack"),
    pytest.param(TFDPModel(alpha=0.3, beta=5.0, repulsion_strength=2.0), id="tfdp"),
]

SAMPLERS = [
    pytest.param(UniformSampler(negative_samples=3, seed=11), id="uniform"),
    pytest.param(
        ProjectionSampler(
            negative_samples=2, selection_range=1, sample_scale=0.6, adaptation_samples=0, seed=5
        ),
        id="projection",
    ),
]

ESTIMATORS = [ForceAtlas2, FruchtermanReingold, YifanHu, Noack, SnapTFDP]


def _exact_pairwise_repulsion(model, embedding, mass):
    """The exact repulsion, assembled from the model's pair coefficient."""
    x = embedding
    delta = x[None, :, :] - x[:, None, :]  # x_j - x_i
    dist = np.sqrt(np.sum(delta * delta, axis=-1))
    floored = np.maximum(dist, x.dtype.type(model.repulsion_floor))
    coefs = model.repulsion_coefficient(mass[:, None], mass[None, :], floored * floored)
    np.fill_diagonal(coefs, 0)
    return -np.sum(coefs[:, :, None] * delta, axis=1)


def _sampled(model, sampler, graph, iteration=0, n_jobs=1):
    model = model.with_overrides(sampler=sampler)
    if hasattr(model, "use_bh"):
        model.use_bh = False
    return model.forces(graph.adj, graph.embedding, graph.mass, n_jobs=n_jobs, iteration=iteration)


def _reference(model, sampler, graph, iteration=0):
    """The specification's field, with its repulsion swapped for the
    transcribed draws."""
    model = model.with_overrides(sampler=sampler)
    knobs = sampler.backend_knobs(model, graph.adj, graph.embedding, graph.mass, iteration, 0)
    exact = model.exact_forces(graph.adj, graph.embedding, graph.mass)
    return (
        exact
        - _exact_pairwise_repulsion(model, graph.embedding, graph.mass)
        + sampled_repulsion(model, graph.adj, graph.embedding, graph.mass, knobs)
    )


def _grid_graph(n=36, dim=2, seed=0):
    """A jittered grid with weighted edges and non-uniform masses.

    Every pair is at least about half a cell apart, so no single draw
    dominates an estimate and a few hundred seeds pin the mean down; a
    Gaussian cloud's near-coincident pairs would make the variance, not the
    bias, what a test of the mean measures.
    """
    rng = np.random.default_rng(seed)
    side = int(np.ceil(n ** (1 / dim)))
    cells = np.array(np.unravel_index(np.arange(n), (side,) * dim)).T.astype(float)
    embedding = cells + 0.2 * rng.uniform(-1, 1, size=cells.shape)
    adj = sp.random(n, n, density=0.15, random_state=rng, format="csr")
    adj.data = rng.lognormal(0.0, 0.5, size=adj.data.shape)
    adj = (adj + adj.T).tocsr()
    mass = rng.uniform(0.5, 2.0, size=n)
    return Graph(adj, embedding, mass)


# -- draw for draw ----------------------------------------------------------------


@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("sampler", SAMPLERS)
@pytest.mark.parametrize("model", MODELS)
def test_the_kernel_draws_what_the_transcription_draws(model, sampler, dtype, dim):
    base = make_decoupled_mass_graph(n=64, dim=dim, seed=dim)
    graph = base.astype(dtype)
    actual = _sampled(model, sampler, graph, iteration=7)
    expected = _reference(model, sampler, graph, iteration=7)
    assert_matches_oracle(actual, expected.astype(dtype), dtype)


@pytest.mark.parametrize("model", MODELS)
def test_the_pair_coefficient_is_the_specifications_repulsion(model):
    """The transcription leans on ``repulsion_coefficient``; with no edges
    and no gravity, the specification is that repulsion and nothing else."""
    graph = make_decoupled_mass_graph(n=40, dim=3, seed=3)
    empty = sp.csr_matrix(graph.adj.shape)
    knobs = {"gravity": 0.0} if isinstance(model, ForceAtlas2Model) else {}
    plain = model.with_overrides(**knobs)
    np.testing.assert_allclose(
        _exact_pairwise_repulsion(plain, graph.embedding, graph.mass),
        plain.exact_forces(empty, graph.embedding, graph.mass),
        rtol=1e-12,
        atol=1e-12,
    )


def test_the_budget_is_k_per_edge_plus_k_per_mean_edge():
    adj = sp.csr_matrix(np.array([[0, 1, 1], [1, 0, 0], [1, 0, 0]], dtype=float))
    # nnz 4 over 3 nodes: every node gets ceil(2 * 4 / 3) = 3 on top of 2 per edge.
    np.testing.assert_array_equal(budgets(adj, 2), [7, 5, 5])


def test_an_isolated_node_still_draws():
    """SNAP-tFDP's isolated nodes are pushed only as somebody else's
    negative; drawing for them from their own side keeps that."""
    adj = sp.csr_matrix(np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=float))
    assert budgets(adj, 3)[2] == 2


# -- in expectation -----------------------------------------------------------------


@pytest.mark.parametrize("model", MODELS)
def test_the_uniform_sampler_is_unbiased(model):
    """Averaged over many iterations' draws, the sampled field converges on
    the specification. The bound is set by the noise, which halves with
    every fourfold increase in draws: this is twice what was measured."""
    graph = _grid_graph()
    exact = model.with_overrides(sampler=None).exact_forces(graph.adj, graph.embedding, graph.mass)
    sampler = UniformSampler(negative_samples=4, seed=1)
    draws = 1500
    mean = sum(_sampled(model, sampler, graph, iteration=t) for t in range(draws)) / draws
    deviation = np.abs(mean - exact).max() / np.abs(exact).max()
    assert deviation < 0.05, f"{deviation:.4f} of the field's scale"


def test_a_whole_graph_window_at_unit_scale_is_unbiased():
    """When the window holds every node the projection sampler draws
    uniformly, and at scale one it estimates the exact field."""
    graph = _grid_graph()
    model = TFDPModel(alpha=0.3, beta=5.0, repulsion_strength=2.0)
    exact = model.exact_forces(graph.adj, graph.embedding, graph.mass)
    sampler = ProjectionSampler(negative_samples=4, sample_scale=1.0, adaptation_samples=0, seed=1)
    draws = 1500
    mean = sum(_sampled(model, sampler, graph, iteration=t) for t in range(draws)) / draws
    assert np.abs(mean - exact).max() < 0.05 * np.abs(exact).max()


# -- bit for bit -------------------------------------------------------------------


@pytest.mark.parametrize("sampler", SAMPLERS)
@pytest.mark.parametrize("model", MODELS)
def test_the_field_is_bitwise_independent_of_the_worker_count(model, sampler):
    graph = make_graph(n=200, dim=2, seed=31)
    one = _sampled(model, sampler, graph, iteration=3, n_jobs=1)
    many = _sampled(model, sampler, graph, iteration=3, n_jobs=4)
    np.testing.assert_array_equal(one.view(np.uint8), many.view(np.uint8))


@pytest.mark.parametrize("model", MODELS)
def test_the_monomorphised_and_runtime_dimension_paths_agree(model):
    """Padding with zero columns changes no distance, so the uniform sampler
    draws and weighs exactly the same pairs on both paths."""
    graph = make_graph(n=64, dim=3, seed=37)
    padded = Graph(
        graph.adj,
        np.ascontiguousarray(np.hstack([graph.embedding, np.zeros((graph.n, 2))])),
        graph.mass,
    )
    sampler = UniformSampler(seed=9)
    const = _sampled(model, sampler, graph, iteration=2)
    dyn = _sampled(model, sampler, padded, iteration=2)
    np.testing.assert_array_equal(
        const.view(np.uint8), np.ascontiguousarray(dyn[:, :3]).view(np.uint8)
    )


def test_each_iteration_draws_afresh():
    graph = make_graph(n=50, dim=2)
    model = TFDPModel()
    sampler = UniformSampler(seed=2)
    np.testing.assert_array_equal(_sampled(model, sampler, graph, 4), _sampled(model, sampler, graph, 4))
    assert not np.array_equal(_sampled(model, sampler, graph, 4), _sampled(model, sampler, graph, 5))


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_a_staged_run_draws_what_one_run_draws(estimator):
    """The draws are keyed on the layout's own iteration count, so stopping
    and resuming does not repeat or skip any. A step rule with no schedule
    of its own isolates the draws."""
    graph = make_graph(n=120, dim=2, seed=5)
    kwargs = dict(repulsion_method="sampled", random_state=7, optimizer=Momentum(1e-3))
    if estimator is not SnapTFDP:
        kwargs["multilevel"] = False
    layout = estimator(**kwargs).prepare_initial(graph.adj, initialization=graph.embedding)
    whole = layout.optimize(12)
    staged = layout.optimize(5).optimize(7)
    np.testing.assert_array_equal(np.asarray(whole), np.asarray(staged))


# -- the projection sampler ---------------------------------------------------------


def test_the_window_is_never_narrower_than_umaps_floor():
    sampler = ProjectionSampler(selection_range=10)
    assert sampler.effective_range(10_000) == MIN_SELECTION_RANGE
    assert sampler.effective_range(50) == 50
    assert ProjectionSampler().effective_range(1_000_000) == 200_000


def test_the_direction_is_a_unit_vector_fixed_by_seed_and_iteration():
    sampler = ProjectionSampler(seed=3)
    a = sampler.direction(4, 3)
    np.testing.assert_allclose(np.linalg.norm(a), 1.0)
    np.testing.assert_array_equal(a, ProjectionSampler(seed=3).direction(4, 3))
    assert not np.array_equal(a, sampler.direction(5, 3))


def test_the_projection_order_breaks_ties_by_index():
    embedding = np.array([[2.0, 0.0], [-0.0, 0.0], [1.0, 5.0], [-0.0, 7.0]])
    order, rank = projection_order(embedding, [1.0, 0.0])
    np.testing.assert_array_equal(order, [1, 3, 2, 0])
    np.testing.assert_array_equal(rank, [3, 0, 2, 1])


def test_the_scale_starts_at_umaps_prior():
    graph = make_graph(n=1000, dim=2)
    model = TFDPModel()
    adaptive = ProjectionSampler(selection_range=250)
    adaptive.prepare(100)
    assert adaptive.scale(model, graph.embedding, graph.mass, 0, 0) == pytest.approx(0.25**0.75)

    fixed = ProjectionSampler(selection_range=250, adaptation_samples=0)
    fixed.prepare(100)
    assert fixed.scale(model, graph.embedding, graph.mass, 0, 0) == pytest.approx(0.25)


def test_the_scale_adapts_only_through_the_first_half_and_within_bounds():
    graph = make_graph(n=1000, dim=2, seed=8)
    model = TFDPModel()
    sampler = ProjectionSampler(selection_range=250, seed=4)
    sampler.prepare(60)
    prior = 0.25**0.75

    scales = []
    rng = np.random.default_rng(0)
    for t in range(60):
        # A layout that changes, so that the measured ratio moves.
        embedding = graph.embedding * (1 + 0.05 * t) + 0.01 * rng.normal(size=graph.embedding.shape)
        scales.append(sampler.scale(model, embedding, graph.mass, t, t))

    changes = [t for t in range(1, 60) if scales[t] != scales[t - 1]]
    assert all(10 < t <= 30 and t % 10 == 0 for t in changes), changes
    assert all(0.5 * prior <= s <= 2.0 * prior for s in scales)
    # Each adjustment is a tenth of a log change clipped to [0.9, 1.1].
    for t in changes:
        assert abs(np.log(scales[t] / scales[t - 1])) <= -0.1 * np.log(0.9) + 1e-12

    sampler.prepare(60)
    assert sampler.scale(model, graph.embedding, graph.mass, 0, 0) == pytest.approx(prior)


def test_a_node_feels_nothing_from_outside_its_window():
    """Nodes on a line, ordered along it. Moving the far end of the line
    further out changes no node's place in the order, so a node whose window
    never reaches that end must feel exactly the same push, bit for bit,
    however far it goes."""
    n = 1200
    embedding = np.column_stack([np.arange(n, dtype=float), np.zeros(n)])
    chain = sp.diags([np.ones(n - 1), np.ones(n - 1)], [-1, 1], format="csr")
    model = SpringElectrical(k=1.0)
    sampler = ProjectionSampler(selection_range=200, adaptation_samples=0, seed=1)

    def push(positions):
        knobs = sampler.backend_knobs(model, chain, positions, np.ones(n), 0, 0)
        knobs["direction"] = [1.0, 0.0]
        return sampled_repulsion(model, chain, positions, np.ones(n), knobs)

    moved = embedding.copy()
    moved[-50:, 0] += 1e6
    before, after = push(embedding), push(moved)
    # The first 300 nodes' windows end at index 400 at most.
    np.testing.assert_array_equal(before[:300], after[:300])
    assert not np.array_equal(before[-50:], after[-50:])

    # And the kernel agrees with the transcription this leans on.
    line = Graph(chain, embedding, np.ones(n))
    np.testing.assert_allclose(
        _sampled(model, sampler, line), _reference(model, sampler, line), rtol=1e-10
    )


# -- the estimators -----------------------------------------------------------------


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_every_estimator_lays_out_with_a_sampled_repulsion(estimator):
    from sklearn.datasets import make_blobs
    from sklearn.model_selection import cross_val_score
    from sklearn.neighbors import KNeighborsClassifier, kneighbors_graph

    x, labels = make_blobs(n_samples=500, centers=4, n_features=8, random_state=0)
    adj = kneighbors_graph(x, 10)
    adj = adj.maximum(adj.T).tocsr()
    layout = estimator(repulsion_method="sampled", random_state=0).fit(adj)
    assert layout.model.sampler is not None
    assert np.isfinite(layout).all()
    accuracy = cross_val_score(KNeighborsClassifier(10), np.asarray(layout), labels, cv=3).mean()
    assert accuracy > 0.95


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_auto_never_samples(estimator):
    graph = make_graph(n=60, dim=2)
    if estimator is SnapTFDP:
        layout = estimator(repulsion_method="exact", n_iter=1).fit(graph.adj)
    else:
        layout = estimator(repulsion_method="auto", n_iter=1).fit(graph.adj)
    assert layout.model.sampler is None


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_a_sampler_instance_is_seeded_from_random_state(estimator):
    graph = make_graph(n=60, dim=2)
    sampler = ProjectionSampler(negative_samples=2)
    est = estimator(repulsion_method=sampler, random_state=12, n_iter=1)
    layout = est.fit(graph.adj)
    assert isinstance(layout.model.sampler, ProjectionSampler)
    assert layout.model.sampler.seed == 12
    assert sampler.seed == 0, "the estimator's own sampler is left as constructed"
    assert clone(est).get_params()["repulsion_method"].negative_samples == 2


def test_the_seed_follows_random_state():
    assert derive_seed(5) == 5
    assert derive_seed(np.random.RandomState(5)) == derive_seed(np.random.RandomState(5))
    assert derive_seed(np.random.default_rng(5)) == derive_seed(np.random.default_rng(5))
    np.random.seed(3)
    first = derive_seed(None)
    np.random.seed(3)
    assert derive_seed(None) == first


def test_a_model_takes_a_sampler_or_a_tree_not_both():
    with pytest.raises(ValueError, match="not both"):
        ForceAtlas2Model(use_bh=True, sampler=UniformSampler())
    with pytest.raises(ValueError, match="at least 1"):
        UniformSampler(negative_samples=0)


def test_a_sampled_layout_pickles_and_resumes_identically():
    graph = make_graph(n=80, dim=2)
    layout = ForceAtlas2(repulsion_method=ProjectionSampler(), random_state=1, n_iter=3).fit(graph.adj)
    restored = pickle.loads(pickle.dumps(layout))
    assert isinstance(restored.model.sampler, ProjectionSampler)
    np.testing.assert_array_equal(
        np.asarray(restored.optimize(3)), np.asarray(layout.optimize(3))
    )


def test_the_samplers_are_exported():
    assert openGraphVis.UniformSampler is UniformSampler
    assert openGraphVis.ProjectionSampler is ProjectionSampler
