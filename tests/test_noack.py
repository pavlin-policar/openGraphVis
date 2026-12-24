"""Noack's ``(a, r)`` energy model: specification, kernels and estimator.

The model is the family the other two are members of, so it is pinned from
three directions rather than two.

1. :func:`naive_noack_forces` transcribes the force law as nested loops over
   node pairs, sharing no code with the vectorized specification it
   validates. As in the other reference suites it is deliberately slow and
   deliberately duplicated, and must never be refactored to share anything
   with what it measures.
2. The compiled kernels are checked against
   :func:`openGraphVis.models.noack_exact_forces`, never the reverse.
3. The exponents of the published models have to land on those models. A
   power is not a division, so ``(1, -1)`` reaches ForceAtlas2's field to
   rounding rather than to the bit -- but a sign error, a dropped mass or an
   exponent off by one all move it far more than rounding does, and that is
   what this catches.
"""

import math
import warnings

import numpy as np
import pytest
import scipy.sparse as sp

from openGraphVis.models import (
    DISTANCE_FLOOR,
    ForceAtlas2Model,
    NoackModel,
    SpringElectrical,
    noack_exact_forces,
)
from openGraphVis.noack import Noack

from .conftest import (
    Graph,
    make_decoupled_mass_graph,
    make_graph,
    make_near_coincident_graph,
)

from .test_bh_convergence import max_relative_error
from .test_equivalence import assert_matches_oracle


DIMS = [1, 2, 3, 5]
DTYPES = [np.float32, np.float64]

#: Force-exponent pairs worth covering: the three published members of the
#: family, a repulsion that decays faster than the inverse distance, and a
#: pair that is integral in neither term so that nothing can accidentally
#: reduce to a multiplication.
EXPONENTS = [
    pytest.param(0.0, -1.0, id="linlog"),
    pytest.param(1.0, -1.0, id="forceatlas2"),
    pytest.param(2.0, -1.0, id="spring"),
    pytest.param(0.0, -2.0, id="fast_decay"),
    pytest.param(0.5, -1.5, id="fractional"),
]


def naive_noack_forces(adj, embedding, mass, a, r, repulsion_strength):
    """The ``(a, r)`` force, transcribed as loops over node pairs.

    Every edge pulls its endpoints together along the unit displacement with
    magnitude ``w d^a``, and every pair pushes apart with
    ``strength m_i m_j d^r``, carrying both masses. The repulsion distance is
    floored; the attraction distance is floored only when its coefficient
    would diverge at zero.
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
            floored = max(dist, DISTANCE_FLOOR)

            pull = floored if a < 1 else dist
            attraction = adj[i, j] * pull ** (a - 1)
            repulsion = repulsion_strength * mass[i] * mass[j] * floored ** (r - 1)

            for c in range(dim):
                force[j, c] += (attraction - repulsion) * delta[c]

    return force


def _oracle(graph, a, r, strength=1.0):
    return noack_exact_forces(
        graph.adj, graph.embedding, graph.mass, a=a, r=r, repulsion_strength=strength
    )


def _kernel(graph, a, r, strength=1.0, **kwargs):
    model = NoackModel(a=a, r=r, repulsion_strength=strength, **kwargs)
    return model.forces(graph.adj, graph.embedding, graph.mass)


# -- the specification --------------------------------------------------------


@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("a,r", EXPONENTS)
def test_the_specification_matches_a_loop_transcription(dim, a, r):
    graph = make_decoupled_mass_graph(n=25, dim=dim, seed=dim)

    for adj in (graph.adj, graph.adj.toarray()):
        expected = naive_noack_forces(adj, graph.embedding, graph.mass, a, r, 0.7)
        actual = noack_exact_forces(
            adj, graph.embedding, graph.mass, a=a, r=r, repulsion_strength=0.7
        )
        kind = "sparse" if sp.issparse(adj) else "dense"
        np.testing.assert_allclose(
            actual, expected, rtol=1e-13, atol=1e-13,
            err_msg=f"{kind} adjacency, dim={dim}, a={a}, r={r}",
        )


def test_the_specification_floors_only_a_diverging_attraction():
    """Coincident nodes must stop attracting once the coefficient is finite.

    Below ``a = 1`` the coefficient diverges and the floor is the only thing
    keeping it finite; at or above it, flooring would leave two nodes that
    have already met still pulling together.
    """
    embedding = np.zeros((2, 2))
    adj = sp.csr_matrix(np.array([[0.0, 1.0], [1.0, 0.0]]))
    mass = np.ones(2)

    settled = noack_exact_forces(adj, embedding, mass, a=2.0, r=-1.0, repulsion_strength=0.0)
    np.testing.assert_array_equal(settled, np.zeros((2, 2)))

    # The displacement is zero either way, so even the diverging branch nets
    # to no force -- what matters is that it stays finite rather than NaN.
    diverging = noack_exact_forces(adj, embedding, mass, a=0.0, r=-1.0, repulsion_strength=0.0)
    assert np.isfinite(diverging).all()


# -- the kernels against the specification ------------------------------------


@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("a,r", EXPONENTS)
@pytest.mark.parametrize("builder", [make_graph, make_decoupled_mass_graph])
def test_exact_kernel_matches_the_specification(dim, a, r, builder):
    graph = builder(n=48, dim=dim)
    np.testing.assert_allclose(
        _kernel(graph, a, r, 0.9), _oracle(graph, a, r, 0.9), rtol=1e-10, atol=0
    )


@pytest.mark.parametrize("a,r", EXPONENTS)
@pytest.mark.parametrize("dim", [1, 2, 3])
def test_opening_every_barnes_hut_cell_matches_the_exact_sum(dim, a, r):
    """``theta = 0`` opens every cell, so the tree walk visits each point
    individually and differs from the exact sum by reassociation only.

    This is what says the traversal and the coefficient are right for an
    arbitrary exponent; the approximation's own quality is the next test.
    """
    graph = make_graph(n=96, dim=dim, seed=3 * dim)
    exact = _kernel(graph, a, r)
    approx = _kernel(graph, a, r, use_bh=True, theta=0.0)
    np.testing.assert_allclose(
        approx, exact, rtol=1e-10, atol=1e-12 * np.median(np.abs(exact)),
        err_msg=f"dim={dim}, a={a}, r={r}",
    )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("outlier", [None, 1e9])
@pytest.mark.parametrize("dim", range(1, 9))
def test_theta_zero_is_exact_on_tight_clusters(dim, outlier, dtype):
    """Points closer together than a Morton key resolves -- tight clusters in
    many dimensions, or any layout beside a far point -- still each count.
    """
    graph = make_graph(n=200, dim=dim, seed=dim)
    rng = np.random.default_rng(dim)
    centres = rng.uniform(0, 1000, (10, dim))
    embedding = centres[np.arange(200) % 10] + 0.3 * rng.standard_normal((200, dim))
    if outlier is not None:
        embedding[0] = outlier
    graph = Graph(graph.adj, embedding, graph.mass).astype(dtype)
    exact = _kernel(graph, 0.0, -1.0)
    approx = _kernel(graph, 0.0, -1.0, use_bh=True, theta=0.0)
    assert max_relative_error(approx, exact) < (1e-10 if dtype == np.float64 else 1e-3)


@pytest.mark.parametrize("floor", [0.0, -0.01, float("nan")])
def test_a_floor_that_is_not_positive_is_rejected(floor):
    with pytest.raises(ValueError, match="dist_floor"):
        NoackModel(dist_floor=floor)
    graph = make_graph(n=20, dim=2)
    with pytest.raises(ValueError, match="dist_floor"):
        Noack(dist_floor=floor).fit(graph.adj)
    layout = Noack(n_iter=1, random_state=0).fit(graph.adj)
    with pytest.raises(ValueError, match="dist_floor"):
        layout.optimize(1, dist_floor=floor)


@pytest.mark.parametrize("a,r", EXPONENTS)
@pytest.mark.parametrize("dim", [2, 3])
def test_refining_theta_converges_on_the_exact_sum(dim, a, r):
    """The approximation has to improve as cells stop being opened less.

    A repulsion that decays faster than the inverse distance concentrates
    the force in nearby cells, so if anything the tree does better below
    ``r = -1`` than at it; what must hold for every exponent is that a
    coarse angle approximates at all and a fine one approximates better.
    """
    graph = make_graph(n=160, dim=dim, seed=7 * dim)
    exact = _kernel(graph, a, r)
    errors = [
        max_relative_error(_kernel(graph, a, r, use_bh=True, theta=t), exact)
        for t in (1.0, 0.5, 0.2)
    ]

    assert all(np.isfinite(errors))
    # Without a measurable error at the coarse angle this would also pass if
    # `use_bh` were silently ignored.
    assert errors[0] > 1e-6, f"the tree is not approximating: {errors}"
    for coarse, fine in zip(errors, errors[1:]):
        assert fine <= coarse, f"errors not monotone: {errors}"



@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("a,r", EXPONENTS)
def test_near_coincident_points_stay_inside_the_floor(a, r, dtype):
    graph = make_near_coincident_graph(dim=2)
    got = _kernel(graph.astype(dtype), a, r)
    want = _oracle(graph.widened(dtype), a, r)
    assert np.isfinite(got).all()
    assert_matches_oracle(got, want, dtype, err_msg=f"a={a}, r={r}")


# -- the family ---------------------------------------------------------------


def test_the_forceatlas2_exponents_reproduce_forceatlas2():
    """``(1, -1)`` with hub-weighted masses is ForceAtlas2 without gravity."""
    graph = make_graph(n=64, dim=2, seed=11)
    fa2 = ForceAtlas2Model(scaling_ratio=1.5, gravity=0.0)
    got = _kernel(graph, 1.0, -1.0, strength=1.5)
    want = fa2.exact_forces(graph.adj, graph.embedding, graph.mass)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=0)


def test_the_spring_exponents_reproduce_the_spring_model():
    """``(2, -1)`` with unit masses is the spring-electrical model at ``k = 1``.

    Unit masses are a degenerate input in general -- they are what hides the
    difference between a repulsion carrying both masses and one carrying the
    pushing node's alone -- which is exactly why they are the condition under
    which the two models coincide, and so are the right fixture here.
    """
    graph = make_graph(n=64, dim=2, seed=13)
    mass = np.ones(graph.n)
    spring = SpringElectrical(k=1.0, repulsion_strength=0.8)
    got = NoackModel(a=2.0, r=-1.0, repulsion_strength=0.8, hub_repulsion=False).forces(
        graph.adj, graph.embedding, mass
    )
    want = spring.exact_forces(graph.adj, graph.embedding, mass)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=0)


@pytest.mark.parametrize("a,r", EXPONENTS)
def test_the_repulsion_is_linear_in_its_strength(a, r):
    graph = make_decoupled_mass_graph(n=40, dim=2, seed=23)
    base = _kernel(graph, a, r, 0.0)
    once = _kernel(graph, a, r, 1.0)
    twice = _kernel(graph, a, r, 2.0)
    np.testing.assert_allclose(twice - base, 2 * (once - base), rtol=1e-11)


@pytest.mark.parametrize("a,r", EXPONENTS)
def test_the_field_conserves_momentum(a, r):
    """Both terms are symmetric in the pair, so the forces cancel in total."""
    graph = make_decoupled_mass_graph(n=40, dim=3, seed=29)
    total = _kernel(graph, a, r).sum(axis=0)
    scale = np.abs(_kernel(graph, a, r)).max()
    np.testing.assert_allclose(total, 0.0, atol=1e-10 * scale)


# -- determinism --------------------------------------------------------------


@pytest.mark.parametrize("use_bh", [False, True])
@pytest.mark.parametrize("dtype", DTYPES)
def test_the_field_is_bitwise_independent_of_the_worker_count(dtype, use_bh):
    graph = make_graph(n=160, dim=2, seed=31).astype(dtype)
    model = NoackModel(a=0.5, r=-1.5, use_bh=use_bh, theta=0.5)
    one = model.forces(graph.adj, graph.embedding, graph.mass, n_jobs=1)
    many = model.forces(graph.adj, graph.embedding, graph.mass, n_jobs=4)
    np.testing.assert_array_equal(one.view(np.uint8), many.view(np.uint8))


@pytest.mark.parametrize("dtype", DTYPES)
def test_the_monomorphised_and_runtime_dimension_paths_agree(dtype):
    """Dimension 3 takes a monomorphised kernel and 5 the runtime twin; a
    field computed in 3 dimensions must not depend on which one ran."""
    graph = make_graph(n=64, dim=3, seed=37).astype(dtype)
    padded = np.ascontiguousarray(
        np.hstack([graph.embedding, np.zeros((graph.n, 2), dtype=dtype)])
    )
    model = NoackModel(a=0.5, r=-1.5)
    const = model.forces(graph.adj, graph.embedding, graph.mass)
    dyn = model.forces(graph.adj, padded, graph.mass)
    np.testing.assert_array_equal(
        const.view(np.uint8), np.ascontiguousarray(dyn[:, :3]).view(np.uint8)
    )


# -- the model and the estimator ----------------------------------------------


def test_hub_repulsion_chooses_the_node_weights():
    """Degrees or unit weights, and either way a mean of one.

    The repulsion carries the product of two weights, so their overall scale
    moves the equilibrium spacing by its square and leaves the optimizer's
    step -- an absolute multiple of `k` -- pointing at the wrong distance.
    What hub repulsion is actually asking for is the *relative* weighting,
    which the normalization preserves exactly.
    """
    graph = make_graph(n=32, dim=2, seed=41)
    degrees = np.ravel(graph.adj.sum(axis=0)) + 1

    hubs = NoackModel(hub_repulsion=True).node_weights(graph.adj)
    flat = NoackModel(hub_repulsion=False).node_weights(graph.adj)

    assert hubs.mean() == pytest.approx(1.0)
    np.testing.assert_allclose(hubs, degrees / degrees.mean())
    # Relative weighting is what survives, and all of it does.
    np.testing.assert_allclose(hubs / hubs[0], degrees / degrees[0])
    np.testing.assert_array_equal(flat, np.ones(graph.n))


def test_the_level_weights_are_normalized_at_every_level():
    """Aggregate counts roughly double per level; their product would grow
    fourfold against an optimizer whose step grows by `level_scale_ratio`."""
    graph = make_graph(n=32, dim=2, seed=41)
    counted = Noack(hub_repulsion=False)
    model = counted.build_model(1.0, graph.n)
    aggregated = np.repeat([1.0, 2.0, 5.0, 8.0], graph.n // 4)

    weights = counted.level_weights(graph.adj, aggregated, model)
    assert weights.mean() == pytest.approx(1.0)
    np.testing.assert_allclose(weights / weights[0], aggregated / aggregated[0])



def test_the_hub_flag_never_reaches_the_backend():
    """The kernels are handed finished masses and have no such keyword."""
    model = NoackModel(hub_repulsion=False)
    assert "hub_repulsion" in model.knobs()
    assert "hub_repulsion" not in model.backend_knobs()
    assert set(model.backend_knobs()) < set(model.knobs())

    # It survives a round trip through `with_overrides`, which goes via
    # `knobs` rather than `backend_knobs`.
    assert model.with_overrides(a=2.0).hub_repulsion is False


def test_the_level_weights_follow_the_hub_flag():
    graph = make_graph(n=32, dim=2, seed=43)
    aggregated = np.full(graph.n, 3.0)

    degrees = np.ravel(graph.adj.sum(axis=0)) + 1
    hubs = Noack(hub_repulsion=True)
    counted = Noack(hub_repulsion=False)
    np.testing.assert_allclose(
        hubs.level_weights(graph.adj, aggregated, hubs.build_model(1.0, graph.n)),
        degrees / degrees.mean(),
    )
    np.testing.assert_allclose(
        counted.level_weights(
            graph.adj, aggregated, counted.build_model(1.0, graph.n)
        ),
        np.ones(graph.n),
    )



@pytest.mark.parametrize("a,r", [(1.0, 1.0), (0.0, 1.0), (-1.0, 0.0)])
def test_an_energy_without_a_stable_equilibrium_warns_and_still_fits(a, r):
    graph = make_graph(n=16, dim=2, seed=47)
    with pytest.warns(UserWarning, match="no stable equilibrium"):
        layout = Noack(a=a, r=r, n_iter=20, random_state=0).fit(graph.adj)
    assert np.isfinite(np.asarray(layout)).all()


@pytest.mark.parametrize(
    "a,r,says",
    [(0.0, 0.0, "no size is preferred"), (1.0, 1.0, "no size is preferred"),
     (0.0, 1.0, "maximum in the layout's size")],
)
def test_the_model_warns_when_a_does_not_exceed_r(a, r, says):
    with pytest.warns(UserWarning, match=says):
        model = NoackModel(a=a, r=r)
    assert (model.a, model.r) == (a, r)


def test_the_model_is_silent_when_a_exceeds_r():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        NoackModel(a=0.0, r=-1.0)
        NoackModel(a=1e-9, r=0.0)


def test_an_override_to_a_not_above_r_warns_and_still_runs():
    graph = make_graph(n=16, dim=2, seed=47)
    layout = Noack(n_iter=5, multilevel=False, random_state=0).fit(graph.adj)
    with pytest.warns(UserWarning, match="no stable equilibrium"):
        layout = layout.optimize(20, a=0.0, r=0.0)
    assert np.isfinite(np.asarray(layout)).all()


def test_the_repulsion_coefficient_carries_the_scale_to_the_exponent_gap():
    """What makes a layout's size track `k` whatever the exponents are."""
    estimator = Noack(a=2.5, r=-0.5, C=3.0)
    model = estimator.build_model(2.0, 100)
    assert model.repulsion_strength == pytest.approx(3.0 * 2.0 ** 3.0)


def test_the_floor_is_measured_in_the_target_spacing():
    """An absolute floor would mean something different at every `k`."""
    estimator = Noack(dist_floor=0.2)
    assert estimator.build_model(0.05, 400).repulsion_floor == pytest.approx(0.01)
    assert estimator.build_model(1.0, 400).repulsion_floor == pytest.approx(0.2)


def test_a_model_pickled_without_k_keeps_its_absolute_floor():
    import pickle

    model = NoackModel(dist_floor=0.03, k=7.0)
    state = dict(vars(model))
    del state["k"]
    old = NoackModel.__new__(NoackModel)
    old.__dict__.update(state)
    restored = pickle.loads(pickle.dumps(old))
    assert restored.repulsion_floor == 0.03
    assert restored.backend_knobs()["dist_floor"] == 0.03


def test_an_optimize_override_measures_the_floor_as_the_estimator_does():
    """`dist_floor` is in units of `k` on the layout's model too, so a
    per-call override applies the floor the estimator parameter would."""
    graph = make_graph(n=60, dim=2, seed=67)
    start = np.ascontiguousarray(graph.embedding * 0.1)
    common = dict(a=1.0, r=-2.0, k=0.1, n_iter=40, multilevel=False,
                  random_state=0)

    staged = Noack(**common).prepare_initial(graph.adj, initialization=start)
    assert staged.model.with_overrides(dist_floor=0.5).repulsion_floor == (
        Noack(dist_floor=0.5, **common).build_model(0.1, graph.n).repulsion_floor
    )

    overridden = staged.optimize(40, dist_floor=0.5)
    fitted = Noack(dist_floor=0.5, **common).fit(graph.adj, initialization=start)
    np.testing.assert_array_equal(np.asarray(overridden), np.asarray(fitted))

    # The floor is doing work: the default one gives a different layout.
    default = staged.optimize(40)
    assert not np.allclose(np.asarray(default), np.asarray(fitted))


def test_changing_k_rescales_the_layout_and_nothing_else():
    """The strength carries ``k^(a - r)`` and the floor ``k``, so a fit at
    one spacing is a fit at another enlarged by their ratio -- floor
    included, which is what an absolute floor would break.

    The fixture is laid out with a floor wide enough to clamp most
    neighbouring pairs, and the comparison against a near-zero floor shows
    that it does: the equality is not the floor going unused.
    """
    graph = make_graph(n=60, dim=2, seed=67)
    start = np.ascontiguousarray(graph.embedding)
    common = dict(a=1.0, r=-2.0, n_iter=40, multilevel=False, random_state=0)

    def fit(k, floor):
        estimator = Noack(k=k, dist_floor=floor, **common)
        return np.asarray(estimator.fit(graph.adj, initialization=start * k))

    unit = fit(1.0, 0.5)
    small = fit(0.01, 0.5)
    np.testing.assert_allclose(small / 0.01, unit, rtol=0, atol=1e-9 * np.ptp(unit))

    unfloored = fit(1.0, 1e-6)
    assert not np.allclose(unfloored, unit, rtol=0, atol=1e-3 * np.ptp(unit))


@pytest.mark.parametrize("multilevel", [False, True])
@pytest.mark.parametrize("a,r", EXPONENTS)
def test_a_layout_settles_for_every_exponent_pair(a, r, multilevel):
    graph = make_graph(n=120, dim=2, seed=53)
    layout = Noack(
        a=a, r=r, n_iter=60, random_state=0, multilevel=multilevel
    ).fit(graph.adj)
    assert layout.shape == (graph.n, 2)
    assert np.isfinite(layout).all()
    # A settled layout is not a single point.
    assert np.std(layout) > 0


# -- the distance floor -------------------------------------------------------


@pytest.mark.parametrize("multilevel", [False, True])
def test_an_optimize_override_of_the_hub_flag_reweights_the_call(multilevel):
    """The hub flag only shapes the masses, so an override has to replace
    them for the call or it changes nothing at all.

    Run against the same call with the masses swapped by hand, and against
    the call without the override, which it must not equal.
    """
    graph = make_graph(n=200, dim=2, seed=71)
    fitted = Noack(n_iter=20, multilevel=multilevel, random_state=0).fit(graph.adj)
    stored = fitted.mass.copy()
    assert not np.array_equal(stored, np.ones(graph.n)), "the fixture has hubs"

    overridden = fitted.optimize(30, hub_repulsion=False)

    by_hand = fitted.copy()
    by_hand.model = fitted.model.with_overrides(hub_repulsion=False)
    by_hand.mass = np.ones(graph.n, dtype=fitted.dtype)
    np.testing.assert_array_equal(
        np.asarray(overridden), np.asarray(by_hand.optimize(30))
    )
    assert not np.allclose(np.asarray(overridden), np.asarray(fitted.optimize(30)))

    # The override lasts for the call: the layout's own masses are untouched.
    np.testing.assert_array_equal(fitted.mass, stored)
    np.testing.assert_array_equal(overridden.mass, stored)


def test_an_override_that_leaves_the_weights_keeps_an_assigned_mass():
    """Swapping the masses is attribute assignment, so an override that does
    not touch the weighting must run on the masses the caller assigned."""
    graph = make_decoupled_mass_graph(n=60, dim=2, seed=73)
    staged = Noack(n_iter=40, multilevel=False, random_state=0).prepare_initial(
        graph.adj
    )
    staged.mass = np.ascontiguousarray(graph.mass, dtype=staged.dtype)

    for override in ({"repulsion_strength": 2.0}, {"dist_floor": 0.2}):
        overridden = staged.optimize(30, **override)

        by_hand = staged.copy()
        by_hand.model = staged.model.with_overrides(**override)
        np.testing.assert_array_equal(
            np.asarray(overridden), np.asarray(by_hand.optimize(30))
        )

        # The assigned masses are doing work: the model's own give another
        # layout.
        by_hand.mass = by_hand.model.node_weights(staged.adj)
        assert not np.allclose(
            np.asarray(overridden), np.asarray(by_hand.optimize(30))
        ), override


def test_the_floor_defaults_to_the_shared_constant():
    """Nothing moves unless a caller asks it to."""
    assert NoackModel().dist_floor == DISTANCE_FLOOR
    assert Noack().dist_floor == DISTANCE_FLOOR
    assert Noack().build_model(1.0, 10).repulsion_floor == DISTANCE_FLOOR


@pytest.mark.parametrize("r", [-1.0, -2.0])
@pytest.mark.parametrize("floor", [0.05, 0.1])
def test_a_raised_floor_reaches_the_kernels_and_the_specification(r, floor):
    """Both halves have to move together, or one is measuring the other wrong.

    The fixture is deliberately compressed into a region a few floors across,
    so that the clamp is doing most of the work rather than a handful of
    coincident pairs.
    """
    graph = make_decoupled_mass_graph(n=48, dim=2, seed=61)
    tight = Graph(graph.adj, np.ascontiguousarray(graph.embedding * 0.03),
                  graph.mass)

    model = NoackModel(a=0.0, r=r, dist_floor=floor)
    np.testing.assert_allclose(
        model.forces(tight.adj, tight.embedding, tight.mass),
        model.exact_forces(tight.adj, tight.embedding, tight.mass),
        rtol=1e-10, atol=0,
    )

    # And it is not a no-op: the default floor gives a different field.
    default = NoackModel(a=0.0, r=r)
    assert not np.allclose(
        model.forces(tight.adj, tight.embedding, tight.mass),
        default.forces(tight.adj, tight.embedding, tight.mass),
        rtol=1e-6,
    )


def test_the_floor_bounds_the_repulsion_between_coincident_nodes():
    """What the floor is for: a pair on top of each other is finite, and the
    bound is the force two nodes exactly a floor apart would feel."""
    embedding = np.zeros((2, 2))
    embedding[1, 0] = 1e-9                      # far inside any floor
    adj = sp.csr_matrix((2, 2))
    mass = np.ones(2)

    for floor in (0.01, 0.1):
        model = NoackModel(a=0.0, r=-2.0, repulsion_strength=1.0,
                           dist_floor=floor)
        got = model.forces(adj, np.ascontiguousarray(embedding), mass)
        assert np.isfinite(got).all()
        # coefficient is strength * m_i * m_j * d^(r - 1) at d = floor
        np.testing.assert_allclose(
            np.abs(got).max(), floor ** (-2.0 - 1.0) * 1e-9, rtol=1e-6,
        )


def test_the_published_models_keep_the_fixed_floor():
    """Only Noack exposes it; ForceAtlas2 and the spring model must not grow
    a knob that would change what their papers define."""
    assert "dist_floor" not in ForceAtlas2Model().knobs()
    assert "dist_floor" not in SpringElectrical().knobs()
    assert "dist_floor" in NoackModel().knobs()
