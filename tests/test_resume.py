"""Resuming a fitted layout: overrides, optimizer state and copies."""

import copy

import numpy as np
import pytest
import scipy.sparse as sp

from openGraphVis import ForceAtlas2, FruchtermanReingold, Noack, SnapTFDP, YifanHu
from openGraphVis.optimizers import (
    AdaptiveSpeed,
    AdaptiveStepLength,
    DeltaBarDelta,
    GeometricCooling,
    Momentum,
)
from openGraphVis.sampling import ProjectionSampler, UniformSampler


def grid(side):
    path = sp.diags([np.ones(side - 1)] * 2, [-1, 1], shape=(side, side))
    eye = sp.eye(side)
    return (sp.kron(path, eye) + sp.kron(eye, path)).tocsr()


def mean_edge_length(layout, adj):
    rows, cols = adj.nonzero()
    positions = np.asarray(layout)
    return np.linalg.norm(positions[rows] - positions[cols], axis=1).mean()


@pytest.mark.parametrize(
    "estimator, overrides",
    [
        (FruchtermanReingold, {"k": 1.0}),
        (YifanHu, {"k": 1.0}),
        (YifanHu, {"C": 2.0}),
        (Noack, {"k": 1.0}),
        (Noack, {"a": 1.0, "r": -2.0}),
        (Noack, {"C": 2.0}),
    ],
)
def test_an_override_rederives_the_repulsion_strength(estimator, overrides):
    adj = grid(8)
    layout = estimator(n_iter=20, random_state=0, k=0.2 if "k" not in overrides else None).fit(adj)

    scale = overrides.get("k", layout.model.k)
    other = {name: value for name, value in overrides.items() if name != "k"}
    wanted = estimator(k=scale, **other).build_model(scale, adj.shape[0])
    overridden = layout.model.with_overrides(**overrides)

    assert overridden.repulsion_strength == wanted.repulsion_strength
    assert overridden.repulsion_strength != layout.model.repulsion_strength


def test_an_explicit_repulsion_strength_wins_over_the_derived_one():
    model = YifanHu().build_model(0.5, 10)

    assert model.with_overrides(repulsion_strength=7.0).repulsion_strength == 7.0
    with pytest.raises(TypeError, match="not both"):
        model.with_overrides(repulsion_strength=7.0, C=2.0)


def test_resuming_noack_leaves_an_equilibrium_in_place():
    """The forces nearly vanish at an equilibrium, so a rate set from them
    afresh throws the layout apart."""
    adj = grid(30)
    fitted = Noack(random_state=0, multilevel=False).fit(adj)
    before = mean_edge_length(fitted, adj)

    for n_iter in (10, 500):
        resumed = fitted.optimize(n_iter)
        assert mean_edge_length(resumed, adj) == pytest.approx(before, rel=0.15)


@pytest.mark.parametrize("optimizer", [AdaptiveStepLength, GeometricCooling])
def test_a_converged_step_restarts_small(optimizer):
    positions = np.random.default_rng(0).normal(size=(20, 2))
    forces = np.random.default_rng(1).normal(size=(20, 2))
    rule = optimizer(k=0.5)

    rule.prepare(positions, None, 100)
    while not rule.converged:
        rule.step(positions, forces)

    rule.prepare(positions, None, 100)
    # A tenth of the initial step, which the run's first iteration moves by.
    before = positions.copy()
    rule.step(positions, forces)
    assert np.linalg.norm(positions - before, axis=1) == pytest.approx(0.05)


def test_an_unconverged_step_carries_over():
    adj = grid(8)
    layout = YifanHu(random_state=0, multilevel=False, n_iter=5).prepare_initial(adj)

    whole = layout.optimize(30)
    staged = layout.optimize(12).optimize(18)

    np.testing.assert_array_equal(np.asarray(staged), np.asarray(whole))


def test_a_converged_level_can_be_optimized_further():
    layout = YifanHu(random_state=0).fit(grid(30))
    level = layout.hierarchy_[0]
    assert level.stopped_by == "converged"

    further = level.embedding.optimize(100)

    assert further.optimization_iters_ - level.embedding.optimization_iters_ > 1


@pytest.mark.parametrize(
    "estimator, optimizer",
    [
        (YifanHu, AdaptiveStepLength),
        (ForceAtlas2, AdaptiveSpeed),
        (Noack, DeltaBarDelta),
        (ForceAtlas2, Momentum),
    ],
)
def test_a_used_optimizer_fits_like_a_new_one(estimator, optimizer):
    params = dict(n_iter=30, random_state=0, multilevel=False)
    used = estimator(optimizer=optimizer(), **params).fit(grid(9)).optimizer
    adj = grid(8)

    for multilevel in (False, True):
        params["multilevel"] = multilevel
        with_used = estimator(optimizer=used, **params).fit(adj)
        with_new = estimator(optimizer=optimizer(), **params).fit(adj)
        np.testing.assert_array_equal(np.asarray(with_used), np.asarray(with_new))


def test_an_unset_optimizer_scale_comes_from_the_estimator():
    estimator = YifanHu(k=0.25, tol=0.5, optimizer=AdaptiveStepLength())
    optimizer = estimator.prepare_initial(grid(8)).optimizer

    assert (optimizer.k, optimizer.tol) == (0.25, 0.5)

    explicit = AdaptiveStepLength(k=2.0, tol=0.1)
    optimizer = YifanHu(k=0.25, tol=0.5, optimizer=explicit).prepare_initial(grid(8))
    assert (optimizer.optimizer.k, optimizer.optimizer.tol) == (2.0, 0.1)


@pytest.mark.parametrize(
    "estimator, state", [(ForceAtlas2, "update"), (Noack, "gains")]
)
def test_a_multilevel_fit_resumes_the_finest_levels_optimizer(estimator, state):
    layout = estimator(n_iter=30, random_state=0, multilevel=True).fit(grid(12))
    finest = layout.hierarchy_[0].embedding.optimizer

    carried = getattr(layout.optimizer, state)
    np.testing.assert_array_equal(carried, getattr(finest, state))
    assert not np.shares_memory(carried, getattr(finest, state))


def test_resuming_a_multilevel_noack_fit_keeps_its_scale():
    adj = grid(30)
    fitted = Noack(random_state=0).fit(adj)

    resumed = fitted.optimize(10)

    assert mean_edge_length(resumed, adj) == pytest.approx(
        mean_edge_length(fitted, adj), rel=0.15
    )


@pytest.mark.parametrize(
    "duplicate", [copy.deepcopy, copy.copy, lambda layout: layout.copy()]
)
def test_optimizing_a_copy_leaves_the_original_alone(duplicate):
    layout = ForceAtlas2(n_iter=20, random_state=0).fit(grid(8))
    expected = np.asarray(layout.optimize(10))

    other = duplicate(layout)
    assert other.optimizer is not layout.optimizer
    assert other.model is not layout.model
    other.optimize(10, inplace=True)

    np.testing.assert_array_equal(np.asarray(layout.optimize(10)), expected)


def test_a_callback_optimizing_its_snapshot_leaves_the_run_alone():
    adj = grid(20)
    params = dict(
        n_iter=60,
        random_state=0,
        repulsion_method=ProjectionSampler(selection_range=200),
        callbacks_every_iters=10,
    )

    def disturb(state):
        state.embedding.optimize(25, inplace=True, callbacks=None)

    plain = ForceAtlas2(**params).fit(adj)
    disturbed = ForceAtlas2(callbacks=disturb, **params).fit(adj)

    np.testing.assert_array_equal(np.asarray(disturbed), np.asarray(plain))


@pytest.mark.parametrize("method", ["exact", "bh", "sampled", ProjectionSampler()])
def test_repulsion_method_can_be_overridden(method):
    adj = grid(8)
    start = ForceAtlas2(n_iter=5, random_state=0, repulsion_method="exact").fit(adj)
    by_hand = start.copy()
    by_hand.model = start.model.with_overrides(
        use_bh=method == "bh",
        sampler={"sampled": UniformSampler()}.get(method, None)
        if isinstance(method, str)
        else method,
    )

    np.testing.assert_array_equal(
        np.asarray(start.optimize(5, repulsion_method=method)),
        np.asarray(by_hand.optimize(5)),
    )


def test_negative_samples_can_be_overridden():
    adj = grid(8)
    layout = SnapTFDP(n_iter=5, random_state=0).fit(adj)
    wanted = SnapTFDP(negative_samples=7, random_state=0).build_model(1.0, 64)

    overridden = layout.model.with_overrides(negative_samples=7)

    assert overridden.repulsion_strength == wanted.repulsion_strength == 7
    assert overridden.sampler.negative_samples == 7
    assert layout.model.sampler.negative_samples == 3
    assert not np.allclose(
        layout.optimize(5, negative_samples=7), layout.optimize(5)
    )
    with pytest.raises(TypeError, match="sampled repulsion"):
        ForceAtlas2(n_iter=2).fit(adj).optimize(2, negative_samples=7)


@pytest.mark.parametrize(
    "estimator, state",
    [(ForceAtlas2, "speed"), (YifanHu, "energy"), (Noack, "gains")],
)
def test_optimizer_state_is_not_an_override(estimator, state):
    layout = estimator(n_iter=5, random_state=0).fit(grid(8))

    with pytest.raises(TypeError, match="Unrecognized optimization parameters"):
        layout.optimize(2, **{state: 1.0})


def test_override_errors_say_what_to_pass():
    adj = grid(8)

    with pytest.raises(TypeError, match="repulsion_method"):
        ForceAtlas2(n_iter=2).fit(adj).optimize(2, sampler="uniform")
    with pytest.raises(TypeError, match="LinearCooling does not stop early"):
        FruchtermanReingold(n_iter=2).fit(adj).optimize(2, tol=0.1)


@pytest.mark.parametrize(
    "index",
    [
        lambda l: l[np.random.default_rng(0).permutation(len(l))],
        lambda l: l[::-1],
        lambda l: l[:10],
        lambda l: l[:, :1],
        lambda l: l[0],
        lambda l: l[5:][:, :],
        lambda l: l.take(np.arange(len(l))[::-1], axis=0),
        lambda l: np.take(l, np.arange(len(l))[::-1], axis=0),
        lambda l: l[::-1] * 2,
        lambda l: l.mean(axis=0),
    ],
)
def test_an_indexed_layout_cannot_be_optimized(index):
    layout = ForceAtlas2(n_iter=5, random_state=0).fit(grid(8))
    derived = index(layout)

    with pytest.raises(ValueError, match="only a whole layout"):
        derived.optimize(2)


@pytest.mark.parametrize(
    "keep",
    [lambda l: l[:], lambda l: l[...], lambda l: l * 2, lambda l: l - l.mean(axis=0)],
)
def test_a_whole_layout_can_still_be_optimized(keep):
    layout = ForceAtlas2(n_iter=5, random_state=0).fit(grid(8))

    assert keep(layout).optimize(2).shape == layout.shape


@pytest.mark.parametrize("reduce", ["mean", "max", "sum", "std"])
def test_reducing_a_layout_gives_a_number(reduce):
    layout = ForceAtlas2(n_iter=5, random_state=0).fit(grid(8))

    value = getattr(layout, reduce)()

    assert not isinstance(value, np.ndarray)
    assert value == getattr(np.asarray(layout), reduce)()


@pytest.mark.parametrize(
    "estimator", [ForceAtlas2, FruchtermanReingold, YifanHu, Noack, SnapTFDP]
)
def test_a_layout_converted_to_float32_can_be_optimized(estimator):
    layout = estimator(n_iter=5, random_state=0).fit(grid(8))

    resumed = layout.astype(np.float32).optimize(5)

    assert resumed.dtype == np.float32
    assert np.isfinite(resumed).all()
