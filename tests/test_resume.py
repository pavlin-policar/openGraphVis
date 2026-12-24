"""Resuming a fitted layout: overrides, optimizer state and copies."""

import numpy as np
import pytest
import scipy.sparse as sp

from openGraphVis import ForceAtlas2, FruchtermanReingold, Noack, YifanHu
from openGraphVis.optimizers import (
    AdaptiveSpeed,
    AdaptiveStepLength,
    DeltaBarDelta,
    GeometricCooling,
    Momentum,
)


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
