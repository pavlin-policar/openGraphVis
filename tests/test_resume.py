"""Resuming a fitted layout: overrides, optimizer state and copies."""

import numpy as np
import pytest
import scipy.sparse as sp

from openGraphVis import FruchtermanReingold, Noack, YifanHu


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
