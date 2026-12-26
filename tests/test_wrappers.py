"""The functional and scikit-learn wrappers lay out what their estimator does."""

import numpy as np
import pytest
from sklearn.base import clone

import openGraphVis
from openGraphVis import sklearn as transformers

from tests.conftest import make_graph

ESTIMATORS = [
    "ForceAtlas2",
    "FruchtermanReingold",
    "YifanHu",
    "Noack",
    "SnapTFDP",
]

#: function, the estimator it stands for, and the parameters its name pins.
FUNCTIONS = [
    ("forceatlas2", "ForceAtlas2", {}),
    ("fruchterman_reingold", "FruchtermanReingold", {}),
    ("spring_layout", "FruchtermanReingold", {}),
    ("yifan_hu", "YifanHu", {}),
    ("sfdp", "YifanHu", {}),
    ("noack", "Noack", {}),
    ("linlog", "Noack", {"a": 0.0, "r": -1.0}),
    ("snap_tfdp", "SnapTFDP", {}),
]

PARAMS = {"n_iter": 10, "random_state": 0}


@pytest.fixture(scope="module")
def adj():
    return make_graph().adj


@pytest.mark.parametrize("function, estimator, pinned", FUNCTIONS)
def test_function_matches_its_estimator(adj, function, estimator, pinned):
    got = getattr(openGraphVis, function)(adj, **PARAMS)
    expected = getattr(openGraphVis, estimator)(**PARAMS, **pinned).fit(adj)

    assert type(got) is type(expected)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))


@pytest.mark.parametrize("name", ESTIMATORS)
def test_transformer_matches_its_estimator(adj, name):
    core = getattr(openGraphVis, name)
    transformer = getattr(transformers, name)(**PARAMS)

    positions = clone(transformer).fit_transform(adj)
    fitted = transformer.fit(adj)

    assert type(positions) is np.ndarray
    np.testing.assert_array_equal(positions, np.asarray(core(**PARAMS).fit(adj)))
    assert fitted is transformer
    assert type(transformer.embedding_) is core.layout_class
    np.testing.assert_array_equal(np.asarray(transformer.embedding_), positions)
