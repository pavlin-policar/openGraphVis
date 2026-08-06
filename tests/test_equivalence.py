"""Equivalence of the Rust update kernels with the frozen NumPy oracle.

``exact_gradient`` in ``openGraphVis.forceatlas2`` is the specification of the
force model. Every case here runs a single update step through
``_backend.update`` and through the oracle on identical inputs and
compares the two.

The parameter values are deliberately non-round (``gravity=1.7``,
``scaling_ratio=2.3``): with round values a dropped or duplicated factor
can land on the same number as a default and go unnoticed.

Tolerances
----------
float64: ``rtol=1e-10``, ``atol=1e-12 * median(|update|)``. The kernels
reduce in a different order than NumPy's vectorised sums, so the two
differ by reassociation rounding alone.

float32: ``rtol=1e-4``, ``atol=1e-5 * median(|update|)``, and the oracle
still runs in float64 on the float32 inputs widened back up. A float32
NumPy oracle would carry its own reduction error and so would bound the
difference between two approximations rather than the kernel's error.

The absolute term is scaled by the median magnitude of the update because
individual components pass through zero, where a relative bound carries no
information; the comparison there is against the size of a typical force.
"""

import itertools

import numpy as np
import pytest

from openGraphVis import _backend, _core
from openGraphVis.forceatlas2 import exact_gradient

DTYPES = [np.float32, np.float64]

# lin_log x dissuade_hubs x strong_gravity
FLAG_GRID = list(itertools.product([False, True], repeat=3))

TIER_A_KNOBS = dict(scaling_ratio=2.3, gravity=1.7)


def rust_update(g, layout="csr", **knobs):
    adj = g.adj if layout == "csr" else g.adj.toarray()
    return _backend.update(adj, g.embedding, g.mass, **knobs)


def oracle_update(g, *, scaling_ratio=2.0, gravity=1.0, lin_log=False,
                  dissuade_hubs=False, strong_gravity=False):
    return exact_gradient(
        g.adj,
        g.embedding,
        g.mass,
        scaling_ratio=scaling_ratio,
        gravity=gravity,
        lin_log=lin_log,
        dissuade_hubs=dissuade_hubs,
        use_strong_gravity=strong_gravity,
    )


def assert_matches_oracle(actual, expected, dtype, err_msg=""):
    assert actual.dtype == dtype, "the result carries the embedding's dtype"
    assert actual.shape == expected.shape

    scale = np.median(np.abs(expected))
    if dtype == np.float64:
        rtol, atol = 1e-10, 1e-12 * scale
    else:
        rtol, atol = 1e-4, 1e-5 * scale
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol,
                               err_msg=err_msg)


@pytest.mark.parametrize("layout", ["csr", "dense"])
@pytest.mark.parametrize("dim", [1, 2, 3, 5])
@pytest.mark.parametrize("lin_log,dissuade_hubs,strong_gravity", FLAG_GRID)
@pytest.mark.parametrize("dtype", DTYPES)
class TestTierAFlagCrossProduct:
    """Every force-model flag combination, in every supported dimension and
    both adjacency layouts."""

    def test_matches_oracle(self, graph, dtype, lin_log, dissuade_hubs,
                            strong_gravity, dim, layout):
        base = graph(n=64, dim=dim, seed=7 * dim + 1)
        flags = dict(lin_log=lin_log, dissuade_hubs=dissuade_hubs,
                     strong_gravity=strong_gravity)

        actual = rust_update(base.astype(dtype), layout, **TIER_A_KNOBS, **flags)
        expected = oracle_update(base.widened(dtype), **TIER_A_KNOBS, **flags)

        assert_matches_oracle(actual, expected, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
class TestTierBValueSweeps:
    """Parameter magnitudes at the default flags, plus the two input shapes
    that stress the clamps and the mass handling."""

    @pytest.mark.parametrize("scaling_ratio", [0.5, 2.0, 10.0])
    @pytest.mark.parametrize("gravity", [0.0, 1.0, 5.0])
    def test_gravity_and_scaling_ratio(self, graph, gravity, scaling_ratio, dtype):
        base = graph(n=64, dim=2, seed=31)
        knobs = dict(gravity=gravity, scaling_ratio=scaling_ratio)

        actual = rust_update(base.astype(dtype), "csr", **knobs)
        expected = oracle_update(base.widened(dtype), **knobs)

        assert_matches_oracle(actual, expected, dtype)

    @pytest.mark.parametrize("layout", ["csr", "dense"])
    def test_decoupled_mass(self, decoupled_mass_graph, layout, dtype):
        # Masses drawn independently of the degrees: a kernel that reads the
        # mass of the wrong endpoint, or recomputes it from the adjacency,
        # cannot hide behind the degree correlation.
        base = decoupled_mass_graph(n=64, dim=2, seed=101)

        actual = rust_update(base.astype(dtype), layout, **TIER_A_KNOBS)
        expected = oracle_update(base.widened(dtype), **TIER_A_KNOBS)

        assert_matches_oracle(actual, expected, dtype)


class TestNearCoincidentPoints:
    """Pairs separated by less than the 0.01 distance floor.

    Only float64 is exercised: at separations of 1e-3 the float32 kernel
    loses most of the significand of ``x_j - x_i`` to cancellation, so the
    difference from a float64 oracle measures input conditioning rather
    than the kernel.
    """

    @pytest.mark.parametrize("layout", ["csr", "dense"])
    @pytest.mark.parametrize("lin_log", [False, True])
    def test_matches_oracle(self, near_coincident_graph, layout, lin_log):
        base = near_coincident_graph(n=48, dim=2, seed=5)
        knobs = dict(lin_log=lin_log, **TIER_A_KNOBS)

        actual = rust_update(base.astype(np.float64), layout, **knobs)
        expected = oracle_update(base, **knobs)

        assert_matches_oracle(actual, expected, np.float64)

    def test_clamp_is_actually_exercised(self, near_coincident_graph):
        # The fixture is only meaningful while it keeps producing pairs
        # below the floor both implementations clamp to.
        base = near_coincident_graph(n=48, dim=2, seed=5)
        delta = base.embedding[:, None, :] - base.embedding[None, :, :]
        dists = np.linalg.norm(delta, axis=-1)
        np.fill_diagonal(dists, np.inf)
        assert (dists < 0.01).any()


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("layout", ["csr", "dense"])
class TestDeterminism:
    def test_repeated_calls_are_bitwise_identical(self, graph, layout, dtype):
        base = graph(n=64, dim=2, seed=13).astype(dtype)
        first = rust_update(base, layout, **TIER_A_KNOBS)
        second = rust_update(base, layout, **TIER_A_KNOBS)

        assert np.array_equal(first, second)

    def test_n_jobs_does_not_change_the_result(self, graph, layout, dtype):
        # Each output row is owned by exactly one worker and its inner sums
        # run in a fixed order, so the thread count cannot reassociate them.
        base = graph(n=64, dim=2, seed=13).astype(dtype)
        one = rust_update(base, layout, n_jobs=1, **TIER_A_KNOBS)
        many = rust_update(base, layout, n_jobs=4, **TIER_A_KNOBS)

        assert np.array_equal(one, many)


class TestBindingContract:
    """Argument validation at the Python boundary."""

    def test_mass_dtype_must_match_the_embedding(self, graph):
        base = graph(n=16, dim=2, seed=1).astype(np.float32)
        with pytest.raises(TypeError, match="float32"):
            _core.update_dense(
                base.adj.toarray(), base.embedding, base.mass.astype(np.float64)
            )

    def test_embedding_dtype_must_be_float(self, graph):
        base = graph(n=16, dim=2, seed=1)
        with pytest.raises(TypeError, match="float32 or float64"):
            _core.update_dense(
                base.adj.toarray().astype(np.int64),
                base.embedding.astype(np.int64),
                base.mass.astype(np.int64),
            )

    def test_high_dimensions_use_the_dynamic_path(self, graph):
        # Dimensions without a monomorphised kernel route through the
        # runtime-dimension twin and must still match the oracle.
        base = graph(n=16, dim=4, seed=1)
        actual = rust_update(base, "dense")
        expected = oracle_update(base)
        assert_matches_oracle(actual, expected, np.float64)

    def test_barnes_hut_dimension_cap(self, graph):
        # A Barnes-Hut cell splits into 2^dim children, so the tree is
        # capped; exact repulsion carries no such limit.
        base = graph(n=16, dim=9, seed=1)
        with pytest.raises(ValueError, match="capped at dimension 8"):
            rust_update(base, "dense", use_bh=True)
        rust_update(base, "dense")

    def test_mass_length_must_match(self, graph):
        base = graph(n=16, dim=2, seed=1)
        with pytest.raises(ValueError, match="mass has length"):
            _core.update_dense(
                base.adj.toarray(), base.embedding, base.mass[:-1].copy()
            )

    def test_non_contiguous_embedding_is_rejected(self, graph):
        base = graph(n=16, dim=3, seed=1)
        strided = base.embedding[:, ::2]
        with pytest.raises(ValueError, match="C-contiguous"):
            _core.update_dense(base.adj.toarray(), strided, base.mass)
