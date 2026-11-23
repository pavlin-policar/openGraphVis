"""Extreme and malformed inputs.

The contract enforced throughout: for any input, openGraphVis either returns a
finite array of the right shape, or raises a clear Python exception. Hangs,
crashes, silent NaN/inf and wrong-shaped returns are failures.

Tests marked ``xfail(strict=True)`` assert the contract against inputs that
currently violate it. When such a test starts passing the marker is what
fails, which is the signal to delete it.

Tests carrying a ``# FINDING:`` comment pin behavior that is within contract
but rough enough to be worth a decision: they lock in what happens today so
that a change is deliberate rather than accidental.
"""

import logging
import multiprocessing
import warnings

import numpy as np
import pytest
import scipy.sparse as sp

from openGraphVis import (
    ForceAtlas2,
    FruchtermanReingold,
    Noack,
    OptimizationInterrupt,
    SnapTFDP,
    YifanHu,
    _backend,
    initialization,
)
from openGraphVis.utils import resolve_n_jobs


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def ring(n, dtype=np.float64):
    """An undirected cycle on ``n`` nodes; empty below two nodes."""
    if n < 2:
        return sp.csr_matrix((n, n), dtype=dtype)
    i = np.arange(n)
    A = sp.coo_matrix((np.ones(n), (i, (i + 1) % n)), shape=(n, n)).tocsr()
    return (A + A.T).astype(dtype)


def masses(adj):
    """The degree-plus-one mass the driver assigns to each node."""
    dtype = adj.dtype if adj.dtype.kind == "f" else np.float64
    return (np.asarray(adj.sum(axis=1)).ravel() + 1).astype(dtype)


def positions(n, d=2, seed=0, dtype=np.float64):
    return np.random.RandomState(seed).randn(n, d).astype(dtype)


def assert_finite_shape(out, shape):
    """The core contract: right shape, no NaN, no inf."""
    arr = np.asarray(out)
    assert arr.shape == shape, f"expected shape {shape}, got {arr.shape}"
    assert np.isfinite(arr).all(), "output contains NaN or inf"


# --------------------------------------------------------------------------
# 1. degenerate sizes
# --------------------------------------------------------------------------

def test_kernel_empty_graph():
    """Zero nodes produce a zero-row forces rather than an error."""
    out = _backend.update(sp.csr_matrix((0, 0)), np.zeros((0, 2)), np.zeros(0))
    assert np.asarray(out).shape == (0, 2)


def test_fit_empty_graph():
    """A graph with no nodes lays out to an empty embedding."""
    # FINDING: the adaptive-speed update divides by n_samples, so an empty
    # graph raises `RuntimeWarning: invalid value encountered in scalar
    # divide` on every iteration. The result is still a well-formed (0, 2)
    # array, but the warnings are noise a caller cannot act on.
    with np.errstate(invalid="ignore"):
        out = ForceAtlas2(n_iter=5, random_state=0).fit(sp.csr_matrix((0, 0)))
    assert np.asarray(out).shape == (0, 2)


def test_kernel_single_node_is_gravity_only():
    """With no neighbours the only force on a lone node is gravity."""
    out = np.asarray(_backend.update(
        sp.csr_matrix((1, 1)), np.array([[3.0, 4.0]]), np.array([1.0])
    ))
    assert_finite_shape(out, (1, 2))
    # gravity of -m * g / |x| * x at |x| = 5 for unit mass and unit gravity
    np.testing.assert_allclose(out, [[-0.6, -0.8]])


def test_fit_single_node_falls_toward_origin():
    """One node under gravity moves inward, and stays put without gravity."""
    adj = sp.csr_matrix((1, 1))
    start = np.array([[10.0, 0.0]])

    pulled = ForceAtlas2(n_iter=200, gravity=1.0, random_state=0).fit(adj, start)
    assert_finite_shape(pulled, (1, 2))
    assert abs(np.asarray(pulled)[0, 0]) < 10.0

    free = ForceAtlas2(n_iter=200, gravity=0.0, random_state=0).fit(adj, start)
    np.testing.assert_array_equal(np.asarray(free), start)


def test_kernel_two_nodes():
    adj = ring(2)
    out = _backend.update(adj, np.array([[0.0, 0.0], [1.0, 0.0]]), masses(adj))
    assert_finite_shape(out, (2, 2))


def test_fit_two_nodes():
    assert_finite_shape(ForceAtlas2(n_iter=20, random_state=0).fit(ring(2)), (2, 2))


# --------------------------------------------------------------------------
# 2. graph shapes
# --------------------------------------------------------------------------

@pytest.mark.parametrize("n_iter", [1, 30])
def test_fully_disconnected(n_iter):
    """With no edges, repulsion and gravity alone must stay finite."""
    out = ForceAtlas2(n_iter=n_iter, random_state=0).fit(sp.csr_matrix((10, 10)))
    assert_finite_shape(out, (10, 2))


def test_single_self_loop():
    adj = sp.lil_matrix((5, 5))
    adj[2, 2] = 1.0
    assert_finite_shape(ForceAtlas2(n_iter=20, random_state=0).fit(adj.tocsr()), (5, 2))


def test_all_self_loops():
    adj = sp.eye(6, format="csr", dtype=np.float64)
    assert_finite_shape(ForceAtlas2(n_iter=20, random_state=0).fit(adj), (6, 2))


def test_self_loop_exerts_no_force():
    """A node is at zero distance from itself, so a self-edge cannot pull."""
    looped = sp.lil_matrix((3, 3))
    looped[0, 0] = 5.0
    emb = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    with_loop = np.asarray(_backend.update(looped.tocsr(), emb, np.ones(3)))
    without = np.asarray(_backend.update(sp.csr_matrix((3, 3)), emb, np.ones(3)))
    np.testing.assert_array_equal(with_loop, without)


def test_single_edge_in_larger_graph():
    adj = sp.lil_matrix((6, 6))
    adj[0, 1] = adj[1, 0] = 1.0
    assert_finite_shape(ForceAtlas2(n_iter=30, random_state=0).fit(adj.tocsr()), (6, 2))


def test_star_graph():
    """A hub of degree n-1 is the worst case for the mass-weighted forces."""
    n = 20
    spokes = sp.coo_matrix(
        (np.ones(n - 1), (np.zeros(n - 1, dtype=int), np.arange(1, n))), shape=(n, n)
    ).tocsr()
    out = ForceAtlas2(n_iter=50, random_state=0).fit(spokes + spokes.T)
    assert_finite_shape(out, (n, 2))


def test_complete_graph():
    n = 30
    adj = sp.csr_matrix(np.ones((n, n)) - np.eye(n))
    assert_finite_shape(ForceAtlas2(n_iter=50, random_state=0).fit(adj), (n, 2))


def test_coo_with_duplicate_entries():
    """A COO matrix carrying repeated (i, j) pairs is accepted as-is."""
    i = np.array([0, 0, 1, 1, 2, 2])
    j = np.array([1, 1, 0, 0, 3, 3])
    adj = sp.coo_matrix((np.ones(6), (i, j)), shape=(4, 4))
    adj = adj + adj.T
    assert_finite_shape(ForceAtlas2(n_iter=20, random_state=0).fit(adj), (4, 2))


def test_coo_duplicates_sum_to_a_heavier_edge():
    """Duplicate COO entries are summed, the scipy convention, not deduplicated."""
    i, j = np.array([0, 0]), np.array([1, 1])
    doubled = sp.coo_matrix((np.ones(2), (i, j)), shape=(2, 2))
    doubled = doubled + doubled.T
    single = sp.coo_matrix((np.ones(1), ([0], [1])), shape=(2, 2))
    single = single + single.T

    emb = positions(2)
    a = np.asarray(_backend.update(doubled.tocsr(), emb, np.ones(2)))
    b = np.asarray(_backend.update(single.tocsr(), emb, np.ones(2)))
    assert not np.array_equal(a, b)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_integer_adjacency_dtype(dtype):
    """Integer edge weights are promoted, not rejected."""
    sparse = ForceAtlas2(n_iter=20, random_state=0).fit(ring(8).astype(dtype))
    dense = ForceAtlas2(n_iter=20, random_state=0).fit(
        np.asarray(ring(8).todense()).astype(dtype)
    )
    assert_finite_shape(sparse, (8, 2))
    np.testing.assert_array_equal(np.asarray(sparse), np.asarray(dense))


def test_kernel_tolerates_negative_weights():
    """Negative weights are physically meaningless but the kernel is total:
    it computes the same repulsion-shaped attraction the spec does."""
    adj = ring(8).tolil()
    adj[0, 1] = adj[1, 0] = -5.0
    adj = adj.tocsr()
    out = _backend.update(adj, positions(8), np.ones(8))
    assert_finite_shape(out, (8, 2))


def test_fit_rejects_negative_weights():
    """A negative weight turns attraction repulsive and drives the adaptive
    speed loop into the square root of a negative swing, so fit() rejects it
    up front."""
    adj = ring(8).tolil()
    adj[0, 1] = adj[1, 0] = -5.0
    with pytest.raises(ValueError, match="negative edge weights"):
        ForceAtlas2(n_iter=30, random_state=0).fit(adj.tocsr())


def test_asymmetric_adjacency_is_rejected():
    """openGraphVis lays out undirected graphs, so asymmetry must be an error."""
    adj = sp.lil_matrix((5, 5))
    adj[0, 1] = 1.0
    with pytest.raises(ValueError, match="symmetric"):
        ForceAtlas2(n_iter=10, random_state=0).fit(adj.tocsr())


def test_asymmetric_dense_adjacency_is_rejected():
    adj = np.zeros((5, 5))
    adj[0, 1] = 1.0
    with pytest.raises(ValueError, match="symmetric"):
        ForceAtlas2(n_iter=10, random_state=0).fit(adj)


def test_non_square_adjacency_is_rejected():
    with pytest.raises(ValueError, match="square"):
        ForceAtlas2(n_iter=5, random_state=0).fit(np.zeros((4, 5)))


# --------------------------------------------------------------------------
# 3. geometry
# --------------------------------------------------------------------------

def test_kernel_all_points_coincident():
    """Coincident points would divide by zero without the distance clamp."""
    adj = ring(10)
    out = _backend.update(adj, np.zeros((10, 2)), masses(adj))
    assert_finite_shape(out, (10, 2))
    # every pairwise displacement is zero, so every force is too
    np.testing.assert_array_equal(np.asarray(out), np.zeros((10, 2)))


def test_fit_all_points_coincident():
    """A perfectly symmetric configuration is a fixed point, not a blow-up."""
    out = ForceAtlas2(n_iter=50, random_state=0).fit(ring(10), np.zeros((10, 2)))
    assert_finite_shape(out, (10, 2))


def test_fit_two_coincident_clusters():
    start = np.zeros((10, 2))
    start[5:, 0] = 1.0
    out = ForceAtlas2(n_iter=50, random_state=0).fit(ring(10), start)
    assert_finite_shape(out, (10, 2))


@pytest.mark.parametrize("d", [1, 2, 3, 4, 8])
def test_fit_collinear_points(d):
    """A degenerate zero-volume configuration must not trap the layout."""
    start = np.zeros((10, d))
    start[:, 0] = np.arange(10, dtype=float)
    out = ForceAtlas2(n_components=d, n_iter=50, random_state=0).fit(ring(10), start)
    assert_finite_shape(out, (10, d))


def numpy_descent_terms(previous, update, mass, half_mass):
    """The adaptive-speed step's three per-node terms as NumPy expressions."""
    swing = np.linalg.norm(previous - update, axis=1)
    return swing, mass * swing, half_mass * np.linalg.norm(previous + update, axis=1)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("d", [1, 2, 3, 4, 5, 8])
def test_descent_terms_match_numpy_in_any_dimension(d, dtype):
    """Dimensions 1-3 take the monomorphised kernel and the rest its runtime
    twin; both compute what the NumPy expressions do.

    NumPy's row reduction is sequential below eight components and pairwise
    from eight on, so the comparison allows rounding rather than demanding
    the same bits."""
    rng = np.random.RandomState(d)
    previous = rng.randn(40, d).astype(dtype)
    update = rng.randn(40, d).astype(dtype)
    mass = rng.uniform(1.0, 5.0, 40).astype(dtype)
    half_mass = 0.5 * mass

    got = _backend.descent_terms(previous, update, mass, half_mass)
    want = numpy_descent_terms(previous, update, mass, half_mass)
    rtol = 8 * np.finfo(dtype).eps
    for g, w in zip(got, want):
        assert g.dtype == dtype
        np.testing.assert_allclose(g, w, rtol=rtol, atol=0)


def test_adaptive_speed_steps_in_four_dimensions_as_with_numpy_terms(monkeypatch):
    """ForceAtlas2's optimizer takes the same steps in four dimensions whether
    its per-node terms come from the kernel or from NumPy."""
    from openGraphVis import optimizers

    rng = np.random.RandomState(4)
    n, d = 30, 4
    start = rng.randn(n, d)
    mass = rng.uniform(1.0, 5.0, n)
    forces = [rng.randn(n, d) for _ in range(5)]

    def run():
        optimizer = optimizers.AdaptiveSpeed()
        positions = start.copy()
        optimizer.prepare(positions, mass, n_iter=len(forces))
        for f in forces:
            optimizer.step(positions, f.copy())
        return positions, optimizer.speed, optimizer.speed_efficiency

    via_kernel = run()
    monkeypatch.setattr(optimizers._backend, "descent_terms", numpy_descent_terms)
    via_numpy = run()

    np.testing.assert_allclose(via_kernel[0], via_numpy[0], rtol=1e-12, atol=0)
    assert via_kernel[1] == pytest.approx(via_numpy[1], rel=1e-12)
    assert via_kernel[2] == pytest.approx(via_numpy[2], rel=1e-12)


def test_huge_coordinate_magnitudes():
    """Coordinates near 1e15 stay finite in the kernel and end to end."""
    adj = ring(10)
    start = np.full((10, 2), 1e15) + np.arange(10)[:, None] * 1e14
    assert_finite_shape(_backend.update(adj, start.copy(), masses(adj)), (10, 2))
    assert_finite_shape(
        ForceAtlas2(n_iter=20, random_state=0).fit(adj, start), (10, 2)
    )


def test_tiny_coordinate_magnitudes():
    """Coordinates near 1e-15 sit far below the 0.01 distance clamp."""
    adj = ring(10)
    start = np.arange(10)[:, None] * np.ones((1, 2)) * 1e-15
    assert_finite_shape(_backend.update(adj, start.copy(), masses(adj)), (10, 2))
    assert_finite_shape(
        ForceAtlas2(n_iter=20, random_state=0).fit(adj, start), (10, 2)
    )


def test_one_dimensional_layout():
    out = ForceAtlas2(n_components=1, n_iter=30, random_state=0).fit(ring(10))
    assert_finite_shape(out, (10, 1))


def test_far_outlier_with_tight_cluster():
    """A point 14 orders of magnitude away from the rest must not overflow."""
    adj = ring(10)
    start = positions(10) * 0.01
    start[0] = 1e12
    assert_finite_shape(_backend.update(adj, start.copy(), masses(adj)), (10, 2))
    assert_finite_shape(
        ForceAtlas2(n_iter=20, random_state=0).fit(adj, start), (10, 2)
    )


# --------------------------------------------------------------------------
# 4. Barnes-Hut stress
# --------------------------------------------------------------------------

def test_bh_all_coincident():
    """Coincident points cannot be separated by subdivision; the tree build
    must terminate anyway."""
    adj = ring(10)
    out = _backend.update(adj, np.zeros((10, 2)), masses(adj), use_bh=True, theta=0.5)
    assert_finite_shape(out, (10, 2))


def test_bh_many_coincident_points():
    """2000 identical coordinates: the degenerate case for a spatial tree."""
    n = 2000
    adj = ring(n)
    out = _backend.update(adj, np.zeros((n, 2)), masses(adj), use_bh=True, theta=0.5)
    assert_finite_shape(out, (n, 2))


def test_bh_coincident_cloud_plus_far_outlier():
    """A bounding box spanning 1e12 around a zero-extent cloud forces the
    deepest subdivision the tree can reach."""
    n = 2000
    adj = ring(n)
    start = np.zeros((n, 2))
    start[0] = 1e12
    out = _backend.update(adj, start, masses(adj), use_bh=True, theta=0.5)
    assert_finite_shape(out, (n, 2))


def test_bh_far_outlier():
    adj = ring(10)
    start = positions(10) * 0.01
    start[0] = 1e12
    out = _backend.update(adj, start, masses(adj), use_bh=True, theta=0.5)
    assert_finite_shape(out, (10, 2))


def test_bh_extreme_and_denormal_spreads():
    n = 1000
    adj = ring(n)
    huge = positions(n)
    huge[0] = 1e300
    assert_finite_shape(
        _backend.update(adj, huge, masses(adj), use_bh=True, theta=0.5), (n, 2)
    )
    assert_finite_shape(
        _backend.update(adj, positions(n) * 1e-300, masses(adj), use_bh=True, theta=0.5),
        (n, 2),
    )


@pytest.mark.parametrize("theta", [0.0, 0.5, 10.0])
def test_bh_absurd_theta_stays_finite(theta):
    """theta=0 degenerates to a full tree walk and theta=10 accepts the root
    cell for everything; both must return finite forces."""
    adj = ring(20)
    out = _backend.update(adj, positions(20), masses(adj), use_bh=True, theta=theta)
    assert_finite_shape(out, (20, 2))


def test_bh_theta_zero_reproduces_exact_repulsion():
    """With no approximation allowed, Barnes-Hut must agree with the exact sum."""
    adj = ring(20)
    emb = positions(20)
    exact = np.asarray(_backend.update(adj, emb, masses(adj), use_bh=False))
    approx = np.asarray(_backend.update(adj, emb, masses(adj), use_bh=True, theta=0.0))
    np.testing.assert_allclose(approx, exact, rtol=1e-10, atol=1e-10)


def test_bh_negative_theta_behaves_as_zero():
    # FINDING: a negative theta is not rejected. It happens to be harmless
    # because no cell can satisfy the acceptance test, so the walk degrades
    # to the exact sum -- but the parameter is never validated.
    adj = ring(20)
    emb = positions(20)
    at_zero = np.asarray(_backend.update(adj, emb, masses(adj), use_bh=True, theta=0.0))
    negative = np.asarray(_backend.update(adj, emb, masses(adj), use_bh=True, theta=-1.0))
    np.testing.assert_array_equal(negative, at_zero)


@pytest.mark.parametrize("d", [1, 2, 3, 8])
def test_bh_supported_dimensions(d):
    """Barnes-Hut is defined up to 8 components, where a cell has 256 children."""
    adj = ring(20)
    out = _backend.update(adj, positions(20, d), masses(adj), use_bh=True, theta=0.5)
    assert_finite_shape(out, (20, d))


def test_bh_ninth_dimension_is_a_clear_error():
    """Past 8 components the caller must be told to use exact repulsion."""
    adj = ring(20)
    with pytest.raises(ValueError, match="8"):
        _backend.update(adj, positions(20, 9), masses(adj), use_bh=True, theta=0.5)


def test_bh_ninth_dimension_is_a_clear_error_from_fit():
    with pytest.raises(ValueError, match="exact"):
        ForceAtlas2(
            n_components=9, n_iter=10, repulsion_method="bh", random_state=0
        ).fit(ring(20))


@pytest.mark.parametrize("n", [0, 1])
def test_bh_degenerate_sizes(n):
    adj = sp.csr_matrix((n, n))
    out = _backend.update(adj, np.zeros((n, 2)), np.ones(n), use_bh=True)
    assert np.asarray(out).shape == (n, 2)


def test_bh_fit_on_coincident_points():
    n = 1000
    out = ForceAtlas2(
        n_iter=20, repulsion_method="bh", random_state=0
    ).fit(ring(n), np.zeros((n, 2)))
    assert_finite_shape(out, (n, 2))


# --------------------------------------------------------------------------
# 5. numeric poison
# --------------------------------------------------------------------------

@pytest.mark.parametrize("poison", [np.nan, np.inf])
@pytest.mark.parametrize("use_bh", [False, True])
def test_poisoned_embedding_propagates(poison, use_bh):
    # FINDING: a non-finite coordinate is neither rejected nor contained. It
    # spreads to every node through the repulsion sum, so one bad coordinate
    # destroys the whole forces with no diagnostic. Garbage in, garbage
    # out is defensible, but a shape/finiteness check on entry would turn a
    # silently ruined layout into an immediate error.
    adj = ring(5)
    emb = positions(5)
    emb[2, 0] = poison
    out = np.asarray(_backend.update(adj, emb, np.ones(5), use_bh=use_bh))
    assert out.shape == (5, 2)
    assert not np.isfinite(out).all()


def test_poisoned_embedding_survives_fit_without_error():
    # FINDING: fit() accepts a NaN initialization and returns a NaN layout.
    adj = ring(5)
    start = positions(5)
    start[2, 0] = np.nan
    out = ForceAtlas2(n_iter=10, random_state=0).fit(adj, start)
    assert np.asarray(out).shape == (5, 2)
    assert np.isnan(np.asarray(out)).any()


@pytest.mark.parametrize("poison", [np.nan, np.inf])
def test_poisoned_adjacency_is_rejected(poison):
    # NaN weights would otherwise also slip through the symmetry check,
    # since nan != nan makes the difference matrix read as asymmetry-free.
    adj = ring(5).tolil()
    adj[0, 1] = adj[1, 0] = poison
    with pytest.raises(ValueError, match="non-finite"):
        ForceAtlas2(n_iter=10, random_state=0).fit(adj.tocsr())


def test_nan_mass_propagates():
    # FINDING: the kernel takes mass on trust. A NaN mass yields a NaN
    # forces rather than an error.
    adj = ring(5)
    mass = masses(adj)
    mass[1] = np.nan
    out = np.asarray(_backend.update(adj, positions(5), mass))
    assert out.shape == (5, 2)
    assert not np.isfinite(out).all()


def test_zero_mass_is_finite():
    """Mass multiplies repulsion and gravity, so zero mass must simply
    switch those forces off rather than divide by anything."""
    adj = ring(5)
    out = _backend.update(adj, positions(5), np.zeros(5))
    assert_finite_shape(out, (5, 2))


def test_negative_mass_is_finite():
    """The driver never produces a negative mass, but the kernel accepts
    arbitrary values and must stay total."""
    adj = ring(5)
    out = _backend.update(adj, positions(5), -np.ones(5))
    assert_finite_shape(out, (5, 2))


def test_zero_mass_with_dissuade_hubs_is_not_finite():
    # FINDING: dissuade_hubs divides each node's attraction by its own mass,
    # so a zero mass produces NaN. Unreachable through the public API, which
    # always assigns mass = degree + 1 >= 1, but the kernel does not guard it.
    adj = ring(5)
    out = np.asarray(_backend.update(adj, positions(5), np.zeros(5), dissuade_hubs=True))
    assert out.shape == (5, 2)
    assert not np.isfinite(out).all()


def test_mass_length_mismatch_is_a_clear_error():
    with pytest.raises(ValueError, match="length"):
        _backend.update(ring(5), positions(5), np.ones(3))


def test_two_dimensional_mass_is_a_clear_error():
    with pytest.raises(TypeError, match="1-dimensional"):
        _backend.update(ring(5), positions(5), np.ones((5, 1)))


def test_float32_overflow_to_inf_is_silent():
    # FINDING: with float32 and weights near 1e30 the attraction term
    # overflows and the kernel returns NaN. Nothing is raised and nothing is
    # warned; the caller sees a poisoned forces. The float64 path at 1e300
    # behaves the same way through fit().
    adj = (ring(10) * 1e30).astype(np.float32)
    mass = masses(adj)
    out = np.asarray(_backend.update(adj, positions(10, dtype=np.float32), mass))
    assert out.shape == (10, 2)
    assert not np.isfinite(out).all()


def test_float64_overflow_through_fit_is_silent():
    # FINDING: as above, reached entirely through the public API.
    with np.errstate(invalid="ignore", over="ignore"):
        out = ForceAtlas2(n_iter=10, random_state=0).fit(ring(10) * 1e300)
    assert np.asarray(out).shape == (10, 2)
    assert not np.isfinite(np.asarray(out)).all()


def test_float32_underflow_stays_finite():
    """Weights near 1e-30 underflow to a vanishing attraction, not to NaN."""
    adj = (ring(10) * 1e-30).astype(np.float32)
    assert_finite_shape(
        _backend.update(adj, positions(10, dtype=np.float32), masses(adj)), (10, 2)
    )
    assert_finite_shape(ForceAtlas2(n_iter=10, random_state=0).fit(adj), (10, 2))


def test_negative_jitter_tolerance_is_rejected():
    """jitter_tolerance scales the global speed and is meaningless below
    zero; left unchecked it drives the speed negative and every coordinate
    becomes NaN, so fit() validates it."""
    with pytest.raises(ValueError, match="jitter_tolerance must be positive"):
        ForceAtlas2(n_iter=50, jitter_tolerance=-1.0, random_state=0).fit(ring(10))


@pytest.mark.parametrize("gravity", [-10.0, 0.0])
def test_unusual_gravity_stays_finite(gravity):
    out = ForceAtlas2(n_iter=50, gravity=gravity, random_state=0).fit(ring(10))
    assert_finite_shape(out, (10, 2))


@pytest.mark.parametrize("scaling_ratio", [0.0, -5.0])
def test_unusual_scaling_ratio_stays_finite(scaling_ratio):
    out = ForceAtlas2(n_iter=50, scaling_ratio=scaling_ratio, random_state=0).fit(ring(10))
    assert_finite_shape(out, (10, 2))


def test_lin_log_on_coincident_points():
    """log1p(d)/d is 0/0 at zero distance; the clamp must keep it finite."""
    adj = ring(10)
    out = _backend.update(adj, np.zeros((10, 2)), masses(adj), lin_log=True)
    assert_finite_shape(out, (10, 2))
    out = ForceAtlas2(n_iter=50, lin_log=True, random_state=0).fit(adj, np.zeros((10, 2)))
    assert_finite_shape(out, (10, 2))


# --------------------------------------------------------------------------
# 6. memory layout and dtype contract
# --------------------------------------------------------------------------

def test_fortran_ordered_embedding_is_rejected():
    """Memory layout must never change the answer.

    The kernel reads the embedding buffer zero-copy in row-major order, so
    anything that is not C-contiguous is rejected. The F-contiguous case
    matters specifically: its buffer is memory-contiguous, so a naive
    contiguity check accepts it and then computes the exact forces of a
    column-interleaved point set. Reachable through the very natural
    ``np.empty((d, n)).T``.
    """
    adj = ring(10)
    f_order = np.asfortranarray(positions(10))
    assert not f_order.flags["C_CONTIGUOUS"]

    with pytest.raises(ValueError, match="C-contiguous"):
        _backend.update(adj, f_order, masses(adj))


def test_fit_copies_the_initialization_so_layout_cannot_corrupt_it():
    """fit() is not affected by the bug above: it copies the initialization
    into a C-ordered buffer first, and never writes to the caller's array."""
    adj = ring(10)
    c_order = positions(10)
    f_order = np.asfortranarray(c_order)
    snapshot = f_order.copy()

    from_c = ForceAtlas2(n_iter=10, random_state=0).fit(adj, c_order)
    from_f = ForceAtlas2(n_iter=10, random_state=0).fit(adj, f_order)
    np.testing.assert_array_equal(np.asarray(from_f), np.asarray(from_c))
    np.testing.assert_array_equal(f_order, snapshot)


def test_single_column_embedding_is_layout_independent():
    """An (n, 1) array is both C- and F-contiguous, so no reinterpretation
    is possible and the two layouts must agree."""
    adj = ring(10)
    c_order = positions(10, 1)
    got = np.asarray(_backend.update(adj, np.asfortranarray(c_order), masses(adj)))
    expected = np.asarray(_backend.update(adj, c_order, masses(adj)))
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize(
    "view",
    [
        pytest.param(lambda a: a[:, :2], id="column-slice"),
        pytest.param(lambda a: a[::2, :2], id="row-stride"),
    ],
)
def test_strided_embedding_views_are_rejected(view):
    """A non-contiguous view cannot be reinterpreted safely, so it must be
    an error rather than a silently wrong answer."""
    backing = np.random.RandomState(0).randn(10, 5)
    emb = view(backing)
    assert not emb.flags["C_CONTIGUOUS"]
    adj = ring(emb.shape[0])
    with pytest.raises(ValueError, match="C-contiguous"):
        _backend.update(adj, emb, np.ones(emb.shape[0]))


@pytest.mark.parametrize("dtype", [np.float16, np.int64])
def test_unsupported_embedding_dtypes_are_rejected(dtype):
    """Only float32 and float64 instantiate the backend kernels."""
    adj = ring(10)
    emb = np.arange(20, dtype=dtype).reshape(10, 2)
    with pytest.raises(TypeError, match="float32 or float64"):
        _backend.update(adj, emb, masses(adj).astype(np.float64))


def test_an_integer_initialization_is_coerced_to_float():
    """Only float32 and float64 reach the kernels, and fit copies anyway.

    The copy is unavoidable -- an initialization is never laid out in
    place -- so making it a float copy costs nothing and saves the caller a
    kernel-level dtype error that never mentions `initialization`.
    """
    integers = np.arange(20).reshape(10, 2)
    from_integers = ForceAtlas2(n_iter=10, random_state=0).fit(
        ring(10), initialization=integers
    )
    from_floats = ForceAtlas2(n_iter=10, random_state=0).fit(
        ring(10), initialization=integers.astype(np.float64)
    )

    assert from_integers.dtype == np.float64
    np.testing.assert_array_equal(
        np.asarray(from_integers), np.asarray(from_floats)
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_an_initializations_float_dtype_is_the_dtype_of_the_run(dtype):
    """Passing float32 coordinates is how a caller asks for a float32 run."""
    layout = ForceAtlas2(n_iter=10, random_state=0).fit(
        ring(10), initialization=np.arange(20).reshape(10, 2).astype(dtype)
    )

    assert layout.dtype == dtype
    assert layout.adj.dtype == dtype
    assert layout.mass.dtype == dtype


def test_mass_dtype_must_match_embedding_dtype():
    """The dtype of the embedding selects the kernel instantiation, so a
    mismatched mass is a clear error rather than a silent cast."""
    adj = ring(10)
    with pytest.raises(TypeError, match="float32"):
        _backend.update(adj, positions(10, dtype=np.float32), masses(adj))


def test_float32_embedding_against_float64_adjacency():
    """A float64 adjacency is cast down to the embedding dtype, not rejected."""
    adj = ring(10)
    out = _backend.update(adj, positions(10, dtype=np.float32),
                          masses(adj).astype(np.float32))
    assert np.asarray(out).dtype == np.float32
    assert_finite_shape(out, (10, 2))


@pytest.mark.parametrize("index_dtype", [np.int32, np.int64])
def test_csr_index_widths(index_dtype):
    """scipy picks int32 or int64 index arrays according to nnz, so both
    must work and must agree bit for bit."""
    adj = ring(10)
    narrow = adj.copy()
    narrow.indices = narrow.indices.astype(index_dtype)
    narrow.indptr = narrow.indptr.astype(index_dtype)

    emb = positions(10)
    got = np.asarray(_backend.update(narrow, emb, masses(adj)))
    expected = np.asarray(_backend.update(adj, emb, masses(adj)))
    np.testing.assert_array_equal(got, expected)
    assert_finite_shape(got, (10, 2))


def test_csr_with_empty_rows():
    """Isolated nodes leave repeated entries in indptr; the row walk must
    handle a zero-length row."""
    adj = sp.lil_matrix((8, 8))
    adj[0, 1] = adj[1, 0] = 1.0
    adj = adj.tocsr()
    assert (np.diff(adj.indptr) == 0).any()
    assert_finite_shape(_backend.update(adj, positions(8), np.ones(8)), (8, 2))


def test_dense_and_sparse_adjacency_agree():
    dense = ForceAtlas2(n_iter=10, random_state=0).fit(np.asarray(ring(10).todense()))
    sparse = ForceAtlas2(n_iter=10, random_state=0).fit(ring(10))
    np.testing.assert_array_equal(np.asarray(dense), np.asarray(sparse))


def test_embedding_rows_must_match_adjacency():
    with pytest.raises(ValueError):
        _backend.update(ring(5), positions(7), np.ones(7))


@pytest.mark.parametrize("n_components", [0, -2])
def test_degenerate_n_components_is_a_clear_error(n_components):
    with pytest.raises(ValueError):
        ForceAtlas2(n_components=n_components, n_iter=5, random_state=0).fit(ring(10))


# --------------------------------------------------------------------------
# 7. API misuse
# --------------------------------------------------------------------------

def test_optimize_on_a_row_slice_errors():
    # FINDING: the docstring says only the full array is a meaningful
    # optimization target, and a row slice does fail -- but with
    # "indptr has length 11, expected 6 for 5 rows", a backend message that
    # names neither the slice nor the mismatch the caller created.
    emb = ForceAtlas2(n_iter=5, random_state=0).fit(ring(10))
    sliced = emb[:5]
    assert type(sliced) is type(emb)
    with pytest.raises(ValueError):
        sliced.optimize(5)


def test_optimize_on_a_column_slice_errors():
    # Slicing columns keeps the row count, so the shapes alone do not catch the
    # mismatch: a 2-component layout becomes a 1-component one while its
    # optimizer state, masses and parameters still describe the 2-component
    # problem. Resuming from that state is rejected, as the row-slice case
    # above already was.
    emb = ForceAtlas2(n_iter=5, random_state=0).fit(ring(10))
    with pytest.raises(ValueError, match="stored update has shape"):
        emb[:, :1].optimize(5)


def test_optimize_on_a_scalar_index_errors():
    # FINDING: indexing a single node yields a 1-D FA2Layout whose
    # optimize() dies with "not enough values to unpack (expected 2, got 1)".
    emb = ForceAtlas2(n_iter=5, random_state=0).fit(ring(10))
    with pytest.raises(ValueError):
        emb[0].optimize(3)


def test_optimize_out_of_place_leaves_the_original_alone():
    emb = ForceAtlas2(n_iter=5, random_state=0).fit(ring(10))
    snapshot = np.array(emb)
    out = emb.optimize(5, inplace=False)
    np.testing.assert_array_equal(np.asarray(emb), snapshot)
    assert_finite_shape(out, (10, 2))


def test_initialization_with_wrong_row_count():
    with pytest.raises(ValueError, match="10 nodes"):
        ForceAtlas2(n_iter=5, random_state=0).fit(ring(10), np.zeros((7, 2)))


def test_initialization_with_wrong_component_count():
    with pytest.raises(ValueError, match="n_components"):
        ForceAtlas2(n_components=3, n_iter=5, random_state=0).fit(ring(10), np.zeros((10, 2)))


def test_initialization_must_be_two_dimensional():
    with pytest.raises(ValueError, match="2-dimensional"):
        ForceAtlas2(n_iter=5, random_state=0).fit(ring(10), np.zeros(10))


def test_unknown_initialization_scheme():
    with pytest.raises(ValueError, match="banana"):
        ForceAtlas2(n_iter=5, random_state=0).fit(ring(10), "banana")


def test_initialization_array_is_never_written_to():
    """The docstring promises the caller's array is copied, not laid out in
    place."""
    start = positions(10)
    snapshot = start.copy()
    ForceAtlas2(n_iter=10, random_state=0).fit(ring(10), start)
    np.testing.assert_array_equal(start, snapshot)


ESTIMATORS = [ForceAtlas2, FruchtermanReingold, YifanHu, Noack, SnapTFDP]
BAD_N_ITER = [0, -1, -5, 2.5, 10.0, "10", None]


#: Every estimator on every path it has; SNAP-tFDP has no multilevel scheme.
RUNS = [
    pytest.param(estimator, multilevel, id=f"{estimator.__name__}-ml{multilevel}")
    for estimator in ESTIMATORS
    for multilevel in (False, True)
    if not (multilevel and estimator is SnapTFDP)
]


@pytest.mark.parametrize("n_iter", BAD_N_ITER)
@pytest.mark.parametrize("estimator,multilevel", RUNS)
def test_an_n_iter_below_one_is_rejected_by_name(estimator, multilevel, n_iter):
    """Zero or a sign slip must not come back as the initialization passed
    off as a finished layout. Fruchterman-Reingold's cooling divides by
    ``n_iter + 1``, so the check also has to come before the optimizer is
    prepared: no warning may escape ahead of the error."""
    instance = estimator(n_iter=n_iter, random_state=0)
    instance.multilevel = multilevel
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match=rf"`n_iter`.*got {n_iter!r}\."):
            instance.fit(ring(10))


@pytest.mark.parametrize("n_iter", BAD_N_ITER)
def test_optimize_rejects_an_n_iter_below_one(n_iter):
    fired = []
    emb = ForceAtlas2(n_iter=5, random_state=0).fit(ring(10))
    snapshot = np.array(emb)
    with pytest.raises(ValueError, match=r"`n_iter`"):
        emb.optimize(
            n_iter, inplace=True, callbacks=lambda state: fired.append(state)
        )
    np.testing.assert_array_equal(np.asarray(emb), snapshot)
    assert emb.optimization_iters_ == 5
    assert fired == []


def test_a_rejected_optimize_applies_no_override():
    """An optimizer override is applied to the live optimizer, so the count
    has to be checked first or an in-place call that raises still changes
    the schedule it was refused on."""
    emb = ForceAtlas2(n_iter=5, random_state=0).fit(ring(10))
    tolerance = emb.optimizer.jitter_tolerance
    with pytest.raises(ValueError, match=r"`n_iter`"):
        emb.optimize(0, inplace=True, jitter_tolerance=tolerance * 2)
    assert emb.optimizer.jitter_tolerance == tolerance


def test_a_numpy_integer_n_iter_is_accepted():
    emb = ForceAtlas2(n_iter=np.int64(3), random_state=0).fit(ring(10))
    assert emb.optimization_iters_ == 3
    assert emb.optimize(np.int32(2)).optimization_iters_ == 5


def test_negative_n_jobs_counts_back_from_every_core():
    """``-1`` is every core, ``-2`` every core but one, as in scikit-learn."""
    n_cores = multiprocessing.cpu_count()

    assert resolve_n_jobs(-1) == n_cores
    assert resolve_n_jobs(-2) == max(n_cores - 1, 1)


def test_n_jobs_below_the_core_count_falls_back_to_one(caplog):
    """A count no machine could satisfy warns rather than failing the run."""
    with caplog.at_level(logging.WARNING, logger="openGraphVis.utils"):
        assert resolve_n_jobs(-multiprocessing.cpu_count() - 5) == 1

    assert "Defaulting to a single job" in caplog.text


def test_zero_n_jobs_falls_back_to_one(caplog):
    with caplog.at_level(logging.WARNING, logger="openGraphVis.utils"):
        assert resolve_n_jobs(0) == 1

    assert "Defaulting to a single job" in caplog.text


@pytest.mark.parametrize("n_jobs", [0, -1, -5, 2])
def test_any_n_jobs_lays_out_a_graph(n_jobs):
    """No worker count reaches the backend as something it would reject."""
    out = ForceAtlas2(n_iter=5, n_jobs=n_jobs, random_state=0).fit(ring(10))
    assert_finite_shape(out, (10, 2))


@pytest.mark.parametrize("use_bh", [False, True])
def test_thread_count_does_not_change_the_result(use_bh):
    """Reductions must be deterministic, not order-of-arrival sums."""
    adj = ring(200)
    emb = positions(200)
    one = np.asarray(_backend.update(adj, emb, masses(adj), n_jobs=1, use_bh=use_bh))
    many = np.asarray(_backend.update(adj, emb, masses(adj), n_jobs=4, use_bh=use_bh))
    assert one.tobytes() == many.tobytes()


def test_exception_from_a_callback_reaches_the_caller():
    """A callback error must not be swallowed into a half-finished layout."""
    def explode(state):
        raise RuntimeError("boom from callback")

    with pytest.raises(RuntimeError, match="boom from callback"):
        ForceAtlas2(
            n_iter=10, callbacks=explode, callbacks_every_iters=2, random_state=0
        ).fit(ring(10))


def test_callbacks_every_iters_zero_is_rejected_by_name():
    # The iteration counter is taken modulo callbacks_every_iters, so zero
    # has to be caught before the loop rather than surfacing as a bare
    # ZeroDivisionError that names no parameter.
    with pytest.raises(ValueError, match=r"`callbacks_every_iters`.*got 0\."):
        ForceAtlas2(
            n_iter=10, callbacks=lambda state: None,
            callbacks_every_iters=0, random_state=0,
        ).fit(ring(10))


def test_negative_callbacks_every_iters_is_rejected_before_any_callback():
    # Python's modulo on a negative divisor would make `i % -3 == 0` true at
    # 3, 6, 9 -- a schedule nobody asked for -- so the sign is validated and
    # the callback never runs.
    fired = []
    with pytest.raises(ValueError, match=r"`callbacks_every_iters`.*got -3\."):
        ForceAtlas2(
            n_iter=10, callbacks=lambda state: fired.append(state.iteration),
            callbacks_every_iters=-3, random_state=0,
        ).fit(ring(10))
    assert fired == []


def test_truthy_callback_stops_the_optimization():
    fired = []

    def stop(state):
        fired.append(state.iteration)
        return True

    out = ForceAtlas2(
        n_iter=100, callbacks=stop, callbacks_every_iters=5, random_state=0
    ).fit(ring(10))
    assert fired == [5]
    assert_finite_shape(out, (10, 2))


def test_propagate_exception_surfaces_the_interrupt():
    emb = ForceAtlas2(n_iter=5, random_state=0).fit(ring(10))
    with pytest.raises(OptimizationInterrupt):
        emb.optimize(
            20, propagate_exception=True,
            callbacks=lambda state: True, callbacks_every_iters=2,
        )


def test_unknown_repulsion_method():
    with pytest.raises(ValueError, match="quantum"):
        ForceAtlas2(n_iter=5, repulsion_method="quantum", random_state=0).fit(ring(10))


def test_unknown_kernel_keyword():
    with pytest.raises(TypeError, match="nonsense"):
        _backend.update(ring(10), positions(10), np.ones(10), nonsense=1)


def test_unknown_optimize_override():
    emb = ForceAtlas2(n_iter=5, random_state=0).fit(ring(10))
    with pytest.raises(TypeError, match="nonexistent_param"):
        emb.optimize(5, nonexistent_param=1.0)


def test_non_numeric_theta():
    with pytest.raises(TypeError):
        ForceAtlas2(n_iter=5, theta="big", random_state=0).fit(ring(10))


def test_spectral_initialization_on_a_tiny_graph():
    # Spectral initialization needs more nodes than it computes eigenvectors,
    # and says so in terms of the graph and the scheme the caller chose
    with pytest.raises(ValueError, match="more than 3 nodes"):
        ForceAtlas2(n_iter=5, random_state=0).fit(ring(3), "spectral")


def test_spectral_initialization_on_an_edgeless_graph():
    # Every node is isolated, so no node has a random walk to take
    with pytest.raises(ValueError, match="isolated node"):
        ForceAtlas2(n_iter=5, random_state=0).fit(sp.csr_matrix((10, 10)), "spectral")


def test_spectral_initialization_stacks_each_component_on_one_point():
    # FINDING: a disconnected graph carries one leading eigenvector per
    # component, and those eigenvectors are constant on the component they
    # belong to. They are what the diffusion map has to spend its coordinates
    # on, so every node of a component starts life on the same point, which is
    # the one arrangement repulsion cannot break up -- coincident nodes have a
    # zero displacement between them and so feel no force to separate.
    # Separating the components is all the scheme does here; laying out their
    # interiors is left to the jitter and to the optimizer.
    sizes = (20, 15)
    adj = sp.lil_matrix((sum(sizes), sum(sizes)))
    adj[: sizes[0], : sizes[0]] = 1
    adj[sizes[0] :, sizes[0] :] = 1
    adj.setdiag(0)
    adj = sp.csr_matrix(adj)

    embedding = initialization.spectral(adj, 2, random_state=0)

    labels = sp.csgraph.connected_components(adj, directed=False)[1]
    assert np.ptp(embedding[labels == 0, 0]) == pytest.approx(0, abs=1e-12)
    # The two components do land apart, which is what the scheme buys
    assert abs(
        embedding[labels == 0, 0].mean() - embedding[labels == 1, 0].mean()
    ) > 1.0


# --------------------------------------------------------------------------
# 8. determinism under stress
# --------------------------------------------------------------------------

def test_coincident_input_is_bitwise_reproducible():
    """The most numerically degenerate input must still be deterministic."""
    adj = ring(30)
    start = np.zeros((30, 2))
    first = np.array(ForceAtlas2(n_iter=50, random_state=0).fit(adj, start.copy()))
    second = np.array(ForceAtlas2(n_iter=50, random_state=0).fit(adj, start.copy()))
    assert first.tobytes() == second.tobytes()


def test_seeded_random_initialization_is_bitwise_reproducible():
    adj = ring(30)
    first = np.array(ForceAtlas2(n_iter=20, random_state=42).fit(adj))
    second = np.array(ForceAtlas2(n_iter=20, random_state=42).fit(adj))
    assert first.tobytes() == second.tobytes()


def test_far_outlier_layout_is_bitwise_reproducible():
    adj = ring(30)
    start = positions(30) * 0.01
    start[0] = 1e12
    first = np.array(ForceAtlas2(n_iter=20, random_state=0).fit(adj, start))
    second = np.array(ForceAtlas2(n_iter=20, random_state=0).fit(adj, start))
    assert first.tobytes() == second.tobytes()
