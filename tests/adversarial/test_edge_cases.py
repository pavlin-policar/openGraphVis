"""Extreme and malformed inputs.

The contract enforced throughout: for any input, openFA2 either returns a
finite array of the right shape, or raises a clear Python exception. Hangs,
crashes, silent NaN/inf and wrong-shaped returns are failures.

Tests marked ``xfail(strict=True)`` assert the contract against inputs that
currently violate it. When such a test starts passing the marker is what
fails, which is the signal to delete it.

Tests carrying a ``# FINDING:`` comment pin behavior that is within contract
but rough enough to be worth a decision: they lock in what happens today so
that a change is deliberate rather than accidental.
"""

import numpy as np
import pytest
import scipy.sparse as sp

from openFA2 import ForceAtlas2, OptimizationInterrupt, _backend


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
    """Zero nodes produce a zero-row gradient rather than an error."""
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


@pytest.mark.xfail(
    strict=True,
    reason="FINDING: negative edge weights make fit() return an all-NaN "
           "embedding with no exception; see test body",
)
def test_fit_rejects_or_survives_negative_weights():
    """A negative weight must produce a finite layout or a clear error.

    Today it produces neither. The kernel is fine -- it matches
    ``exact_gradient`` exactly -- but the repelling edge drives the node's
    swing negative, and the driver's speed update takes the square root of
    that negative swing. NaN appears at iteration 4 and spreads to every
    coordinate, and fit() returns it with only a RuntimeWarning.
    """
    adj = ring(8).tolil()
    adj[0, 1] = adj[1, 0] = -5.0
    adj = adj.tocsr()
    with np.errstate(invalid="ignore"):
        out = ForceAtlas2(n_iter=30, random_state=0).fit(adj)
    assert_finite_shape(out, (8, 2))


def test_asymmetric_adjacency_is_rejected():
    """openFA2 lays out undirected graphs, so asymmetry must be an error."""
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


@pytest.mark.parametrize("d", [2, 3])
def test_fit_collinear_points(d):
    """A degenerate zero-volume configuration must not trap the layout."""
    start = np.zeros((10, d))
    start[:, 0] = np.arange(10, dtype=float)
    out = ForceAtlas2(n_components=d, n_iter=50, random_state=0).fit(ring(10), start)
    assert_finite_shape(out, (10, d))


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
            n_components=9, n_iter=10, negative_gradient_method="bh", random_state=0
        ).fit(ring(20))


@pytest.mark.parametrize("n", [0, 1])
def test_bh_degenerate_sizes(n):
    adj = sp.csr_matrix((n, n))
    out = _backend.update(adj, np.zeros((n, 2)), np.ones(n), use_bh=True)
    assert np.asarray(out).shape == (n, 2)


def test_bh_fit_on_coincident_points():
    n = 1000
    out = ForceAtlas2(
        n_iter=20, negative_gradient_method="bh", random_state=0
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
    # destroys the whole gradient with no diagnostic. Garbage in, garbage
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
def test_poisoned_adjacency_propagates(poison):
    # FINDING: NaN or inf edge weights pass validation -- note that NaN also
    # slips through the symmetry check -- and produce a fully non-finite
    # embedding with no exception and no warning.
    adj = ring(5).tolil()
    adj[0, 1] = adj[1, 0] = poison
    out = ForceAtlas2(n_iter=10, random_state=0).fit(adj.tocsr())
    assert np.asarray(out).shape == (5, 2)
    assert not np.isfinite(np.asarray(out)).all()


def test_nan_mass_propagates():
    # FINDING: the kernel takes mass on trust. A NaN mass yields a NaN
    # gradient rather than an error.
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
    # warned; the caller sees a poisoned gradient. The float64 path at 1e300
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


@pytest.mark.xfail(
    strict=True,
    reason="FINDING: a negative jitter_tolerance yields an all-NaN layout "
           "instead of a validation error",
)
def test_negative_jitter_tolerance_is_rejected():
    """jitter_tolerance scales the global speed and is meaningless below
    zero. It drives the speed negative, and the driver then takes the square
    root of a negative number, so every coordinate becomes NaN silently."""
    with np.errstate(invalid="ignore"):
        out = ForceAtlas2(n_iter=50, jitter_tolerance=-1.0, random_state=0).fit(ring(10))
    assert_finite_shape(out, (10, 2))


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

@pytest.mark.xfail(
    strict=True,
    reason="FINDING: a Fortran-ordered embedding is read as if C-ordered, "
           "silently computing forces for scrambled coordinates",
)
def test_fortran_ordered_embedding_matches_c_ordered():
    """Memory layout must not change the answer.

    An ``(n, d)`` Fortran-ordered array is not C-contiguous, yet the kernel
    accepts it and reads its buffer in C order, which interleaves the
    columns. The result is not an approximation, it is the gradient of a
    different point set: it matches ``exact_gradient`` applied to the
    misread buffer to the last bit. Genuinely strided views are rejected
    with "embedding must be C-contiguous", so only the F-contiguous case
    slips through -- including the very natural ``np.empty((d, n)).T``.
    """
    adj = ring(10)
    c_order = positions(10)
    f_order = np.asfortranarray(c_order)
    assert not f_order.flags["C_CONTIGUOUS"]

    expected = np.asarray(_backend.update(adj, c_order, masses(adj)))
    got = np.asarray(_backend.update(adj, f_order, masses(adj)))
    np.testing.assert_array_equal(got, expected)


def test_fortran_ordered_embedding_current_behavior():
    """Pins the corruption above so its extent is visible: the two layouts
    disagree by order-100 absolute force on a unit-scale embedding, and the
    input array itself is left unmodified."""
    adj = ring(10)
    c_order = positions(10)
    f_order = np.asfortranarray(c_order)
    snapshot = f_order.copy()

    expected = np.asarray(_backend.update(adj, c_order, masses(adj)))
    got = np.asarray(_backend.update(adj, f_order, masses(adj)))
    assert np.abs(got - expected).max() > 1.0
    np.testing.assert_array_equal(f_order, snapshot)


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


def test_integer_initialization_is_rejected_by_fit():
    # FINDING: an integer initialization array raises, but the message comes
    # from the kernel and talks about "embedding", never naming the
    # `initialization` argument the caller actually passed. fit() copies the
    # array anyway, so coercing it to the working dtype would cost nothing.
    with pytest.raises(TypeError, match="float32 or float64"):
        ForceAtlas2(n_iter=10, random_state=0).fit(
            ring(10), initialization=np.arange(20).reshape(10, 2)
        )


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


def test_optimize_on_a_column_slice_silently_succeeds():
    # FINDING: slicing columns keeps the row count, so nothing catches the
    # mismatch: a 2-component layout becomes a 1-component one and optimizes
    # happily against parameters describing the 2-component problem. The
    # inherited attributes make this look like a supported operation.
    emb = ForceAtlas2(n_iter=5, random_state=0).fit(ring(10))
    out = emb[:, :1].optimize(5)
    assert_finite_shape(out, (10, 1))


def test_optimize_on_a_scalar_index_errors():
    # FINDING: indexing a single node yields a 1-D FA2Embedding whose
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


@pytest.mark.parametrize("n_iter", [0, -5])
def test_non_positive_n_iter_returns_the_initialization(n_iter):
    # FINDING: a negative n_iter is silently treated as zero rather than
    # rejected, so a sign slip yields an unoptimized layout with no signal.
    start = positions(10)
    out = ForceAtlas2(n_iter=n_iter, random_state=0).fit(ring(10), start)
    np.testing.assert_array_equal(np.asarray(out), start)


def test_optimize_with_non_positive_n_iter_is_a_no_op():
    emb = ForceAtlas2(n_iter=5, random_state=0).fit(ring(10))
    snapshot = np.array(emb)
    np.testing.assert_array_equal(np.asarray(emb.optimize(-3)), snapshot)


def test_invalid_n_jobs_is_a_clear_error():
    with pytest.raises(ValueError, match="n_jobs"):
        ForceAtlas2(n_iter=5, n_jobs=-5, random_state=0).fit(ring(10))


@pytest.mark.parametrize("n_jobs", [0, -1])
def test_all_cores_n_jobs_runs(n_jobs):
    """0 and -1 both mean "use every core"."""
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
    def explode(iteration, embedding):
        raise RuntimeError("boom from callback")

    with pytest.raises(RuntimeError, match="boom from callback"):
        ForceAtlas2(
            n_iter=10, callbacks=explode, callbacks_every_iters=2, random_state=0
        ).fit(ring(10))


def test_callbacks_every_iters_zero_raises_zero_division():
    # FINDING: the iteration counter is taken modulo callbacks_every_iters
    # with no validation, so zero surfaces as a bare
    # `ZeroDivisionError: division by zero` from deep inside the loop. The
    # contract is met -- an exception is raised -- but the message tells the
    # caller nothing about which parameter is wrong.
    with pytest.raises(ZeroDivisionError):
        ForceAtlas2(
            n_iter=10, callbacks=lambda i, e: None,
            callbacks_every_iters=0, random_state=0,
        ).fit(ring(10))


def test_negative_callbacks_every_iters_behaves_as_its_absolute_value():
    # FINDING: -3 is not rejected. Python's modulo on a negative divisor
    # makes `i % -3 == 0` true at 3, 6, 9, so the callback fires on the same
    # schedule as 3 would. Harmless today, but nothing validates the sign.
    fired = []
    ForceAtlas2(
        n_iter=10, callbacks=lambda i, e: fired.append(i),
        callbacks_every_iters=-3, random_state=0,
    ).fit(ring(10))
    assert fired == [3, 6, 9]


def test_truthy_callback_stops_the_optimization():
    fired = []

    def stop(iteration, embedding):
        fired.append(iteration)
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
            callbacks=lambda i, e: True, callbacks_every_iters=2,
        )


def test_unknown_negative_gradient_method():
    with pytest.raises(ValueError, match="quantum"):
        ForceAtlas2(n_iter=5, negative_gradient_method="quantum", random_state=0).fit(ring(10))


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
    # FINDING: spectral initialization needs more nodes than eigenvectors, so
    # graphs with three or fewer nodes fail inside scipy with
    # "Cannot use scipy.linalg.eigh for sparse A with k >= N", which names
    # neither openFA2 nor the initialization scheme the caller chose.
    with pytest.raises(TypeError):
        ForceAtlas2(n_iter=5, random_state=0).fit(ring(3), "spectral")


def test_spectral_initialization_on_a_disconnected_graph():
    # FINDING: a graph with no edges has a singular transition matrix, and
    # the failure surfaces as a bare `RuntimeError: Factor is exactly
    # singular` from the sparse solver.
    with pytest.raises(RuntimeError):
        ForceAtlas2(n_iter=5, random_state=0).fit(sp.csr_matrix((10, 10)), "spectral")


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
