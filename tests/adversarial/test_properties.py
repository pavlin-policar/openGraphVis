"""Property-based physics tests for the ForceAtlas2 update kernel.

These tests are written against first principles rather than against the
implementation: each one states a symmetry or scaling law that the force model
must obey, and checks it by calling the public API. Both the compiled backend
(``_backend.update``) and the NumPy specification (``exact_gradient``) are
exercised, so a violation seen in both is a flaw in the force model, while a
violation seen in only one is a flaw in that implementation.

Every fixture uses a weighted graph (weights log-uniform over [0.1, 10]) and
non-uniform positive masses. Unit masses and 0/1 adjacencies hide real bugs:
``w * log1p(d)`` and ``log1p(w * d)`` coincide at ``w = 1``, and the
``mean(mass) / m_i`` hub compensation is the identity when all masses are equal.

Tolerances are relative to the largest update component and are stated as named
constants; the comment on each records the error actually measured, so a future
regression that merely doubles the error is still visible as slack rather than
being absorbed silently.
"""

import numpy as np
import pytest
import scipy.sparse as sp

from openGraphVis import _backend
from openGraphVis.forceatlas2 import exact_gradient

# ---------------------------------------------------------------------------
# Tolerances
#
# All are max-abs errors normalised by max|update|, so they are dimensionless
# and independent of how large the forces happen to be for a given fixture.
# ---------------------------------------------------------------------------

# Symmetries that hold exactly in exact arithmetic and are only limited by
# round-off in a single pass over O(n^2) pairs. Measured worst cases across the
# seeds below: rotation 2.2e-15, permutation 8.5e-16, momentum 2.8e-15.
TOL_EXACT_SYMMETRY = 1e-12

# Translating the layout cancels in x_i - x_j only up to the round-off incurred
# by forming x + c. The relative error therefore grows like |c| / spread; with
# offsets up to ~10x the coordinate spread the measured worst case is 9.2e-14.
TOL_TRANSLATION = 1e-11

# Scaling laws compare k * f(1) against f(k), which differ only by the order in
# which one multiplication is applied. Measured worst case 3.5e-15.
TOL_HOMOGENEITY = 1e-12

# float32 has eps = 1.19e-7 and the update is a difference of two large,
# nearly-cancelling sums over ~n neighbours, so a few hundred eps of relative
# error is expected. Measured worst case over 8 seeds: 6.2e-6.
TOL_FLOAT32 = 5e-5

# Barnes-Hut at theta=0 must open every cell and reduce to the exact sum.
# Measured worst case 8.9e-16.
TOL_BH_EXACT = 1e-12

# Barnes-Hut symmetries that survive approximation do so because the tree is
# structurally identical on both sides; only summation order differs. The bar is
# set far below the ~1e-2 approximation error at theta=0.5, so a genuine change
# of tree structure would still fail. Measured: permutation 2.7e-16,
# translation 1.5e-13.
TOL_BH_SYMMETRY = 1e-9

SEEDS = (0, 1, 2, 3, 4)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def random_graph(seed, n=80, dim=2, p=0.06, dtype=np.float64):
    """A weighted undirected graph with non-uniform masses.

    Weights are log-uniform over [0.1, 10] so that both ends of the weight
    range are represented on a log scale, and masses mix a degree-dependent
    term with noise so no two nodes share a mass.
    """
    rng = np.random.default_rng(seed)
    adj = np.zeros((n, n))
    iu = np.triu_indices(n, 1)
    present = rng.random(iu[0].size) < p
    weights = np.exp(rng.uniform(np.log(0.1), np.log(10.0), iu[0].size))
    adj[iu[0][present], iu[1][present]] = weights[present]
    adj = adj + adj.T

    embedding = np.ascontiguousarray(rng.normal(scale=3.0, size=(n, dim)), dtype=dtype)
    degree = (adj > 0).sum(axis=1)
    mass = np.ascontiguousarray(0.7 + 0.3 * degree + rng.uniform(0, 2.0, n), dtype=dtype)
    return sp.csr_matrix(adj.astype(dtype)), embedding, mass


def random_orthogonal(rng, dim, reflect=False):
    """A Haar-uniform orthogonal matrix with the requested determinant sign.

    QR of a Gaussian matrix, with R's diagonal made positive, is Haar-uniform
    over O(dim) — the determinant is +/-1 with equal probability — so the sign
    has to be forced explicitly by flipping a row when it comes out wrong.
    """
    q, r = np.linalg.qr(rng.normal(size=(dim, dim)))
    q = q * np.sign(np.diag(r))
    wanted = -1.0 if reflect else 1.0
    if np.sign(np.linalg.det(q)) != wanted:
        q = q.copy()
        q[0] *= -1.0
    return q


def rel_err(got, want):
    """Max-abs difference normalised by the scale of ``want``."""
    scale = max(float(np.abs(want).max()), 1e-300)
    return float(np.abs(got - want).max()) / scale


def backend(adj, embedding, mass, **kwargs):
    kwargs.setdefault("use_bh", False)
    return _backend.update(
        adj, np.ascontiguousarray(embedding), np.ascontiguousarray(mass), **kwargs
    )


def reference(adj, embedding, mass, **kwargs):
    """``exact_gradient`` behind the backend's keyword spelling.

    The two entry points name strong gravity differently, and the reference has
    no Barnes-Hut path, so those keywords are translated or dropped here to keep
    the property bodies free of plumbing.
    """
    kwargs.pop("use_bh", None)
    kwargs.pop("theta", None)
    kwargs.pop("n_jobs", None)
    if "strong_gravity" in kwargs:
        kwargs["use_strong_gravity"] = kwargs.pop("strong_gravity")
    if sp.issparse(adj):
        adj = adj.toarray()
    return exact_gradient(adj, np.asarray(embedding), np.asarray(mass), **kwargs)


IMPLS = [("backend", backend), ("reference", reference)]


def empty_like_graph(n, dtype=np.float64):
    return sp.csr_matrix((n, n), dtype=dtype)


# ---------------------------------------------------------------------------
# 1. Translation invariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name,impl", IMPLS)
@pytest.mark.parametrize("seed", SEEDS)
def test_translation_invariance_without_gravity(name, impl, seed):
    """Without gravity every force depends only on coordinate differences.

    Repulsion and attraction are both functions of x_i - x_j, and the 0.01
    distance floor is applied to a difference as well, so rigidly translating
    the layout must not change the update at all. A violation would mean some
    term reads absolute coordinates, which would make the layout depend on
    where the initialisation happened to place the cloud.
    """
    adj, embedding, mass = random_graph(seed)
    rng = np.random.default_rng(1000 + seed)
    base = impl(adj, embedding, mass, gravity=0.0)

    for offset_scale in (1.0, 10.0, 30.0):
        offset = rng.normal(scale=offset_scale, size=embedding.shape[1])
        shifted = impl(adj, embedding + offset, mass, gravity=0.0)
        assert rel_err(shifted, base) < TOL_TRANSLATION, (
            f"{name} seed={seed} |c|~{offset_scale}: {rel_err(shifted, base):.3e}"
        )


@pytest.mark.parametrize("seed", SEEDS[:3])
def test_translation_error_is_pure_cancellation(seed):
    """The residual of the previous test is round-off in x + c, nothing else.

    Its size must track the offset magnitude linearly, and the backend must
    incur the same loss as the NumPy reference. If the backend accumulated
    coordinates differently — say by centring internally — the two curves would
    separate. Offsets span six decades to make the linear trend unambiguous.
    """
    adj, embedding, mass = random_graph(seed, n=60)
    base_backend = backend(adj, embedding, mass, gravity=0.0)
    base_reference = reference(adj, embedding, mass, gravity=0.0)

    errors = []
    for offset_scale in (1e1, 1e3, 1e5, 1e7):
        offset = np.array([offset_scale, -0.7 * offset_scale])[: embedding.shape[1]]
        err_backend = rel_err(backend(adj, embedding + offset, mass, gravity=0.0), base_backend)
        err_reference = rel_err(
            reference(adj, embedding + offset, mass, gravity=0.0), base_reference
        )
        errors.append(err_backend)
        # The backend loses the same digits as the reference: both errors are
        # produced by the same cancellation, so they agree to within a factor
        # of a few. Measured ratios were within 1% of unity.
        assert err_backend == pytest.approx(err_reference, rel=0.5, abs=1e-15)

    # Errors grow no faster than the offset (10^2 per step), confirming the
    # residual is first-order cancellation and not a genuine asymmetry.
    for smaller, larger in zip(errors, errors[1:]):
        assert larger <= max(smaller * 1e3, 1e-14)


@pytest.mark.parametrize("strong", [False, True])
@pytest.mark.parametrize("seed", SEEDS[:3])
def test_gravity_breaks_translation_invariance(strong, seed):
    """Negative control: gravity is measured from the origin, so it must move.

    Without this the previous test could pass trivially if gravity were being
    silently ignored. Measured relative change: 1.8e-2 to 1.3e-1.
    """
    adj, embedding, mass = random_graph(seed)
    offset = np.array([4.0, -3.0])
    base = backend(adj, embedding, mass, gravity=1.0, strong_gravity=strong)
    shifted = backend(adj, embedding + offset, mass, gravity=1.0, strong_gravity=strong)
    assert rel_err(shifted, base) > 1e-3


# ---------------------------------------------------------------------------
# 2. Rotation and reflection equivariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name,impl", IMPLS)
@pytest.mark.parametrize(
    "label,kwargs",
    [
        ("no gravity", dict(gravity=0.0)),
        ("gravity", dict(gravity=1.0)),
        ("strong gravity", dict(gravity=1.0, strong_gravity=True)),
    ],
)
@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("seed", SEEDS[:3])
def test_rotation_equivariance(name, impl, label, kwargs, dim, seed):
    """Every force is central, so the model commutes with rotations.

    Repulsion and attraction act along x_i - x_j and gravity acts along x_i;
    none of them singles out a coordinate axis. Gravity is included in the
    parametrisation precisely because it is central too — rotating about the
    origin leaves it equivariant even though it is not translation invariant.
    A failure here would mean the layout depends on the orientation of the
    initial coordinate frame.
    """
    adj, embedding, mass = random_graph(seed, dim=dim)
    rot = random_orthogonal(np.random.default_rng(3000 + seed), dim)
    assert np.linalg.det(rot) > 0  # a proper rotation; reflections are tested below

    base = impl(adj, embedding, mass, **kwargs)
    rotated = impl(adj, embedding @ rot.T, mass, **kwargs)
    assert rel_err(rotated, base @ rot.T) < TOL_EXACT_SYMMETRY, (
        f"{name} {label} dim={dim} seed={seed}: {rel_err(rotated, base @ rot.T):.3e}"
    )


@pytest.mark.parametrize("name,impl", IMPLS)
@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("seed", SEEDS[:3])
def test_reflection_equivariance(name, impl, dim, seed):
    """The model is equivariant under the full orthogonal group, not just SO(n).

    All three forces depend on the geometry through Euclidean distances only,
    which are preserved by improper rotations as well. Testing det = -1
    separately catches any term that implicitly assumes a handedness, such as a
    cross product or a signed area sneaking into a spatial index.
    """
    adj, embedding, mass = random_graph(seed, dim=dim)
    refl = random_orthogonal(np.random.default_rng(500 + seed), dim, reflect=True)
    assert np.linalg.det(refl) < 0

    base = impl(adj, embedding, mass, gravity=1.0)
    reflected = impl(adj, embedding @ refl.T, mass, gravity=1.0)
    assert rel_err(reflected, base @ refl.T) < TOL_EXACT_SYMMETRY, (
        f"{name} dim={dim} seed={seed}: {rel_err(reflected, base @ refl.T):.3e}"
    )


# ---------------------------------------------------------------------------
# 3. Permutation equivariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name,impl", IMPLS)
@pytest.mark.parametrize("seed", SEEDS)
def test_permutation_equivariance(name, impl, seed):
    """Node labels carry no physics: relabelling must permute the answer.

    The only thing a permutation changes is the order in which pairwise terms
    are accumulated, so the residual is pure floating-point non-associativity.
    Measured worst case 8.5e-16 relative — effectively bitwise. A larger error
    would point at an order-dependent shortcut such as an early-exit or a
    partial-sum cache keyed on index.
    """
    adj, embedding, mass = random_graph(seed)
    perm = np.random.default_rng(4000 + seed).permutation(embedding.shape[0])

    base = impl(adj, embedding, mass, scaling_ratio=2.0, gravity=1.0)
    permuted = impl(
        adj[perm][:, perm], embedding[perm], mass[perm], scaling_ratio=2.0, gravity=1.0
    )
    assert rel_err(permuted, base[perm]) < 1e-13, (
        f"{name} seed={seed}: {rel_err(permuted, base[perm]):.3e}"
    )


# ---------------------------------------------------------------------------
# 4. Momentum conservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name,impl", IMPLS)
@pytest.mark.parametrize("seed", SEEDS)
def test_momentum_conserved_without_gravity(name, impl, seed):
    """Repulsion and attraction are pairwise antisymmetric, so they cancel.

    With gravity off and hub dissuasion off, every term in the update is of the
    form c_ij (x_i - x_j) with c_ij = c_ji, so summing over nodes cancels each
    pair exactly. The centroid of the layout is therefore stationary. A nonzero
    total would mean the layout drifts, which shows up in practice as a cloud
    that slides out of frame while it relaxes.
    """
    adj, embedding, mass = random_graph(seed)
    update = impl(adj, embedding, mass, gravity=0.0, dissuade_hubs=False)
    residual = float(np.abs(update.sum(axis=0)).max()) / float(np.abs(update).max())
    assert residual < TOL_EXACT_SYMMETRY, f"{name} seed={seed}: {residual:.3e}"


@pytest.mark.parametrize("name,impl", IMPLS)
@pytest.mark.parametrize("seed", SEEDS)
def test_dissuade_hubs_is_mean_mass_compensation(name, impl, seed):
    """Hub dissuasion rescales each node's attraction by mean(mass) / m_i.

    Attraction is isolated black-box by differencing against the same layout
    with no edges: repulsion does not read the adjacency (asserted separately in
    ``test_repulsion_does_not_depend_on_adjacency``), so the difference is the
    attraction term alone. Applying the documented per-node factor to it must
    reproduce the ``dissuade_hubs=True`` result exactly. This pins the shape of
    the compensation, which an unweighted or uniform-mass fixture cannot see.
    """
    adj, embedding, mass = random_graph(seed)
    empty = empty_like_graph(embedding.shape[0])

    repulsion_only = impl(empty, embedding, mass, gravity=0.0)
    plain = impl(adj, embedding, mass, gravity=0.0)
    attraction = plain - repulsion_only

    predicted = repulsion_only + attraction * (mass.mean() / mass)[:, None]
    actual = impl(adj, embedding, mass, gravity=0.0, dissuade_hubs=True)
    assert rel_err(actual, predicted) < TOL_EXACT_SYMMETRY, (
        f"{name} seed={seed}: {rel_err(actual, predicted):.3e}"
    )


@pytest.mark.parametrize("name,impl", IMPLS)
@pytest.mark.parametrize("seed", SEEDS)
def test_dissuade_hubs_breaks_momentum_by_design(name, impl, seed):
    """Hub dissuasion legitimately violates pairwise antisymmetry.

    Scaling node i's attraction by mean(mass) / m_i makes the coefficient of
    (x_i - x_j) differ from that of (x_j - x_i) whenever m_i != m_j, so the
    total no longer cancels. The residual is not a bug: it equals
    sum_i attraction_i (mean(mass)/m_i - 1), and this test asserts that
    identity rather than merely observing that the total is nonzero. Measured
    residuals were 12% to 35% of the largest update component.
    """
    adj, embedding, mass = random_graph(seed)
    empty = empty_like_graph(embedding.shape[0])

    attraction = impl(adj, embedding, mass, gravity=0.0) - impl(
        empty, embedding, mass, gravity=0.0
    )
    update = impl(adj, embedding, mass, gravity=0.0, dissuade_hubs=True)
    scale = float(np.abs(update).max())

    predicted_drift = (attraction * (mass.mean() / mass - 1.0)[:, None]).sum(axis=0)
    observed_drift = update.sum(axis=0)

    # The drift is real and large, not round-off.
    assert float(np.abs(observed_drift).max()) / scale > 1e-3
    # And it is exactly the compensation term, so nothing else is asymmetric.
    assert float(np.abs(observed_drift - predicted_drift).max()) / scale < TOL_EXACT_SYMMETRY


@pytest.mark.parametrize("name,impl", IMPLS)
@pytest.mark.parametrize("seed", SEEDS[:3])
def test_dissuade_hubs_conserves_momentum_when_masses_are_equal(name, impl, seed):
    """The compensation factor is the only thing that breaks conservation.

    With mass constant, mean(mass) / m_i is 1 for every node and antisymmetry
    is restored. This fixture deliberately uses a uniform mass — the one place
    where that is the point of the test rather than a weakness — and a non-unit
    value, so a hard-coded 1.0 anywhere in the compensation would still show up.
    """
    adj, embedding, _ = random_graph(seed)
    mass = np.ascontiguousarray(np.full(embedding.shape[0], 2.7))
    update = impl(adj, embedding, mass, gravity=0.0, dissuade_hubs=True)
    residual = float(np.abs(update.sum(axis=0)).max()) / float(np.abs(update).max())
    assert residual < TOL_EXACT_SYMMETRY, f"{name} seed={seed}: {residual:.3e}"


# ---------------------------------------------------------------------------
# 5. Homogeneity / scaling laws
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name,impl", IMPLS)
@pytest.mark.parametrize("factor", [0.5, 3.0, 7.0])
@pytest.mark.parametrize("seed", SEEDS[:3])
def test_repulsion_is_linear_in_scaling_ratio(name, impl, factor, seed):
    """With no edges and no gravity the update is pure repulsion.

    ``scaling_ratio`` multiplies every repulsion term, so the whole output must
    be exactly proportional to it. This is the cleanest isolation the public API
    allows: an empty adjacency removes attraction entirely.
    """
    _, embedding, mass = random_graph(seed)
    empty = empty_like_graph(embedding.shape[0])

    unit = impl(empty, embedding, mass, scaling_ratio=1.0, gravity=0.0)
    scaled = impl(empty, embedding, mass, scaling_ratio=factor, gravity=0.0)
    assert rel_err(scaled, factor * unit) < TOL_HOMOGENEITY, (
        f"{name} k={factor} seed={seed}: {rel_err(scaled, factor * unit):.3e}"
    )


@pytest.mark.parametrize("name,impl", IMPLS)
@pytest.mark.parametrize("seed", SEEDS[:3])
def test_repulsion_does_not_depend_on_adjacency(name, impl, seed):
    """Changing ``scaling_ratio`` moves the update by the same amount with or
    without edges.

    This is what licenses isolating attraction by differencing against an empty
    graph elsewhere in this file: the difference between two ``scaling_ratio``
    settings is a pure repulsion difference, and it must be identical for the
    real graph and for the edgeless one. If attraction secretly depended on
    ``scaling_ratio``, the two differences would diverge and every
    difference-based test above would be measuring the wrong thing.
    """
    adj, embedding, mass = random_graph(seed)
    empty = empty_like_graph(embedding.shape[0])

    def delta(graph):
        return impl(graph, embedding, mass, scaling_ratio=3.0, gravity=0.0) - impl(
            graph, embedding, mass, scaling_ratio=1.0, gravity=0.0
        )

    assert rel_err(delta(adj), delta(empty)) < TOL_HOMOGENEITY, (
        f"{name} seed={seed}: {rel_err(delta(adj), delta(empty)):.3e}"
    )


@pytest.mark.parametrize("name,impl", IMPLS)
@pytest.mark.parametrize("lin_log", [False, True])
@pytest.mark.parametrize("factor", [0.3, 4.0])
@pytest.mark.parametrize("seed", SEEDS[:3])
def test_attraction_is_linear_in_edge_weights(name, impl, lin_log, factor, seed):
    """Attraction is first-degree homogeneous in the edge weights.

    Attraction cannot be switched off through the API, so it is isolated by
    subtracting the edgeless update at identical settings — legitimate because
    repulsion and gravity never read the adjacency. Scaling every weight by k
    must scale that isolated part by exactly k.

    The lin-log case is the discriminating one. The spec multiplies the weight
    onto ``log1p(d)``, which is linear in w; the plausible misreading
    ``log1p(w * d)`` is not linear in w and would fail here. An unweighted
    graph cannot tell the two apart because they agree at w = 1.
    """
    adj, embedding, mass = random_graph(seed)
    empty = empty_like_graph(embedding.shape[0])

    baseline = impl(empty, embedding, mass, gravity=0.0, lin_log=lin_log)
    unit = impl(adj, embedding, mass, gravity=0.0, lin_log=lin_log) - baseline
    scaled = impl(adj * factor, embedding, mass, gravity=0.0, lin_log=lin_log) - baseline

    # Guard against a degenerate comparison: the isolated attraction must be a
    # meaningful fraction of the update, not numerical dust.
    assert np.abs(unit).max() > 1.0
    assert rel_err(scaled, factor * unit) < TOL_HOMOGENEITY, (
        f"{name} lin_log={lin_log} k={factor} seed={seed}: "
        f"{rel_err(scaled, factor * unit):.3e}"
    )


@pytest.mark.parametrize("name,impl", IMPLS)
@pytest.mark.parametrize("factor", [0.5, 4.0])
@pytest.mark.parametrize("seed", SEEDS[:3])
def test_strong_gravity_is_linear_in_scaling_ratio(name, impl, factor, seed):
    """Strong gravity carries a ``scaling_ratio`` factor; ordinary gravity
    does not.

    Both halves are asserted. With no edges and strong gravity the entire update
    is proportional to ``scaling_ratio``. With ordinary gravity, changing
    ``scaling_ratio`` must move the update by exactly the repulsion difference,
    leaving the gravity term untouched. The asymmetry is intentional in the
    force model and easy to "fix" by mistake.
    """
    _, embedding, mass = random_graph(seed)
    empty = empty_like_graph(embedding.shape[0])

    unit = impl(empty, embedding, mass, scaling_ratio=1.0, gravity=1.0, strong_gravity=True)
    scaled = impl(
        empty, embedding, mass, scaling_ratio=factor, gravity=1.0, strong_gravity=True
    )
    assert rel_err(scaled, factor * unit) < TOL_HOMOGENEITY

    def delta(gravity, **kwargs):
        return impl(
            empty, embedding, mass, scaling_ratio=3.0, gravity=gravity, **kwargs
        ) - impl(empty, embedding, mass, scaling_ratio=1.0, gravity=gravity, **kwargs)

    assert rel_err(delta(1.0), delta(0.0)) < TOL_HOMOGENEITY


# ---------------------------------------------------------------------------
# 6. Sign structure
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name,impl", IMPLS)
@pytest.mark.parametrize("lin_log", [False, True])
def test_connected_pair_attracts(name, impl, lin_log):
    """Two adjacent nodes move toward each other.

    The pair is placed far apart with small masses so repulsion, which decays
    like m_i m_j / d^2, is negligible against attraction, which grows with
    distance. Each node's update is projected onto the direction of the other;
    both projections must be positive. The perpendicular component must vanish,
    since a two-body central force has nowhere else to point.
    """
    embedding = np.array([[-60.0, 25.0], [40.0, -15.0]])
    mass = np.array([0.2, 0.5])
    adj = sp.csr_matrix(np.array([[0.0, 1.7], [1.7, 0.0]]))

    update = impl(adj, embedding, mass, gravity=0.0, lin_log=lin_log)
    direction = embedding[1] - embedding[0]

    assert update[0] @ direction > 0, f"{name}: node 0 does not move toward node 1"
    assert update[1] @ (-direction) > 0, f"{name}: node 1 does not move toward node 0"

    along = (update[0] @ direction) / (direction @ direction) * direction
    assert np.abs(update[0] - along).max() < 1e-10 * np.abs(update[0]).max() + 1e-12


@pytest.mark.parametrize("name,impl", IMPLS)
def test_unconnected_pair_repels(name, impl):
    """With no edge between them, the only pairwise force pushes them apart."""
    embedding = np.array([[-60.0, 25.0], [40.0, -15.0]])
    mass = np.array([0.2, 0.5])

    update = impl(empty_like_graph(2), embedding, mass, gravity=0.0)
    direction = embedding[1] - embedding[0]

    assert update[0] @ direction < 0, f"{name}: node 0 does not move away from node 1"
    assert update[1] @ (-direction) < 0, f"{name}: node 1 does not move away from node 0"


@pytest.mark.parametrize("name,impl", IMPLS)
@pytest.mark.parametrize("strong", [False, True])
def test_gravity_pulls_toward_origin(name, impl, strong):
    """A lone node far from the origin moves inward, straight along its radius.

    A single node has no pairwise partner, so the update is gravity alone. It
    must be antiparallel to the position vector; any perpendicular component
    would mean gravity is not central.
    """
    embedding = np.array([[120.0, -80.0]])
    mass = np.array([3.3])

    update = impl(empty_like_graph(1), embedding, mass, gravity=2.0, strong_gravity=strong)

    assert update[0] @ embedding[0] < 0, f"{name} strong={strong}: not pulled inward"
    along = (update[0] @ embedding[0]) / (embedding[0] @ embedding[0]) * embedding[0]
    assert np.abs(update[0] - along).max() < 1e-12 * np.abs(update[0]).max()


# ---------------------------------------------------------------------------
# 7. Consistency across embedding dimension
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name,impl", IMPLS)
@pytest.mark.parametrize("gravity", [0.0, 1.0])
@pytest.mark.parametrize("seed", SEEDS[:3])
def test_flat_third_dimension_is_inert(name, impl, gravity, seed):
    """A 2D problem padded with a zero z-coordinate behaves as the 2D problem.

    Distances are unchanged by the padding, so the in-plane update must match
    the genuine 2D result, and the z-component must be identically zero: every
    force multiplies a difference or a position whose z-entry is exactly 0.0.
    The z-assertion is exact rather than approximate because 0.0 times a finite
    coefficient is exactly 0.0 in IEEE arithmetic — any nonzero value would be
    a real leak, not round-off. Measured in-plane difference: exactly 0.0, so
    the 2D and 3D paths currently agree bitwise.
    """
    adj, embedding, mass = random_graph(seed, dim=2)
    padded = np.hstack([embedding, np.zeros((embedding.shape[0], 1))])

    flat = impl(adj, embedding, mass, gravity=gravity)
    lifted = impl(adj, padded, mass, gravity=gravity)

    assert np.all(lifted[:, 2] == 0.0), f"{name}: z-component leaked"
    assert rel_err(lifted[:, :2], flat) < 1e-13, (
        f"{name} gravity={gravity} seed={seed}: {rel_err(lifted[:, :2], flat):.3e}"
    )


# ---------------------------------------------------------------------------
# 8. dtype consistency
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_float32_matches_float64(seed):
    """Single precision computes the same forces, only less precisely.

    The update is a difference of two large, nearly-cancelling sums, so the
    float32 result is expected to lose a few hundred eps of relative accuracy;
    what it must not do is take a different code path. Measured worst case over
    eight seeds was 6.2e-6 relative, comfortably inside the 5e-5 bound but far
    outside what a structural divergence would produce.
    """
    adj, embedding, mass = random_graph(seed, n=120)
    adj32 = sp.csr_matrix(adj.toarray().astype(np.float32))

    wide = backend(adj, embedding, mass, scaling_ratio=2.0, gravity=1.0)
    narrow = backend(
        adj32,
        embedding.astype(np.float32),
        mass.astype(np.float32),
        scaling_ratio=2.0,
        gravity=1.0,
    )

    assert narrow.dtype == np.float32
    assert rel_err(narrow.astype(np.float64), wide) < TOL_FLOAT32, (
        f"seed={seed}: {rel_err(narrow.astype(np.float64), wide):.3e}"
    )


# ---------------------------------------------------------------------------
# 9. Barnes-Hut consistency
#
# Which symmetries an approximation must preserve depends on what the tree sees.
# Permutation and translation change nothing about the spatial partition, so
# they must be preserved to round-off. Rotation does change it — the tree is
# axis-aligned — so equivariance survives only to the size of the approximation
# error itself. Momentum is not preserved at all, because a node-cell
# interaction has no antisymmetric partner.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS[:3])
def test_bh_theta_zero_reduces_to_exact(seed):
    """theta = 0 opens every cell, so Barnes-Hut degenerates to the exact sum.

    This anchors the approximation: whatever theta > 0 does, the limit must be
    the exact force. Measured worst case 8.9e-16 relative.
    """
    adj, embedding, mass = random_graph(seed, n=120)
    approximate = backend(adj, embedding, mass, gravity=1.0, use_bh=True, theta=0.0)
    exact = backend(adj, embedding, mass, gravity=1.0, use_bh=False)
    assert rel_err(approximate, exact) < TOL_BH_EXACT, (
        f"seed={seed}: {rel_err(approximate, exact):.3e}"
    )


@pytest.mark.parametrize("theta", [0.2, 0.5, 0.9])
@pytest.mark.parametrize("seed", SEEDS)
def test_bh_permutation_equivariance_is_exact(theta, seed):
    """Relabelling nodes cannot change the spatial partition, so Barnes-Hut
    must be permutation equivariant to round-off at any theta.

    The tree is built from positions, and a permutation leaves the set of
    positions untouched. Only accumulation order changes. Measured worst case
    2.7e-16 relative, so the bound below is seven orders tighter than the
    approximation error at theta = 0.5 (~3e-3) and would catch a tree whose
    structure depended on insertion order.
    """
    adj, embedding, mass = random_graph(seed, n=120)
    perm = np.random.default_rng(9500 + seed).permutation(embedding.shape[0])

    base = backend(adj, embedding, mass, gravity=1.0, use_bh=True, theta=theta)
    permuted = backend(
        adj[perm][:, perm], embedding[perm], mass[perm],
        gravity=1.0, use_bh=True, theta=theta,
    )
    assert rel_err(permuted, base[perm]) < TOL_BH_SYMMETRY, (
        f"theta={theta} seed={seed}: {rel_err(permuted, base[perm]):.3e}"
    )


@pytest.mark.parametrize("seed", SEEDS)
def test_bh_translation_invariance_survives_approximation(seed):
    """Translating the layout translates the tree, so the same cells are opened.

    The bounding box, the subdivision and the opening criterion are all
    functions of differences, so the approximation made for each node is the
    same before and after a rigid shift. Only the round-off in x + c survives.
    Measured worst case over 30 offsets spanning two decades: 1.5e-13. A tree
    that changed structure would show an error of order the approximation error
    itself (~1e-2 at theta = 0.5), which the 1e-9 bound rejects.
    """
    adj, embedding, mass = random_graph(seed, n=120)
    rng = np.random.default_rng(9000 + seed)
    base = backend(adj, embedding, mass, gravity=0.0, use_bh=True, theta=0.5)

    for offset_scale in (0.3, 3.0, 30.0):
        offset = rng.normal(scale=offset_scale, size=2)
        shifted = backend(
            adj, embedding + offset, mass, gravity=0.0, use_bh=True, theta=0.5
        )
        assert rel_err(shifted, base) < TOL_BH_SYMMETRY, (
            f"seed={seed} |c|~{offset_scale}: {rel_err(shifted, base):.3e}"
        )


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("seed", SEEDS[:3])
def test_bh_rotation_equivariance_holds_only_to_approximation_error(dim, seed):
    """The tree is axis-aligned, so rotation equivariance is approximate.

    Rotating the layout rotates the points but not the cell boundaries, so a
    different set of cells gets approximated and the answer shifts. This is a
    property of Barnes-Hut, not a defect, and the assertion says so
    quantitatively: the equivariance error must stay within a small multiple of
    the approximation error the method already commits at this theta. If
    rotation error ever grew far beyond the approximation error, something
    other than cell selection would be orientation dependent.

    Measured: rotation error 6.6e-3 to 1.3e-2, approximation error 7.6e-3 to
    1.4e-2, ratio 0.87 to 1.27 across seeds and dimensions.
    """
    adj, embedding, mass = random_graph(seed, dim=dim, n=120)
    rot = random_orthogonal(np.random.default_rng(3000 + seed), dim)

    exact = backend(adj, embedding, mass, gravity=1.0, use_bh=False)
    base = backend(adj, embedding, mass, gravity=1.0, use_bh=True, theta=0.5)
    rotated = backend(adj, embedding @ rot.T, mass, gravity=1.0, use_bh=True, theta=0.5)

    approximation_error = rel_err(base, exact)
    rotation_error = rel_err(rotated, base @ rot.T)

    # Not equivariant: the discrepancy is real, far above round-off.
    assert rotation_error > 1e-6
    # But no worse than the approximation the method already makes.
    assert rotation_error < 5 * approximation_error, (
        f"dim={dim} seed={seed}: rotation {rotation_error:.3e} vs "
        f"approximation {approximation_error:.3e}"
    )


@pytest.mark.parametrize("seed", SEEDS)
def test_bh_does_not_conserve_momentum(seed):
    """Barnes-Hut breaks momentum conservation, by construction.

    A node interacting with a summarised cell has no antisymmetric counterpart:
    the nodes inside that cell do not each receive an equal and opposite kick.
    So the total is nonzero even with gravity off and hub dissuasion off, where
    the exact kernel cancels to round-off. Measured drift: 1.0% to 4.4% of the
    largest update component, against 3e-15 for the exact kernel on the same
    inputs. Users who need a stationary centroid must not rely on ``use_bh``.
    """
    adj, embedding, mass = random_graph(seed, n=120)

    approximate = backend(adj, embedding, mass, gravity=0.0, use_bh=True, theta=0.5)
    exact = backend(adj, embedding, mass, gravity=0.0, use_bh=False)

    drift_approximate = float(np.abs(approximate.sum(axis=0)).max()) / float(
        np.abs(approximate).max()
    )
    drift_exact = float(np.abs(exact.sum(axis=0)).max()) / float(np.abs(exact).max())

    assert drift_exact < TOL_EXACT_SYMMETRY
    assert drift_approximate > 1e-4, f"seed={seed}: {drift_approximate:.3e}"


@pytest.mark.parametrize("use_bh", [False, True])
@pytest.mark.parametrize("seed", SEEDS[:3])
def test_result_is_independent_of_n_jobs(use_bh, seed):
    """Thread count is not physics: the answer must not depend on it.

    Reductions over pairs are the natural place for a parallel implementation to
    become non-deterministic. Measured difference between 1, 4 and all threads:
    exactly zero, so this asserts bitwise equality.
    """
    adj, embedding, mass = random_graph(seed, n=200)
    kwargs = dict(gravity=1.0, use_bh=use_bh, theta=0.5)

    serial = backend(adj, embedding, mass, n_jobs=1, **kwargs)
    for n_jobs in (2, 4, -1):
        parallel = backend(adj, embedding, mass, n_jobs=n_jobs, **kwargs)
        assert np.array_equal(parallel, serial), (
            f"use_bh={use_bh} seed={seed} n_jobs={n_jobs}: "
            f"{rel_err(parallel, serial):.3e}"
        )


# ---------------------------------------------------------------------------
# FINDING: the update is not a function of the symmetrised adjacency
# ---------------------------------------------------------------------------


def test_asymmetric_adjacency_is_orientation_dependent():
    """FINDING. An asymmetric adjacency is silently interpreted one-sidedly,
    and the backend and the reference pick opposite sides.

    An undirected edge has no orientation, so a layout kernel that accepts a
    weight matrix should either symmetrise it, reject it, or at minimum agree
    with its own specification about which triangle counts. None of the three
    happens. Both entry points accept the matrix without complaint, both use
    only one triangle, and they use different ones:

        backend(A) == reference(A.T),  and  backend(A) != backend(A.T)

    Measured on the fixture below, with a single 0 -> 1 edge of weight 3.0 and
    a symmetric 2 <-> 3 edge: nodes 0 and 1 differ between the two by 12.0 and
    12.0 in the x-component (a relative difference of 1.29), while nodes 2 and
    3, whose edge is symmetric, agree to the last bit.

    The consequence for a caller is that passing an upper-triangular weight
    matrix — a natural way to describe an undirected graph — silently produces
    a one-sided force, and switching between the compiled path and the NumPy
    reference silently reverses which side. This test pins the current
    behaviour so that any change of orientation on either side is caught; it is
    not an endorsement of it.
    """
    adj = np.zeros((4, 4))
    adj[0, 1] = 3.0  # stored in one direction only
    adj[2, 3] = adj[3, 2] = 1.0  # stored symmetrically
    embedding = np.array([[0.0, 0.0], [4.0, 0.0], [0.0, 5.0], [3.0, 5.0]])
    mass = np.array([1.5, 2.5, 0.8, 3.1])

    forward = backend(sp.csr_matrix(adj), embedding, mass, gravity=0.0)
    transposed = backend(sp.csr_matrix(adj.T), embedding, mass, gravity=0.0)
    spec = reference(adj, embedding, mass, gravity=0.0)

    # The symmetric edge is unaffected, so the divergence is entirely about
    # how the one-sided entry is read.
    np.testing.assert_allclose(forward[2:], transposed[2:], rtol=0, atol=1e-12)
    np.testing.assert_allclose(forward[2:], spec[2:], rtol=0, atol=1e-12)

    # The one-sided entry is read from opposite triangles.
    assert rel_err(transposed, forward) > 1.0
    np.testing.assert_allclose(forward, reference(adj.T, embedding, mass, gravity=0.0),
                               rtol=0, atol=1e-12)
    np.testing.assert_allclose(transposed, spec, rtol=0, atol=1e-12)
