"""Deliberately defective update steps, for measuring what the suite detects.

Each mutant carries exactly one defect in the ForceAtlas2 force model,
transcribed from ``openGraphVis.forceatlas2.exact_forces`` minus the
``prevent_overlap`` branch, which the backend seam does not expose.
Substituted for the compiled backend, a mutant that leaves the test suite
green marks a formula the suite does not constrain.

How the defect is delivered
---------------------------
A mutant returns ``real_backend(...) + (mutant_forces - faithful_forces)``.
The two force evaluations differ only in the defect, so the difference is the
defect's exact contribution and the returned value is the defective one.

Routing through the real backend buys three things a standalone
reimplementation cannot: the extension's argument validation (dtype,
contiguity and shape rules, which the suite pins separately from the
arithmetic), its Barnes-Hut approximation error, and bit-identical output
when the defect is null. The cost is that the compiled kernel still runs, so
a mutant proves nothing about which code path produced a number -- only about
whether the suite notices the number being wrong.
"""

import numpy as np
import scipy.sparse as sp

#: Below this separation the reference floors the pairwise distance.
DISTANCE_CLAMP = 0.01


def _densify(adj, dtype):
    if sp.issparse(adj):
        adj = adj.toarray()
    return np.asarray(adj, dtype=dtype)


def _pairwise(embedding, clamp=DISTANCE_CLAMP):
    """Displacements ``x_i - x_j`` and their floored norms."""
    delta = embedding[:, np.newaxis, :] - embedding[np.newaxis, :, :]
    dists = np.linalg.norm(delta, axis=-1)
    if clamp > 0:
        np.clip(dists, clamp, None, out=dists)
    else:
        # The self-pair distance is zero and, unfloored, nothing keeps it
        # finite. It cancels out of every force, so a placeholder keeps the
        # arithmetic defined without touching a pair the model sums over.
        np.fill_diagonal(dists, 1)
    return delta, dists


def _forces(*args, **kwargs):
    """The force model, with floating point complaints silenced.

    An unfloored distance can divide by a denormal, and a kill has to be
    attributable to a wrong number rather than to a warning the suite happens
    to promote into an error.
    """
    with np.errstate(all="ignore"):
        return _forces_impl(*args, **kwargs)


def _forces_impl(
    adj,
    embedding,
    mass,
    scaling_ratio,
    dissuade_hubs,
    gravity,
    strong_gravity,
    lin_log,
    *,
    clamp=DISTANCE_CLAMP,
    lin_log_inside=False,
    hub_mean_compensation=True,
    strong_gravity_scaled=True,
    repulsion_unit_mass=False,
    gravity_sign=-1,
    attraction_transposed=False,
):
    dtype = embedding.dtype
    adj = _densify(adj, dtype)
    mass = np.asarray(mass, dtype=dtype)

    delta, dists = _pairwise(embedding, clamp=clamp)

    # Repulsive forces
    if repulsion_unit_mass:
        pair_mass = np.ones_like(dists)
    else:
        pair_mass = mass * mass[:, None]
    F_rep = scaling_ratio * pair_mass / dists ** 2
    np.fill_diagonal(F_rep, 0)
    F_rep = np.sum(F_rep[:, :, np.newaxis] * delta, axis=0)

    # Attractive forces
    if lin_log:
        if lin_log_inside:
            coefs = np.log1p(adj * dists) / dists
        else:
            coefs = adj * (np.log1p(dists) / dists)
    else:
        coefs = adj
    if attraction_transposed:
        coefs = coefs.T
    F_attr = np.sum(coefs[:, :, np.newaxis] * delta, axis=0)
    if dissuade_hubs:
        if hub_mean_compensation:
            F_attr = F_attr * (np.mean(mass) / mass[:, None])
        else:
            F_attr = F_attr / mass[:, None]

    # Gravitational forces
    if strong_gravity:
        strength = scaling_ratio if strong_gravity_scaled else 1
        F_gravity = strength * gravity * mass[:, None] * embedding
    else:
        norms = np.linalg.norm(embedding, axis=1)
        np.clip(norms, DISTANCE_CLAMP, None, out=norms)
        F_gravity = (gravity * mass / norms)[:, None] * embedding

    return F_attr - F_rep + gravity_sign * F_gravity


def _make_update(real_update, bh_only=False, **defect):
    """Wrap a defect into a drop-in replacement for ``_backend.update``."""

    def update(
        adj,
        embedding,
        mass,
        scaling_ratio=2.0,
        dissuade_hubs=False,
        gravity=1.0,
        strong_gravity=False,
        lin_log=False,
        use_bh=False,
        theta=0.5,
        n_jobs=1,
        model="fa2",
        sampler=None,
        **other,
    ):
        faithful = real_update(
            adj,
            embedding,
            mass,
            scaling_ratio=scaling_ratio,
            dissuade_hubs=dissuade_hubs,
            gravity=gravity,
            strong_gravity=strong_gravity,
            lin_log=lin_log,
            use_bh=use_bh,
            theta=theta,
            n_jobs=n_jobs,
            model=model,
            sampler=sampler,
            **other,
        )
        # The defects transcribe ForceAtlas2's full field: any other model, and
        # any sampled estimate, goes through untouched.
        if model != "fa2" or sampler is not None:
            return faithful
        if not defect or (bh_only and not use_bh):
            return faithful

        args = (
            adj,
            embedding,
            mass,
            scaling_ratio,
            dissuade_hubs,
            gravity,
            strong_gravity,
            lin_log,
        )
        contribution = _forces(*args, **defect) - _forces(*args)
        return faithful + contribution.astype(faithful.dtype)

    return update


def _make_coarsened_tree(real_update, decimals=3):
    """A Barnes-Hut path whose geometry is built from coarsened positions.

    The tree's own approximation error is kept and the coarsening is layered
    on top, so the mutant is a plausibly-wrong tree rather than a suspiciously
    exact one: a test that pins Barnes-Hut against exact repulsion loosely
    enough to tolerate ``theta`` still passes.
    """

    def update(
        adj,
        embedding,
        mass,
        scaling_ratio=2.0,
        dissuade_hubs=False,
        gravity=1.0,
        strong_gravity=False,
        lin_log=False,
        use_bh=False,
        theta=0.5,
        n_jobs=1,
        model="fa2",
        sampler=None,
        **other,
    ):
        faithful = real_update(
            adj,
            embedding,
            mass,
            scaling_ratio=scaling_ratio,
            dissuade_hubs=dissuade_hubs,
            gravity=gravity,
            strong_gravity=strong_gravity,
            lin_log=lin_log,
            use_bh=use_bh,
            theta=theta,
            n_jobs=n_jobs,
            model=model,
            sampler=sampler,
            **other,
        )
        # The defects transcribe ForceAtlas2's full field: any other model, and
        # any sampled estimate, goes through untouched.
        if model != "fa2" or sampler is not None:
            return faithful
        if not use_bh:
            return faithful

        tail = (mass, scaling_ratio, dissuade_hubs, gravity, strong_gravity,
                lin_log)
        coarse = np.ascontiguousarray(
            np.round(embedding, decimals), dtype=embedding.dtype
        )
        contribution = _forces(adj, coarse, *tail) - _forces(adj, embedding, *tail)
        return faithful + contribution.astype(faithful.dtype)

    return update


#: name -> (factory, one-line description of the defect)
MUTANTS = {
    "control": (
        lambda real: _make_update(real),
        "no defect; measures the harness against the real backend",
    ),
    "lin_log_inside": (
        lambda real: _make_update(real, lin_log_inside=True),
        "lin-log uses log1p(w*d)/d instead of w*log1p(d)/d",
    ),
    "hubs_no_mean": (
        lambda real: _make_update(real, hub_mean_compensation=False),
        "dissuade_hubs divides attraction by mass without the mean(mass) factor",
    ),
    "strong_gravity_unscaled": (
        lambda real: _make_update(real, strong_gravity_scaled=False),
        "strong gravity drops the scaling_ratio factor",
    ),
    "no_distance_clamp": (
        lambda real: _make_update(real, clamp=0.0),
        "pairwise distances are not floored at 0.01",
    ),
    "repulsion_unit_mass": (
        lambda real: _make_update(real, repulsion_unit_mass=True),
        "repulsion treats every mass as 1.0; attraction and gravity keep true masses",
    ),
    "bh_coarsened_tree": (
        lambda real: _make_coarsened_tree(real),
        "Barnes-Hut builds its geometry from positions rounded to 3 decimals",
    ),
    "gravity_sign_flip": (
        lambda real: _make_update(real, gravity_sign=+1),
        "gravity pushes outward instead of pulling inward",
    ),
    "attraction_transposed": (
        lambda real: _make_update(real, attraction_transposed=True),
        "attraction reduces over the transposed adjacency (expected to survive: "
        "the public API rejects asymmetric adjacencies)",
    ),
}
