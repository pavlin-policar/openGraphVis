"""Force models: the rule turning a layout into a force on each node.

A model is the half of a force-directed algorithm that answers *which way
should this node go*. It takes the graph and the current positions and
returns the ``(n, d)`` net force on every node, which an
:mod:`~openGraphVis.optimizers` optimizer then turns into actual movement.

Three models live here, each stated as the coefficient its force multiplies
the displacement ``x_j - x_i`` by, which is one power of `d` below the force's
own magnitude:

============================ ===================== ======================
model                        attraction            repulsion
============================ ===================== ======================
:class:`ForceAtlas2Model`    ``w`` or lin-log      ``s m_i m_j / d^2``
:class:`SpringElectrical`    ``w d / k``           ``strength m_j / d^2``
:class:`NoackModel`          ``w d^(a - 2)``       ``C m_i m_j d^(r - 2)``
============================ ===================== ======================

Fruchterman-Reingold and Yifan Hu are both :class:`SpringElectrical`. Hu
presents his model as Fruchterman and Reingold's with a strength coefficient
`C` added, so the force laws are the same and the algorithms differ in how
`k` and the strength are chosen, in which optimizer drives them, and in
whether they run multilevel. Keeping one model rather than two is not a
shortcut: it is what the papers say, and it means a fix to the kernel cannot
land in one algorithm and miss the other.

:class:`NoackModel` is the family the other two are members of, with the
exponents left open: ForceAtlas2 sits at ``(a, r) = (2, 0)`` and the
spring-electrical pair at ``(3, 0)``. It is a separate model rather than the
implementation of the other two, because a runtime exponent costs a ``powf``
per interaction and gives up the vectorised repulsion, and neither published
algorithm should pay that to reach a formula it already has in closed form.

Each model also carries the ``node_weights`` its algorithm defines, because
the weights are part of the model rather than of the graph: ForceAtlas2 uses
the weighted degree plus one, the spring-electrical algorithms use unit
weights on a flat graph and aggregate counts on a coarsened one, and Noack's
model takes either depending on whether its repulsion is meant to see hubs.


The ``*_exact_forces`` functions at the bottom are the pure-NumPy
specifications the compiled kernels are verified against. They materialise
``(n, n)`` intermediates, so they are correctness references and not fast
paths.
"""

import numpy as np
import scipy.sparse as sp

from openGraphVis import _backend

#: Pairwise distances below this are treated as this, in every kernel that
#: divides by a distance. Matches `Scalar::dist_floor` in the Rust core.
DISTANCE_FLOOR = 0.01


def default_k(n_samples, area=1.0):
    """The spring-electrical natural length, ``C sqrt(area / |V|)`` at ``C = 1``.

    Fruchterman and Reingold's rule, and what networkx uses. Yifan Hu's `K`
    has no universal default -- he notes it only scales the layout -- so it
    is derived the same way.
    """
    return np.sqrt(area / max(n_samples, 1))


class ForceModel:
    """Base class: the force each node feels, given the layout."""

    #: The name the compiled backend knows this model by.
    backend_name = None

    def forces(self, adj, embedding, mass, n_jobs=1):
        """The ``(n, d)`` net force on each node."""
        return _backend.update(
            adj,
            embedding,
            mass,
            model=self.backend_name,
            n_jobs=n_jobs,
            **self.backend_knobs(),
        )

    def knobs(self):
        """The model's parameters, as the constructor's keyword arguments.

        These double as the backend's arguments for every parameter the
        kernels read, which is what makes :meth:`with_overrides` possible.
        """
        raise NotImplementedError

    def backend_knobs(self):
        """The subset of :meth:`knobs` the compiled backend accepts.

        Usually all of them. A parameter that shapes the *masses* rather than
        the force -- Noack's hub repulsion -- never reaches the kernels,
        which are handed the finished masses, and so is dropped here.
        """
        return self.knobs()


    def with_overrides(self, **overrides):
        """A copy of this model with some parameters replaced."""
        unknown = set(overrides) - set(self.knobs())
        if unknown:
            raise TypeError(
                f"{type(self).__name__} has no parameters {sorted(unknown)}."
            )
        return type(self)(**{**self.knobs(), **overrides})

    def node_weights(self, adj):
        """The per-node weights this model's repulsion is scaled by."""
        raise NotImplementedError

    def exact_forces(self, adj, embedding, mass):
        """The same force, computed by the NumPy specification."""
        raise NotImplementedError

    def __repr__(self):
        fields = ", ".join(f"{k}={v!r}" for k, v in sorted(self.knobs().items()))
        return f"{type(self).__name__}({fields})"


class ForceAtlas2Model(ForceModel):
    """ForceAtlas2 (Jacomy et al. 2014).

    See :func:`~openGraphVis.forceatlas2.exact_forces`, which is this model's
    frozen specification.
    """

    backend_name = "fa2"

    def __init__(
        self,
        scaling_ratio=2.0,
        dissuade_hubs=False,
        gravity=1.0,
        strong_gravity=False,
        lin_log=False,
        use_bh=False,
        theta=0.5,
    ):
        self.scaling_ratio = scaling_ratio
        self.dissuade_hubs = dissuade_hubs
        self.gravity = gravity
        self.strong_gravity = strong_gravity
        self.lin_log = lin_log
        self.use_bh = use_bh
        self.theta = theta

    def knobs(self):
        return {
            "scaling_ratio": self.scaling_ratio,
            "dissuade_hubs": self.dissuade_hubs,
            "gravity": self.gravity,
            "strong_gravity": self.strong_gravity,
            "lin_log": self.lin_log,
            "use_bh": self.use_bh,
            "theta": self.theta,
        }

    def node_weights(self, adj):
        """Weighted degree plus one, so an isolated node still repels."""
        return np.ravel(adj.sum(axis=0)) + 1

    def exact_forces(self, adj, embedding, mass):
        from openGraphVis.forceatlas2 import exact_forces

        return exact_forces(
            adj,
            embedding,
            mass,
            scaling_ratio=self.scaling_ratio,
            dissuade_hubs=self.dissuade_hubs,
            gravity=self.gravity,
            strong_gravity=self.strong_gravity,
            lin_log=self.lin_log,
        )


class SpringElectrical(ForceModel):
    """The spring-electrical model of Fruchterman-Reingold and Yifan Hu.

    Every edge pulls with a force of magnitude ``w d^2 / k`` and every pair of
    nodes pushes with ``strength * m_j / d``, which along the unit
    displacement are coefficients of ``w d / k`` and ``strength m_j / d^2``.

    The repulsion carries the weight of the node doing the pushing but not of
    the one being pushed -- Hu writes the force from a group of vertices as
    ``|S| C K^2 / d``, with the receiving vertex's own weight absent. On a
    graph with unit weights this is indistinguishable from ForceAtlas2's
    ``m_i m_j``, which is why the distinction only shows up once coarsening
    starts producing nodes of different weights.

    Parameters
    ----------
    k: float
        The natural spring length: roughly the distance an isolated pair of
        connected nodes settles at, up to the strength coefficient.

    repulsion_strength: float
        ``k**2`` reproduces Fruchterman-Reingold; ``C * k**2`` with
        ``C = 0.2`` reproduces Yifan Hu's default.

    """

    backend_name = "spring_electrical"

    def __init__(self, k=1.0, repulsion_strength=None, use_bh=False, theta=0.5):
        self.k = k
        self.repulsion_strength = k * k if repulsion_strength is None else repulsion_strength
        self.use_bh = use_bh
        self.theta = theta

    def knobs(self):
        return {
            "k": self.k,
            "repulsion_strength": self.repulsion_strength,
            "use_bh": self.use_bh,
            "theta": self.theta,
        }

    def node_weights(self, adj):
        """Unit weights.

        A flat graph has one original vertex per node. A coarsened one does
        not, and the multilevel driver supplies the aggregate counts itself
        rather than deriving them here.
        """
        return np.ones(adj.shape[0])

    def exact_forces(self, adj, embedding, mass):
        return spring_exact_forces(
            adj,
            embedding,
            mass,
            k=self.k,
            repulsion_strength=self.repulsion_strength,
        )


class NoackModel(ForceModel):
    """Noack's ``(a, r)`` energy model (Noack 2007).

    An attraction of magnitude ``w d^a`` along each edge and a repulsion of
    magnitude ``C g_i g_j d^r`` between every pair of nodes, with ``g`` the
    node weight this package calls mass. They are the negative gradient of
    Noack's energy

    ``U(a, r) = sum_E w_ij d_ij^(a+1) / (a+1) - C sum_ij g_i g_j d_ij^(r+1) / (r+1)``,

    reading ``d^0 / 0`` as ``log d``. `a` and `r` are the *force* exponents,
    as in Noack's paper. Stated the way the kernels want them -- as
    coefficients on the displacement -- the forces are ``w d^(a - 1)`` and
    ``C g_i g_j d^(r - 1)``.

    Both of this package's other models are members of the family. ForceAtlas2
    is ``(1, -1)`` with hub-weighted masses, Fruchterman-Reingold and Yifan Hu
    are ``(2, -1)``, and Noack's own LinLog -- linear attraction energy,
    logarithmic repulsion energy -- is ``(0, -1)``. ForceAtlas2's lin-log
    attraction is *not* in the family: ``w log(1 + d) / d`` is not a power of
    the distance, though it approaches the ``a = 0`` coefficient from above as
    the distance grows.

    Two things follow from the energy and are enforced rather than assumed.
    The layout only has a finite equilibrium when ``a > r``, since otherwise
    repulsion dominates attraction at every distance and the graph expands
    without bound; the estimator validates it. And there is no gravity --
    Noack defines none -- so a layout under this model is recentred rather
    than pulled to the origin, exactly as the spring-electrical model is.

    Parameters
    ----------
    a: float
        The attraction's force exponent.

    r: float
        The repulsion's force exponent. Must be below `a`.

    repulsion_strength: float
        The coefficient the repulsion's power is scaled by, Noack's `C`. It
        carries the dimensions of a length to the ``a - r``, which is what
        :class:`~openGraphVis.noack.Noack` uses to set the size of a level.

    hub_repulsion: bool
        Whether ``node_weights`` returns the weighted degree plus one, so that
        well-connected nodes push harder -- Noack's `gamma`, and what
        ForceAtlas2 does -- or unit weights, so that the repulsion sees only
        the geometry. Note that this scales the *repulsion*, where
        ForceAtlas2's ``dissuade_hubs`` divides a node's *attraction* by its
        own mass; the two are different knobs with similar names.

        It never reaches the backend: the kernels are handed finished masses,
        and on a coarsened graph the driver overrides them either way.

    use_bh: bool
        Whether the repulsion is approximated with a Barnes-Hut tree. The
        tree summarises a cell by its summed mass, which stays exact for any
        exponent because the far node's mass enters the coefficient linearly.
        Its opening criterion is calibrated for a repulsion that decays, so
        ``r >= 0`` is outside what the default `theta` was chosen for.

    theta: float
        The Barnes-Hut opening angle.

    """

    backend_name = "noack"

    def __init__(
        self,
        a=0.0,
        r=-1.0,
        repulsion_strength=1.0,
        hub_repulsion=True,
        dist_floor=DISTANCE_FLOOR,
        use_bh=False,
        theta=0.5,
    ):
        self.a = a
        self.r = r
        self.repulsion_strength = repulsion_strength
        self.hub_repulsion = hub_repulsion
        self.dist_floor = dist_floor
        self.use_bh = use_bh
        self.theta = theta

    def knobs(self):
        return {
            "a": self.a,
            "r": self.r,
            "repulsion_strength": self.repulsion_strength,
            "hub_repulsion": self.hub_repulsion,
            "dist_floor": self.dist_floor,
            "use_bh": self.use_bh,
            "theta": self.theta,
        }


    def backend_knobs(self):
        """Everything but the hub flag, which only ever shapes the masses,
        with the exponents handed over as the energy exponents the kernels
        are written in."""
        knobs = self.knobs()
        del knobs["hub_repulsion"]
        knobs["a"] = self.a + 1
        knobs["r"] = self.r + 1
        return knobs

    def node_weights(self, adj):
        """Noack's ``gamma``: weighted degree plus one, or unit weights,
        normalized to a mean of one.

        The plus one is ForceAtlas2's, and is there for the same reason: an
        isolated node has degree zero and would otherwise neither push nor be
        pushed, collapsing onto whatever else sits at the origin.

        The normalization is what makes `repulsion_strength` mean the same
        thing on every graph. The repulsion carries the product of two
        weights, so leaving degrees raw puts the equilibrium spacing a factor
        of the mean degree squared away from where the estimator's `k` says
        it is -- on a graph of mean degree 12, a hundred and fifty times. The
        layout's *shape* survives that, since an equilibrium rescales into
        another equilibrium, but the optimizer's step and its convergence
        tolerance are both absolute multiples of `k`, so a run whose
        equilibrium sits far outside them stops long before reaching it.
        Dividing by the mean leaves the relative weighting -- which is the
        whole content of hub repulsion -- untouched.
        """
        if self.hub_repulsion:
            weights = np.ravel(adj.sum(axis=0)) + 1
            return weights / weights.mean()
        return np.ones(adj.shape[0])


    def exact_forces(self, adj, embedding, mass):
        return noack_exact_forces(
            adj,
            embedding,
            mass,
            a=self.a,
            r=self.r,
            repulsion_strength=self.repulsion_strength,
            dist_floor=self.dist_floor,
        )



def spring_exact_forces(

    adj,
    embedding: np.ndarray,
    mass: np.ndarray,
    k: float = 1.0,
    repulsion_strength: float = None,
) -> np.ndarray:
    """The net spring-electrical force on every node.

    This is the canonical specification of the spring-electrical force model,
    in the sense :func:`~openGraphVis.forceatlas2.exact_forces` is for
    ForceAtlas2: the compiled backend is verified against it and never the
    reverse. It materializes ``(n, n)`` intermediates, so it is a correctness
    reference, not a fast path. Works for any embedding dimensionality.

    Two details worth stating, because both are easy to get backwards:

    * The repulsion is weighted by the mass of the node doing the pushing
      only. A fixture with uniform masses cannot tell that apart from
      ForceAtlas2's product of both masses.
    * The attraction distance is **not** floored, while the repulsion
      distance is. Flooring the attraction would leave two coincident nodes
      attracting each other, which is the one configuration where the
      attraction must vanish.

    """
    if repulsion_strength is None:
        repulsion_strength = k * k
    if sp.issparse(adj):
        adj = adj.toarray()

    # delta[i, j] = x_i - x_j
    delta = embedding[:, np.newaxis, :] - embedding[np.newaxis, :, :]
    dists = np.linalg.norm(delta, axis=-1)

    # Repulsion divides by the distance, so it takes the floor. The sum runs
    # over the first index, so the pushing node is `i` and it is `mass[i]`
    # that scales the force.
    repulsion_dists = np.clip(dists, DISTANCE_FLOOR, None)
    F_rep = repulsion_strength * mass[:, None] / repulsion_dists ** 2
    np.fill_diagonal(F_rep, 0)  # Nodes don't interact with themselves
    F_rep = np.sum(F_rep[:, :, np.newaxis] * delta, axis=0)

    # Attraction is finite at zero distance and is left unfloored. A
    # self-loop contributes a zero delta and so drops out on its own.
    coefs = adj * dists / k
    F_attr = np.sum(coefs[:, :, np.newaxis] * delta, axis=0)

    return F_attr - F_rep


def noack_exact_forces(
    adj,
    embedding: np.ndarray,
    mass: np.ndarray,
    a: float = 0.0,
    r: float = -1.0,
    repulsion_strength: float = 1.0,
    dist_floor: float = DISTANCE_FLOOR,
) -> np.ndarray:

    """The net force on every node under Noack's ``(a, r)`` energy model.

    This is the canonical specification of the model, in the sense
    :func:`~openGraphVis.forceatlas2.exact_forces` is for ForceAtlas2 and
    :func:`spring_exact_forces` for the spring-electrical pair: the compiled
    backend is verified against it and never the reverse. It materializes
    ``(n, n)`` intermediates, so it is a correctness reference, not a fast
    path. Works for any embedding dimensionality.

    Four details worth stating:

    * The repulsion carries the mass of both nodes, Noack's
      ``gamma_i gamma_j``. Whether those masses encode degrees is
      :class:`NoackModel`'s business, not this function's.
    * `a` and `r` are force exponents: an edge pulls with ``w d^a`` and a
      pair pushes with ``C g_i g_j d^r``.
    * The attraction distance is floored only when ``a < 1``, which is
      exactly when the coefficient diverges at zero. Flooring it at or above
      ``a = 1`` would leave two coincident nodes attracting, and ``d ** 0``
      is already ``1`` at zero distance.
    * The repulsion distance is always floored, since ``r < 1`` for every
      exponent that produces a layout. The floor holds the *coefficient* at
      its value a floor apart, so inside it the force falls linearly to
      zero with the displacement.

    """
    if sp.issparse(adj):
        adj = adj.toarray()

    # delta[i, j] = x_i - x_j
    delta = embedding[:, np.newaxis, :] - embedding[np.newaxis, :, :]
    dists = np.linalg.norm(delta, axis=-1)

    # The sum runs over the first index, so the node being pushed is `j` and
    # the product of masses is symmetric in the two.
    repulsion_dists = np.clip(dists, dist_floor, None)
    F_rep = repulsion_strength * np.outer(mass, mass) * repulsion_dists ** (r - 1)

    np.fill_diagonal(F_rep, 0)  # Nodes don't interact with themselves
    F_rep = np.sum(F_rep[:, :, np.newaxis] * delta, axis=0)

    # A self-loop contributes a zero delta and drops out on its own, floored
    # distance or not.
    attraction_dists = np.clip(dists, dist_floor, None) if a < 1 else dists

    coefs = adj * attraction_dists ** (a - 1)
    F_attr = np.sum(coefs[:, :, np.newaxis] * delta, axis=0)

    return F_attr - F_rep
