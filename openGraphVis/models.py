"""Force models: the rule turning a layout into a force on each node.

A model is the half of a force-directed algorithm that answers *which way
should this node go*. It takes the graph and the current positions and
returns the ``(n, d)`` net force on every node, which an
:mod:`~openGraphVis.optimizers` optimizer then turns into actual movement.

Two models live here:

============================ ===================== ======================
model                        attraction            repulsion
============================ ===================== ======================
:class:`ForceAtlas2Model`    ``w`` or lin-log      ``s m_i m_j / d^2``
:class:`SpringElectrical`    ``w d / k``           ``strength m_j / d^2``
============================ ===================== ======================

Fruchterman-Reingold and Yifan Hu are both :class:`SpringElectrical`. Hu
presents his model as Fruchterman and Reingold's with a strength coefficient
`C` added, so the force laws are the same and the algorithms differ in how
`k` and the strength are chosen, in which optimizer drives them, and in
whether they run multilevel. Keeping one model rather than two is not a
shortcut: it is what the papers say, and it means a fix to the kernel cannot
land in one algorithm and miss the other.

Each model also carries the ``node_weights`` its algorithm defines, because
the weights are part of the model rather than of the graph: ForceAtlas2 uses
the weighted degree plus one, and the spring-electrical algorithms use unit
weights on a flat graph and aggregate counts on a coarsened one.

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
            adj, embedding, mass, model=self.backend_name, n_jobs=n_jobs, **self.knobs()
        )

    def knobs(self):
        """The model's parameters, as the backend's keyword arguments.

        These double as the constructor's arguments, which is what makes
        :meth:`with_overrides` possible.
        """
        raise NotImplementedError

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
