"""The ForceAtlas2 graph layout algorithm.

The public surface is the :class:`ForceAtlas2` estimator, the
:class:`FA2Layout` array it produces, and the :func:`forceatlas2`
convenience wrapper. :func:`exact_forces` at the bottom of this module is the
frozen NumPy specification of the force model that the compiled backend is
verified against.
"""

import logging
import warnings
from typing import Union

import numpy as np
import scipy.sparse as sp

from openGraphVis import base
from openGraphVis.models import ForceAtlas2Model
from openGraphVis.multilevel import typical_spacing
from openGraphVis.optimizers import AdaptiveSpeed

log = logging.getLogger(__name__)

# Initialize helpful types for type checking
SparseMatrix = Union[sp.csr_matrix, sp.csc_matrix, sp.coo_matrix]
DenseMatrix = Union[np.ndarray]

#: Graphs with fewer nodes than this get the larger default repulsion scaling.
SMALL_GRAPH_THRESHOLD = 100


def default_scaling_ratio(scaling_ratio, n_samples):
    """Pick the repulsion scaling for a graph of ``n_samples`` nodes."""
    if scaling_ratio is not None:
        return scaling_ratio
    return 10.0 if n_samples < SMALL_GRAPH_THRESHOLD else 2.0


#: The adaptive speed carried across optimization runs.
#:
#: ForceAtlas2's optimizer *is* its resumable state -- the speed, its
#: efficiency factor and the previous update are what a resumed run picks back
#: up -- so the two are one object. See
#: :class:`~openGraphVis.optimizers.AdaptiveSpeed`.
OptimizerState = AdaptiveSpeed


class FA2Layout(base.LayoutEmbedding):
    """A ForceAtlas2 layout that remembers how to continue optimizing itself.

    An ``(n_samples, n_components)`` array carrying the graph it was laid out
    from, the node masses, the :class:`~openGraphVis.models.ForceAtlas2Model`
    that produced it and the adaptive speed the optimization has reached.
    Calling :meth:`~openGraphVis.base.LayoutEmbedding.optimize` resumes from
    that state, so a layout can be run in stages and inspected in between.

    See :class:`~openGraphVis.base.LayoutEmbedding`, which is where all of the
    behaviour lives; this class exists to give ForceAtlas2 layouts their own
    type and their own name in verbose output.
    """

    _PICKLE_SENTINEL = "__openGraphVis_FA2Layout__"
    label = "ForceAtlas2"


class ForceAtlas2(base.LayoutEstimator):
    """ForceAtlas2 graph layout (Jacomy et al., 2014).

    Gephi's default, and the algorithm this package began as. Attraction
    along an edge is proportional to the distance, repulsion between two
    nodes carries the product of both their masses, and gravity holds the
    disconnected parts of a graph together.

    Parameters
    ----------
    n_components: int
        The dimensionality of the layout.

    scaling_ratio: float, optional
        The strength of the repulsive force. ``None`` uses ``2.0`` for graphs
        with at least 100 nodes and ``10.0`` for smaller ones, which keeps
        small graphs from collapsing onto themselves.

    dissuade_hubs: bool
        Compensate the attraction of each node by its mass, which pushes
        highly connected hubs towards the periphery and leaves authorities in
        the center.

    gravity: float
        The strength of the force pulling nodes towards the origin, which
        keeps disconnected components from drifting apart.

    strong_gravity: bool
        Make gravity proportional to the distance from the origin rather than
        constant, producing a far more compact layout.

    lin_log: bool
        Use a logarithmic attraction, which tightens clusters at the cost of
        slower convergence.

    jitter_tolerance: float
        How much swinging the adaptive speed tolerates before it is reined
        in. Larger values converge faster but more erratically. Ignored if
        ``optimizer`` is given.

    repulsion_method: Union[str, NegativeSampler]
        How the repulsive forces are computed: ``"exact"`` sums over every
        pair of nodes, ``"bh"`` approximates them with a Barnes-Hut tree, and
        ``"auto"`` picks between them by graph size. See
        :data:`~openGraphVis.base.BARNES_HUT_THRESHOLD` for where the
        crossover sits and why.
        ``"sampled"`` estimates the repulsion from a few negatives drawn per
        edge, in ``O(|E|)``, and a
        :class:`~openGraphVis.sampling.NegativeSampler` instance chooses how
        they are drawn; see :mod:`openGraphVis.sampling`. ``"auto"`` never
        samples.

    theta: float
        The Barnes-Hut opening angle. Larger values approximate the repulsive
        forces more coarsely and run faster.

    n_iter: int
        The number of optimization iterations run by :meth:`fit`.

    initialization: Union[str, np.ndarray]
        The starting positions: one of ``"random"`` or ``"spectral"``, or an
        array with ``n_components`` columns. :meth:`fit` overrides this for a
        single call.

    random_state: Union[int, np.random.RandomState, np.random.Generator, None]
        Seeds the initialization; the optimization itself is deterministic.

    n_jobs: int
        The number of threads the backend uses, following the scikit-learn
        convention: ``-1`` is every core, ``-2`` every core but one. The
        result is bitwise identical for every value.

    callbacks: Union[Callable, List[Callable]]
        Called every ``callbacks_every_iters`` iterations with an
        :class:`~openGraphVis.callbacks.IterationState` snapshot. A truthy
        return stops the run. The two-argument signature
        ``callback(iteration, embedding)`` is still accepted but emits a
        ``FutureWarning`` and will be removed in a future release.

    callbacks_every_iters: int
        How often the callbacks are invoked, in iterations of the whole run:
        the count carries on across ``optimize`` calls and down a multilevel
        hierarchy.

    optimizer: Optimizer, optional
        The step rule. ``None`` uses
        :class:`~openGraphVis.optimizers.AdaptiveSpeed`, which is what the
        paper specifies. Any optimizer works; the pairing is a default, not a
        requirement.
        Each fit starts from a new copy of it, without the state of any
        earlier run.

    multilevel: bool
        Lay out a coarsened graph and refine downwards rather than laying out
        the graph directly. ForceAtlas2's paper predates the multilevel
        schemes and defines nothing of the sort, which is why this is off by
        default -- but the scheme is model-independent, and on a mesh large
        enough for a single-level run to tangle it is worth having.

    coarsening: str
        Which scheme builds the hierarchy; see
        :mod:`openGraphVis.coarsening`. Ignored unless ``multilevel``.

    verbose: bool

    """

    def __init__(
        self,
        n_components: int = 2,
        scaling_ratio: float = None,
        dissuade_hubs: bool = False,
        gravity: float = 1.0,
        strong_gravity: bool = False,
        lin_log: bool = False,
        jitter_tolerance: float = 1.0,
        repulsion_method="auto",
        theta: float = 0.5,
        n_iter: int = 100,
        initialization: Union[str, np.ndarray] = "random",
        random_state=None,
        n_jobs: int = 1,
        callbacks=None,
        callbacks_every_iters: int = 50,
        optimizer=None,
        multilevel: bool = False,
        coarsening: str = "matching",
        verbose: bool = False,
    ):
        self.n_components = n_components
        self.scaling_ratio = scaling_ratio
        self.dissuade_hubs = dissuade_hubs
        self.gravity = gravity
        self.strong_gravity = strong_gravity
        self.lin_log = lin_log
        self.jitter_tolerance = jitter_tolerance
        self.repulsion_method = repulsion_method
        self.theta = theta
        self.n_iter = n_iter
        self.initialization = initialization
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.callbacks = callbacks
        self.callbacks_every_iters = callbacks_every_iters
        self.optimizer = optimizer
        self.multilevel = multilevel
        self.coarsening = coarsening
        self.verbose = verbose

    layout_class = FA2Layout

    #: ForceAtlas2 has no natural spring length to grow at coarser levels.
    #: What sets the size of a level here is the balance between gravity,
    #: which pulls towards the origin, and a repulsion carrying the product
    #: of two masses -- and on a coarsened graph the masses are larger,
    #: because they are weighted degrees and coarsening sums edge weights.
    #: A coarse level therefore spreads itself out without being told to.
    level_scale_ratio = 1.0

    def level_scale(self, n_samples):
        """The repulsion scaling, which is the per-level force parameter."""
        return default_scaling_ratio(self.scaling_ratio, n_samples)

    def build_model(self, scale, n_samples):
        """The force model at a given repulsion scaling."""
        return ForceAtlas2Model(
            scaling_ratio=scale,
            dissuade_hubs=self.dissuade_hubs,
            gravity=self.gravity,
            strong_gravity=self.strong_gravity,
            lin_log=self.lin_log,
            **self._repulsion(n_samples),
            theta=self.theta,
        )

    def build_optimizer(self, scale):
        """The step rule for a level laid out from scratch."""
        if self.optimizer is not None:
            return self._own_optimizer()
        return AdaptiveSpeed(jitter_tolerance=self.jitter_tolerance)

    def build_refiner(self, scale):
        """The step rule for a level inherited from a coarser one.

        The same adaptive speed, which needs no separate conservative
        variant: it starts from rest and scales each node's step down by its
        own swinging, so a layout that is already settled is one it barely
        moves. That is what makes a resumed ForceAtlas2 run continue rather
        than restart, and a refinement level is a resumed run.
        """
        return self.build_optimizer(scale)

    def jitter_scale(self, scale, embedding, n_fine):
        """Taken from the layout, since there is no spring length to scale.

        The repulsion scaling is a force coefficient rather than a distance,
        so a hundredth of it means nothing here. What the jitter has to be
        small against is the spacing between neighbouring nodes, and the
        coarse layout is the only thing that knows what that is.
        """
        return 0.01 * typical_spacing(embedding, n_fine)

    def level_weights(self, adj, aggregated, model):
        """The weighted degree of the coarse graph, not the aggregate count.

        ForceAtlas2's mass is a property of the graph a node sits in rather
        than a count of what it stands for, so a coarsened level recomputes
        it. Hu's spring-electrical repulsion wants the count, which is what
        the default does.
        """
        return model.node_weights(adj)


def forceatlas2(adj, initialization="random", *, init=None, **kwargs):
    """Lay out a graph with ForceAtlas2.

    A shorthand for constructing a :class:`ForceAtlas2` and calling its
    :meth:`~openGraphVis.base.LayoutEstimator.fit`; every keyword the
    estimator takes is accepted here.

    Parameters
    ----------
    adj: Union[SparseMatrix, DenseMatrix]
        The symmetric graph adjacency matrix.

    initialization: Union[str, np.ndarray]
        One of ``"random"`` or ``"spectral"``, or an array of starting
        positions with ``n_components`` columns.

    init: Union[str, np.ndarray]
        Deprecated alias for ``initialization``.

    Returns
    -------
    FA2Layout

    """
    if init is not None:
        warnings.warn(
            "The `init` parameter has been renamed to `initialization` and "
            "will be removed in a future release.",
            FutureWarning,
            stacklevel=2,
        )
        initialization = init

    return ForceAtlas2(**kwargs).fit(adj, initialization=initialization)


def exact_forces(
    adj: Union[SparseMatrix, DenseMatrix],
    embedding: np.ndarray,
    mass: np.ndarray,
    scaling_ratio: float = 2,
    dissuade_hubs: bool = False,
    gravity: float = 1,
    strong_gravity: bool = False,
    lin_log: bool = False,
    prevent_overlap: bool = False,
    point_sizes: np.ndarray = None,
) -> np.ndarray:
    """The net force on every node.

    This is the canonical specification of the force model: the compiled
    backend is verified against it. It materializes (n, n) intermediates,
    so it is a correctness reference, not a fast path. Works for any
    embedding dimensionality.
    """
    if sp.issparse(adj):
        adj = adj.toarray()

    # delta[i, j] = x_i - x_j
    delta = embedding[:, np.newaxis, :] - embedding[np.newaxis, :, :]
    dists = np.linalg.norm(delta, axis=-1)
    if prevent_overlap:
        if point_sizes is None:
            raise ValueError(
                "If `prevent_overlap=True`, then `point_sizes` must be specified."
            )
        dists = dists - point_sizes - point_sizes[:, None]
        overlap_mask = dists < 0
    else:
        overlap_mask = np.zeros((embedding.shape[0],) * 2, dtype=bool)
    np.clip(dists, 0.01, None, out=dists)

    # Repulsive forces
    F_rep = np.where(
        overlap_mask,
        100 * scaling_ratio * mass * mass[:, None],
        scaling_ratio * mass * mass[:, None] / dists ** 2,
    )
    np.fill_diagonal(F_rep, 0)  # Nodes don't interact with themseleves
    F_rep = np.sum(F_rep[:, :, np.newaxis] * delta, axis=0)

    # Attractive forces. In lin-log mode the edge weight multiplies
    # log(1 + d), not the distance inside the logarithm.
    if lin_log:
        coefs = adj * (np.log1p(dists) / dists)
    else:
        coefs = adj
    # If points overlapping, their attraction is zero
    coefs = np.where(overlap_mask, 0, coefs)
    F_attr = np.sum(coefs[:, :, np.newaxis] * delta, axis=0)
    if dissuade_hubs:
        # Attraction is compensated by the mean mass so that dissuading hubs
        # rescales the attraction/repulsion balance rather than weakening
        # attraction outright.
        F_attr = F_attr * (np.mean(mass) / mass[:, None])

    # Gravitational forces. Strong gravity is scaled by `scaling_ratio` and
    # normal gravity is not; the asymmetry is intentional.
    if strong_gravity:
        F_gravity = scaling_ratio * gravity * mass[:, None] * embedding
    else:
        norms = np.linalg.norm(embedding, axis=1)
        np.clip(norms, 0.01, None, out=norms)
        F_gravity = (gravity * mass / norms)[:, None] * embedding

    return F_attr - F_rep - F_gravity
