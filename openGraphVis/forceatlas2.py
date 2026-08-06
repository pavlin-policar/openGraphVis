"""The ForceAtlas2 graph layout algorithm.

The public surface is the :class:`ForceAtlas2` estimator, the
:class:`FA2Embedding` array it produces, and the :func:`forceatlas2`
convenience wrapper. :func:`exact_gradient` at the bottom of this module is
the frozen NumPy specification of the force model that the compiled backend
is verified against.
"""

import inspect
import logging
import warnings
from dataclasses import dataclass, field
from typing import Union

import numpy as np
import scipy.sparse as sp
from sklearn.base import BaseEstimator

from openGraphVis import _base
from openGraphVis import initialization as initialization_scheme
from openGraphVis import utils
from openGraphVis.models import ForceAtlas2Model
from openGraphVis.multilevel import MultilevelMixin
from openGraphVis.optimizers import AdaptiveSpeed

log = logging.getLogger(__name__)

# Initialize helpful types for type checking
SparseMatrix = Union[sp.csr_matrix, sp.csc_matrix, sp.coo_matrix]
DenseMatrix = Union[np.ndarray]

#: Graphs with fewer nodes than this get the larger default repulsion scaling.
SMALL_GRAPH_THRESHOLD = 100
#: Re-exported from `_base`, where every algorithm reads them.
BARNES_HUT_THRESHOLD = _base.BARNES_HUT_THRESHOLD
MAX_BARNES_HUT_COMPONENTS = _base.MAX_BARNES_HUT_COMPONENTS
#: How often a verbose run reports its progress.
PROGRESS_EVERY_ITERS = 50


def _resolve_scaling_ratio(scaling_ratio, n_samples):
    """Pick the repulsion scaling for a graph of ``n_samples`` nodes."""
    if scaling_ratio is not None:
        return scaling_ratio
    return 10.0 if n_samples < SMALL_GRAPH_THRESHOLD else 2.0


#: Historical name; the worker count is resolved for every algorithm now.
_resolve_n_jobs = utils.resolve_n_jobs


class OptimizationInterrupt(InterruptedError):
    """Raised when a callback requests that optimization stop.

    Parameters
    ----------
    final_embedding: FA2Embedding
        The embedding as it stood when the callback asked to stop. The
        optimization is interrupted between iterations, so the embedding is
        a complete layout and can be optimized further.

    """

    def __init__(self, final_embedding):
        super().__init__("The optimization was interrupted by a callback.")
        self.final_embedding = final_embedding


@dataclass
class IterationState:
    """Per-iteration snapshot passed to optimization callbacks.

    Constructed only when a callback fires, and holds copies of the embedding
    and gradient so a callback can retain the state it is handed.

    Attributes
    ----------
    iteration: int
        The 1-based index of the current iteration *within the active*
        :meth:`~FA2Embedding.optimize` *call*. It always runs from 1 to
        ``n_iter`` and resets at the start of each new call, so it is the
        right field for a per-call milestone. For a counter that accumulates
        across consecutive calls -- when plotting a trajectory across several
        optimization stages, say -- read
        ``state.embedding.optimization_iters_`` instead.

    embedding: FA2Embedding
        A snapshot of the layout at the current iteration, carrying its
        current ``optimization_iters_``. The positions are a copy, so
        retaining the snapshot past the callback keeps the layout as it stood;
        the ``optimizer`` it carries is the live one the run is still
        adapting.

    gradient: np.ndarray
        The net force on each node this iteration, the quantity
        :func:`exact_gradient` specifies. The step actually applied is this
        scaled per node by the adaptive speed.

    diagnostics: dict
        Whatever the optimizer driving this run reports each iteration.
        ForceAtlas2's adaptive speed reports ``speed``, ``speed_efficiency``,
        ``swinging`` and ``traction``; Fruchterman-Reingold reports its
        ``temperature``, Yifan Hu its ``step_length`` and ``energy``.

    speed, speed_efficiency, swinging, traction: float
        ForceAtlas2's four diagnostics, read straight out of
        ``diagnostics``. They are ``None`` under any other optimizer, which
        does not report them.

    """

    iteration: int
    embedding: np.ndarray
    gradient: np.ndarray
    diagnostics: dict = field(default_factory=dict)

    @property
    def speed(self):
        """The global speed each node's step is scaled by."""
        return self.diagnostics.get("speed")

    @property
    def speed_efficiency(self):
        """The damping factor on the speed's response to swinging."""
        return self.diagnostics.get("speed_efficiency")

    @property
    def swinging(self):
        """How much the nodes are oscillating rather than travelling."""
        return self.diagnostics.get("swinging")

    @property
    def traction(self):
        """How much the nodes are travelling rather than oscillating."""
        return self.diagnostics.get("traction")


def _adapt_callback(callback):
    """Wrap a user callback so the optimizer can always invoke it as ``c(state)``.

    Old-style two-argument callbacks ``c(iteration, embedding)`` are still
    accepted but emit a FutureWarning at registration time.
    """
    try:
        signature = inspect.signature(callback)
    except (TypeError, ValueError):
        # Builtins and C extensions have no introspectable signature; assume
        # they take the state.
        return callback

    positional = (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    )
    n_required = sum(
        1
        for p in signature.parameters.values()
        if p.kind in positional and p.default is inspect.Parameter.empty
    )
    accepts_var_positional = any(
        p.kind is inspect.Parameter.VAR_POSITIONAL
        for p in signature.parameters.values()
    )

    if n_required == 1 or (n_required == 0 and accepts_var_positional):
        return callback

    if n_required == 2:
        warnings.warn(
            "Callbacks taking (iteration, embedding) are deprecated and will "
            "be removed in a future release. Switch to a single-argument "
            "callback `callback(state: IterationState)` to access the full "
            "per-iteration state (including the gradient, the adaptive speed, "
            "and the swinging/traction ratio).",
            FutureWarning,
            stacklevel=3,
        )

        def wrapped(state, _callback=callback):
            return _callback(state.iteration, state.embedding)

        # Class-based callbacks subclassing `Callback` register this hook, so
        # it has to survive the wrapping.
        if hasattr(callback, "optimization_about_to_start"):
            wrapped.optimization_about_to_start = callback.optimization_about_to_start
        return wrapped

    raise TypeError(
        f"Callback must accept either a single IterationState argument or the "
        f"deprecated (iteration, embedding) signature; got a callable "
        f"requiring {n_required} positional arguments."
    )


def _handle_callbacks(callbacks):
    """Normalize the ``callbacks`` parameter into a list of callables."""
    if callbacks is None:
        return []

    if callable(callbacks):
        callbacks = [callbacks]

    callbacks = list(callbacks)
    for callback in callbacks:
        if not callable(callback):
            raise ValueError(f"Callback `{callback}` is not callable.")

    return [_adapt_callback(callback) for callback in callbacks]


def _check_initialization_components(initialization, n_components):
    """Check that provided starting positions have the expected width."""
    if initialization.shape[1] != n_components:
        raise ValueError(
            f"The provided initialization contains "
            f"{initialization.shape[1]} components, but `n_components` is "
            f"{n_components}."
        )


def _check_adjacency(adj):
    """Validate a graph adjacency matrix and return it in CSR format.

    The force model reduces over the rows of the adjacency, which matches the
    specification's column sums only when the graph is undirected, so an
    asymmetric adjacency is rejected rather than silently laid out.
    """
    if adj.ndim != 2:
        raise ValueError("The graph adjacency matrix must be a 2-dimensional matrix.")
    if adj.shape[0] != adj.shape[1]:
        raise ValueError(
            f"The graph adjacency matrix must be square, but has shape "
            f"{adj.shape}."
        )

    adj = sp.csr_matrix(adj)

    if adj.data.size:
        if not np.all(np.isfinite(adj.data)):
            raise ValueError(
                "The graph adjacency matrix contains non-finite edge weights."
            )
        # A negative weight turns attraction repulsive; downstream, it drives
        # the adaptive speed loop into the square root of a negative swing.
        if adj.data.min() < 0:
            raise ValueError(
                "The graph adjacency matrix contains negative edge weights; "
                "all weights must be non-negative."
            )

    difference = abs(adj - adj.T)
    if difference.nnz > 0:
        scale = max(abs(adj).max(), 1.0)
        if difference.max() > 1e-8 * scale:
            raise ValueError(
                "The graph adjacency matrix must be symmetric: openGraphVis lays "
                "out undirected graphs. Symmetrize the matrix before passing "
                "it in, e.g. with `adj = (adj + adj.T) / 2`."
            )

    return adj


#: The adaptive speed carried across optimization runs.
#:
#: ForceAtlas2's optimizer *is* its resumable state -- the speed, its
#: efficiency factor and the previous update are what a resumed run picks back
#: up -- so the two are one object. See
#: :class:`~openGraphVis.optimizers.AdaptiveSpeed`.
OptimizerState = AdaptiveSpeed


def gradient_descent(
    embedding,
    adj,
    mass,
    n_iter,
    state,
    scaling_ratio: float = None,
    dissuade_hubs: bool = False,
    gravity: float = 1.0,
    use_strong_gravity: bool = False,
    lin_log: bool = False,
    theta: float = 0.5,
    repulsion_method: str = "auto",
    jitter_tolerance: float = 1.0,
    n_jobs: int = 1,
    callbacks=None,
    callbacks_every_iters: int = 50,
    verbose: bool = False,
):
    """Step an embedding through ``n_iter`` ForceAtlas2 iterations in place.

    Parameters
    ----------
    embedding: np.ndarray
        The layout to step, of shape ``(n_samples, n_components)``. It is
        modified in place and is what the callbacks are handed.

    adj: sp.csr_matrix
        The symmetric graph adjacency, in the dtype of ``embedding``.

    mass: np.ndarray
        The per-node masses, in the dtype of ``embedding``.

    n_iter: int
        The number of iterations to run.

    state: OptimizerState
        The adaptive speed to resume from. It is updated in place, including
        when the run is interrupted.

    scaling_ratio: float
        The strength of the repulsive force. ``None`` selects a default from
        the size of the graph.

    jitter_tolerance: float
        How much swinging is tolerated before the global speed is reined in.
        Larger values converge faster but more erratically.

    repulsion_method: str
        One of ``"auto"``, ``"exact"`` or ``"bh"``.

    Raises
    ------
    OptimizationInterrupt
        If a callback returns a truthy value. The exception carries the
        embedding as it stood at the end of that iteration.

    """
    n_samples, n_components = embedding.shape

    model = ForceAtlas2Model(
        scaling_ratio=_resolve_scaling_ratio(scaling_ratio, n_samples),
        dissuade_hubs=dissuade_hubs,
        gravity=gravity,
        strong_gravity=use_strong_gravity,
        lin_log=lin_log,
        use_bh=_base.resolve_repulsion_method(
            repulsion_method, n_samples, n_components
        ),
        theta=theta,
    )
    # The optimizer is the resumable state, and the tolerance is part of it:
    # setting it here is what makes a per-call override stick for the rest of
    # the schedule.
    state.jitter_tolerance = jitter_tolerance

    return _base.run_layout(
        embedding=embedding,
        adj=adj,
        mass=mass,
        model=model,
        optimizer=state,
        n_iter=n_iter,
        callbacks=callbacks,
        callbacks_every_iters=callbacks_every_iters,
        n_jobs=n_jobs,
        verbose=verbose,
        label="ForceAtlas2",
    )


class FA2Embedding(_base.LayoutEmbedding):
    """A ForceAtlas2 layout that remembers how to continue optimizing itself.

    An ``(n_samples, n_components)`` array carrying the graph it was laid out
    from, the node masses, the :class:`~openGraphVis.models.ForceAtlas2Model` that
    produced it and the adaptive speed the optimization has reached. Calling
    :meth:`~openGraphVis._base.LayoutEmbedding.optimize` resumes from that state,
    so a layout can be run in stages and inspected in between.

    See :class:`~openGraphVis._base.LayoutEmbedding`, which is where all of the
    behaviour lives; this class exists to give ForceAtlas2 layouts their own
    type and their own name in verbose output.
    """

    _PICKLE_SENTINEL = "__openGraphVis_FA2Embedding__"
    label = "ForceAtlas2"


class ForceAtlas2(MultilevelMixin, BaseEstimator):
    """ForceAtlas2 graph layout.

    Parameters
    ----------
    n_components: int
        The dimension of the embedding space.

    scaling_ratio: float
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

    use_strong_gravity: bool
        Make gravity proportional to the distance from the origin rather than
        constant, producing a far more compact layout.

    lin_log: bool
        Use a logarithmic attraction, which tightens clusters at the cost of
        slower convergence.

    theta: float
        The Barnes-Hut trade-off parameter. Larger values approximate the
        repulsive forces more coarsely and run faster.

    repulsion_method: str
        How the repulsive forces are computed: ``"exact"`` sums over every
        pair of nodes, ``"bh"`` approximates them with a Barnes-Hut tree, and
        ``"auto"`` picks ``"exact"`` below 10,000 nodes and ``"bh"`` above.

    jitter_tolerance: float
        How much swinging is tolerated before the global speed is reined in.
        Larger values converge faster but more erratically.

    n_iter: int
        The number of optimization iterations run by :meth:`fit`.

    initialization: Union[str, np.ndarray]
        The starting positions: one of ``"random"`` or ``"spectral"``, or an
        array with ``n_components`` columns. :meth:`fit` overrides this for a
        single call.

    n_jobs: int
        The number of threads the backend uses. This follows the scikit-learn
        convention, ``-1`` meaning all processors, ``-2`` all but one, etc.

    callbacks: Union[Callable, List[Callable]]
        Called every ``callbacks_every_iters`` iterations with an
        :class:`IterationState` snapshot. A truthy return stops the run. The
        two-argument signature ``callback(iteration, embedding)`` is still
        accepted but emits a ``FutureWarning`` and will be removed in a future
        release.

    callbacks_every_iters: int
        How often the callbacks are invoked.

    random_state: Union[int, np.random.RandomState, np.random.Generator, None]
        Seeds the initialization; the optimization itself is deterministic.

    verbose: bool

    """

    def __init__(
        self,
        n_components: int = 2,
        scaling_ratio: float = None,
        dissuade_hubs: bool = False,
        gravity: float = 1.0,
        use_strong_gravity: bool = False,
        lin_log: bool = False,
        theta: float = 0.5,
        repulsion_method: str = "auto",
        jitter_tolerance: float = 1.0,
        n_iter: int = 100,
        initialization: Union[str, np.ndarray] = "random",
        n_jobs: int = 1,
        callbacks=None,
        callbacks_every_iters: int = 50,
        random_state=None,
        multilevel: bool = False,
        coarsening: str = "matching",
        verbose: bool = False,
    ):
        self.n_components = n_components
        self.scaling_ratio = scaling_ratio
        self.dissuade_hubs = dissuade_hubs
        self.gravity = gravity
        self.use_strong_gravity = use_strong_gravity
        self.lin_log = lin_log
        self.theta = theta
        self.repulsion_method = repulsion_method
        self.jitter_tolerance = jitter_tolerance
        self.n_iter = n_iter

        if isinstance(initialization, np.ndarray):
            _check_initialization_components(initialization, n_components)
        self.initialization = initialization

        self.n_jobs = n_jobs
        self.callbacks = callbacks
        self.callbacks_every_iters = callbacks_every_iters
        self.random_state = random_state
        self.multilevel = multilevel
        self.coarsening = coarsening
        self.verbose = verbose

    layout_class = FA2Embedding
    #: ForceAtlas2 has no natural spring length to grow at coarser levels.
    #: What sets the size of a level here is the balance between gravity,
    #: which pulls towards the origin, and a repulsion carrying the product
    #: of two masses -- and on a coarsened graph the masses are larger,
    #: because they are weighted degrees and coarsening sums edge weights.
    #: A coarse level therefore spreads itself out without being told to.
    level_scale_ratio = 1.0

    def level_scale(self, n_samples):
        """The repulsion scaling, which is the per-level force parameter."""
        return _resolve_scaling_ratio(self.scaling_ratio, n_samples)

    def build_model(self, scaling_ratio, n_samples):
        """The force model at a given level."""
        return ForceAtlas2Model(
            scaling_ratio=scaling_ratio,
            dissuade_hubs=self.dissuade_hubs,
            gravity=self.gravity,
            strong_gravity=self.use_strong_gravity,
            lin_log=self.lin_log,
            use_bh=_base.resolve_repulsion_method(
                self.repulsion_method, n_samples, self.n_components
            ),
            theta=self.theta,
        )

    def build_optimizer(self, scaling_ratio):
        """The step rule for a level laid out from scratch."""
        return AdaptiveSpeed(jitter_tolerance=self.jitter_tolerance)

    def build_refiner(self, scaling_ratio):
        """The step rule for a level inherited from a coarser one.

        The same adaptive speed, which needs no separate conservative
        variant: it starts from rest and scales each node's step down by its
        own swinging, so a layout that is already settled is one it barely
        moves. That is what makes a resumed ForceAtlas2 run continue rather
        than restart, and a refinement level is a resumed run.
        """
        return self.build_optimizer(scaling_ratio)

    def jitter_scale(self, scaling_ratio, embedding, n_fine):
        """Taken from the layout, since there is no spring length to scale.

        The repulsion scaling is a force coefficient rather than a distance,
        so a hundredth of it means nothing here. What the jitter has to be
        small against is the spacing between neighbouring nodes, and the
        coarse layout is the only thing that knows what that is.
        """
        from openGraphVis.multilevel import typical_spacing

        return 0.01 * typical_spacing(embedding, n_fine)

    def level_weights(self, adj, aggregated, model):
        """The weighted degree of the coarse graph, not the aggregate count.

        ForceAtlas2's mass is a property of the graph a node sits in rather
        than a count of what it stands for, so a coarsened level recomputes
        it. Hu's spring-electrical repulsion wants the count, which is what
        the default does.
        """
        return model.node_weights(adj)

    def fit(
        self,
        adj: Union[SparseMatrix, DenseMatrix],
        initialization: Union[str, np.ndarray] = None,
    ) -> FA2Embedding:
        """Lay out a graph.

        Parameters
        ----------
        adj: Union[SparseMatrix, DenseMatrix]
            The symmetric graph adjacency matrix.

        initialization: Optional[Union[str, np.ndarray]]
            One of ``"random"`` or ``"spectral"``, or an array of starting
            positions with ``n_components`` columns. An array is copied, never
            laid out in place. ``None`` uses the scheme the estimator was
            constructed with.

        Returns
        -------
        FA2Embedding
            A fully optimized layout.

        """
        if self.verbose:
            print("-" * 80, repr(self), "-" * 80, sep="\n")

        if self.multilevel:
            from openGraphVis.multilevel import multilevel_layout

            return multilevel_layout(self, adj, initialization=initialization)

        embedding = self.prepare_initial(adj, initialization)

        return embedding.optimize(n_iter=self.n_iter, inplace=True)

    def prepare_initial(
        self,
        adj: Union[SparseMatrix, DenseMatrix],
        initialization: Union[str, np.ndarray] = None,
    ) -> FA2Embedding:
        """Build an unoptimized embedding of a graph.

        The layout is initialized and paired with the graph, the node masses
        and the estimator's parameters, but no iterations are run. Use this to
        drive the optimization yourself, in stages, through
        :meth:`~FA2Embedding.optimize`.

        Parameters
        ----------
        adj: Union[SparseMatrix, DenseMatrix]
            The symmetric graph adjacency matrix.

        initialization: Optional[Union[str, np.ndarray]]
            One of ``"random"`` or ``"spectral"``, or an array of starting
            positions with ``n_components`` columns. ``None`` uses the scheme
            the estimator was constructed with.

        Returns
        -------
        FA2Embedding
            An embedding that has been through no iterations.

        """
        adj = _check_adjacency(adj)

        if initialization is None:
            initialization = self.initialization
        embedding = self._initialize(adj, initialization)

        n_samples = embedding.shape[0]
        # The parameters whose defaults depend on the graph are resolved here,
        # so that the layout carries the values the run will actually use
        # rather than the placeholders.
        model = self.build_model(self.level_scale(n_samples), n_samples)

        # Matching the dtypes here keeps the backend from re-casting the edge
        # weights on every iteration.
        adj = adj.astype(embedding.dtype, copy=False)
        mass = model.node_weights(adj).astype(embedding.dtype)

        return FA2Embedding(
            embedding,
            adj,
            mass,
            model,
            self.build_optimizer(model.scaling_ratio),
            n_jobs=self.n_jobs,
            callbacks=self.callbacks,
            callbacks_every_iters=self.callbacks_every_iters,
            verbose=self.verbose,
        )

    def _initialize(self, adj, initialization):
        """Resolve the ``initialization`` parameter into starting positions."""
        if isinstance(initialization, np.ndarray):
            if initialization.ndim != 2:
                raise ValueError(
                    f"The provided initialization must be a 2-dimensional "
                    f"array, but has {initialization.ndim} dimensions."
                )
            if initialization.shape[0] != adj.shape[0]:
                raise ValueError(
                    f"The provided initialization contains "
                    f"{initialization.shape[0]} points, but the graph has "
                    f"{adj.shape[0]} nodes."
                )
            _check_initialization_components(initialization, self.n_components)
            return np.array(initialization, copy=True, order="C")

        if initialization == "random":
            return initialization_scheme.random(
                adj.shape[0],
                n_components=self.n_components,
                random_state=self.random_state,
                verbose=self.verbose,
            )
        if initialization == "spectral":
            return initialization_scheme.spectral(
                adj,
                n_components=self.n_components,
                random_state=self.random_state,
                verbose=self.verbose,
            )

        raise ValueError(f"Unrecognized initialization scheme `{initialization}`.")


def forceatlas2(
    adj: Union[SparseMatrix, DenseMatrix],
    initialization: Union[str, np.ndarray] = "random",
    *,
    n_components: int = 2,
    scaling_ratio: float = None,
    dissuade_hubs: bool = False,
    gravity: float = 1.0,
    use_strong_gravity: bool = False,
    lin_log: bool = False,
    theta: float = 0.5,
    repulsion_method: str = "auto",
    jitter_tolerance: float = 1.0,
    n_iter: int = 100,
    n_jobs: int = 1,
    callbacks=None,
    callbacks_every_iters: int = 50,
    random_state=None,
    verbose: bool = False,
    init: Union[str, np.ndarray] = None,
) -> FA2Embedding:
    """Lay out a graph with ForceAtlas2.

    A shorthand for constructing a :class:`ForceAtlas2` and calling its
    :meth:`~ForceAtlas2.fit`; see that class for the parameters.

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
    FA2Embedding

    """
    if init is not None:
        warnings.warn(
            "The `init` parameter has been renamed to `initialization` and "
            "will be removed in a future release.",
            FutureWarning,
            stacklevel=2,
        )
        initialization = init

    return ForceAtlas2(
        n_components=n_components,
        scaling_ratio=scaling_ratio,
        dissuade_hubs=dissuade_hubs,
        gravity=gravity,
        use_strong_gravity=use_strong_gravity,
        lin_log=lin_log,
        theta=theta,
        repulsion_method=repulsion_method,
        jitter_tolerance=jitter_tolerance,
        n_iter=n_iter,
        initialization=initialization,
        n_jobs=n_jobs,
        callbacks=callbacks,
        callbacks_every_iters=callbacks_every_iters,
        random_state=random_state,
        verbose=verbose,
    ).fit(adj)


def exact_gradient(
    adj: Union[SparseMatrix, DenseMatrix],
    embedding: np.ndarray,
    mass: np.ndarray,
    scaling_ratio: float = 2,
    dissuade_hubs: bool = False,
    gravity: float = 1,
    use_strong_gravity: bool = False,
    lin_log: bool = False,
    prevent_overlap: bool = False,
    point_sizes: np.ndarray = None,
) -> np.ndarray:
    """Calculate the update step.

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
    if use_strong_gravity:
        F_gravity = scaling_ratio * gravity * mass[:, None] * embedding
    else:
        norms = np.linalg.norm(embedding, axis=1)
        np.clip(norms, 0.01, None, out=norms)
        F_gravity = (gravity * mass / norms)[:, None] * embedding

    return F_attr - F_rep - F_gravity
