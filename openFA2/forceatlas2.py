"""The ForceAtlas2 graph layout algorithm.

The public surface is the :class:`ForceAtlas2` estimator, the
:class:`FA2Embedding` array it produces, and the :func:`forceatlas2`
convenience wrapper. :func:`exact_gradient` at the bottom of this module is
the frozen NumPy specification of the force model that the compiled backend
is verified against.
"""

import inspect
import logging
import multiprocessing
import warnings
from dataclasses import dataclass
from typing import Union

import numpy as np
import scipy.sparse as sp
from sklearn.base import BaseEstimator

from openFA2 import _backend
from openFA2 import initialization as initialization_scheme
from openFA2 import utils

log = logging.getLogger(__name__)

# Initialize helpful types for type checking
SparseMatrix = Union[sp.csr_matrix, sp.csc_matrix, sp.coo_matrix]
DenseMatrix = Union[np.ndarray]

#: Graphs with fewer nodes than this get the larger default repulsion scaling.
SMALL_GRAPH_THRESHOLD = 100
#: ``negative_gradient_method="auto"`` switches to Barnes-Hut at this size.
BARNES_HUT_THRESHOLD = 10_000
#: The Barnes-Hut tree is only built for embeddings up to this dimensionality.
MAX_BARNES_HUT_COMPONENTS = 8
#: How often a verbose run reports its progress.
PROGRESS_EVERY_ITERS = 50


def _resolve_scaling_ratio(scaling_ratio, n_samples):
    """Pick the repulsion scaling for a graph of ``n_samples`` nodes."""
    if scaling_ratio is not None:
        return scaling_ratio
    return 10.0 if n_samples < SMALL_GRAPH_THRESHOLD else 2.0


def _resolve_negative_gradient_method(method, n_samples, n_components):
    """Map a negative gradient method onto the backend's ``use_bh`` flag."""
    if method == "auto":
        method = "exact" if n_samples < BARNES_HUT_THRESHOLD else "bh"

    if method == "exact":
        return False
    if method == "bh":
        if n_components > MAX_BARNES_HUT_COMPONENTS:
            raise ValueError(
                f"Barnes-Hut supports up to {MAX_BARNES_HUT_COMPONENTS} "
                f"components, but the embedding has {n_components}. Use "
                f"`negative_gradient_method='exact'`."
            )
        return True

    raise ValueError(
        f"Unrecognized negative gradient method `{method}`. Expected one of "
        f"'auto', 'exact', 'bh'."
    )


def _resolve_n_jobs(n_jobs):
    """Resolve a scikit-learn worker count into a positive thread count.

    ``-1`` is every core, ``-2`` every core but one, and so on.
    """
    requested = n_jobs
    n_cores = multiprocessing.cpu_count()

    if n_jobs < 0:
        # -1 means every core, so the count is offset by one before negating
        n_jobs = n_cores + n_jobs + 1

    if n_jobs <= 0:
        log.warning(
            "`n_jobs` received the value %d, which resolves to %d threads on a "
            "machine with %d cores. Defaulting to a single job.",
            requested,
            n_jobs,
            n_cores,
        )
        n_jobs = 1

    return n_jobs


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
        the ``optimizer_state`` it carries is the live one the run is still
        adapting.

    gradient: np.ndarray
        The net force on each node this iteration, the quantity
        :func:`exact_gradient` specifies. The step actually applied is this
        scaled per node by the adaptive speed.

    speed: float
        The global speed each node's step is scaled by.

    speed_efficiency: float
        The damping factor on the speed's response to swinging.

    swinging: float
        The mean mass-weighted swing of the graph -- how much the nodes are
        oscillating rather than travelling.

    traction: float
        The mean mass-weighted traction of the graph -- how much the nodes are
        travelling rather than oscillating.

    """

    iteration: int
    embedding: np.ndarray
    gradient: np.ndarray
    speed: float
    speed_efficiency: float
    swinging: float
    traction: float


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
                "The graph adjacency matrix must be symmetric: openFA2 lays "
                "out undirected graphs. Symmetrize the matrix before passing "
                "it in, e.g. with `adj = (adj + adj.T) / 2`."
            )

    return adj


class OptimizerState:
    """The adaptive speed carried across optimization runs.

    ForceAtlas2 scales each update by a global speed that adapts to the ratio
    between the swinging and traction of the graph. The speed, its efficiency
    factor and the previous update are kept alongside the embedding so a
    resumed optimization picks the adaptation up where it left off.

    """

    def __init__(self, speed=1.0, speed_efficiency=1.0, update=None):
        self.speed = speed
        self.speed_efficiency = speed_efficiency
        self.update = update

    def copy(self):
        return OptimizerState(
            self.speed,
            self.speed_efficiency,
            None if self.update is None else np.copy(self.update),
        )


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
    negative_gradient_method: str = "auto",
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

    negative_gradient_method: str
        One of ``"auto"``, ``"exact"`` or ``"bh"``.

    Raises
    ------
    OptimizationInterrupt
        If a callback returns a truthy value. The exception carries the
        embedding as it stood at the end of that iteration.

    """
    n_samples, n_components = embedding.shape

    # The backend takes plain arrays; this view shares memory with `embedding`,
    # so stepping it steps the caller's array.
    positions = np.asarray(embedding)

    # A non-positive jitter tolerance drives the adaptive speed negative,
    # after which the step scaling takes the square root of a negative value.
    if jitter_tolerance <= 0:
        raise ValueError(
            f"jitter_tolerance must be positive, got {jitter_tolerance}."
        )

    scaling_ratio = _resolve_scaling_ratio(scaling_ratio, n_samples)
    use_bh = _resolve_negative_gradient_method(
        negative_gradient_method, n_samples, n_components
    )
    n_jobs = _resolve_n_jobs(n_jobs)
    callbacks = _handle_callbacks(callbacks)

    # `gradient_descent` also steps plain arrays, which carry no counter.
    tracks_iters = hasattr(embedding, "optimization_iters_")
    initial_iter = getattr(embedding, "optimization_iters_", 0) or 0
    completed_iters = initial_iter

    for callback in callbacks:
        if hasattr(callback, "optimization_about_to_start"):
            callback.optimization_about_to_start()

    speed = state.speed
    speed_efficiency = state.speed_efficiency
    update = state.update
    if update is None:
        update = np.zeros_like(positions)
    elif update.shape != positions.shape:
        raise ValueError(
            f"cannot resume optimization: the stored update has shape "
            f"{update.shape} but the embedding has shape {positions.shape}. "
            f"Slicing an FA2Embedding's columns narrows the layout while its "
            f"optimizer state, masses and parameters still describe the "
            f"original one."
        )

    min_speed_efficiency = 0.05

    # `0.5 * mass` does not change between iterations.
    half_mass = 0.5 * mass

    try:
        with utils.Timer(f"Running {n_iter} ForceAtlas2 iterations...", verbose):
            for iteration in range(n_iter):
                previous_update = update

                update = _backend.update(
                    adj,
                    positions,
                    mass,
                    scaling_ratio=scaling_ratio,
                    dissuade_hubs=dissuade_hubs,
                    gravity=gravity,
                    strong_gravity=use_strong_gravity,
                    lin_log=lin_log,
                    use_bh=use_bh,
                    theta=theta,
                    n_jobs=n_jobs,
                )

                # Both row norms and both mass weightings in one pass over
                # the two force arrays. As NumPy expressions this was six
                # separate passes, and the two norms alone were two thirds of
                # everything the driver did.
                #
                # The sums stay here: the kernel returns the per-node terms, so
                # `np.sum` reduces the same values in the same pairwise order
                # it always did.
                point_swing, swing_term, traction_term = _backend.descent_terms(
                    previous_update, update, mass, half_mass
                )
                global_swinging = np.sum(swing_term) / n_samples
                global_traction = np.sum(traction_term) / n_samples

                optimal_jitter_tol = 0.05 * np.sqrt(n_samples)
                jitter = jitter_tolerance * np.clip(
                    optimal_jitter_tol * global_traction / (n_samples ** 2),
                    a_min=np.sqrt(optimal_jitter_tol),
                    a_max=10,
                )

                # Protective against erratic behavior
                if global_traction > 0 and global_swinging / global_traction > 2.0:
                    if speed_efficiency > min_speed_efficiency:
                        speed_efficiency *= 0.5
                    jitter = max(jitter, jitter_tolerance)

                if global_swinging == 0:
                    target_speed = np.inf
                else:
                    target_speed = (
                        jitter * speed_efficiency * global_traction / global_swinging
                    )

                if global_swinging > jitter * global_traction:
                    if speed_efficiency > min_speed_efficiency:
                        speed_efficiency *= 0.7
                elif speed < 1000:
                    speed_efficiency *= 1.3

                # But the speed shouldn't rise too much too quickly, since it would
                # make the convergence drop dramatically.
                max_rise = 0.5
                speed += min(target_speed - speed, max_rise * speed)

                factor = speed / (1 + np.sqrt(speed * point_swing))

                positions += factor[:, None] * update

                if verbose and (iteration + 1) % PROGRESS_EVERY_ITERS == 0:
                    print(
                        "Iteration %4d, speed: %.4f, swinging/traction: %.4f"
                        % (
                            iteration + 1,
                            speed,
                            global_swinging / global_traction
                            if global_traction > 0
                            else np.inf,
                        )
                    )

                completed_iters = initial_iter + iteration + 1

                if callbacks and (iteration + 1) % callbacks_every_iters == 0:
                    snapshot = embedding.copy()
                    if tracks_iters:
                        snapshot.optimization_iters_ = completed_iters
                    iteration_state = IterationState(
                        iteration=iteration + 1,
                        embedding=snapshot,
                        gradient=np.copy(update),
                        speed=speed,
                        speed_efficiency=speed_efficiency,
                        swinging=global_swinging,
                        traction=global_traction,
                    )
                    # Every callback is given the iteration before any of them
                    # can stop the run.
                    results = [callback(iteration_state) for callback in callbacks]
                    if any(bool(result) for result in results):
                        raise OptimizationInterrupt(embedding)
    finally:
        state.speed = speed
        state.speed_efficiency = speed_efficiency
        state.update = update
        if tracks_iters:
            embedding.optimization_iters_ = completed_iters

    return embedding


class FA2Embedding(np.ndarray):
    """A ForceAtlas2 layout that remembers how to continue optimizing itself.

    An ``(n_samples, n_components)`` array that additionally carries the graph
    it was laid out from, the node masses, the force model parameters and the
    adaptive speed the optimization has reached. Calling :meth:`optimize`
    resumes from that state, so a layout can be run in stages and inspected in
    between.

    Views and slices inherit these attributes so that ordinary NumPy
    operations work, but only the full array is a meaningful optimization
    target: the parameters describe the whole graph, not a subset of it.

    Parameters
    ----------
    embedding: np.ndarray
        The initial node positions. The array is used as-is where possible,
        so callers pass in an array they own.

    adj: sp.csr_matrix
        The symmetric graph adjacency, in the dtype of ``embedding``.

    mass: np.ndarray
        The per-node masses, in the dtype of ``embedding``.

    optimizer_state: OptimizerState
        The adaptive speed to resume from. A fresh state is used by default.

    **gradient_descent_params: dict
        The force model and optimization parameters passed to
        :func:`gradient_descent`.

    Attributes
    ----------
    optimization_iters_: int
        The total number of iterations this embedding has been through,
        accumulated across consecutive :meth:`optimize` calls. See
        :class:`IterationState` for how it relates to the per-call counter.

    """

    def __new__(cls, embedding, adj, mass, optimizer_state=None, **gradient_descent_params):
        obj = np.ascontiguousarray(embedding).view(cls)
        obj.adj = adj
        obj.mass = mass
        obj.optimizer_state = (
            OptimizerState() if optimizer_state is None else optimizer_state
        )
        obj.gradient_descent_params = gradient_descent_params
        obj.optimization_iters_ = 0
        return obj

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self.adj = getattr(obj, "adj", None)
        self.mass = getattr(obj, "mass", None)
        self.optimizer_state = getattr(obj, "optimizer_state", None)
        self.gradient_descent_params = getattr(obj, "gradient_descent_params", {})
        self.optimization_iters_ = getattr(obj, "optimization_iters_", 0)

    # numpy's ndarray pickle state is a tuple of opaque values, so the
    # embedding's own state rides along as a single tagged dict appended to it.
    # The tag lets the schema evolve by bumping `_PICKLE_VERSION` rather than
    # by relying on the tuple's length.
    _PICKLE_SENTINEL = "__openFA2_FA2Embedding__"
    _PICKLE_VERSION = 1

    def __reduce__(self):
        reconstruct, args, state = super().__reduce__()
        payload = {
            "_sentinel": self._PICKLE_SENTINEL,
            "_version": self._PICKLE_VERSION,
            "adj": self.adj,
            "mass": self.mass,
            "optimizer_state": self.optimizer_state,
            "gradient_descent_params": self.gradient_descent_params,
            "optimization_iters_": self.optimization_iters_,
        }
        return reconstruct, args, state + (payload,)

    def __setstate__(self, state):
        if (
            isinstance(state[-1], dict)
            and state[-1].get("_sentinel") == self._PICKLE_SENTINEL
        ):
            payload = state[-1]
            version = payload.get("_version")
            if version != self._PICKLE_VERSION:
                raise ValueError(
                    f"Unsupported FA2Embedding pickle version: {version!r}. "
                    f"This pickle was produced by a newer openFA2."
                )
            self.adj = payload["adj"]
            self.mass = payload["mass"]
            self.optimizer_state = payload["optimizer_state"]
            self.gradient_descent_params = payload["gradient_descent_params"]
            self.optimization_iters_ = payload["optimization_iters_"]
            super().__setstate__(state[:-1])
            return

        # An untagged tuple is a 0.1.0 pickle, written before the graph
        # travelled with the array. The positions survive; nothing resumable
        # does, and `__array_finalize__` does not run on this path.
        self.adj = None
        self.mass = None
        self.optimizer_state = OptimizerState()
        self.gradient_descent_params = {}
        self.optimization_iters_ = 0
        super().__setstate__(state)

    def optimize(self, n_iter, inplace=False, propagate_exception=False, **overrides):
        """Run further ForceAtlas2 iterations on this embedding.

        Parameters
        ----------
        n_iter: int
            The number of iterations to run.

        inplace: bool
            If ``True``, this embedding is stepped and returned. Otherwise a
            copy is optimized, and this embedding is left untouched and still
            resumable from the state it is in now.

        propagate_exception: bool
            Whether an :class:`OptimizationInterrupt` raised by a callback
            reaches the caller. If ``False``, the interrupt is caught and the
            interrupted embedding is returned.

        **overrides: dict
            Force model and optimization parameters that apply to this call
            only; the embedding keeps the parameters it was created with.

        Returns
        -------
        FA2Embedding

        """
        unknown = set(overrides) - set(self.gradient_descent_params)
        if unknown:
            raise TypeError(
                f"Unrecognized optimization parameters: {sorted(unknown)}. "
                f"Expected any of {sorted(self.gradient_descent_params)}."
            )

        params = dict(self.gradient_descent_params)
        params.update(overrides)

        if inplace:
            embedding = self
        else:
            embedding = FA2Embedding(
                np.copy(self),
                self.adj,
                self.mass,
                optimizer_state=self.optimizer_state.copy(),
                **self.gradient_descent_params,
            )
            embedding.optimization_iters_ = self.optimization_iters_

        try:
            gradient_descent(
                embedding=embedding,
                adj=embedding.adj,
                mass=embedding.mass,
                n_iter=n_iter,
                state=embedding.optimizer_state,
                **params,
            )
        except OptimizationInterrupt as ex:
            if propagate_exception:
                raise
            return ex.final_embedding

        return embedding


class ForceAtlas2(BaseEstimator):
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

    negative_gradient_method: str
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
        negative_gradient_method: str = "auto",
        jitter_tolerance: float = 1.0,
        n_iter: int = 100,
        initialization: Union[str, np.ndarray] = "random",
        n_jobs: int = 1,
        callbacks=None,
        callbacks_every_iters: int = 50,
        random_state=None,
        verbose: bool = False,
    ):
        self.n_components = n_components
        self.scaling_ratio = scaling_ratio
        self.dissuade_hubs = dissuade_hubs
        self.gravity = gravity
        self.use_strong_gravity = use_strong_gravity
        self.lin_log = lin_log
        self.theta = theta
        self.negative_gradient_method = negative_gradient_method
        self.jitter_tolerance = jitter_tolerance
        self.n_iter = n_iter

        if isinstance(initialization, np.ndarray):
            _check_initialization_components(initialization, n_components)
        self.initialization = initialization

        self.n_jobs = n_jobs
        self.callbacks = callbacks
        self.callbacks_every_iters = callbacks_every_iters
        self.random_state = random_state
        self.verbose = verbose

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

        # Matching the dtypes here keeps the backend from re-casting the edge
        # weights on every iteration.
        adj = adj.astype(embedding.dtype, copy=False)
        mass = (np.ravel(adj.sum(axis=0)) + 1).astype(embedding.dtype)

        return FA2Embedding(
            embedding,
            adj,
            mass,
            scaling_ratio=self.scaling_ratio,
            dissuade_hubs=self.dissuade_hubs,
            gravity=self.gravity,
            use_strong_gravity=self.use_strong_gravity,
            lin_log=self.lin_log,
            theta=self.theta,
            negative_gradient_method=self.negative_gradient_method,
            jitter_tolerance=self.jitter_tolerance,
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
    negative_gradient_method: str = "auto",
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
        negative_gradient_method=negative_gradient_method,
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
