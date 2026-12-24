"""Machinery every layout algorithm shares.

What differs between the algorithms in this package is the force model and
the optimizer. Everything around those -- validating the graph, resolving an
initialization, running the iteration loop, carrying enough state on the
result that optimization can be resumed, firing callbacks, surviving a
pickle -- is the same work, and it lives here so that adding an algorithm
means adding a model, an optimizer and a set of defaults rather than another
copy of the driver.

Three things live here. :class:`LayoutEstimator` is the base every algorithm
subclasses, and holds everything about running one that is not the algorithm
itself. :class:`LayoutEmbedding` is the array they return, which remembers
enough to keep optimizing. :func:`run_layout` is the loop in between.
"""

import copy
import numbers

import numpy as np
import scipy.sparse as sp
from sklearn.base import BaseEstimator

from openGraphVis import initialization as initialization_scheme
from openGraphVis import sampling, utils
from openGraphVis.callbacks import (
    IterationState,
    OptimizationInterrupt,
    handle_callbacks,
    resolve_stop_signal,
)

#: How often a verbose run reports its progress.
PROGRESS_EVERY_ITERS = 50

#: ``repulsion_method="auto"`` approximates above this many nodes.
#:
#: Measured, not guessed. The exact kernel is O(n^2) and the tree O(n log n),
#: and they cross at roughly 400 nodes on one thread and 700 on all of them;
#: by 10 000 nodes the exact kernel is 10-15x slower. The threshold sits
#: above the crossover with enough margin that the approximation is only
#: taken where it is comfortably winning.
BARNES_HUT_THRESHOLD = 1_000

#: A Barnes-Hut cell splits into up to 2^d children, so the tree is capped.
MAX_BARNES_HUT_COMPONENTS = 8

#: Walshaw's ratio between one multilevel level's spring length and the next.
GAMMA = np.sqrt(7.0 / 4.0)


def resolve_repulsion_method(method, n_samples, n_components):
    """Map a ``repulsion_method`` onto ``"exact"``, ``"bh"`` or ``"sampled"``.

    A :class:`~openGraphVis.sampling.NegativeSampler` instance resolves to
    ``"sampled"``, as the string does. ``"auto"`` never samples: sampling
    changes the force into an estimate of it, which is a choice to make, not
    a default to fall into.
    """
    if isinstance(method, sampling.NegativeSampler):
        return "sampled"
    if method == "auto":
        method = "bh" if n_samples >= BARNES_HUT_THRESHOLD else "exact"
        if n_components > MAX_BARNES_HUT_COMPONENTS:
            method = "exact"

    if method in ("exact", "sampled"):
        return method
    if method == "bh":
        if n_components > MAX_BARNES_HUT_COMPONENTS:
            raise ValueError(
                f"Barnes-Hut splits a cell into up to 2^d children and is capped at "
                f"{MAX_BARNES_HUT_COMPONENTS} components, but n_components is "
                f"{n_components}. Use repulsion_method='exact' or 'sampled'."
            )
        return method

    raise ValueError(
        f"Unrecognized repulsion_method {method!r}; expected 'auto', 'exact', "
        f"'bh', 'sampled' or a NegativeSampler."
    )


def check_adjacency(adj):
    """Validate a graph and return it as CSR in a float dtype.

    The kernels reduce over adjacency rows and the specifications over
    columns; the two agree only for a symmetric matrix, so an asymmetric one
    is rejected rather than silently laid out as its transpose.
    """
    if adj.ndim != 2:
        raise ValueError(
            f"The graph adjacency matrix must be 2-dimensional, but has "
            f"{adj.ndim} dimensions."
        )
    if adj.shape[0] != adj.shape[1]:
        raise ValueError(
            f"The graph adjacency matrix must be square, but has shape "
            f"{adj.shape}."
        )

    adj = sp.csr_matrix(adj) if not sp.issparse(adj) else adj.tocsr()
    if not np.issubdtype(adj.dtype, np.floating):
        adj = adj.astype(np.float64)

    if adj.data.size:
        if not np.all(np.isfinite(adj.data)):
            raise ValueError(
                "The graph adjacency matrix contains non-finite edge weights."
            )
        # A negative weight turns attraction repulsive; downstream it drives
        # the adaptive speed into the square root of a negative swing, and
        # Yifan Hu's step length into a negative energy.
        if adj.data.min() < 0:
            raise ValueError(
                "The graph adjacency matrix contains negative edge weights; "
                "all weights must be non-negative."
            )

    difference = abs(adj - adj.T)
    if difference.nnz and difference.max() > 1e-8 * max(abs(adj).max(), 1.0):
        raise ValueError(
            "The graph adjacency matrix must be symmetric: openGraphVis lays "
            "out undirected graphs. Symmetrize it before passing it in, e.g. "
            "with `adj = adj.maximum(adj.T)`."
        )
    return adj


def check_iteration_count(name, value):
    """Reject an iteration count or period that is not an integer of at
    least 1, naming the parameter.

    Zero or a negative count would otherwise run nothing and hand back the
    starting layout as if it were a finished one, and a zero period would
    surface as a bare ``ZeroDivisionError`` from the modulo.
    """
    if not isinstance(value, numbers.Integral) or value < 1:
        raise ValueError(
            f"`{name}` must be an integer of at least 1, but got {value!r}."
        )


def layout_dtype(adj):
    """The dtype a graph is laid out in: float32 for a float32 graph, and
    float64 for every other.

    On a graph of a few million nodes the difference is not a rounding
    detail: it is half the memory and roughly twice the kernel throughput.
    Any other floating dtype -- float16, longdouble -- has no kernel, and
    gets float64.
    """
    return np.dtype(np.float32) if adj.dtype == np.float32 else np.dtype(np.float64)


def resolve_initialization(initialization, adj, n_components, random_state, verbose):
    """Turn an initialization name or array into starting coordinates.

    A named scheme is laid out in the graph's dtype; see
    :func:`layout_dtype`. An array is copied rather than laid out in place,
    and keeps its own floating dtype: passing float32 coordinates is how a
    caller asks for a float32 run of a float64 graph.
    """
    if isinstance(initialization, np.ndarray):
        if initialization.ndim != 2:
            raise ValueError(
                f"The provided initialization must be a 2-dimensional array, "
                f"but has {initialization.ndim} dimensions."
            )
        if initialization.shape[0] != adj.shape[0]:
            raise ValueError(
                f"The provided initialization contains "
                f"{initialization.shape[0]} points, but the graph has "
                f"{adj.shape[0]} nodes."
            )
        if initialization.shape[1] != n_components:
            raise ValueError(
                f"The provided initialization contains "
                f"{initialization.shape[1]} components, but `n_components` is "
                f"{n_components}."
            )
        dtype = (
            initialization.dtype
            if np.issubdtype(initialization.dtype, np.floating)
            else np.float64
        )
        return np.array(initialization, dtype=dtype, copy=True, order="C")

    if initialization == "random":
        embedding = initialization_scheme.random(
            adj.shape[0], n_components, random_state=random_state, verbose=verbose
        )
        return np.ascontiguousarray(embedding, dtype=layout_dtype(adj))
    if initialization == "spectral":
        embedding = initialization_scheme.spectral(
            adj, n_components, random_state=random_state, verbose=verbose
        )
        return np.ascontiguousarray(embedding, dtype=layout_dtype(adj))
    raise ValueError(
        f"Unrecognized initialization {initialization!r}; expected 'random', "
        f"'spectral' or an array of starting coordinates."
    )


def run_layout(
    embedding,
    adj,
    mass,
    model,
    optimizer,
    n_iter,
    callbacks=None,
    callbacks_every_iters=50,
    n_jobs=1,
    verbose=False,
    label="layout",
    level=0,
    n_levels=1,
    hierarchy=None,
    notify_start=True,
):
    """Step a layout through ``n_iter`` iterations in place.

    ``embedding`` is a :class:`LayoutEmbedding`: its ``optimization_iters_``
    is where the iteration count resumes from, and is advanced by every
    iteration run, however the run ends.

    The loop is the whole of what a force-directed algorithm does: ask the
    model for the force on every node, hand it to the optimizer, repeat. An
    optimizer that defines a convergence criterion can stop the run early by
    reporting :attr:`~openGraphVis.optimizers.Optimizer.converged`.

    ``level``, ``n_levels`` and ``hierarchy`` describe where this loop sits
    in a multilevel run and are reported to callbacks; the defaults describe
    a single-level one. ``notify_start`` is what keeps
    ``optimization_about_to_start`` firing once per multilevel fit rather
    than once per level: the driver fires it and the levels do not.

    Callbacks fire whenever the accumulated count reaches a multiple of
    ``callbacks_every_iters``, not the count within this call, so the
    schedule runs on unbroken across ``optimize`` calls and down a
    multilevel hierarchy: a level shorter than the period still fires if it
    crosses a multiple, and splitting a run into several calls fires at the
    same points as running it in one.

    Returns
    -------
    tuple
        The layout, and how many iterations were actually run -- fewer than
        ``n_iter`` if the optimizer converged early.

    Raises
    ------
    ValueError
        If ``n_iter`` or ``callbacks_every_iters`` is not an integer of at
        least 1. Both are checked before the optimizer is prepared and before
        any iteration runs.
    OptimizationInterrupt
        If a callback asks to stop, carrying the
        :class:`~openGraphVis.callbacks.StopSignal` it asked for.

    """
    check_iteration_count("n_iter", n_iter)
    check_iteration_count("callbacks_every_iters", callbacks_every_iters)

    positions = np.asarray(embedding)
    callbacks = handle_callbacks(callbacks)
    n_jobs = utils.resolve_n_jobs(n_jobs)

    initial_iter = embedding.optimization_iters_
    completed_iters = initial_iter

    if notify_start:
        for callback in callbacks:
            if hasattr(callback, "optimization_about_to_start"):
                callback.optimization_about_to_start()

    optimizer.prepare(positions, mass, n_iter)
    model.prepare(n_iter)

    try:
        with utils.Timer(f"Running {n_iter} {label} iterations...", verbose):
            for iteration in range(n_iter):
                forces = model.forces(
                    adj,
                    positions,
                    mass,
                    n_jobs=n_jobs,
                    iteration=initial_iter + iteration,
                    run_iteration=iteration,
                )
                report = optimizer.step(positions, forces)

                if verbose and (iteration + 1) % PROGRESS_EVERY_ITERS == 0:
                    summary = ", ".join(
                        f"{k}: {v:.4g}"
                        for k, v in report.items()
                        if isinstance(v, (int, float))
                    )
                    print(f"Iteration {iteration + 1:4d}, {summary}")

                completed_iters = initial_iter + iteration + 1

                if callbacks and completed_iters % callbacks_every_iters == 0:
                    snapshot = embedding.copy()
                    snapshot.optimization_iters_ = completed_iters
                    state = IterationState(
                        iteration=iteration + 1,
                        embedding=snapshot,
                        forces=np.copy(forces),
                        diagnostics=dict(report),
                        level=level,
                        n_levels=n_levels,
                        hierarchy=hierarchy,
                    )
                    # Every callback is given the iteration before any of them
                    # can stop the run.
                    results = [callback(state) for callback in callbacks]
                    signal = resolve_stop_signal(results)
                    if signal is not None:
                        raise OptimizationInterrupt(embedding, signal)

                if optimizer.converged:
                    if verbose:
                        print(f"Converged after {iteration + 1} iterations.")
                    break
    finally:
        embedding.optimization_iters_ = completed_iters

    return embedding, completed_iters - initial_iter


class LayoutEmbedding(np.ndarray):
    """A layout that remembers how to continue optimizing itself.

    An ``(n_samples, n_components)`` array that additionally carries
    everything needed to run more iterations on it:

    ======================= ===============================================
    attribute               what it holds
    ======================= ===============================================
    ``adj``                 the symmetric graph, CSR in the array's dtype
    ``mass``                the per-node weights the repulsion is scaled by
    ``model``               the force law; see :mod:`openGraphVis.models`
    ``optimizer``           the step rule *and* its state, mid-schedule
    ``params``              callbacks, ``n_jobs``, verbosity
    ``optimization_iters_`` iterations run, accumulated across calls
    ``hierarchy_``          the levels a multilevel fit went through
    ======================= ===============================================

    That split is the whole design: a resumed run picks up the optimizer's
    schedule where it left off rather than restarting it, and swapping the
    model or the optimizer on an existing layout is an attribute assignment.

    :meth:`copy` and :func:`copy.copy` give the new layout its own model,
    optimizer and sampler and share the graph; :func:`copy.deepcopy` copies
    the graph too. Optimizing a copy therefore never moves the original on.

    Views and slices inherit these attributes so that ordinary NumPy
    operations work, but only a whole layout can be optimized: the graph and
    the masses describe every node, in order. What indexing or ``take`` hands
    back, a permutation or a subset, raises from :meth:`optimize`, as does
    anything computed from it. NumPy functions that reorder rows some other
    way, such as ``np.roll``, are not detected.

    All of it survives pickling. ``__array_finalize__`` does not run on the
    unpickling path, so without an explicit payload a restored layout would
    carry positions and nothing else.

    Each algorithm subclasses this to give its layouts their own type and
    their own name in verbose output; the behaviour is all here.
    """

    #: Distinguishes this class's pickle payload from numpy's own opaque
    #: state tuple. Each subclass overrides it, so a payload can never be
    #: read back into the wrong class.
    _PICKLE_SENTINEL = "__openGraphVis_LayoutEmbedding__"
    _PICKLE_VERSION = 3

    #: The instance attributes that travel with the array.
    _CARRIED = (
        "adj",
        "mass",
        "model",
        "optimizer",
        "params",
        "optimization_iters_",
        "hierarchy_",
        "_partial",
    )

    def __new__(cls, embedding, adj, mass, model, optimizer, **params):
        obj = np.ascontiguousarray(embedding).view(cls)
        obj.adj = adj
        obj.mass = mass
        obj.model = model
        obj.optimizer = optimizer
        obj.params = params
        obj.optimization_iters_ = 0
        obj.hierarchy_ = None
        obj._partial = False
        return obj

    def __array_finalize__(self, obj):
        if obj is None:
            return
        for name in self._CARRIED:
            setattr(self, name, getattr(obj, name, None))
        if self.params is None:
            self.params = {}
        if self.optimization_iters_ is None:
            self.optimization_iters_ = 0

    def copy(self, order="C"):
        result = super().copy(order)
        result.model = copy.deepcopy(self.model)
        result.optimizer = None if self.optimizer is None else self.optimizer.copy()
        result.params = dict(self.params)
        return result

    def __copy__(self):
        return self.copy()

    def __deepcopy__(self, memo):
        result = self.copy()
        memo[id(self)] = result
        for name in ("adj", "mass", "hierarchy_"):
            setattr(result, name, copy.deepcopy(getattr(self, name), memo))
        # The run's settings stay shared: a callback may hold an open file.
        return result

    def __getitem__(self, key):
        result = super().__getitem__(key)
        if isinstance(result, LayoutEmbedding) and not (
            # `layout[:]` and `layout[...]` are the whole layout still.
            result.shape == self.shape
            and result.strides == self.strides
            and result.ctypes.data == self.ctypes.data
        ):
            result._partial = True
        return result

    def take(self, *args, **kwargs):
        result = super().take(*args, **kwargs)
        if isinstance(result, LayoutEmbedding):
            result._partial = True
        return result

    def __array_wrap__(self, array, *args):
        # A reduction over every axis is a number, not a layout without axes.
        if array.ndim == 0:
            return array[()]
        return super().__array_wrap__(array, *args)

    def __reduce__(self):
        reconstruct, args, state = super().__reduce__()
        payload = {
            "_sentinel": self._PICKLE_SENTINEL,
            "_version": self._PICKLE_VERSION,
        }
        payload.update({name: getattr(self, name) for name in self._CARRIED})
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
                    f"Unsupported {type(self).__name__} pickle version: "
                    f"{version!r}. This pickle was produced by a newer openGraphVis."
                )
            for name in self._CARRIED:
                setattr(self, name, payload.get(name))
            super().__setstate__(state[:-1])
            return

        raise ValueError(
            f"This pickle does not carry {type(self).__name__} state. It was "
            f"written by a version of openGraphVis that predates the class."
        )

    #: What a verbose run calls this algorithm.
    label = "layout"

    def _split_overrides(self, overrides):
        """Sort per-call overrides by which of the three owners takes them.

        A name is routed to *every* owner that has it, not the first. Yifan
        Hu's ``k`` is genuinely both the model's spring length and the
        optimizer's step scale -- they are one quantity -- so overriding it
        has to reach both or it leaves the two disagreeing.
        """
        model_knobs = (
            {*self.model.knobs(), "repulsion_method", "negative_samples"}
            if self.model is not None
            else set()
        )
        optimizer_knobs = (
            self.optimizer.parameters() if self.optimizer is not None else set()
        )
        run_knobs = set(self.params)

        unknown = set(overrides) - model_knobs - optimizer_knobs - run_knobs
        if unknown:
            known = sorted(model_knobs | optimizer_knobs | run_knobs)
            hint = (
                f" `tol` is read by an optimizer that stops early, and "
                f"{type(self.optimizer).__name__} does not stop early."
                if "tol" in unknown
                else ""
            )
            raise TypeError(
                f"Unrecognized optimization parameters: {sorted(unknown)}. "
                f"Expected any of {known}.{hint}"
            )

        return (
            {k: v for k, v in overrides.items() if k in model_knobs},
            {k: v for k, v in overrides.items() if k in optimizer_knobs},
            {k: v for k, v in overrides.items() if k in run_knobs},
        )

    def _overridden_model(self, overrides):
        """A copy of :attr:`model` under `overrides`, with a
        ``repulsion_method`` turned into the ``use_bh`` and ``sampler`` it
        stands for on this graph."""
        sampler = overrides.get("sampler")
        if not (sampler is None or isinstance(sampler, sampling.NegativeSampler)):
            raise TypeError(
                f"`sampler` must be a NegativeSampler or None, but got "
                f"{sampler!r}. Choose how the repulsion is computed with "
                f"`repulsion_method`."
            )
        if "repulsion_method" not in overrides:
            return self.model.with_overrides(**overrides)

        overrides = dict(overrides)
        method = overrides.pop("repulsion_method")
        if "use_bh" in overrides or "sampler" in overrides:
            raise TypeError(
                "`repulsion_method` sets `use_bh` and `sampler`; pass it or "
                "them, not both."
            )
        resolved = resolve_repulsion_method(method, *self.shape)
        knobs = self.model.knobs()
        sampler = None
        if resolved == "sampled":
            sampler = sampling.resolve_sampler(method)
            if isinstance(method, str):
                if self.model.sampler is not None:
                    sampler = self.model.sampler
                elif "negative_samples" in knobs:
                    sampler.negative_samples = knobs["negative_samples"]
        overrides["sampler"] = sampler
        if "use_bh" in knobs:
            overrides["use_bh"] = resolved == "bh"
        elif resolved == "bh":
            raise ValueError(
                f"{type(self.model).__name__} has no Barnes-Hut repulsion; use "
                f"repulsion_method='exact' or 'sampled'."
            )
        return self.model.with_overrides(**overrides)

    def _mass_under(self, model):
        """The masses a call running ``model`` in place of :attr:`model`
        should use.

        A parameter that only shapes the masses never reaches the kernels,
        which are handed finished masses, so overriding it has to replace
        them for the call or it does nothing. Whether a parameter shapes
        them is read off the weights themselves rather than off a list of
        names: when the two models weight the graph alike, the stored masses
        stand, since they may be ones a caller assigned on purpose.
        """
        new = np.ascontiguousarray(model.node_weights(self.adj), dtype=self.dtype)
        old = np.ascontiguousarray(self.model.node_weights(self.adj), dtype=self.dtype)
        return self.mass if np.array_equal(new, old) else new

    def optimize(self, n_iter, inplace=False, propagate_exception=False, **overrides):
        """Run further iterations on this layout.

        Parameters
        ----------
        n_iter: int
            The number of iterations to run.

        inplace: bool
            If ``True``, this layout is stepped and returned. Otherwise a
            copy is optimized and this one is left untouched, still resumable
            from the state it is in now.

        propagate_exception: bool
            Whether an
            :class:`~openGraphVis.callbacks.OptimizationInterrupt` raised by a
            callback reaches the caller.

        **overrides: dict
            Any of the model's parameters, the optimizer's, or the run's,
            applying to this call. ``repulsion_method`` and
            ``negative_samples`` are taken as the estimators take them; an
            optimizer's internal state is not a parameter. A model override is applied to a copy and
            so lasts only for the call; an optimizer override is applied to
            the live optimizer, because an optimizer's parameters are part of
            its schedule, and so lasts for later calls too.

            A model override that changes the model's node weights --
            Noack's ``hub_repulsion``, SNAP-tFDP's ``degree_weighting`` --
            runs the call on the overridden model's weights, and leaves
            ``mass`` as it was. One that leaves the weights alone runs on
            ``mass`` as it stands, including masses assigned to it by hand.

        Raises
        ------
        ValueError
            If ``n_iter`` is not an integer of at least 1. It is checked
            before any override is applied, so an in-place call leaves the
            layout and its optimizer as they were.
        TypeError
            If an override names no parameter of the model, the optimizer
            or the run.

        """
        check_iteration_count("n_iter", n_iter)
        if self._partial or self.ndim != 2 or self.shape[0] != self.adj.shape[0]:
            raise ValueError(
                f"Cannot optimize an array of shape {self.shape} taken from a "
                f"layout of {self.adj.shape[0]} nodes: only a whole layout, "
                f"its rows in the graph's order, can be optimized."
            )
        model_overrides, optimizer_overrides, params = self._split_overrides(overrides)

        embedding = self if inplace else self.copy()
        if embedding.adj.dtype != embedding.dtype:
            # An `astype` of a layout: bring what it carries to its dtype.
            embedding.adj = embedding.adj.astype(embedding.dtype)
            embedding.mass = np.ascontiguousarray(embedding.mass, embedding.dtype)
            embedding.optimizer = embedding.optimizer.copy()
            embedding.optimizer._cast(embedding.dtype)

        model, mass = embedding.model, embedding.mass
        if model_overrides:
            model = embedding._overridden_model(model_overrides)
            mass = embedding._mass_under(model)
        for name, value in optimizer_overrides.items():
            setattr(embedding.optimizer, name, value)

        try:
            run_layout(
                embedding=embedding,
                adj=embedding.adj,
                mass=mass,
                model=model,
                optimizer=embedding.optimizer,
                n_iter=n_iter,
                label=self.label,
                **{**embedding.params, **params},
            )
        except OptimizationInterrupt as ex:
            if propagate_exception:
                raise
            return ex.final_embedding

        return embedding


class LayoutEstimator(BaseEstimator):
    """The base every layout algorithm in this package subclasses.

    A subclass supplies its own constructor parameters and answers a handful
    of questions about itself: which layout class it returns, what its force
    model and optimizer are, and -- if it is to run multilevel -- what those
    become at a coarser level. Validating the graph, resolving the
    initialization, choosing between the exact and the approximate
    repulsion, and running a level are all handled here.

    The per-level hooks take a *scale*: the one number that has to grow as
    the graph gets coarser, because a coarse layout is correct but too small
    for the finer graph to inherit directly. For the spring-electrical
    algorithms that number is the natural spring length and the growth
    factor is :data:`GAMMA`, which is Walshaw's rule and the one Hu adopts.
    An algorithm whose own force balance sets the size of a level overrides
    :attr:`level_scale_ratio` to 1.
    """

    #: The :class:`LayoutEmbedding` subclass this algorithm returns.
    layout_class = LayoutEmbedding

    #: How much the per-level scale grows at each coarser level.
    level_scale_ratio = GAMMA

    # -- what a subclass must answer --------------------------------------

    def level_scale(self, n_samples):
        """The per-level parameter for a graph of ``n_samples`` nodes."""
        raise NotImplementedError

    def build_model(self, scale, n_samples):
        """The force model at a given level."""
        raise NotImplementedError

    def build_optimizer(self, scale):
        """The step rule for a level laid out from scratch."""
        raise NotImplementedError

    def build_refiner(self, scale):
        """The step rule for a level inherited from a coarser one.

        The layout it starts from is already globally right, so the rule
        that refines it must not be free to escape a minimum: a step large
        enough to leave one is large enough to destroy the answer the
        coarser levels worked out.
        """
        raise NotImplementedError

    # -- what a subclass may override --------------------------------------

    def jitter_scale(self, scale, embedding, n_fine):
        """How far a prolongated node is nudged off its group's position.

        A hundredth of the natural spring length, which is Hu's rule. An
        algorithm with no such length overrides this; see
        :func:`~openGraphVis.multilevel.typical_spacing`.
        """
        return 0.01 * scale

    def level_weights(self, adj, aggregated, model):
        """The per-node weights on a coarsened graph.

        ``aggregated`` counts how many original nodes each coarse node
        stands for, which is what Hu's repulsion wants. A model whose
        weights are a property of the graph rather than a count --
        ForceAtlas2's degrees -- takes them from the coarse graph instead.
        """
        return aggregated

    # -- the shared implementation ------------------------------------------

    def _own_optimizer(self, **defaults):
        """A new copy of the ``optimizer`` this estimator was given, with each
        parameter it leaves at ``None`` taken from `defaults`."""
        optimizer = self.optimizer.fresh()
        # Before filling, so that what is filled in here is not taken for the
        # caller's own setting when this copy is later used as `optimizer=`.
        optimizer._remember()
        for name, value in defaults.items():
            if getattr(optimizer, name, value) is None:
                setattr(optimizer, name, value)
        return optimizer

    def _repulsion(self, n_samples):
        """How a level of this size computes its repulsion, as the model's
        ``use_bh`` and ``sampler`` keywords.

        A sampler is handed over as a copy seeded from ``random_state``, so
        the estimator's own stays as constructed and a fit is reproducible
        from its parameters.
        """
        method = resolve_repulsion_method(
            self.repulsion_method, n_samples, self.n_components
        )
        if method != "sampled":
            return {"use_bh": method == "bh", "sampler": None}
        sampler = sampling.resolve_sampler(self.repulsion_method)
        seed = sampling.derive_seed(self.random_state)
        return {"use_bh": False, "sampler": sampler.with_seed(seed)}

    def prepare_initial(self, adj, initialization=None):
        """Build an unoptimized layout of a graph.

        The layout is initialized and paired with the graph, the node
        weights and the estimator's parameters, but no iterations are run.
        Use this to drive the optimization yourself, in stages, through
        :meth:`LayoutEmbedding.optimize`.

        Parameters
        ----------
        adj: Union[sp.spmatrix, np.ndarray]
            The symmetric graph adjacency matrix.

        initialization: Optional[Union[str, np.ndarray]]
            One of ``"random"`` or ``"spectral"``, or an array of starting
            positions with ``n_components`` columns. ``None`` uses the
            scheme the estimator was constructed with. A named scheme is
            laid out in float32 for a float32 graph and in float64 for any
            other. An array is copied, never laid out in place, and its
            floating dtype is the dtype the run uses, whatever the graph's.

        Returns
        -------
        LayoutEmbedding
            A layout that has been through no iterations.

        """
        adj = check_adjacency(adj)
        n_samples = adj.shape[0]

        embedding = resolve_initialization(
            self.initialization if initialization is None else initialization,
            adj,
            self.n_components,
            utils.check_random_state(self.random_state),
            self.verbose,
        )

        # The parameters whose defaults depend on the graph are resolved
        # here, so the layout carries the values the run will actually use
        # rather than the placeholders.
        scale = self.level_scale(n_samples)
        model = self.build_model(scale, n_samples)

        # Matching the dtypes keeps the backend from re-casting the edge
        # weights on every iteration.
        mass = np.ascontiguousarray(model.node_weights(adj), dtype=embedding.dtype)

        return self.layout_class(
            embedding,
            adj.astype(embedding.dtype, copy=False),
            mass,
            model,
            self.build_optimizer(scale),
            callbacks=self.callbacks,
            callbacks_every_iters=self.callbacks_every_iters,
            n_jobs=self.n_jobs,
            verbose=self.verbose,
        )

    def fit(self, adj, initialization=None):
        """Lay out a graph.

        Parameters
        ----------
        adj: Union[sp.spmatrix, np.ndarray]
            The symmetric graph adjacency matrix.

        initialization: Optional[Union[str, np.ndarray]]
            One of ``"random"`` or ``"spectral"``, or an array of starting
            positions with ``n_components`` columns. ``None`` uses the
            scheme the estimator was constructed with.

        Returns
        -------
        LayoutEmbedding
            A fully optimized layout, which can be optimized further with
            :meth:`LayoutEmbedding.optimize`. A callback that ends the run
            early shortens it rather than raising; what comes back is the
            layout as it stood, of the graph that was passed in. A multilevel
            fit also carries the levels it went through as ``hierarchy_``.

            The layout is float32 for a float32 graph and float64 for any
            other. The one exception is a single-level fit started from an
            array, which keeps the array's floating dtype; a multilevel fit
            lays out every level in the graph's dtype, an array included.

        Raises
        ------
        ValueError
            If ``n_iter`` or ``callbacks_every_iters`` is not an integer of
            at least 1.

        """
        if self.verbose:
            print("-" * 80, repr(self), "-" * 80, sep="\n")

        if self.multilevel:
            # Deferred because the multilevel driver is written against this
            # class, so at module scope the import runs the other way.
            from openGraphVis.multilevel import multilevel_layout

            try:
                return multilevel_layout(self, adj, initialization=initialization)
            except OptimizationInterrupt as stop:
                # `fit` returns a layout however the run ended, which is what
                # the single-level path below does through `optimize`.
                return stop.final_embedding

        embedding = self.prepare_initial(adj, initialization=initialization)
        return embedding.optimize(self.n_iter, inplace=True)
