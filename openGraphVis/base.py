"""Machinery every layout algorithm shares.

What differs between the algorithms in this package is the force model and
the optimizer. Everything around those -- validating the graph, resolving an
initialization, carrying enough state on the result that optimization can be
resumed, firing callbacks, surviving a pickle -- is the same work, and it
lives here so that adding an algorithm means adding a model, an optimizer and
a set of defaults rather than another copy of the driver.
"""

import numpy as np
import scipy.sparse as sp

from openGraphVis import initialization as initialization_scheme
from openGraphVis import utils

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

#: A Barnes-Hut cell has 2^d children, so the tree stops being affordable.
MAX_BARNES_HUT_COMPONENTS = 8


def resolve_repulsion_method(method, n_samples, n_components):
    """Map a ``repulsion_method`` onto the backend's ``use_bh`` flag."""
    if method == "auto":
        method = "bh" if n_samples >= BARNES_HUT_THRESHOLD else "exact"
        if n_components > MAX_BARNES_HUT_COMPONENTS:
            method = "exact"

    if method == "exact":
        return False
    if method == "bh":
        if n_components > MAX_BARNES_HUT_COMPONENTS:
            raise ValueError(
                f"Barnes-Hut needs 2^d children per cell and is capped at "
                f"{MAX_BARNES_HUT_COMPONENTS} components, but n_components is "
                f"{n_components}. Use repulsion_method='exact'."
            )
        return True

    raise ValueError(
        f"Unrecognized repulsion_method {method!r}; expected 'auto', 'exact' "
        f"or 'bh'."
    )


def check_adjacency(adj):
    """Validate a graph and return it as CSR in a float dtype.

    The kernels reduce over adjacency rows and the specifications over
    columns; the two agree only for a symmetric matrix, so an asymmetric one
    is rejected rather than silently laid out as its transpose.
    """
    if adj.ndim != 2 or adj.shape[0] != adj.shape[1]:
        raise ValueError(f"The adjacency matrix must be square, got {adj.shape}.")

    adj = sp.csr_matrix(adj) if not sp.issparse(adj) else adj.tocsr()
    if not np.issubdtype(adj.dtype, np.floating):
        adj = adj.astype(np.float64)

    difference = abs(adj - adj.T)
    if difference.nnz and difference.max() > 1e-8 * max(abs(adj).max(), 1.0):
        raise ValueError(
            "The adjacency matrix must be symmetric: openGraphVis lays out "
            "undirected graphs. Symmetrize it with `adj.maximum(adj.T)`."
        )
    return adj


def resolve_initialization(initialization, adj, n_components, random_state, verbose):
    """Turn an initialization name or array into starting coordinates."""
    if isinstance(initialization, np.ndarray):
        if initialization.shape[0] != adj.shape[0]:
            raise ValueError(
                f"The initialization has {initialization.shape[0]} rows but the "
                f"graph has {adj.shape[0]} nodes."
            )
        if initialization.shape[1] != n_components:
            raise ValueError(
                f"The initialization has {initialization.shape[1]} columns but "
                f"n_components is {n_components}."
            )
        return np.ascontiguousarray(initialization, dtype=np.float64)

    if initialization == "random":
        return initialization_scheme.random(
            adj.shape[0], n_components, random_state=random_state, verbose=verbose
        )
    if initialization == "spectral":
        return initialization_scheme.spectral(
            adj, n_components, random_state=random_state, verbose=verbose
        )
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
):
    """Step an embedding through ``n_iter`` iterations in place.

    The loop is the whole of what a force-directed algorithm does: ask the
    model for the force on every node, hand it to the optimizer, repeat. An
    optimizer that defines a convergence criterion can stop the run early by
    reporting :attr:`~openGraphVis.optimizers.Optimizer.converged`.

    Raises
    ------
    OptimizationInterrupt
        If a callback returns a truthy value.

    """
    from openGraphVis.forceatlas2 import (
        IterationState,
        OptimizationInterrupt,
        _handle_callbacks,
    )

    positions = np.asarray(embedding)
    callbacks = _handle_callbacks(callbacks)
    n_jobs = utils.resolve_n_jobs(n_jobs)

    tracks_iters = hasattr(embedding, "optimization_iters_")
    initial_iter = getattr(embedding, "optimization_iters_", 0) or 0
    completed_iters = initial_iter

    for callback in callbacks:
        if hasattr(callback, "optimization_about_to_start"):
            callback.optimization_about_to_start()

    optimizer.prepare(positions, mass, n_iter)

    try:
        with utils.Timer(f"Running {n_iter} {label} iterations...", verbose):
            for iteration in range(n_iter):
                gradient = model.gradient(adj, positions, mass, n_jobs=n_jobs)
                report = optimizer.step(positions, gradient)

                if verbose and (iteration + 1) % PROGRESS_EVERY_ITERS == 0:
                    summary = ", ".join(
                        f"{k}: {v:.4g}"
                        for k, v in report.items()
                        if isinstance(v, (int, float))
                    )
                    print(f"Iteration {iteration + 1:4d}, {summary}")

                completed_iters = initial_iter + iteration + 1

                if callbacks and (iteration + 1) % callbacks_every_iters == 0:
                    snapshot = embedding.copy()
                    if tracks_iters:
                        snapshot.optimization_iters_ = completed_iters
                    state = IterationState(
                        iteration=iteration + 1,
                        embedding=snapshot,
                        gradient=np.copy(gradient),
                        diagnostics=dict(report),
                    )
                    # Every callback is given the iteration before any of them
                    # can stop the run.
                    results = [callback(state) for callback in callbacks]
                    if any(bool(result) for result in results):
                        raise OptimizationInterrupt(embedding)

                if optimizer.converged:
                    if verbose:
                        print(f"Converged after {iteration + 1} iterations.")
                    break
    finally:
        if tracks_iters:
            embedding.optimization_iters_ = completed_iters

    return embedding


class LayoutEmbedding(np.ndarray):
    """A layout that remembers how to continue optimizing itself.

    An ``(n_samples, n_components)`` array that additionally carries
    everything needed to run more iterations on it:

    ==================== ==================================================
    attribute            what it holds
    ==================== ==================================================
    ``adj``              the symmetric graph, CSR in the array's dtype
    ``mass``             the per-node weights the model's repulsion uses
    ``model``            the force law; see :mod:`openGraphVis.models`
    ``optimizer``        the step rule *and* its state, mid-schedule
    ``params``           the run parameters: callbacks, ``n_jobs``, verbosity
    ``optimization_iters_`` iterations run, accumulated across calls
    ==================== ==================================================

    That split is the whole design: a resumed run picks up the optimizer's
    schedule where it left off rather than restarting it, and swapping the
    model or the optimizer on an existing layout is an attribute assignment.

    Views and slices inherit these attributes so that ordinary NumPy
    operations work, but only the full array is a meaningful optimization
    target: the graph and the masses describe every node, not a subset.

    All of it survives pickling. ``__array_finalize__`` does not run on the
    unpickling path, so without an explicit payload a restored embedding would
    carry positions and nothing else.

    Each algorithm subclasses this to give its layouts their own type and
    their own name in verbose output; the behaviour is all here.
    """

    #: Distinguishes this class's pickle payload from numpy's own opaque
    #: state tuple. Each subclass overrides it, so a payload can never be
    #: read back into the wrong class.
    _PICKLE_SENTINEL = "__openGraphVis_LayoutEmbedding__"
    _PICKLE_VERSION = 2

    #: The instance attributes that travel with the array.
    _CARRIED = ("adj", "mass", "model", "optimizer", "params", "optimization_iters_")

    def __new__(cls, embedding, adj, mass, model, optimizer, **params):
        obj = np.ascontiguousarray(embedding).view(cls)
        obj.adj = adj
        obj.mass = mass
        obj.model = model
        obj.optimizer = optimizer
        obj.params = params
        obj.optimization_iters_ = 0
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
                setattr(self, name, payload[name])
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
        model_knobs = set(self.model.knobs()) if self.model is not None else set()
        optimizer_knobs = (
            {name for name in vars(self.optimizer) if not name.startswith("_")}
            if self.optimizer is not None
            else set()
        )
        run_knobs = set(self.params)

        unknown = set(overrides) - model_knobs - optimizer_knobs - run_knobs
        if unknown:
            known = sorted(model_knobs | optimizer_knobs | run_knobs)
            raise TypeError(
                f"Unrecognized optimization parameters: {sorted(unknown)}. "
                f"Expected any of {known}."
            )

        return (
            {k: v for k, v in overrides.items() if k in model_knobs},
            {k: v for k, v in overrides.items() if k in optimizer_knobs},
            {k: v for k, v in overrides.items() if k in run_knobs},
        )

    def optimize(self, n_iter, inplace=False, propagate_exception=False, **overrides):
        """Run further iterations on this embedding.

        Parameters
        ----------
        n_iter: int
            The number of iterations to run.

        inplace: bool
            If ``True``, this embedding is stepped and returned. Otherwise a
            copy is optimized and this embedding is left untouched, still
            resumable from the state it is in now.

        propagate_exception: bool
            Whether an :class:`~openGraphVis.forceatlas2.OptimizationInterrupt`
            raised by a callback reaches the caller.

        **overrides: dict
            Any of the model's parameters, the optimizer's, or the run's,
            applying to this call. A model override is applied to a copy and
            so lasts only for the call; an optimizer override is applied to
            the live optimizer, because an optimizer's parameters are part of
            the schedule it is midway through.

        """
        from openGraphVis.forceatlas2 import OptimizationInterrupt

        model_overrides, optimizer_overrides, params = self._split_overrides(overrides)

        if inplace:
            embedding = self
        else:
            embedding = type(self)(
                np.copy(self),
                self.adj,
                self.mass,
                self.model,
                self.optimizer.copy(),
                **self.params,
            )
            embedding.optimization_iters_ = self.optimization_iters_

        model = embedding.model
        if model_overrides:
            model = model.with_overrides(**model_overrides)
        for name, value in optimizer_overrides.items():
            setattr(embedding.optimizer, name, value)

        try:
            run_layout(
                embedding=embedding,
                adj=embedding.adj,
                mass=embedding.mass,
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
