"""Hooks for observing and interrupting an optimization run.

A callback is handed an :class:`IterationState` every
``callbacks_every_iters`` iterations and can stop the run by returning a
truthy value, which reaches the caller as an
:class:`OptimizationInterrupt`.

The machinery is shared by every algorithm in the package, which is why it
lives here rather than beside any one of them.
"""

import inspect
import warnings
from dataclasses import dataclass, field

import numpy as np

__all__ = ["Callback", "IterationState", "OptimizationInterrupt"]


class OptimizationInterrupt(InterruptedError):
    """Raised when a callback requests that optimization stop.

    Parameters
    ----------
    final_embedding: LayoutEmbedding
        The layout as it stood when the callback asked to stop. The run is
        interrupted between iterations, so this is a complete layout and can
        be optimized further.

    """

    def __init__(self, final_embedding):
        super().__init__("The optimization was interrupted by a callback.")
        self.final_embedding = final_embedding


@dataclass
class IterationState:
    """Per-iteration snapshot passed to optimization callbacks.

    Constructed only when a callback fires, and holds copies of the layout
    and the forces so a callback can retain the state it is handed.

    Attributes
    ----------
    iteration: int
        The 1-based index of the current iteration *within the active*
        :meth:`~openGraphVis.base.LayoutEmbedding.optimize` *call*. It always
        runs from 1 to ``n_iter`` and resets at the start of each new call,
        so it is the right field for a per-call milestone. For a counter that
        accumulates across consecutive calls -- when plotting a trajectory
        across several optimization stages, say -- read
        ``state.embedding.optimization_iters_`` instead.

    embedding: LayoutEmbedding
        A snapshot of the layout at the current iteration, carrying its
        current ``optimization_iters_``. The positions are a copy, so
        retaining the snapshot past the callback keeps the layout as it
        stood; the ``optimizer`` it carries is the live one the run is still
        adapting.

    forces: np.ndarray
        The net force on each node this iteration, the quantity the model's
        NumPy specification defines. What the node actually moves is this
        put through the optimizer, which may rescale it, cap it, or discard
        its magnitude entirely.

    diagnostics: dict
        Whatever the optimizer driving this run reports each iteration. The
        keys are the optimizer's own: ForceAtlas2's adaptive speed reports
        ``speed``, ``speed_efficiency``, ``swinging`` and ``traction``;
        Fruchterman-Reingold's cooling reports ``temperature``; Yifan Hu's
        step length reports ``step_length``, ``energy`` and
        ``displacement``.

    speed, speed_efficiency, swinging, traction: float
        ForceAtlas2's four diagnostics, read straight out of
        ``diagnostics`` for convenience. They are ``None`` under any other
        optimizer, which does not report them.

    """

    iteration: int
    embedding: np.ndarray
    forces: np.ndarray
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


class Callback:
    """Base class for optimization callbacks.

    A callback is invoked every ``callbacks_every_iters`` iterations with an
    :class:`IterationState` snapshot of the run. Returning a truthy value
    stops it.

    Any callable taking a single argument is accepted wherever a callback is,
    as is a list of them. Subclassing is only necessary to use the
    :meth:`optimization_about_to_start` hook or to keep state between calls.

    """

    def optimization_about_to_start(self):
        """Invoked once before the first iteration of an optimization run."""

    def __call__(self, state: IterationState):
        """Report on the state of the optimization.

        Parameters
        ----------
        state: IterationState
            A snapshot of the current iteration: the iteration number, the
            layout and the forces (both copies), and whatever the driving
            optimizer reports.

        Returns
        -------
        bool
            A truthy value stops the optimization.

        """
        raise NotImplementedError()


def adapt_callback(callback):
    """Wrap a callback so the driver can always invoke it as ``c(state)``.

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
            "per-iteration state (including the forces and whatever the "
            "driving optimizer reports).",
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


def handle_callbacks(callbacks):
    """Normalize the ``callbacks`` parameter into a list of callables."""
    if callbacks is None:
        return []

    if callable(callbacks):
        callbacks = [callbacks]

    callbacks = list(callbacks)
    for callback in callbacks:
        if not callable(callback):
            raise ValueError(f"Callback `{callback}` is not callable.")

    return [adapt_callback(callback) for callback in callbacks]
