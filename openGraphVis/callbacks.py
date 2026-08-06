"""Hooks for observing and interrupting an optimization run."""

from openGraphVis.forceatlas2 import IterationState, OptimizationInterrupt

__all__ = ["Callback", "IterationState", "OptimizationInterrupt"]


class Callback:
    """Base class for optimization callbacks.

    A callback is invoked every ``callbacks_every_iters`` iterations with an
    :class:`~openGraphVis.forceatlas2.IterationState` snapshot of the run.
    Returning a truthy value stops it.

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
            embedding and the gradient (both copies), the adaptive speed and
            its efficiency, and the graph's swinging and traction. See
            :class:`~openGraphVis.forceatlas2.IterationState` for the full list.

        Returns
        -------
        bool
            A truthy value stops the optimization.

        """
        raise NotImplementedError()
