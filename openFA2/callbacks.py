"""Hooks for observing and interrupting an optimization run."""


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


class Callback:
    """Base class for optimization callbacks.

    A callback is invoked every ``callbacks_every_iters`` iterations with the
    1-based iteration count within the current optimization call and the
    embedding being optimized. Returning a truthy value stops the run.

    Any callable with a matching signature is accepted wherever a callback is,
    as is a list of them. Subclassing is only necessary to use the
    :meth:`optimization_about_to_start` hook or to keep state between calls.

    """

    def optimization_about_to_start(self):
        """Invoked once before the first iteration of an optimization run."""

    def __call__(self, iteration, embedding):
        """Report on the state of the optimization.

        Parameters
        ----------
        iteration: int
            The 1-based iteration count within the current optimization call.

        embedding: FA2Embedding
            The embedding being optimized. It is stepped in place, so a
            callback that keeps it around must copy it.

        Returns
        -------
        bool
            A truthy value stops the optimization.

        """
        raise NotImplementedError()
