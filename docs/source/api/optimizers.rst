Optimizers
==========

A force model says which way each node should go; an optimizer decides how
far. The two are separate objects, so any optimizer can drive any model —
though each algorithm defaults to the one it was published with, since the
pairing is usually load-bearing.

One caveat when mixing: an optimizer's scale has to suit the model it drives.
ForceAtlas2's forces carry the product of two masses and a scaling ratio, so
they are orders of magnitude larger than Fruchterman-Reingold's, and a
temperature tuned for one throttles the other.

.. automodule:: openGraphVis.optimizers

    .. autoclass:: Optimizer
        :members: prepare, step, converged, copy

    .. autoclass:: AdaptiveSpeed
        :members:

    .. autoclass:: LinearCooling
        :members:

    .. autoclass:: AdaptiveStepLength
        :members:

    .. autoclass:: GeometricCooling
        :members:

    .. autoclass:: Momentum
        :members:

    .. autoclass:: DeltaBarDelta
        :members:

    .. autoclass:: Adam
        :members:
