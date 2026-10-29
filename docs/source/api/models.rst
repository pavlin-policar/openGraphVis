Force models
============

A force model takes a graph and the current positions and returns the
``(n, d)`` force on each node. Fruchterman-Reingold and Yifan Hu share one
model: Hu presents his as Fruchterman and Reingold's with a strength
coefficient added, so they are the same force law differing in constants, in
the optimizer that drives them, and in whether the run is multilevel.

:class:`~openGraphVis.models.NoackModel` is the family both of the others
belong to, with its two force exponents left open. ForceAtlas2 sits at
``(a, r) = (1, -1)`` and the spring-electrical pair at ``(2, -1)``; the
published models keep their own closed-form kernels because a runtime
exponent costs a power per interaction and gives up the vectorised repulsion.

.. automodule:: openGraphVis.models

    .. autoclass:: ForceModel
        :members: forces, knobs, backend_knobs, node_weights, exact_forces

    .. autoclass:: ForceAtlas2Model
        :members:

    .. autoclass:: SpringElectrical
        :members:

    .. autoclass:: NoackModel
        :members:

    .. autofunction:: spring_exact_forces
    .. autofunction:: noack_exact_forces
    .. autofunction:: default_k

