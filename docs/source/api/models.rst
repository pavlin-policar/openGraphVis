Force models
============

A force model takes a graph and the current positions and returns the
``(n, d)`` force on each node. Fruchterman-Reingold and Yifan Hu share one
model: Hu presents his as Fruchterman and Reingold's with a strength
coefficient added, so they are the same force law differing in constants, in
the optimizer that drives them, and in whether the run is multilevel.

.. automodule:: openGraphVis.models

    .. autoclass:: ForceModel
        :members: forces, node_weights, exact_forces

    .. autoclass:: ForceAtlas2Model
        :members:

    .. autoclass:: SpringElectrical
        :members:

    .. autofunction:: spring_exact_forces
    .. autofunction:: default_k
