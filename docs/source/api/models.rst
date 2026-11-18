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

:class:`~openGraphVis.models.TFDPModel` is t-FDP's bounded force under
SNAP-tFDP's degree weight. Its repulsion weight is a *sum* of two masses
where every other model multiplies them, which does not summarise over tree
cells, so it has exact and sampled repulsion but no Barnes-Hut.

How any model's repulsion is computed -- exactly, with a tree, or from
sampled pairs -- is a parameter of the model, not a different model; see
:doc:`sampling`.

.. automodule:: openGraphVis.models

    .. autoclass:: ForceModel
        :members: forces, prepare, knobs, backend_knobs, node_weights,
                  exact_forces, repulsion_coefficient, uniform_share

    .. autoclass:: ForceAtlas2Model
        :members:

    .. autoclass:: SpringElectrical
        :members:

    .. autoclass:: NoackModel
        :members:

    .. autoclass:: TFDPModel
        :members:

    .. autofunction:: spring_exact_forces
    .. autofunction:: noack_exact_forces
    .. autofunction:: tfdp_exact_forces
    .. autofunction:: default_k

