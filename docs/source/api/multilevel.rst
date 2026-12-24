Multilevel coarsening
=====================

Lay out a coarsened graph, then push the result down and refine. The point is
escaping local minima rather than speed: on a 20x20 mesh, whose
minimum-energy layout is the mesh itself, single-level Yifan Hu reaches a
distance correlation of 0.64 to 0.98 over ten seeds (median 0.76), and
multilevel 0.98 to 0.99.

:class:`~openGraphVis.YifanHu` runs multilevel by default.

.. automodule:: openGraphVis.multilevel
    :members: build_hierarchy, prolongate, multilevel_layout, typical_spacing,
              Hierarchy, Level

The scheme is model-independent: any
:class:`~openGraphVis.base.LayoutEstimator` supplies its per-level force
model, optimizer and refiner, and the driver does the rest.

A finished fit carries the levels it went through as ``layout.hierarchy_``,
each holding its own graph, the layout it finished on, and what ended it.

Coarsening schemes
------------------

.. automodule:: openGraphVis.coarsening

    .. autoclass:: Coarsening
        :members:

    .. autofunction:: coarsen
    .. autofunction:: heavy_edge_matching
    .. autofunction:: mivs_coarsening
    .. autofunction:: hybrid_coarsening
    .. autofunction:: algebraic_coarsening
    .. autofunction:: landmark_coarsening
    .. autofunction:: algebraic_affinity
    .. autofunction:: maximal_independent_set
