Shared machinery
================

Every algorithm in this package is a :class:`~openGraphVis.base.LayoutEstimator`
returning a :class:`~openGraphVis.base.LayoutEmbedding`. The estimator holds
everything about running a layout that is not the algorithm itself --
validating the graph, resolving the initialization, choosing between exact
and approximate repulsion, driving the levels of a multilevel run -- so an
algorithm is a force model, an optimizer, and a set of published defaults.

.. automodule:: openGraphVis.base

    .. autoclass:: LayoutEstimator
        :members: fit, prepare_initial, level_scale, build_model,
                  build_optimizer, build_refiner, jitter_scale, level_weights

    .. autoclass:: LayoutEmbedding
        :members: optimize

    .. autofunction:: run_layout
    .. autofunction:: check_adjacency
    .. autofunction:: resolve_initialization
    .. autofunction:: resolve_repulsion_method

    .. autodata:: BARNES_HUT_THRESHOLD
    .. autodata:: MAX_BARNES_HUT_COMPONENTS
    .. autodata:: GAMMA
