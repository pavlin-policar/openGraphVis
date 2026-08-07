openGraphVis: Fast, parallel force-directed graph layout
========================================================

openGraphVis is a Python library of force-directed layout algorithms, which
position the nodes of a graph by simulating attraction along its edges and
repulsion between every pair of nodes. It is built on a Rust core and exposes
an API modelled on `openTSNE <https://github.com/pavlin-policar/openTSNE>`__:
layouts are objects that remember their graph, so an embedding can be
optimized further, pickled, or resumed with different parameters.

Three algorithms, sharing one Barnes-Hut implementation:

.. list-table::
   :header-rows: 1

   * - Algorithm
     - Reference
     - Also known as
   * - :class:`~openGraphVis.ForceAtlas2`
     - Jacomy et al., 2014 [1]_
     - Gephi's default
   * - :class:`~openGraphVis.FruchtermanReingold`
     - Fruchterman & Reingold, 1991
     - ``networkx.spring_layout``
   * - :class:`~openGraphVis.YifanHu`
     - Hu, 2005
     - Graphviz and graph-tool ``sfdp``

Repulsion can be computed exactly in :math:`O(n^2)`, or approximated with a
Barnes-Hut tree in :math:`O(n \log n)`, which is what makes graphs of hundreds
of thousands of nodes practical. Results are bitwise identical no matter how
many threads are used.

The three differ in three places and share everything else. A *force model*
answers which way each node is pushed, an *optimizer* decides how far it
moves, and a set of published defaults ties them together; the model and the
optimizer are separate objects and any pairing works, so an algorithm can be
run under a step rule its authors never proposed. See :doc:`api/models` and
:doc:`api/optimizers`.

Everything around those is shared, and lives on one base class. Validating
the graph, resolving an initialization, choosing between exact and
approximate repulsion, running a level, carrying enough state on the result
to resume, firing callbacks and surviving a pickle are implemented once, in
:doc:`api/base`. That is what makes the three interchangeable in user code:
the same parameters, the same layout object and the same hooks, whichever
one you reach for.

**Multilevel coarsening** applies to all three. A large graph started from
random positions settles into a tangle no amount of further iteration
undoes, so the scheme lays out a coarsened graph, pushes the answer back
down and refines. :class:`~openGraphVis.YifanHu` runs this way by default
because his paper defines the algorithm that way; pass ``multilevel=True``
to the others. Five coarsening schemes are interchangeable; see
:doc:`api/multilevel`.

.. figure:: images/macosko_2015.png
   :width: 500px
   :align: center
   :alt: Macosko 2015 mouse retina laid out with openGraphVis

   44,808 single cell transcriptomes from the mouse retina [2]_, connected into
   a 15-nearest-neighbor graph and laid out with openGraphVis. Colors denote cell
   types assigned in the original publication.

.. toctree::
    :maxdepth: 2
    :caption: User Guide

    installation
    usage
    coarsening-schemes
    animation
    advanced
    benchmarks

.. toctree::
    :maxdepth: 2
    :caption: API Reference

    api/index

References
----------

.. [1] Jacomy, Mathieu, et al. `"ForceAtlas2, a continuous graph layout algorithm for handy network visualization designed for the Gephi software" <https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0098679>`__, PLoS ONE (2014).

.. [2] Macosko, Evan Z., et al. `"Highly parallel genome-wide expression profiling of individual cells using nanoliter droplets" <https://www.sciencedirect.com/science/article/pii/S0092867415005498>`__, Cell (2015).
