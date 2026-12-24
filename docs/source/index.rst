openGraphVis: Fast, parallel force-directed graph layout
========================================================

openGraphVis is a Python library of force-directed layout algorithms, which
position the nodes of a graph by simulating attraction along its edges and
repulsion between every pair of nodes. It is built on a Rust core and exposes
an API modelled on `openTSNE <https://github.com/pavlin-policar/openTSNE>`__:
layouts are objects that remember their graph, so an embedding can be
optimized further, pickled, or resumed with different parameters.

Five algorithms, the first four sharing one Barnes-Hut implementation:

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
   * - :class:`~openGraphVis.Noack`
     - Noack, 2007 [2]_
     - LinLog, and the family the three above belong to
   * - :class:`~openGraphVis.SnapTFDP`
     - Chen et al. [4]_
     - t-FDP [5]_ with a sampled repulsion


Repulsion can be computed exactly in :math:`O(n^2)`, approximated with a
Barnes-Hut tree in :math:`O(n \log n)`, which is what makes graphs of hundreds
of thousands of nodes practical, or estimated from a few negatives sampled per
edge in :math:`O(|E|)`, as UMAP [6]_ and SNAP-tFDP do, which reaches millions.
Every algorithm takes every method its force law allows, which for
:class:`~openGraphVis.SnapTFDP` excludes Barnes-Hut. Results are bitwise
identical no matter how many threads are used -- sampled ones included,
because every draw is a hash of the seed, the iteration and the node rather
than a generator the threads would share.

The algorithms differ in three places and share everything else. A *force model*
answers which way each node is pushed, an *optimizer* decides how far it
moves, and a set of published defaults ties them together; the model and the
optimizer are separate objects and any pairing works, so an algorithm can be
run under a step rule its authors never proposed. See :doc:`api/models` and
:doc:`api/optimizers`.

Noack's is the odd one out, and the reason the other three are interesting
together: his energy model is a two-parameter family that contains all of
them. In force exponents, ForceAtlas2 is the ``(a, r) = (1, -1)`` member,
Fruchterman-Reingold and Yifan Hu the ``(2, -1)`` one, and the exponents in
between -- and outside -- are layouts nobody gave a name to.
:class:`~openGraphVis.Noack` is how you reach them; the named three keep their
own kernels, which are faster for being closed-form.


Everything around those is shared, and lives on one base class. Validating
the graph, resolving an initialization, choosing between exact and
approximate repulsion, running a level, carrying enough state on the result
to resume, firing callbacks and surviving a pickle are implemented once, in
:doc:`api/base`. That is what makes the five interchangeable in user code:
the same run parameters, the same layout object and the same hooks, whichever
one you reach for.

**Multilevel coarsening** applies to the four older algorithms. A large graph
started from random positions settles into a tangle no amount of further iteration
undoes, so the scheme lays out a coarsened graph, pushes the answer back
down and refines. :class:`~openGraphVis.YifanHu` runs this way by default
because his paper defines the algorithm that way, as does
:class:`~openGraphVis.Noack`; pass ``multilevel=True`` to the other two. Five
coarsening schemes are interchangeable; see :doc:`api/multilevel`.


.. figure:: images/macosko_2015.png
   :width: 500px
   :align: center
   :alt: Macosko 2015 mouse retina laid out with openGraphVis

   44,808 single cell transcriptomes from the mouse retina [3]_, connected into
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

.. [2] Noack, Andreas. `"Energy Models for Graph Clustering" <https://jgaa.info/index.php/jgaa/article/view/paper186>`__, Journal of Graph Algorithms and Applications (2007).

.. [3] Macosko, Evan Z., et al. `"Highly parallel genome-wide expression profiling of individual cells using nanoliter droplets" <https://www.sciencedirect.com/science/article/pii/S0092867415005498>`__, Cell (2015).

.. [4] Chen, Xin, et al. "SNAP-tFDP: Massively Scalable Graph Layouts via Sparse Negative Sampling", IEEE Transactions on Visualization and Computer Graphics.

.. [5] Zhong, Fahai, et al. `"Force-directed graph layouts revisited: a new force based on the t-distribution" <https://doi.org/10.1109/TVCG.2023.3238821>`__, IEEE Transactions on Visualization and Computer Graphics (2023).

.. [6] McInnes, Leland, et al. `"UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction" <https://arxiv.org/abs/1802.03426>`__ (2018).
