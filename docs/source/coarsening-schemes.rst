Coarsening schemes
==================

Multilevel layout rests on one operation: replacing a graph with a smaller one
that keeps its shape. A *coarsening scheme* decides how. It partitions the
nodes into groups, and each group becomes a single node of the coarse graph.

Every scheme returns a :class:`~openGraphVis.coarsening.Coarsening` carrying two
sparse operators. The **aggregation** ``S`` is an ``n x n_coarse`` 0/1 matrix
with one entry per fine node; the coarse graph is ``S.T @ A @ S`` with its
diagonal cleared, which sums the weights of every edge collapsed into one. The
**prolongation** ``P`` goes the other way, as ``x_fine = P @ x_coarse``, to
push a coarse layout back down. It is usually ``S`` -- every node in a group
starts where its group ended up -- but a scheme may interpolate instead, and
``mivs`` does.

Five schemes ship, and any of them can drive any algorithm:

.. code-block:: python

    openGraphVis.YifanHu(coarsening="landmark").fit(graph)

How each one groups
-------------------

.. figure:: images/coarsening-mechanisms.svg
   :width: 100%
   :align: center
   :alt: The grouping rule behind each of the five coarsening schemes

   What each scheme does to one small grid. Thick lines tie the members of a
   group together; filled nodes are the ones a group is built around.

``matching`` collapses pairs. Each node, visited in random order, takes its
heaviest-weight neighbour that is still free; a node whose neighbours are all
taken survives alone. Hu calls this edge collapsing. Because a group is at
most two nodes, a level can never remove more than half the graph, and on a
star -- whose maximal matching is a single edge -- it removes exactly one node.

``mivs`` collapses onto a maximal independent set. The set members become the
coarse nodes and everything else joins a neighbour in the set, so a group can
hold a node and all of its followers rather than just a pair. Its prolongation
averages: a node outside the set starts at the mean of the set members it
touches, rather than exactly on top of one of them, which leaves far fewer
nodes coincident after a level is pushed down.

``hybrid`` is Yifan Hu's own default: run ``matching``, and if the level kept
more than 75% of the nodes, throw it away and redo it with ``mivs``. It buys
one good level on graphs where matching stalls.

``algebraic`` pairs nodes like ``matching`` does, but chooses the partner by
random-walk affinity rather than by edge weight. A few random vectors are
relaxed with a lazy walk, ``x <- (1 - omega) x + omega D^-1 A x``; nodes the
walk mixes between quickly end up with similar values, and the affinity is the
reciprocal of the spread between them. This asks which neighbour a walk cannot
tell the node apart from, which is a different question from which edge is
heaviest -- a heavy edge into a dense cluster couples much less than a light
edge that is a region's only exit.

``landmark`` grows Voronoi cells. Landmarks are chosen greedily in descending
order of weighted degree, subject to no two being adjacent -- weighted degree
is the random walk's stationary distribution, so these are the nodes a long
walk spends the most time at, spread out enough not to duplicate each other.
Every other node then joins its nearest landmark by a multi-source
breadth-first search.

``algebraic`` and ``landmark`` are not from Hu's paper. Both replace "which
nodes are joined by a heavy edge" with "which nodes does a random walk treat
as the same place", which is the better question on graphs whose edge weights
are similarities rather than distances.

What that looks like on a graph
-------------------------------

.. figure:: images/coarsening-schemes-grid.png
   :width: 100%
   :align: center
   :alt: One level of each scheme applied to a 7x6 grid

   One level of coarsening on a 7x6 grid. Each group's members are tied to
   their centroid.

A grid is the clearest case, because its groups are visible rather than
asserted: the pair-based schemes produce dominoes and ``mivs`` produces
plus-shapes and T-shapes. It also shows how little separates the three
pair-based schemes on a regular unweighted graph -- ``matching`` and
``hybrid`` return the identical partition here, because matching already kept
only 55% and so never triggered the fallback, and ``algebraic`` differs only
in which of several equally heavy edges it happened to prefer. Their
differences appear on irregular and weighted graphs, not on a mesh.

How far each one gets
---------------------

.. figure:: images/coarsening-shrink.png
   :width: 100%
   :align: center
   :alt: Nodes remaining per level, and the number of levels, for each scheme

   Coarsening the digits k-nearest-neighbor graph. Reproduce with
   ``python docs/scripts/coarsening_figures.py``.

The three pair-based schemes trace the same curve, halving the graph at every
level and taking twelve levels to reach two nodes. ``mivs`` and ``landmark``
fall much faster and are done in four.

Both reach a coarsest graph small enough to lay out, so on this graph the
choice is not about how far coarsening gets but about **how many levels it
gets there in**. That is what the multilevel scheme actually consumes: each
level is a chance to correct the layout on a slightly larger graph, and a
hierarchy with four levels hands the finest graph a much rougher answer than
one with twelve. Aggressive coarsening also risks a group large enough to span
two clusters, which coarsens away the distinction between them before the
layout ever sees it.

On larger graphs the aggressive schemes stop shrinking rather than merely
shrinking in fewer steps. Across four SNAP graphs ``matching`` coarsens
between 7x and 10x further than ``hybrid`` does -- `com-dblp.ungraph` reaches
0.97% of its nodes under ``matching`` against ``hybrid``'s 9.90%.

Building the hierarchy costs milliseconds against a layout's seconds, so it is
not worth choosing a scheme on speed. The matching and independent-set loops
are Python loops over the adjacency's non-zeros, though, which is fine at the
sizes coarsening is normally run at and is not fine at several million edges.

Which to use
------------

============= ================================== =================
scheme        groups                             typical reduction
============= ================================== =================
``matching``  pairs of adjacent nodes            just under 2x
``mivs``      a node and its followers           2-4x
``hybrid``    matching, ``mivs`` when it stalls  just under 2x
``algebraic`` pairs, by random-walk affinity     just under 2x
``landmark``  Voronoi cells around landmarks     3-10x
============= ================================== =================

Start with ``matching``, the default. It is the slowest per level and the one
that keeps going, and a deep hierarchy is what the scheme is built to exploit.

Reach for ``algebraic`` when edge weights are similarities rather than
distances -- a k-nearest-neighbor graph with distance-derived weights, a
correlation network -- since that is exactly where heaviest-edge and
best-coupled disagree.

Reach for ``landmark`` when the graph is large enough that twelve levels of
Python coarsening is itself the bottleneck, and you can afford a rougher
hierarchy.

``hybrid`` is there because it is what Hu specifies; ``mivs`` is mostly of
interest as the fallback ``hybrid`` is built from.

When coarsening stops
---------------------

:func:`~openGraphVis.multilevel.build_hierarchy` coarsens until the graph is
down to two nodes, until 64 levels have been built, or until the graph has
stopped shrinking.

"Stopped shrinking" is judged over a window of three levels rather than one.
On a mesh, where a scheme removes a steady half of the nodes at every level,
either test gives the same answer. On a graph with a heavy degree-1 tail the
per-level reduction degrades gradually, and one level drifting above the
threshold is not the same thing as the scheme having stalled -- judged a
single level at a time, coarsening `com-dblp.ungraph` stopped with 15% of the
nodes left, where judging over three levels reaches an order of magnitude
further.

The degradation is structural rather than a defect in any scheme. Collapsing
an edge turns it into a self-loop, which is cleared, so a node whose only edge
went to its partner is isolated in the coarse graph -- and an isolated node
never matches again. Every level strands a few more.

Calling a scheme directly
-------------------------

The schemes are ordinary functions, usable without an estimator:

.. code-block:: python

    import numpy as np
    from openGraphVis import coarsening

    weights = np.ones(graph.shape[0])
    step = coarsening.coarsen(graph, weights, "matching", random_state=0)

    step.n_coarse                       # how many nodes survive
    step.reduction                      # the fraction that survive
    step.assignment                     # which coarse node each fine node joins
    coarse_graph, coarse_weights = step.coarsen(graph, weights)

:func:`~openGraphVis.multilevel.build_hierarchy` applies that repeatedly and
returns the whole stack, which is what the figures on this page are built
from.
