Benchmarks
==========

How openGraphVis compares against the other implementations of the same three
algorithms, on the same graphs, doing the same amount of work.

.. figure:: images/benchmark-groups.png
   :width: 100%
   :align: center
   :alt: Runtime against graph size for each algorithm and its competitors

   Wall clock for 50 iterations on one thread, against graph size. Both axes
   are logarithmic, so a straight line is a power law and its slope is the
   exponent.

Read the rightmost panel before drawing conclusions from the second one.

What the comparison holds equal
-------------------------------

Every library gets the same cached k-nearest-neighbor graph, the same starting
positions, and the same iteration count. Two things had to be switched off to
make that last part true:

**Early stopping.** networkx's ``spring_layout`` stops when its displacement
threshold is met, which on a 2,000-node graph happens after a handful of
iterations -- 0.17 s against 11.2 s for the full hundred. Leaving it on
compares 100 iterations against about 5. The threshold is set to zero here,
and so are openGraphVis's and ``sfdp``'s convergence tests.

**Multilevel coarsening.** openGraphVis and ``sfdp`` both spend the iteration
budget once per level, and they coarsen to different depths, so a shared
``n_iter`` would buy each of them a different amount of work. Both run
single-level.

What it does not hold equal is ``theta``. Both openGraphVis and ``fa2`` accept
a cell when ``size / distance < theta``, but openGraphVis's ``size`` is the
side of the subdivided square while ``fa2``'s is twice the largest distance
from a region's center of mass to a node in it. The same number buys different
accuracy in each, so every library runs at its own default and no attempt is
made to match them.

Barnes-Hut is most of the gap against igraph
---------------------------------------------

Neither ``networkx`` nor ``python-igraph`` has a Barnes-Hut option: both
compute repulsion exactly, between every pair of nodes. openGraphVis uses the
tree by default above 1,000 nodes. So the Fruchterman-Reingold panel compares
:math:`O(n \log n)` against :math:`O(n^2)`, and the margin grows with the
graph for a reason that has nothing to do with implementation quality.

The fitted slopes say it plainly: openGraphVis scales as roughly
:math:`n^{1.0}` across this range and igraph as :math:`n^{1.9}`.

Running openGraphVis with ``repulsion_method="exact"`` puts both sides on the
same asymptotics, and the gap against igraph almost entirely disappears:

===================== ============ ============ ============
library                  n = 1,000    n = 2,000    n = 5,000
===================== ============ ============ ============
openGraphVis (exact)       0.06 s       0.24 s       1.46 s
python-igraph              0.09 s       0.33 s       1.85 s
networkx                   1.87 s       5.63 s      29.83 s
===================== ============ ============ ============

At matched asymptotics igraph is **1.3-1.5x** slower, not the 86x the default
configuration shows at 50,000 nodes. igraph's Fruchterman-Reingold is
compiled C and about as fast as openGraphVis's exact path; what it does not
have is the tree. networkx stays 20-30x slower even here, which is a real
implementation gap -- its repulsion is a Python loop over nodes.

The honest summary of that panel is that openGraphVis is much faster than
igraph *on large graphs, because it approximates and igraph cannot*, and
roughly as fast when both compute the same thing.

The like-for-like comparisons
------------------------------

Two of the four panels compare implementations that make the same
approximation, and those are the ones that measure implementation.

**Yifan Hu against graph-tool's** ``sfdp`` is the cleanest comparison on this
page: the same algorithm from the same paper, both Barnes-Hut, both compiled,
both given ``C = 0.2``. openGraphVis is **8.7x to 16x** faster, widening with
graph size.

===================== ============ ============ ============ ============
library                  n = 5,000   n = 10,000   n = 20,000   n = 50,000
===================== ============ ============ ============ ============
openGraphVis               0.15 s       0.34 s       0.72 s       1.93 s
graph-tool ``sfdp``        1.89 s       4.64 s      10.22 s      30.83 s
===================== ============ ============ ============ ============

**ForceAtlas2 against** ``fa2_modified`` is **13x to 60x**, widening with
size. Both use Barnes-Hut, so this is implementation, but the two are not
comparable in the way the ``sfdp`` pair are: ``fa2`` is Python with a Cython
core, and it converts the adjacency to LIL and indexes it once per edge in
Python before it starts. It also derives node mass from the unweighted degree
where openGraphVis uses the weighted degree, so on a weighted graph the two
optimize different objectives and their layouts are not two renderings of one
answer. Runtime does not depend on the mass values, so the timings stand.

Threads
-------

.. figure:: images/benchmark-threads.png
   :width: 100%
   :align: center
   :alt: Runtime and speedup against thread count on a 50,000-node graph

   ForceAtlas2 on 50,000 nodes, across thread counts.

Eight threads take a 50,000-node layout from 1.94 s to 0.66 s, a **2.9x**
speedup -- well short of linear. Parallelism is over output rows only, and at
this size a meaningful share of each iteration is the tree build and the
driver arithmetic around the parallel region.

The layout does not depend on the thread count. All four runs above were
checked to produce bit-for-bit identical coordinates, which is a property the
library guarantees rather than an accident of this graph: each node's sum runs
sequentially in ascending index order, and only the distribution of nodes
across threads changes.

What was measured
-----------------

============== ==========================================================
measured       2026-08-07, Apple M1 Pro (8 performance + 2 efficiency
               cores), macOS 26.5.1, Python 3.11.4
graphs         k-nearest-neighbor graphs (k = 15) over Gaussian blobs,
               1,000 to 50,000 nodes, built with ``bench_graphs.py``
work           50 iterations, one thread, best of 2 runs
versions       openGraphVis 0.1.0, graph-tool 3.6, python-igraph 1.0.0,
               networkx 3.6.1, ``fa2_modified``, numpy 2.4.6, scipy 1.17.1
============== ==========================================================

Best of N rather than the mean: the distribution is a floor plus whatever else
the machine is doing, and the floor is what is being measured. Nothing else
ran during the sweep.

Two libraries were capped so the sweep finishes in minutes rather than hours,
and the omissions are recorded in the data file rather than left implicit:
``fa2`` above 20,000 nodes, and networkx's default ``"energy"`` method above
5,000.

Reproducing it
--------------

The numbers on this page are read from
:download:`benchmarks.json <data/benchmarks.json>`, which
``benchmark_figures.py`` draws without measuring anything itself, so the page
and the data cannot drift apart.

.. code-block:: text

    pip install networkx igraph fa2_modified matplotlib
    python docs/scripts/bench_graphs.py 1000 2000 5000 10000 20000 50000
    python docs/scripts/bench_sweep.py --out docs/source/data/benchmarks.json \
        --graph-tool-python /path/to/graph-tool/env/bin/python
    python docs/scripts/benchmark_figures.py

``graph-tool`` is conda-only and links against its own Python, so it needs its
own environment; without ``--graph-tool-python`` the ``sfdp`` comparison is
skipped and the omission recorded. Build one wheel with
``maturin build --release`` and install that same wheel into both
environments, so every measurement runs bit-identical compiled code -- a debug
build is 10-50x slower and would invalidate the sweep silently.

``docs/scripts/README.md`` has the rest of the detail.

A caveat on all of it
---------------------

These measure throughput on one machine, on one family of graphs, at a fixed
iteration count with every convergence test disabled. That is the right setup
for comparing implementations and the wrong one for predicting what a run will
cost you.

In particular, a library that stops early is doing something useful, and this
setup deliberately takes that away from it. networkx's threshold exists
because a converged layout does not need more iterations; at its default it
would finish the 2,000-node graph in 0.17 s rather than 11.2 s. What the
numbers here support is "openGraphVis does a given amount of layout work
faster", not "openGraphVis reaches a good layout faster" -- the second claim
needs a quality measure, and this page does not have one.
