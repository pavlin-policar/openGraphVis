Benchmarks
==========

How openGraphVis compares against the other implementations of the same three
algorithms, on the same graphs, doing the same amount of work: 50 iterations
on one thread, from 1,000 nodes to 200,000.

Each comparison gets its own row below, on linear axes. A logarithmic axis
turns "twelve times slower" into a constant vertical offset, which is not the
question these plots are read for; the cost of the linear axis is that a curve
close to zero has no visible shape, so the fitted exponent in ``t ~ n^b`` is
quoted alongside each one.

Before any of it: **two of the four rows are not measuring implementation
speed.** Which ones, and why, is under
:ref:`the second row <benchmark-fruchterman-reingold>`.

What the comparison holds equal
-------------------------------

Every library gets the same cached k-nearest-neighbor graph, the same starting
positions, and the same iteration count. Two things had to be switched off to
make the last of those true.

**Early stopping.** networkx's ``spring_layout`` stops when its displacement
threshold is met, which on a 2,000-node graph happens after a handful of
iterations -- 0.17 s against 11.2 s for the full hundred. Leaving it on
compares 100 iterations against about 5. The threshold is set to zero here,
and so are openGraphVis's and ``sfdp``'s convergence tests.

**Multilevel coarsening.** openGraphVis and ``sfdp`` both spend the iteration
budget once per level, and they coarsen to different depths, so a shared
``n_iter`` would buy each of them a different amount of work. Both run
single-level.

What is deliberately *not* matched is ``theta``. Both openGraphVis and ``fa2``
accept a cell when ``size / distance < theta``, but openGraphVis's ``size`` is
the side of the subdivided square while ``fa2``'s is twice the largest
distance from a region's center of mass to a node in it. The same number buys
different accuracy in each, so every library runs at its own default.

.. _benchmark-forceatlas2:

ForceAtlas2 against ``fa2_modified``
-------------------------------------

.. figure:: images/benchmark-forceatlas2.png
   :width: 100%
   :align: center
   :alt: Runtime against graph size for openGraphVis and fa2_modified

Both use Barnes-Hut, so this is a comparison of implementations. openGraphVis
is **14x to 92x** faster, widening with graph size, and scales as
:math:`n^{1.10}` against ``fa2``'s :math:`n^{1.48}`.

The gap is large because ``fa2`` is Python with a Cython core, and a good deal
of what it does per iteration stays in Python. It also converts the adjacency
to LIL and indexes it once per edge in Python before it starts, which is why
the harness measures the setup separately.

One difference worth knowing when comparing the *layouts* rather than the
timings: ``fa2`` derives node mass from the unweighted degree where
openGraphVis uses the weighted degree, so on a weighted graph the two optimize
different objectives and their outputs are not two renderings of one answer.
Runtime does not depend on the mass values, so the timings stand.

``fa2`` is not run past 50,000 nodes; at that size it already needs about two
and a half minutes per run.

.. _benchmark-fruchterman-reingold:

Fruchterman-Reingold against igraph and networkx
-------------------------------------------------

.. figure:: images/benchmark-fruchterman-reingold.png
   :width: 100%
   :align: center
   :alt: Runtime against graph size for openGraphVis, python-igraph and networkx

**This row does not measure implementation speed, and the numbers on it should
not be quoted as though it does.** Neither ``networkx`` nor ``python-igraph``
has a Barnes-Hut option: both compute repulsion between every pair of nodes,
while openGraphVis uses the tree by default above 1,000 nodes. The margin
grows with the graph because the asymptotics differ, not because the code is
better.

The fitted exponents say it outright -- openGraphVis :math:`n^{1.09}`, igraph
:math:`n^{1.93}`, networkx :math:`n^{1.72}`. The next row puts both sides on
the same asymptotics and is the one to read.

Two things here are still worth knowing. igraph's Fruchterman-Reingold is
compiled C and holds up until the quadratic term takes over. And networkx's
``spring_layout`` **no longer runs Fruchterman-Reingold by default**: since
networkx 3.5 it takes a ``method``, defaulting to ``"auto"``, which selects a
different energy-based algorithm above 500 nodes. Both are plotted -- the
``method="force"`` line is the one that implements this algorithm, and the
default line is what a networkx user actually gets.

.. _benchmark-exact:

The same comparison, with exact repulsion on both sides
---------------------------------------------------------

.. figure:: images/benchmark-exact.png
   :width: 100%
   :align: center
   :alt: Runtime with exact repulsion in openGraphVis, igraph and networkx

Running openGraphVis with ``repulsion_method="exact"`` gives every library the
same :math:`O(n^2)` repulsion, and the picture changes completely:

===================== ============ ============ ============ ===============
library                  n = 1,000    n = 2,000    n = 5,000    scaling
===================== ============ ============ ============ ===============
openGraphVis (exact)       0.06 s       0.25 s       1.49 s    :math:`n^{1.95}`
python-igraph              0.09 s       0.33 s       1.89 s    :math:`n^{1.86}`
networkx                   1.91 s       5.72 s      30.98 s    :math:`n^{1.74}`
===================== ============ ============ ============ ===============

**igraph is 1.3x to 1.5x slower here, not the 85x the row above shows at
50,000 nodes.** Its Fruchterman-Reingold is about as fast as openGraphVis's
exact path; what it does not have is the tree. The honest statement of that
row is that openGraphVis is much faster than igraph on large graphs *because
it approximates and igraph cannot*, and roughly as fast when both compute the
same thing.

networkx stays **21x to 30x** slower even at matched asymptotics. That gap is
a real implementation difference -- its repulsion is a Python loop over nodes.

Only three sizes appear here because both sides are quadratic.

.. _benchmark-yifan-hu:

Yifan Hu against graph-tool's ``sfdp``
----------------------------------------

.. figure:: images/benchmark-yifan-hu.png
   :width: 100%
   :align: center
   :alt: Runtime against graph size for openGraphVis and graph-tool sfdp

**This is the cleanest comparison on the page**: the same algorithm from the
same paper, both Barnes-Hut, both compiled, both given ``C = 0.2``, and both
run to 200,000 nodes. openGraphVis is **7.6x to 15.7x** faster, widening with
size, and the two scale similarly -- :math:`n^{1.09}` against
:math:`n^{1.18}` -- so this is implementation rather than asymptotics.

At 200,000 nodes that is 8.9 s against 140 s.

If you want one number from this page, take it from this row.

Threads
-------

.. figure:: images/benchmark-threads.png
   :width: 100%
   :align: center
   :alt: Runtime and speedup against thread count

Eight threads take a 200,000-node ForceAtlas2 layout from 9.31 s to 3.07 s, a
**3.0x** speedup -- real, but well short of linear. Parallelism is over output
rows only, and a meaningful share of each iteration is the tree build and the
driver arithmetic around the parallel region, neither of which it covers.

The layout does not depend on the thread count. Every run above was checked to
produce bit-for-bit identical coordinates, which the library guarantees rather
than happening to achieve here: each node's sum runs sequentially in ascending
index order, and only the distribution of nodes across threads changes.

What was measured
-----------------

============== ==========================================================
measured       Apple M1 Pro (8 performance + 2 efficiency cores),
               macOS 26.5.1, Python 3.11.4
graphs         k-nearest-neighbor graphs (k = 15) over Gaussian blobs,
               1,000 to 200,000 nodes, built by ``bench_graphs.py``
work           50 iterations, one thread, best of 3 runs
versions       openGraphVis 0.1.0, graph-tool 3.6, python-igraph 1.0.0,
               networkx 3.6.1, ``fa2_modified``, numpy 2.4.6, scipy 1.17.1
============== ==========================================================

Best of N rather than the mean: the distribution is a floor plus whatever else
the machine is doing, and the floor is what is being measured. Nothing else
ran during the sweep.

Where a library is not plotted to 200,000 nodes it was capped so the sweep
finishes in a sensible time, and every cap is recorded in the data file rather
than left implicit: ``fa2`` and ``python-igraph`` at 50,000, networkx at
5,000. igraph needs about two and a half minutes for a single 50,000-node
point, so 200,000 would be roughly forty.

.. note::

   Wall clock is the one measurement here that CPU contention invalidates, and
   it is easy to get wrong without noticing. An earlier version of this sweep
   produced a dataset in which igraph measured 1.88 s at one point and 3.42 s
   at another, for the same library, the same size and the same graph --
   enough to turn "1.3x slower" into "2.3x slower".

   The harness now records the spread across a measurement's repeats, and
   ``benchmark_figures.py`` refuses to pass quietly when repeats disagree by
   more than 15% *and* by more than 50 ms, or when a library that appears in
   two comparisons at one size does not produce the same number twice.
   ``bench_sweep.py --repair`` re-measures exactly the records that rule
   rejects, at more repeats, and replaces one only if the new measurement is
   itself stable -- re-running until a number is likeable is how a benchmark
   becomes fiction.

   One point in the data published here is still flagged: networkx's default
   method at 1,000 nodes varies by about 18% between repeats even at five
   repeats, which looks like a property of that algorithm rather than of the
   machine. It is left flagged rather than quietly replaced.

Reproducing it
--------------

The numbers here are read from
:download:`benchmarks.json <data/benchmarks.json>`, which
``benchmark_figures.py`` draws without measuring anything itself, so the page
and the data cannot drift apart.

.. code-block:: text

    pip install networkx igraph fa2_modified matplotlib
    python docs/scripts/bench_graphs.py 1000 2000 5000 10000 20000 50000 100000 200000
    python docs/scripts/bench_sweep.py --out docs/source/data/benchmarks.json \
        --repeat 3 --graph-tool-python /path/to/graph-tool/env/bin/python
    python docs/scripts/benchmark_figures.py

``graph-tool`` is conda-only and links against its own Python, so it needs its
own environment; without ``--graph-tool-python`` the ``sfdp`` comparison is
skipped and the omission recorded. Build one wheel with
``maturin build --release`` and install that same wheel into both
environments, so every measurement runs bit-identical compiled code -- a debug
build is 10-50x slower and would invalidate the sweep silently.

``docs/scripts/README.md`` has the rest.

A caveat on all of it
---------------------

These measure throughput on one machine, on one family of graphs, at a fixed
iteration count with every convergence test disabled. That is the right setup
for comparing implementations and the wrong one for predicting what a run will
cost you.

A library that stops early is doing something useful, and this setup
deliberately takes that away from it: networkx at its default threshold would
finish the 2,000-node graph in 0.17 s rather than 11.2 s. What these numbers
support is "openGraphVis does a given amount of layout work faster", not
"openGraphVis reaches a good layout faster". The second claim needs a quality
measure, and this page does not have one.
