Usage
=====

The graph
---------

Every algorithm takes one argument: a symmetric adjacency matrix, sparse or
dense, with non-negative weights. It is validated rather than repaired -- the
kernels reduce over rows and the specifications over columns, and the two
agree only if the matrix is symmetric, so an asymmetric one is rejected
instead of being quietly laid out as its transpose.

A k-nearest-neighbor graph is directed as built, so symmetrize it first:

.. code-block:: python

    from sklearn.datasets import load_digits
    from sklearn.neighbors import kneighbors_graph

    X, y = load_digits(return_X_y=True)
    graph = kneighbors_graph(X, n_neighbors=15, mode="connectivity")
    graph = graph.maximum(graph.T)

A first layout
--------------

.. code-block:: python

    import openGraphVis

    embedding = openGraphVis.ForceAtlas2(n_iter=500, random_state=0).fit(
        graph, initialization="spectral"
    )

    import matplotlib.pyplot as plt
    plt.scatter(*embedding.T, c=y, s=5, cmap="tab10")

``fit`` returns a :class:`~openGraphVis.base.LayoutEmbedding`, which is a numpy
array -- index it, plot it, pass it anywhere an array goes -- that also
remembers the graph it came from, the force model, and the optimizer's state.

Continuing a layout
-------------------

Because the embedding carries that state, a run can be picked up where it
stopped rather than restarted:

.. code-block:: python

    embedding = embedding.optimize(n_iter=100)

The positions and whatever the optimizer carries between iterations pick up
where they stopped: ForceAtlas2's speed, Yifan Hu's step length, Noack's
gains and calibrated rate. A multilevel fit hands on its finest level's
state where the refinement ran the same rule. A step length that had
converged restarts at a tenth of its initial value, so that there is movement
left to make.

A schedule written against the iteration budget starts again:
Fruchterman-Reingold's temperature returns to one tenth of the layout's
current width and cools to zero over the new ``n_iter``. Splitting one run
into several calls therefore gives a different layout under some optimizers;
:doc:`animation` lists which.

``optimize`` also accepts any parameter of the model, the optimizer or the
run, so a later stage can be given its own settings without rebuilding the
estimator:

.. code-block:: python

    embedding = embedding.optimize(n_iter=100, gravity=0.1, n_jobs=-1)

The names are the ones the estimators take, ``repulsion_method``,
``negative_samples`` and ``C`` included. Coefficients that follow from a
parameter follow the override too, so ``k=1.0`` changes the repulsion's
strength along with the spring length.

It returns a new embedding by default and leaves the original alone. Pass
``inplace=True`` to modify in place, which avoids a copy of the coordinates on
a large graph. A copy made with ``copy()`` or ``copy.deepcopy`` has its own
model and optimizer as well, so optimizing it leaves the original where it was.

Only a whole layout can be optimized. A slice or a reordering such as
``embedding[order]`` no longer matches the graph, and its ``optimize`` raises
``ValueError``.

To drive the optimization yourself, ``prepare_initial`` builds the layout
without running any iterations:

.. code-block:: python

    layout = openGraphVis.ForceAtlas2(random_state=0).prepare_initial(graph)
    layout = layout.optimize(50, inplace=True)   # inspect between stages
    layout = layout.optimize(50, inplace=True)

Choosing an algorithm
---------------------

The five share their run arguments (``n_iter``, ``initialization``,
``repulsion_method``, callbacks and so on) and return the same kind of object,
so switching between them is a one-word change. Each model adds its own
parameters, and :class:`~openGraphVis.SnapTFDP` has no Barnes-Hut, ``theta``
or multilevel mode:

.. code-block:: python

    openGraphVis.ForceAtlas2(n_iter=500).fit(graph)          # clustered layouts
    openGraphVis.FruchtermanReingold(n_iter=500).fit(graph)  # the classic default
    openGraphVis.YifanHu(n_iter=500).fit(graph)              # meshes, large graphs
    openGraphVis.Noack(n_iter=500).fit(graph)                # exponents of your own
    openGraphVis.SnapTFDP(n_iter=50).fit(graph)              # communities, at scale

They differ in three places -- the force law, the step rule, and the defaults
their papers specify -- and share everything else.
:class:`~openGraphVis.ForceAtlas2` separates clusters most aggressively, which
is why Gephi uses it for community structure.
:class:`~openGraphVis.FruchtermanReingold` is the one most readers already
know; it is what ``networkx.spring_layout`` implements.
:class:`~openGraphVis.YifanHu` is the strongest on meshes and large sparse
graphs, and is what Graphviz and graph-tool call ``sfdp``.
:class:`~openGraphVis.Noack` is the family the other three are members of,
with the two force exponents left as parameters; its defaults are Noack's
LinLog. Reach for it when the exponent you want is one the named
three do not offer -- at their own exponents they are the faster way to the
same drawing. :class:`~openGraphVis.SnapTFDP` is t-FDP's bounded force under
a degree weight that draws communities tight and spaces them by how many
edges join them, with a sampled repulsion that costs :math:`O(|E|)` per
iteration rather than :math:`O(n \log n)`; it is the one to reach for on
graphs of millions of nodes.

Each has a functional shorthand taking the same keywords, and the
best-known algorithms carry the name their other implementations use:

.. code-block:: python

    openGraphVis.forceatlas2(graph, lin_log=True)
    openGraphVis.fruchterman_reingold(graph)   # openGraphVis.spring_layout is the same
    openGraphVis.yifan_hu(graph)               # openGraphVis.sfdp is the same
    openGraphVis.noack(graph, a=0.5, r=-1.5)   # openGraphVis.linlog pins (0, -1)
    openGraphVis.snap_tfdp(graph)

Note the differing defaults: ``ForceAtlas2`` runs 100 iterations,
``SnapTFDP`` the paper's 50 and the other three 500, and ``YifanHu`` and
``Noack`` are multilevel out of the box where the others are not.
``SnapTFDP`` has no multilevel mode at all; its paper's point is that it
does not need one.


Initialization
--------------

The starting positions matter more than they look like they should, because a
force layout only ever finds the nearest minimum to wherever it began.

``"random"`` is the default and is what the four older papers specify;
SNAP-tFDP starts from pivot MDS, which is not implemented here.

``"spectral"`` starts from the leading eigenvectors of the graph Laplacian,
which already carry the coarse structure, so the run spends its iterations
refining rather than untangling:

.. code-block:: python

    openGraphVis.ForceAtlas2().fit(graph, initialization="spectral")

An array works too, which is how a layout is seeded from another layout --
a previous run, a different algorithm, or coordinates from somewhere else
entirely:

.. code-block:: python

    start = openGraphVis.YifanHu(n_iter=200).fit(graph)
    refined = openGraphVis.ForceAtlas2(n_iter=200).fit(graph, initialization=start)

Exact and approximate repulsion
-------------------------------

Attraction runs along edges, of which a sparse graph has few. Repulsion acts
between every pair of nodes, which is the whole cost of the algorithm.
Computing it exactly is :math:`O(n^2)`; approximating distant groups of nodes
by their center of mass with a Barnes-Hut tree is :math:`O(n \log n)`.

``repulsion_method="auto"``, the default, uses the tree above
:data:`~openGraphVis.base.BARNES_HUT_THRESHOLD` (1000) nodes and the exact sum
below it. Force either with ``"exact"`` or ``"bh"``, and control the
approximation with ``theta`` -- smaller is more accurate and slower, 0.5 is
the default:

.. code-block:: python

    openGraphVis.ForceAtlas2(repulsion_method="exact").fit(graph)
    openGraphVis.ForceAtlas2(repulsion_method="bh", theta=0.2).fit(graph)

Any embedding dimensionality works. Barnes-Hut splits a cell into
up to :math:`2^d` children, so it is capped at
:data:`~openGraphVis.base.MAX_BARNES_HUT_COMPONENTS` (8) components; above
that ``"auto"`` falls back to the exact sum:

.. code-block:: python

    openGraphVis.ForceAtlas2(n_components=3).fit(graph)

Sampled repulsion
-----------------

The third way to compute the repulsion is not to compute it: each node draws
a few other nodes at random, a few per edge, and is pushed by those alone,
each draw weighted so that the pushes add up to the full repulsion on
average. That is how UMAP and SNAP-tFDP lay out millions of points, and it
costs :math:`O(|E|)` per iteration with no tree to build. Every algorithm
accepts it:

.. code-block:: python

    openGraphVis.ForceAtlas2(repulsion_method="sampled").fit(graph)
    openGraphVis.Noack(repulsion_method=openGraphVis.UniformSampler(negative_samples=5)).fit(graph)

``"sampled"`` draws uniformly over the graph, which is an unbiased estimate of
the exact field: the layout follows the same forces, plus noise that shrinks
as ``negative_samples`` grows. :class:`~openGraphVis.sampling.ProjectionSampler` is
UMAP 0.6's hard-negative mining instead. It draws from the nodes nearest each
node along a random direction, so the draws land where the repulsion is
strong, and weights them by a calibrated constant rather than by their
probability -- an estimate deliberately biased toward near pairs, which on
very large graphs buys accuracy where it matters:

.. code-block:: python

    sampler = openGraphVis.ProjectionSampler(selection_range=200_000)
    openGraphVis.SnapTFDP(repulsion_method=sampler).fit(graph)

The draws are seeded from ``random_state``, and the result is bitwise
identical for any ``n_jobs``, as every other repulsion here is. A layout
optimized in stages also draws exactly what one run of the same length does,
because each iteration's draws are keyed on the layout's own iteration count.
``"auto"`` never picks sampling: an estimate of the force is a choice to
make, not a default to fall into. See :mod:`openGraphVis.sampling`.

Threads
-------

``n_jobs`` follows the scikit-learn convention: ``-1`` uses every processor,
``-2`` all but one.

.. code-block:: python

    openGraphVis.ForceAtlas2(n_jobs=-1).fit(graph)

**The layout does not depend on this choice.** Parallelism is over output rows
only and each node's sum runs sequentially in ascending index order, so a run
on eight threads produces bit-for-bit the same coordinates as a run on one.
Reproducing a result therefore needs only ``random_state``, not a matching
thread count.

Multilevel coarsening
---------------------

A large graph started from random positions settles into a tangle that no
amount of further iteration undoes. The nodes are moved one at a time by local
forces, and once the global arrangement is wrong, no local move fixes it.

Coarsening decides the global structure on a graph small enough to get right,
then hands that answer down: merge nodes into groups until the graph is tiny,
lay the tiny graph out, then place each fine node where its group ended up and
refine. Repeat, one level at a time, until the original graph is back.

.. code-block:: python

    openGraphVis.FruchtermanReingold(multilevel=True).fit(graph)
    openGraphVis.ForceAtlas2(multilevel=True, coarsening="algebraic").fit(graph)

:class:`~openGraphVis.YifanHu` runs this way by default because his paper
defines the algorithm that way, and :class:`~openGraphVis.Noack` follows it.
The other two default to off, since their papers predate the scheme.


How much it buys is easiest to see on a graph whose correct layout is known.
On a 20x20 mesh -- whose minimum-energy layout is the mesh itself -- single-level
:class:`~openGraphVis.YifanHu` reaches a correlation between layout and mesh
distances of 0.64 to 0.98 over ten seeds (median 0.76), and multilevel 0.98 to
0.99.

Speed is a side effect rather than the point. Every level starts from a layout
that is already nearly right and so needs far fewer iterations than a run from
scratch, which is why the whole multilevel algorithm costs no more than about
twice the single-level one despite laying out every level of a hierarchy.

Five coarsening schemes decide how nodes are grouped, and they are
interchangeable:

.. code-block:: python

    openGraphVis.YifanHu(coarsening="hybrid").fit(graph)

``"matching"`` is the default and pairs up adjacent nodes; ``"hybrid"`` is
Yifan Hu's own; ``"mivs"``, ``"algebraic"`` and ``"landmark"`` group
differently again. Which to reach for, and what each does to a graph, is
:doc:`its own page <coarsening-schemes>`.

Watching a run
--------------

Callbacks fire during optimization. Each is handed an
:class:`~openGraphVis.callbacks.IterationState` describing the run so far, and
a truthy return value stops the optimization early:

.. code-block:: python

    class Snapshot(openGraphVis.Callback):
        def __call__(self, state):
            print(state.iteration, state.embedding.std(), state.speed)
            return state.swinging > 10 * state.traction

    openGraphVis.ForceAtlas2(
        callbacks=Snapshot(), callbacks_every_iters=25
    ).fit(graph)

A multilevel fit is a sequence of levels rather than one loop, and callbacks
fire throughout it, every ``callbacks_every_iters`` iterations of the whole
descent. ``state.level`` says which, counting down from
``state.n_levels - 1`` to 0 -- the graph you passed in. The layout a callback
is handed is that level's own, so above level 0 it has fewer nodes, and
anything indexed by node has to check first:

.. code-block:: python

    def __call__(self, state):
        if state.level == 0:
            self.history.append(np.asarray(state.embedding))

Returning ``True`` ends the whole run. To end only the level being watched and
carry on to the next, return
:attr:`StopSignal.THIS_LEVEL <openGraphVis.callbacks.StopSignal.THIS_LEVEL>`.
Either way the run finishes descending the hierarchy, so what comes back is
always a layout of the graph you passed in. The levels it went through are
kept as ``layout.hierarchy_``.

:doc:`advanced` covers all of this in full, along with what each level records
about how it ended.

``verbose=True`` prints per-level and per-iteration progress without any
callback of your own.

scikit-learn pipelines
----------------------

:mod:`openGraphVis.sklearn` mirrors all five estimators as transformers.

``fit_transform`` returns a plain array, as a scikit-learn transformer must,
and the full resumable layout stays available as ``embedding_``:

.. code-block:: python

    from openGraphVis.sklearn import YifanHu

    model = YifanHu(n_iter=200)
    positions = model.fit_transform(graph)   # np.ndarray
    model.embedding_                         # the resumable HuLayout
