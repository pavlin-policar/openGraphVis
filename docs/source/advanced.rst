Advanced usage
==============

Mixing models and optimizers
----------------------------

An algorithm here is three things: a **force model**, which says which way each
node is pushed; an **optimizer**, which decides how far it actually moves; and
a set of published defaults tying them together. The first two are separate
objects, and any pairing works:

.. code-block:: python

    from openGraphVis.optimizers import GeometricCooling, Momentum

    openGraphVis.FruchtermanReingold(
        optimizer=Momentum(learning_rate=0.05)
    ).fit(graph)

    openGraphVis.ForceAtlas2(
        optimizer=GeometricCooling(step_length=0.1)
    ).fit(graph)

Each algorithm defaults to the optimizer it was published with, because the
pairing is usually load-bearing:

===================== ================================= =========================
algorithm             optimizer                         refiner
===================== ================================= =========================
`ForceAtlas2`         `AdaptiveSpeed`                   `AdaptiveSpeed`
`FruchtermanReingold` `LinearCooling`                   `GeometricCooling`
`YifanHu`             `AdaptiveStepLength`              `GeometricCooling`
`Noack`               `DeltaBarDelta`                   `DeltaBarDelta`
`SnapTFDP`            `Adam`                            --

===================== ================================= =========================


Yifan Hu's adaptive step length is what lets his model escape local minima,
and ForceAtlas2's adaptive speed is tuned against the magnitudes its own
forces produce. Substituting either changes the algorithm's character, not
just its speed.

`Noack` is the exception, because Noack's paper is about the energy and says
nothing about how to descend it. Its default,
:class:`~openGraphVis.optimizers.DeltaBarDelta`, is openTSNE's step rule --
per-coordinate gains, momentum, a per-node step cap -- ending in a phase
where the learning rate decays. It was chosen by running every optimizer in
the package across the family on a 70k-node nearest-neighbour graph:

* Hu's adaptive step stops itself after a few hundred iterations while the
  layout is still visibly moving.
* ForceAtlas2's adaptive speed is the best rule at ``a <= 1`` and diverges at
  ``a = 2``, where attraction grows with the square of the distance.
* Any rule at a fixed rate keeps oscillating at ``a = 0``. There an edge
  pulls equally hard at every length, the energy has a kink rather than a
  smooth minimum, and only a shrinking rate comes to rest.

``DeltaBarDelta`` is the only one that stays stable and comes to rest at every
exponent tested. It sets its rate from the layout it starts on, which is what
lets one rule serve forces orders of magnitude apart, and it runs every
iteration it is given, so it is slower than a rule that stops early -- two
to three times, on the graphs it was compared on.

`SnapTFDP` is the other exception, because its paper's step rule cannot
survive the change that makes it deterministic. SNAP-tFDP moves both nodes
of a pair the moment each sampled force is drawn, so a hub's hundred edges
move it a hundred small times, each seeing where the last left it. Here the
forces of an iteration are summed and applied together -- the only order
that stays bitwise identical across threads -- and a hub's summed force is a
hundred times any one of them. The paper's decaying step size, applied to
that, throws hubs out of the layout unless it is damped by degree, and
damped it falls far behind. UMAP 0.6 met the same change and answered it
with :class:`~openGraphVis.optimizers.Adam`, whose step is about one learning
rate long whatever the force's magnitude and whose first moment averages the
sampling noise away. On com-dblp from a random start it reaches a better
silhouette than ``DeltaBarDelta`` at 50 and at 200 iterations.

Every length in ``Noack`` is measured in its target spacing ``k``: the
repulsion strength is ``C k^(a - r)`` and the distance floor is
``dist_floor * k``. Changing ``k`` therefore rescales the layout and nothing
else, and ``k=1`` reproduces the convention of Noack's paper, where ``C`` is
the repulsion strength itself. The floor matters most below ``r = -1``: it
holds each pair's force coefficient at its value a floor apart, so inside the
floor the repulsion fades to zero, and a floor comparable to the spacing of
neighbouring nodes lets dense regions collapse. Measuring it in ``k`` keeps it
a small fraction of that spacing at any graph size.

A fitted layout's :class:`~openGraphVis.models.NoackModel` carries ``k`` as
well, so ``layout.optimize(n, dist_floor=f)`` applies the same floor that
``Noack(dist_floor=f)`` would. It derives its ``repulsion_strength`` as
``C k^(a - r)``, so overriding ``C``, ``k``, ``a`` or ``r`` carries through to
it; overriding ``repulsion_strength`` itself sets an absolute strength.



.. warning::

   An optimizer's scale has to suit the model it drives. ForceAtlas2's forces
   carry the product of two node masses and a scaling ratio, so they are
   orders of magnitude larger than Fruchterman-Reingold's. A temperature tuned
   for one throttles the other, and a step length tuned for one sends the
   other across the plane on its first iteration.

   The optimizers with a ``k`` or ``step_length`` argument take it in the units
   of the model's natural spring length, so deriving it from the model you are
   pairing with -- rather than from the one it shipped with -- is the reliable
   way to mix.

The reason mixing works at all is that a force is a force: every model returns
an ``(n, d)`` array, and every optimizer consumes one. Nothing in an optimizer
knows which model produced its input.

Per-level control in a multilevel run
-------------------------------------

A multilevel run does not use one model and one optimizer; it builds a fresh
pair for every level, because the force parameters are per-level state. The
estimator answers four questions for each level, and
:func:`~openGraphVis.multilevel.multilevel_layout` asks nothing else about the
algorithm it is driving:

``level_scale(n_samples)``
    The force parameter at the finest level -- ForceAtlas2's scaling ratio,
    the spring length ``k`` for the other two.

``build_model(scale, n_samples)``
    The force model at that scale.

``build_optimizer(scale)``
    The step rule for a level laid out from scratch.

``build_refiner(scale)``
    The step rule for a level inherited from a coarser one.

The split between the last two matters. The coarsest level runs the
algorithm's real optimizer, which for Yifan Hu can *grow* the step to escape a
minimum. The refinement levels must not: they start from a layout that is
already globally right, and a step large enough to escape a minimum is large
enough to destroy one. They use plain geometric cooling, which can only
shrink. ForceAtlas2 is the exception -- its adaptive speed starts from rest
and scales each node's step down by that node's own swinging, so a settled
layout is one it barely moves, and it needs no separate conservative variant.

Passing ``optimizer=`` overrides both. Every level starts from a new copy of
it, without whatever state a previous run left in the object, and a ``k`` or
``tol`` it leaves unset is filled from the estimator:

.. code-block:: python

    openGraphVis.YifanHu(
        multilevel=True, optimizer=Momentum(learning_rate=0.02)
    ).fit(graph)

The spring length is also per-level. A coarse layout is correct but too small
-- the finer graph has more nodes and needs more room -- so rather than
rescaling the coordinates, each finer level *reduces* the natural spring
length by :data:`~openGraphVis.base.GAMMA`, following Walshaw. That is why the
model is rebuilt per level instead of being constructed once and reused.

Combining a coarsening scheme with an optimizer
-----------------------------------------------

The coarsening scheme and the optimizer are independent choices, and both are
independent of the algorithm:

.. code-block:: python

    openGraphVis.ForceAtlas2(
        multilevel=True,
        coarsening="algebraic",
        optimizer=GeometricCooling(step_length=0.1),
    ).fit(graph)

Two interactions are worth knowing about.

**Aggressive coarsening wants a capable refiner.** ``landmark`` and ``mivs``
produce four or five levels where ``matching`` produces twelve, so each
prolongation hands the finer level a much rougher starting layout with much
more to fix. A refiner that can only shrink its step has fewer iterations of
useful movement to work with. Pairing aggressive coarsening with a fixed
conservative optimizer is the combination most likely to disappoint.

**Coincident nodes are a real failure mode, and the jitter is what prevents
it.** Under edge collapsing both nodes of a pair land on exactly the same
point, where the displacement between them is zero -- and so is the repulsion
meant to push them apart. They would stay welded together for the rest of the
run. :func:`~openGraphVis.multilevel.prolongate` perturbs them, with an
absolute rather than a relative displacement, precisely because a jitter
measured as a fraction of the local spread would be zero for the layouts that
need it most. ``mivs`` is the one scheme that mostly sidesteps this, because
its prolongation averages over the set members a node touches rather than
copying one of them.

Inspecting and interrupting a run
---------------------------------

A callback is handed an :class:`~openGraphVis.callbacks.IterationState` and
can stop the run by returning something truthy:

.. code-block:: python

    class Trace(openGraphVis.Callback):
        def __init__(self):
            self.history = []

        def optimization_about_to_start(self):
            self.history.clear()

        def __call__(self, state):
            self.history.append(
                (state.embedding.optimization_iters_, state.diagnostics)
            )

    trace = Trace()
    openGraphVis.FruchtermanReingold(
        callbacks=trace, callbacks_every_iters=10
    ).fit(graph)

``state.iteration`` counts from 1 within the current ``optimize`` call, or
within the current level of a multilevel run, and resets at the start of the
next one. A trajectory spanning several stages should read
``state.embedding.optimization_iters_`` instead, which accumulates.

The schedule runs on the accumulated count, not the per-call one: a callback
fires whenever ``optimization_iters_`` reaches a multiple of
``callbacks_every_iters``. Splitting a run into several ``optimize`` calls
therefore fires at the same points as running it in one, and a call shorter
than the period is not skipped, it fires if it crosses a multiple. The
corollary is that ``state.iteration`` at a firing need not itself be a
multiple of the period.

``state.diagnostics`` carries whatever the driving optimizer reports, under
that optimizer's own keys -- ``speed``, ``speed_efficiency``, ``swinging`` and
``traction`` for ForceAtlas2's adaptive speed, ``temperature`` for
Fruchterman-Reingold's cooling, and ``step_length``, ``energy`` and
``displacement`` for Yifan Hu's step length. ForceAtlas2's four are also
exposed directly on the state as a convenience, and are ``None`` under any
other optimizer.

``state.forces`` is the raw model output before the optimizer touches it,
which is the quantity the NumPy specification defines -- not what the node
actually moves.

Stopping early normally just returns the layout. Passing
``propagate_exception=True`` to ``optimize`` instead raises
:class:`~openGraphVis.callbacks.OptimizationInterrupt`, which carries the
layout as ``final_embedding``; the run is interrupted between iterations, so
that layout is complete and can be optimized further:

.. code-block:: python

    from openGraphVis import OptimizationInterrupt

    layout = openGraphVis.ForceAtlas2(
        callbacks=lambda state: state.iteration >= 100, callbacks_every_iters=25
    ).prepare_initial(graph)
    try:
        layout.optimize(500, inplace=True, propagate_exception=True)
    except OptimizationInterrupt as stop:
        layout = stop.final_embedding

Callbacks in a multilevel run
-----------------------------

A multilevel fit is a sequence of levels rather than one loop, and callbacks
fire throughout it, at whichever levels the schedule falls in. ``state.level``
says which, numbered so that 0 is the finest -- the graph you passed in -- and
``state.n_levels`` says how many there are. Levels are laid out coarsest
first, so ``level`` counts down.

The layout a callback is handed is the *current level's*, which above level 0
has fewer nodes than the graph you passed in. Anything assuming a fixed node
count -- a scatter plot's offsets, an array indexed by node, a comparison
against known labels -- has to check the level first:

.. code-block:: python

    def __call__(self, state):
        if state.level == 0:                  # the graph that was passed in
            self.history.append(np.asarray(state.embedding))

``state.iteration`` restarts at each level, the same way it restarts at each
``optimize`` call. ``state.embedding.optimization_iters_`` is the counter that
runs on down the hierarchy, and it is the one the schedule follows: callbacks
fire once every ``callbacks_every_iters`` iterations of the whole descent, so
a run whose levels are each shorter than the period is still watched, by
whichever levels the multiples fall in. ``optimization_about_to_start`` fires
once for the whole descent, not once per level, so a callback that clears its
history there keeps the whole run.

Stopping part of a run
~~~~~~~~~~~~~~~~~~~~~~

Returning ``True`` ends the whole run, wherever it is asked for. A layout of a
coarse graph is not an answer to the question you asked -- it has the wrong
number of points -- so the run finishes descending the hierarchy without
refining anything, and what comes back is a complete layout of your own graph
that can be optimized further. A poor one, if you stopped high up.

:class:`~openGraphVis.callbacks.StopSignal` says how much to stop:

.. code-block:: python

    from openGraphVis import StopSignal

    class StopWhenSettled(openGraphVis.Callback):
        def __call__(self, state):
            if plateaued(state.diagnostics):
                return StopSignal.THIS_LEVEL   # descend to the next level
            if state.level == 0 and self.good_enough:
                return StopSignal.WHOLE_RUN    # the same as returning True

``THIS_LEVEL`` is a convergence criterion of your own: it ends the level and
the run carries on to the next. Both members are truthy, so the rule is
unchanged -- a falsy return continues and anything else stops something.

What the run leaves behind
~~~~~~~~~~~~~~~~~~~~~~~~~~

The coarse levels are where a run's global structure was actually decided, so
they are kept rather than discarded. ``layout.hierarchy_`` holds them, finest
first:

.. code-block:: python

    layout = openGraphVis.YifanHu().fit(graph)

    layout.hierarchy_.sizes             # [1797, 928, 475, ..., 3, 2]
    layout.hierarchy_.optimization_iters_

    coarse = layout.hierarchy_[-1]      # the coarsest level
    coarse.n_samples                    # 2
    coarse.n_iter                       # iterations spent there
    coarse.stopped_by                   # "converged", "budget", or a StopSignal
    coarse.embedding.optimize(50)       # a layout in its own right

``stopped_by`` is what tells a callback's stop apart from the optimizer's own
convergence criterion, which otherwise both simply end a level early.

Keeping every level costs about one more copy of the graph and its layout,
whatever the depth of the hierarchy, because coarsening is geometric: the
levels below the finest sum to roughly the size of the finest one again.
A single-level fit records nothing and ``hierarchy_`` is ``None``.

Controlling the repulsion approximation
---------------------------------------

``theta`` is the Barnes-Hut opening angle: a cell is accepted as a single
point when its size divided by the distance to it falls below ``theta``.
Smaller is more accurate and slower, and 0 is the exact sum.

.. code-block:: python

    openGraphVis.ForceAtlas2(repulsion_method="bh", theta=0.2).fit(graph)

.. note::

   ``theta`` is not comparable across libraries. openGraphVis's *size* is the
   side of the subdivided square, while some other implementations use twice
   the largest distance from a region's center of mass to a node in it. The
   same numeric ``theta`` therefore buys different accuracy in each, and
   comparing two libraries at a matched ``theta`` compares nothing in
   particular.

The exact sum is available at any size and is what the approximation is
verified against:

.. code-block:: python

    exact = openGraphVis.ForceAtlas2(repulsion_method="exact", n_iter=100)

Beyond :data:`~openGraphVis.base.MAX_BARNES_HUT_COMPONENTS` (8) components the
tree could split a cell into more than 256 children, so ``"bh"`` raises there and
``"auto"`` falls back to the exact sum.

Tuning a sampled repulsion
--------------------------

A sampler's cost and noise are both set by ``negative_samples``, the draws
per edge: node ``i`` draws ``k * nnz_i + ceil(k * nnz / n)`` negatives per
iteration, ``nnz_i`` being its stored edges. That is SNAP-tFDP's count --
``k`` along each of a node's own edges, and as many again on average as
somebody else's negative -- and it means an isolated node still feels a
repulsion. The noise in each node's push falls as one over the square root
of ``k``; the cost rises linearly.

:class:`~openGraphVis.sampling.UniformSampler` draws each negative uniformly with the
probability the model's repulsion asks for and in proportion to node mass
otherwise, and weights it by the inverse of that probability. The share
changes the noise, never the expectation: a repulsion carrying the pushing
node's mass is drawn by mass, and t-FDP's additive ``m_i + m_j`` in
proportion to the pair weight, which is SNAP-tFDP's own distribution.

:class:`~openGraphVis.sampling.ProjectionSampler` trades the expectation for focus.
``selection_range`` is how many nodes the window around each node holds,
never fewer than 200; while it covers the whole graph the sampler is uniform
and unbiased, and below that each draw carries a constant scale, started at
UMAP's ``(range / n) ** 0.75`` and adjusted every ten iterations through the
first half of a run by comparing the push of window draws with that of
uniform ones. A window much narrower than the graph pulls the layout in:
on com-dblp, a window of 20 000 of its 317 000 nodes left the layout at less
than half the uniform sampler's size after 50 iterations, and at 60% of it
after 200. Turning the adjustment off with
``adaptation_samples=0`` falls back to ``range / n``, the scale that makes
the window's own sum unbiased and ignores everything outside it.

Floating-point precision
------------------------

A layout is computed in its graph's dtype: a float32 adjacency matrix is laid
out in float32, and any other -- float64, or an integer one -- in float64.
The graph, the node weights and the positions the layout carries all share
that dtype, because the kernels take them together and never cast. On a graph
of millions of nodes float32 halves the memory and roughly doubles the kernel
throughput.

.. code-block:: python

    layout = openGraphVis.ForceAtlas2().fit(graph.astype(np.float32))
    layout.dtype                  # float32, as are layout.adj and layout.mass

A starting array passed as ``initialization`` decides the dtype instead on a
single-level fit, so float32 coordinates are a way to run a float64 graph in
float32. A multilevel fit lays every level out in the graph's dtype, and
casts the array to it.


Writing your own
----------------

A **force model** subclasses :class:`~openGraphVis.models.ForceModel` and
answers three things: ``knobs()``, returning its parameters as its
constructor's keyword arguments; ``node_weights(adj)``, the per-node weights
its repulsion scales by; and either the compiled ``backend_name`` or an
override of ``forces()`` computing them in NumPy. Because ``knobs()`` doubles
as the constructor's arguments, ``with_overrides()`` comes for free -- which
is what lets ``optimize(gravity=0.1)`` work.

Those knobs are also what reaches the backend. A model carrying a parameter
the kernels never see -- one that shapes the masses rather than the force,
as :class:`~openGraphVis.models.NoackModel`'s ``hub_repulsion`` does --
narrows them by overriding ``backend_knobs()``. ``optimize`` still honours
such a parameter: when an override changes what ``node_weights`` returns, the
call runs on the overridden model's weights, and otherwise on the layout's
``mass`` as it stands, including masses assigned to it by hand.


An **optimizer** subclasses :class:`~openGraphVis.optimizers.Optimizer` and
implements ``step(positions, forces)``, advancing ``positions`` in place and
returning a dict of diagnostics. ``prepare(positions, mass, n_iter)`` is
called before every run, including a resumed one, so a schedule that depends
on the iteration budget restarts there. Define ``converged`` if the rule has a
stopping criterion.

.. code-block:: python

    import numpy as np
    from openGraphVis.optimizers import Optimizer

    class FixedStep(Optimizer):
        """Move every node a fixed distance along its force."""

        def __init__(self, step_length=0.1):
            self.step_length = step_length

        def step(self, positions, forces):
            norms = np.linalg.norm(forces, axis=1, keepdims=True)
            direction = forces / np.maximum(norms, 1e-12)
            positions += self.step_length * direction
            return {"step_length": self.step_length}

    openGraphVis.FruchtermanReingold(optimizer=FixedStep(0.05)).fit(graph)

A whole **algorithm** subclasses :class:`~openGraphVis.base.LayoutEstimator`
and answers ``level_scale``, ``build_model``, ``build_optimizer`` and
``build_refiner``. Validation, initialization, ``fit``, ``prepare_initial``,
the exact-versus-Barnes-Hut decision and the multilevel driver all come from
the base, and the Barnes-Hut tree, the blocked descent and the vector
summation are model-independent.

If the force law itself is new, it also needs a ``RepulsionLaw`` or
``EdgeLaw`` in the Rust core, and -- non-negotiably -- a pure-NumPy function
that is its frozen specification, which the compiled kernel is verified
against and never the reverse.
