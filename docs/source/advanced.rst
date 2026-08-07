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
===================== ================================= =========================

Yifan Hu's adaptive step length is what lets his model escape local minima,
and ForceAtlas2's adaptive speed is tuned against the magnitudes its own
forces produce. Substituting either changes the algorithm's character, not
just its speed.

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

Passing ``optimizer=`` overrides both, on every level:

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

.. warning::

   Callbacks do not fire during a **multilevel** fit. The per-level runs do
   not receive them, so neither the tracing nor the early stop above happens
   while the hierarchy is being laid out, and a callback asking to stop is
   ignored. This affects ``YifanHu`` by default, since it is multilevel out of
   the box, and either of the other two run with ``multilevel=True``.

   Callbacks attached to the estimator *are* carried onto the returned layout,
   so they fire normally on any subsequent ``optimize`` call:

   .. code-block:: python

       layout = openGraphVis.YifanHu(callbacks=trace).fit(graph)  # trace silent
       layout = layout.optimize(100)                              # trace fires

``state.iteration`` counts from 1 within the current ``optimize`` call and
resets on the next one, so a trajectory spanning several stages should read
``state.embedding.optimization_iters_`` instead, which accumulates.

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

    layout = openGraphVis.ForceAtlas2().prepare_initial(graph)
    try:
        layout.optimize(500, inplace=True, propagate_exception=True)
    except OptimizationInterrupt as stop:
        layout = stop.final_embedding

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
tree would need more than 256 children per cell, so ``"bh"`` raises there and
``"auto"`` falls back to the exact sum.

Writing your own
----------------

A **force model** subclasses :class:`~openGraphVis.models.ForceModel` and
answers three things: ``knobs()``, returning its parameters as the backend's
keyword arguments; ``node_weights(adj)``, the per-node weights its repulsion
scales by; and either the compiled ``backend_name`` or an override of
``forces()`` computing them in NumPy. Because ``knobs()`` doubles as the
constructor's arguments, ``with_overrides()`` comes for free -- which is what
lets ``optimize(gravity=0.1)`` work.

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
