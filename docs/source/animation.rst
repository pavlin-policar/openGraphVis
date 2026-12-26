Animating a layout
==================

A force layout is a simulation, and watching it run tells you things a final
picture does not: whether it untangled or merely stopped, which clusters
formed early and which were still drifting at the end, and whether the run
needed more iterations than it was given.

.. figure:: images/forceatlas2-digits.gif
   :width: 460px
   :align: center
   :alt: ForceAtlas2 laying out a k-nearest-neighbor graph of handwritten digits

   ForceAtlas2 on a 15-nearest-neighbor graph of the handwritten digits,
   started from random positions and colored by digit. Reproduce with
   ``python docs/scripts/animation_figures.py``.

Recording the frames
--------------------

A callback is handed the layout at each iteration it fires on, and the
positions it receives are already a copy, so keeping them is safe:

.. code-block:: python

    import numpy as np
    import openGraphVis

    class Recorder(openGraphVis.Callback):
        def __init__(self):
            self.frames = []

        def optimization_about_to_start(self):
            self.frames.clear()

        def __call__(self, state):
            self.frames.append(np.asarray(state.embedding))

    recorder = Recorder()
    layout = openGraphVis.ForceAtlas2(
        n_iter=300,
        random_state=0,
        callbacks=recorder,
        callbacks_every_iters=3,
    ).fit(graph, initialization="random")

    frames = recorder.frames + [np.asarray(layout)]

``callbacks_every_iters`` is the frame rate. Every iteration is almost always
more frames than an animation needs and costs a full copy of the layout each
time; every third is a good starting point for a few hundred iterations.

Rendering it
------------

Matplotlib will write a GIF through Pillow, so nothing else needs installing:

.. code-block:: python

    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    final = frames[-1]
    centre = (final.max(axis=0) + final.min(axis=0)) / 2
    span = np.ptp(final, axis=0).max() / 2 * 1.10

    fig, ax = plt.subplots(figsize=(4.5, 4.5), dpi=100)
    ax.set_xlim(centre[0] - span, centre[0] + span)
    ax.set_ylim(centre[1] - span, centre[1] + span)
    ax.set_aspect("equal")
    ax.axis("off")

    scatter = ax.scatter(*frames[0].T, c=labels, s=6, cmap="tab10", linewidths=0)

    def draw(index):
        scatter.set_offsets(frames[index])
        return (scatter,)

    animation = FuncAnimation(fig, draw, frames=len(frames), interval=50, blit=False)
    animation.save("layout.gif", writer=PillowWriter(fps=20), dpi=100)

Four details do most of the work here, and three of them are things that go
wrong silently.

**Fix the axes, and centre them on the layout.** Recomputing the limits per
frame makes the camera chase the layout, which looks like nothing is
happening: the graph fills the frame from the first iteration to the last.
Setting them from the *final* extent instead means the run is watched
expanding into place. Centre on that extent rather than on the origin -- a
force layout is free to drift, and a window centred at the origin clips it.

**Use** ``set_offsets`` **rather than redrawing.** Clearing the axes and
calling ``scatter`` again each frame is slower by a wide margin.

**Turn blitting off when saving.** Blitting caches the background and redraws
only the animated artists, which is what an interactive backend wants; a
writer saving to a file grabs the whole canvas regardless.

**Give the figure a whole number of pixels.** ``figsize`` times ``dpi`` has to
land on an integer. ``4.6 * 100`` is ``459.99...``, which gets truncated in one
place and rounded in another, and every row of the saved frame comes out
shifted a pixel from the one above it -- the animation is sheared, diagonally,
with horizontal text rendered at an angle. ``4.5 * 100`` is exactly 450 and is
fine. This one is worth knowing about because a sheared GIF still plays, and
nothing anywhere reports an error.

For a long or large animation, write MP4 instead — a GIF is limited to 256
colors and its files grow quickly:

.. code-block:: python

    animation.save("layout.mp4", writer="ffmpeg", fps=20)

Watch the memory
----------------

Each frame is a full copy of the layout: ``n_samples * n_components * 8``
bytes. That is nothing on the digits graph and is not nothing on a large one
-- 50,000 nodes in two dimensions is 800 KB per frame, so a hundred frames is
80 MB of retained snapshots.

On a large graph, either raise ``callbacks_every_iters``, or render each frame
inside the callback and keep the image rather than the coordinates, or record
a subsample of the nodes:

.. code-block:: python

    class Subsampled(openGraphVis.Callback):
        def __init__(self, index):
            self.index = index
            self.frames = []

        def __call__(self, state):
            self.frames.append(np.asarray(state.embedding)[self.index])

    rng = np.random.default_rng(0)
    sample = rng.choice(graph.shape[0], size=min(5000, graph.shape[0]), replace=False)
    recorder = Subsampled(sample)

Choosing the frames
-------------------

A force layout does most of its visible work early: the first few dozen
iterations pull the structure out of the noise, and the rest is refinement
that barely moves a pixel. A uniform frame interval spends most of the
animation on the part where nothing changes.

Recording every iteration and then keeping a geometric subset gives an
animation that slows down as the layout settles:

.. code-block:: python

    steps = np.unique(np.geomspace(1, len(recorder.frames), 120).astype(int)) - 1
    frames = [recorder.frames[i] for i in steps]

.. warning::

   A **multilevel** run fires callbacks at every level, and the layout each
   one is handed is that level's own -- so the frames change shape partway
   through, and ``set_offsets`` raises on the first one that does. ``YifanHu``
   is multilevel by default.

   Record the finest level, which is the graph you passed in:

   .. code-block:: python

       def __call__(self, state):
           if state.level == 0:
               self.frames.append(np.asarray(state.embedding))

   That animates the refinement of the full graph, which is the part worth
   watching: the coarse levels are a handful of points each. To animate the
   whole descent instead, keep ``state.level`` alongside each frame and build
   a new scatter whenever it changes.

Animating stages by hand
------------------------

``prepare_initial`` and ``optimize`` give frame-by-frame control without a
callback:

.. code-block:: python

    layout = openGraphVis.ForceAtlas2(random_state=0).prepare_initial(graph)

    frames = [np.asarray(layout).copy()]
    for _ in range(100):
        layout = layout.optimize(3, inplace=True)
        frames.append(np.asarray(layout).copy())

.. warning::

   **Whether this is the same run as a single** ``optimize(300)`` **depends on
   the optimizer.** :meth:`~openGraphVis.optimizers.Optimizer.prepare` runs at
   the start of every ``optimize`` call, so an optimizer whose schedule is
   written against the iteration budget restarts that schedule each time.

   Splitting 30 iterations into ten calls of three, on the digits graph:

   ========================================== ==========================
   optimizer                                  split against one call
   ========================================== ==========================
   ``AdaptiveSpeed`` (ForceAtlas2)            bit-for-bit identical
   ``AdaptiveStepLength`` (Yifan Hu)          bit-for-bit identical
   ``LinearCooling`` (Fruchterman-Reingold)   completely different
   ``DeltaBarDelta`` (Noack)                  different
   ``Adam`` (SNAP-tFDP)                       completely different
   ========================================== ==========================

   ForceAtlas2's and Yifan Hu's rules carry their state across calls and have
   no fixed schedule to restart, so splitting them costs nothing -- until Yifan
   Hu's converges, where one run would stop and a further call restarts the
   step. Linear
   cooling is written to reach zero temperature at the end of its budget:
   ten calls reheat it ten times, each to a tenth of the layout's width, and
   the layout that comes out is not a slower version of the same answer but
   a different one. On this graph the median node lands a quarter of the
   layout's width from where a single call puts it, nearly as far as a
   different random seed moves it. SNAP-tFDP's Adam restarts its warm-up and
   its moments, and lands about as far off. Noack's delta-bar-delta keeps its
   gains, velocity and learning rate across calls but decays the rate over the
   last quarter of every call, so ten calls decay ten times; on this graph the
   median node lands 3% of the layout's width from where a single call puts it.

   So this loop is safe for animating ForceAtlas2 and Yifan Hu, close for
   Noack, and misleading for Fruchterman-Reingold and SNAP-tFDP. Use a callback whenever the animation is meant to
   show the run a user would actually get; reach for the loop when the point
   is to inspect or change something between stages.
