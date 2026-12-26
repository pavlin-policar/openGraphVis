"""The multilevel scheme (Hu 2005, section 5).

A force-directed layout is gradient descent on an energy with an enormous
number of local minima, and it moves one node at a time. Started from random
positions, a large graph settles into a tangle that no amount of further
iteration undoes -- Hu shows a 936-vertex mesh where the single-level
algorithm is still a hairball after 70 iterations and the multilevel one has
it nearly untangled.

The fix is to decide the global structure on a graph small enough that there
is almost nothing to get wrong, then hand that answer down::

    coarsen the graph until it is tiny
    lay out the tiny graph from random positions
    for each level, finest last:
        place each fine node where its coarse node ended up
        jitter, then refine

Speed is a side effect rather than the point. Every level starts from a
layout that is already nearly right, so it needs far fewer iterations than a
run from scratch; Hu measures the whole multilevel algorithm at no more than
twice the cost of the single-level one and often less.

Three details carry most of the weight
--------------------------------------

**The spring length shrinks as the graph grows.** A coarse layout is correct
but too small: the finer graph has more nodes and needs more room. Hu handles
this for the spring-electrical model the way Walshaw does -- by leaving the
coordinates alone and *reducing* the natural spring length at each finer
level, ``K_fine = K_coarse / gamma``. So ``K`` is per-level state, not a
constant, which is why the estimator rebuilds its model at every level rather
than reusing one.

**Prolongated nodes must be separated.** Under edge collapsing, both nodes of
a collapsed pair land on exactly the same point. Coincident nodes have a zero
displacement between them, so the repulsion that should push them apart is
zero times a bounded coefficient -- they would stay welded together for the
rest of the run. Hu perturbs them randomly and so does this.

**Each estimator chooses its refiner.** A refinement level starts from a
layout that is already globally right, and a step large enough to escape a
minimum is large enough to destroy it. So where Yifan Hu's coarsest level runs
the adaptive step length, which can grow the step, its finer levels use plain
geometric cooling, as Hu specifies, and so do Fruchterman-Reingold's. The
other algorithms refine with their own optimizer; see ``build_refiner``.

The scheme itself is model-independent: :func:`multilevel_layout` drives any
:class:`~openGraphVis.base.LayoutEstimator` through the per-level hooks that
class defines.

What the run leaves behind
--------------------------

A multilevel run is a sequence of layouts, not one layout, and the coarse
ones are worth keeping: they are where the global structure was decided, and
comparing a level against the one below it is how you see what refinement
actually did. So the run records each level in a :class:`Level` and hands the
whole :class:`Hierarchy` back on ``layout.hierarchy_``.

Keeping them is affordable because coarsening is geometric. The levels below
the finest sum to roughly the size of the finest one again, whatever the
graph -- so the record costs about what the graph and its layout already do,
and cannot grow with the depth of the hierarchy.
"""

from collections.abc import Sequence

import numpy as np

from openGraphVis import base
from openGraphVis import coarsening as coarsening_schemes
from openGraphVis import initialization as initialization_scheme
from openGraphVis.base import GAMMA
from openGraphVis.callbacks import (
    OptimizationInterrupt,
    StopSignal,
    handle_callbacks,
)
from openGraphVis.utils import check_random_state

#: Coarsening stops at this many nodes.
MIN_COARSE_SIZE = 2
#: ...or when this many consecutive levels together leave more than this
#: fraction of the nodes.
MIN_REDUCTION = 0.75
REDUCTION_WINDOW = 3
#: A hard cap, so a scheme that stops shrinking cannot loop forever.
MAX_LEVELS = 64

__all__ = [
    "build_hierarchy",
    "multilevel_layout",
    "prolongate",
    "typical_spacing",
    "Hierarchy",
    "Level",
    "GAMMA",
]


class Level:
    """One level of a hierarchy, and what the run made of it.

    Attributes
    ----------
    index: int
        Which level this is, numbered so that 0 is the finest -- the graph
        the caller passed in. Levels are laid out coarsest first, so the run
        visits them in decreasing order.

    adj: sp.csr_matrix
        The graph at this level.

    weights: np.ndarray
        How many nodes of the original graph each node here stands for.

    coarsening: Optional[Coarsening]
        The grouping that produced the level *above* this one, and so the
        prolongation that brings that level's layout back down to this one.
        ``None`` on the coarsest level, which nothing was coarsened from.

    embedding: Optional[LayoutEmbedding]
        The layout of this level's graph, set once the level finishes. It is
        a layout in its own right, carrying this level's graph, model and
        optimizer, so a coarse level can be plotted or optimized further on
        its own. ``None`` until the level completes, which is what a
        callback watching a run in progress sees below it.

        A level the run only passed through -- because a callback ended the
        run at a coarser one -- holds the layout it inherited, unrefined,
        with ``n_iter`` at 0.

    n_iter: int
        How many iterations ran at this level.

    stopped_by: Optional[Union[str, StopSignal]]
        What ended the level: ``"converged"`` if the optimizer's own
        criterion was met, ``"budget"`` if it ran out of iterations, a
        :class:`~openGraphVis.callbacks.StopSignal` if a callback ended it,
        or ``None`` if the level never ran. Convergence and a callback's
        stop are indistinguishable from the outside otherwise -- both simply
        end the level early -- which is what this field is for.

    """

    def __init__(self, index, adj, weights, coarsening=None):
        self.index = index
        self.adj = adj
        self.weights = weights
        self.coarsening = coarsening
        self.embedding = None
        self.n_iter = 0
        self.stopped_by = None

    @property
    def n_samples(self):
        """How many nodes this level's graph has."""
        return self.adj.shape[0]

    def _record(self, embedding, n_iter, stopped_by):
        """Store the outcome of laying this level out."""
        self.embedding = embedding
        self.n_iter = n_iter
        self.stopped_by = stopped_by

    def __repr__(self):
        return (
            f"<Level {self.index}: {self.n_samples:,} nodes, "
            f"{self.n_iter} iters, stopped_by={self.stopped_by!r}>"
        )


class Hierarchy(Sequence):
    """The levels of a coarsened graph, finest first.

    Indexed by level number, so ``hierarchy[0]`` is the graph that was passed
    in and ``hierarchy[-1]`` is the coarsest one -- the same numbering
    callbacks see as ``state.level``.
    """

    def __init__(self, levels):
        self.levels = list(levels)

    def __getitem__(self, index):
        return self.levels[index]

    def __len__(self):
        return len(self.levels)

    @property
    def sizes(self):
        """Each level's node count, finest first."""
        return [level.n_samples for level in self.levels]

    @property
    def optimization_iters_(self):
        """Every level's iterations, which is what the whole run cost."""
        return sum(level.n_iter for level in self.levels)

    def __repr__(self):
        return f"<Hierarchy: {' -> '.join(f'{n:,}' for n in self.sizes)}>"


def build_hierarchy(
    adj, weights, scheme="matching", random_state=None, min_size=MIN_COARSE_SIZE
):
    """Coarsen repeatedly, finest first.

    Returns a :class:`Hierarchy` of :class:`Level` objects, one per level
    that was coarsened plus the coarsest graph, which carries no coarsening
    of its own. The layout fields of each level are left for
    :func:`multilevel_layout` to fill in.

    Coarsening stops at ``min_size`` nodes, or when the graph has stopped
    shrinking. "Stopped shrinking" is measured over a window of
    ``REDUCTION_WINDOW`` levels rather than a single one: on a mesh a
    scheme removes a steady half of the nodes at every level and either test
    gives the same answer, but on a graph with a heavy degree-1 tail the
    per-level reduction degrades gradually, and a single level drifting above
    the threshold is not the same thing as the scheme having stalled.

    The degradation is structural rather than a defect in any scheme.
    Collapsing an edge turns it into a self-loop, which is cleared, so a node
    whose only edge went to its partner is isolated in the coarse graph -- and
    an isolated node never matches again. Every level strands a few more, and
    the per-level ratio creeps towards one while the graph is still shrinking
    usefully. Judged one level at a time, coarsening `com-dblp.ungraph`
    stopped with 15% of the nodes left; judged over three, it reaches an order
    of magnitude further.
    """
    rng = check_random_state(random_state)
    levels = []
    recent = []

    for _ in range(MAX_LEVELS):
        if adj.shape[0] <= min_size:
            break
        step = coarsening_schemes.coarsen(adj, weights, scheme, random_state=rng)

        # A single-node coarsest level carries no layout at all -- every finer
        # level would then start from one point -- and the aggressive schemes
        # reach it in a few steps.
        if step.n_coarse < min_size:
            break
        # A level that removes nothing whatever is a stall on its own; waiting
        # out the window would only repeat it.
        if step.reduction >= 1.0:
            break

        recent.append(step.reduction)
        del recent[:-REDUCTION_WINDOW]

        coarse_adj, coarse_weights = step.coarsen(adj, weights)
        levels.append(Level(len(levels), adj, weights, step))
        adj, weights = coarse_adj, coarse_weights

        if len(recent) == REDUCTION_WINDOW and np.prod(recent) > MIN_REDUCTION:
            break

    levels.append(Level(len(levels), adj, weights))
    return Hierarchy(levels)


def prolongate(coarsening, coarse_embedding, scale=None, random_state=None):
    """Push a coarse layout down to the finer graph.

    Every fine node lands where its group ended up, then gets a small random
    perturbation. The perturbation is not cosmetic: under edge collapsing the
    two nodes of a pair land on the identical point, where the displacement
    between them is zero and so is the repulsion meant to separate them.

    ``scale`` is an absolute displacement rather than a relative one because
    a group's nodes land on exactly one point, and a jitter measured as a
    fraction of the local spread would be zero for precisely the layouts that
    need it most.
    """
    fine = coarsening.prolongation() @ coarse_embedding
    fine = np.ascontiguousarray(fine, dtype=coarse_embedding.dtype)
    return initialization_scheme.jitter(
        fine, absolute_scale=scale, inplace=True, random_state=random_state
    )


def typical_spacing(embedding, n_samples):
    """Roughly how far apart neighbouring nodes sit in a layout.

    The extent divided by the square root of the node count: what the spacing
    would be if the nodes were spread evenly over the area they occupy. For a
    spring-electrical layout this recovers the natural spring length, and for
    a model that has no such parameter it is the only length available.
    """
    extent = np.ptp(embedding, axis=0).max() if embedding.size else 0.0
    if extent <= 0:
        return 1e-3
    return extent / max(np.sqrt(n_samples), 1.0)


def multilevel_layout(estimator, adj, initialization=None):
    """Lay out a graph by coarsening, laying out, and refining downwards.

    ``estimator`` is any :class:`~openGraphVis.base.LayoutEstimator`. The
    per-level hooks that class defines -- ``build_model``,
    ``build_optimizer``, ``build_refiner``, ``jitter_scale`` and
    ``level_weights`` -- are the whole of what this driver needs to know
    about the algorithm it is running.

    The returned layout carries the :class:`Hierarchy` it came out of as
    ``hierarchy_``, with every level's own layout on it.

    Raises
    ------
    OptimizationInterrupt
        If a callback asks to end the whole run. What it carries is a layout
        of ``adj`` rather than of the coarse graph the callback was watching;
        see :func:`_descend_unrefined`.

    """
    # Checked here as well as per level, so a bad count fails before the
    # hierarchy is built and the start hook fires.
    base.check_iteration_count("n_iter", estimator.n_iter)
    base.check_iteration_count(
        "callbacks_every_iters", estimator.callbacks_every_iters
    )
    rng = check_random_state(estimator.random_state)
    adj = base.check_adjacency(adj)
    n_samples = adj.shape[0]

    # Every level is laid out in the graph's own dtype, the rule a
    # single-level fit applies to a named initialization. A caller's array is
    # cast to it as well, where a single-level fit keeps the array's dtype.
    dtype = base.layout_dtype(adj)
    counts = np.ones(n_samples, dtype=dtype)
    hierarchy = build_hierarchy(
        adj, counts, scheme=estimator.coarsening, random_state=rng
    )
    n_levels = len(hierarchy)

    if estimator.verbose:
        sizes = " -> ".join(f"{n:,}" for n in hierarchy.sizes)
        print(f"Multilevel hierarchy: {sizes}")

    # The per-level scale grows as the graphs get coarser, so that a coarse
    # layout is spread over the room its own node count needs.
    scale_fine = estimator.level_scale(n_samples)
    scale_by_level = [
        scale_fine * estimator.level_scale_ratio ** level for level in range(n_levels)
    ]

    # The coarsest level: a random layout refined with the algorithm's own
    # optimizer, which at this size has few enough minima to find a good one.
    #
    # A caller-supplied initialization describes the original graph, so it
    # only applies when nothing was coarsened away. Otherwise the coarsest
    # graph starts from random positions, which is the whole premise -- at
    # two or three nodes there is nothing a better starting point could buy.
    coarsest = hierarchy[-1]
    if coarsest.n_samples == n_samples:
        if initialization is None:
            initialization = estimator.initialization
        embedding = base.resolve_initialization(
            initialization,
            coarsest.adj,
            estimator.n_components,
            rng,
            estimator.verbose,
        )
    else:
        embedding = initialization_scheme.random(
            coarsest.n_samples, estimator.n_components, random_state=rng
        )
    embedding = np.ascontiguousarray(embedding, dtype=dtype)

    # The whole descent is one run, so the start hook fires once here rather
    # than once at every level. Adapting the callbacks here too means a
    # deprecated signature is reported once instead of once per level.
    callbacks = handle_callbacks(estimator.callbacks)
    for callback in callbacks:
        if hasattr(callback, "optimization_about_to_start"):
            callback.optimization_about_to_start()

    level = coarsest
    try:
        layout = _run_level(
            estimator, hierarchy, level, embedding, scale_by_level[-1],
            refine=False, callbacks=callbacks, iters_before=0,
        )

        # ...and back down, one level at a time.
        for index in range(n_levels - 2, -1, -1):
            level = hierarchy[index]
            positions = prolongate(
                level.coarsening,
                layout,
                scale=estimator.jitter_scale(
                    scale_by_level[index], layout, level.n_samples
                ),
                random_state=rng,
            )
            layout = _run_level(
                estimator, hierarchy, level, positions, scale_by_level[index],
                refine=True, callbacks=callbacks,
                iters_before=layout.optimization_iters_,
            )
    except OptimizationInterrupt as stop:
        interrupted = stop.final_embedding
        final = _descend_unrefined(
            estimator, hierarchy, level, interrupted, scale_by_level, rng
        )
        raise OptimizationInterrupt(
            _resumable(estimator, hierarchy, final, scale_fine,
                       interrupted.optimization_iters_),
            stop.signal,
        ) from None

    return _resumable(
        estimator, hierarchy, layout, scale_fine, layout.optimization_iters_
    )


def _resumable(estimator, hierarchy, embedding, scale_fine, completed):
    """Build the layout of the original graph that the caller gets back.

    Its optimizer is the algorithm's own rather than the conservative
    refiner the finest level ran under, because a further ``optimize`` call
    on a finished layout is a run in its own right, not more refinement.
    Where the two are the same rule, it is the finest level's, state and all.

    The positions are copied off the finest level rather than shared with it.
    ``hierarchy_[0].embedding`` is a record of where that level finished, and
    an in-place ``optimize`` on the returned layout would otherwise rewrite
    that record underneath it.
    """
    finest = hierarchy[0]
    model = estimator.build_model(scale_fine, finest.n_samples)
    mass = estimator.level_weights(finest.adj, finest.weights, model)
    optimizer = estimator.build_optimizer(scale_fine)
    refined = finest.embedding.optimizer
    if type(refined) is type(optimizer):
        optimizer = refined.copy()
    layout = estimator.layout_class(
        np.copy(embedding),
        finest.adj.astype(embedding.dtype, copy=False),
        np.ascontiguousarray(mass, dtype=embedding.dtype),
        model,
        optimizer,
        callbacks=estimator.callbacks,
        callbacks_every_iters=estimator.callbacks_every_iters,
        n_jobs=estimator.n_jobs,
        verbose=estimator.verbose,
    )
    layout.hierarchy_ = hierarchy
    # Every level's iterations, since every one of them moved these nodes:
    # the coarse levels through the nodes this one was prolongated from.
    layout.optimization_iters_ = completed
    return layout


def _descend_unrefined(estimator, hierarchy, level, embedding, scale_by_level, rng):
    """Carry an interrupted layout down to the finest graph without refining.

    A layout of a coarse graph is not a layout of the graph the caller asked
    about -- it has the wrong number of points -- so a run that stops partway
    up the hierarchy still has to finish descending it. Every remaining level
    is prolongated and none is optimized, which produces exactly what the
    level below the interrupt would have started from: every node placed,
    nothing refined.

    The jitter is applied on the way down as usual. Skipping it would leave
    each collapsed pair sitting on one point, where the repulsion that
    separates them is zero, and the layout that reaches the caller could not
    be optimized out of it.
    """
    for index in range(level.index - 1, -1, -1):
        finer = hierarchy[index]
        positions = prolongate(
            finer.coarsening,
            embedding,
            scale=estimator.jitter_scale(
                scale_by_level[index], embedding, finer.n_samples
            ),
            random_state=rng,
        )
        embedding = _level_layout(
            estimator, hierarchy, finer, positions, scale_by_level[index],
            refine=True, iters_before=embedding.optimization_iters_,
        )
        finer._record(embedding, 0, None)
    return embedding


def _level_layout(estimator, hierarchy, level, embedding, scale, refine, iters_before):
    """Pair a level's positions with everything needed to optimize them.

    The level gets a layout of its own rather than a bare array so that the
    callbacks watching it are handed the same kind of object they are handed
    everywhere else -- one that knows its graph, its model and how many
    iterations the run has spent so far.
    """
    embedding = np.ascontiguousarray(embedding)
    model = estimator.build_model(scale, level.n_samples)
    mass = np.ascontiguousarray(
        estimator.level_weights(level.adj, level.weights, model), dtype=embedding.dtype
    )
    optimizer = (
        estimator.build_refiner(scale) if refine else estimator.build_optimizer(scale)
    )

    layout = estimator.layout_class(
        embedding,
        level.adj.astype(embedding.dtype, copy=False),
        mass,
        model,
        optimizer,
        callbacks=estimator.callbacks,
        callbacks_every_iters=estimator.callbacks_every_iters,
        n_jobs=estimator.n_jobs,
        verbose=estimator.verbose,
    )
    layout.hierarchy_ = hierarchy
    # The count runs on down the hierarchy rather than restarting at each
    # level, so a callback reading it sees one continuous total.
    layout.optimization_iters_ = iters_before
    return layout


def _run_level(
    estimator, hierarchy, level, embedding, scale, refine, callbacks, iters_before
):
    """Optimize one level of the hierarchy, and record what it did.

    Returns the level's layout. Whatever ended the level is recorded on it;
    a callback asking to end the whole run is recorded and then propagated.
    """
    layout = _level_layout(
        estimator, hierarchy, level, embedding, scale, refine, iters_before
    )
    label = f"level {level.index} ({level.n_samples:,} node) " + (
        "refinement" if refine else "layout"
    )

    signal = None
    try:
        base.run_layout(
            embedding=layout,
            adj=layout.adj,
            mass=layout.mass,
            model=layout.model,
            optimizer=layout.optimizer,
            n_iter=estimator.n_iter,
            callbacks=callbacks,
            callbacks_every_iters=estimator.callbacks_every_iters,
            n_jobs=estimator.n_jobs,
            verbose=estimator.verbose,
            label=label,
            level=level.index,
            n_levels=len(hierarchy),
            hierarchy=hierarchy,
            notify_start=False,
        )
    except OptimizationInterrupt as stop:
        signal = stop.signal
        if signal is StopSignal.WHOLE_RUN:
            level._record(layout, layout.optimization_iters_ - iters_before, signal)
            raise

    if signal is None:
        signal = "converged" if layout.optimizer.converged else "budget"
    level._record(layout, layout.optimization_iters_ - iters_before, signal)
    return layout
