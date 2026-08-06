"""The multilevel scheme (Hu 2005, section 5).

A force-directed layout is gradient descent on an energy with an enormous
number of local minima, and it moves one node at a time. Started from random
positions, a large graph settles into a tangle that no amount of further
iteration undoes -- Hu shows a 936-vertex mesh where the single-level
algorithm is still a hairball after 70 iterations and the multilevel one has
it nearly untangled.

The fix is to decide the global structure on a graph small enough that there
is almost nothing to get wrong, then hand that answer down:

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

**Refinement cools conservatively.** The coarsest level runs the adaptive
step length, which can grow the step to escape a minimum. The refinement
levels must not: the layout they start from is already globally right, and a
step large enough to escape a minimum is large enough to destroy it. They use
plain geometric cooling instead, which is what Hu specifies.
"""

import numpy as np

from openGraphVis import _base
from openGraphVis import coarsening as coarsening_schemes
from openGraphVis import initialization as initialization_scheme
from openGraphVis.utils import check_random_state

#: Coarsening stops at this many nodes.
MIN_COARSE_SIZE = 2
#: ...or when this many consecutive levels together fail to remove this
#: fraction of the nodes.
MIN_REDUCTION = 0.75
REDUCTION_WINDOW = 3
#: A hard cap, so a scheme that stops shrinking cannot loop forever.
MAX_LEVELS = 64
#: Walshaw's ratio between one level's natural spring length and the next.
GAMMA = np.sqrt(7.0 / 4.0)


def build_hierarchy(
    adj, weights, scheme="matching", random_state=None, min_size=MIN_COARSE_SIZE
):
    """Coarsen repeatedly, finest first.

    Returns a list of ``(adj, weights, coarsening)`` triples, one per level
    that was coarsened, plus the coarsest graph as ``(adj, weights, None)``.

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
        levels.append((adj, weights, step))
        adj, weights = coarse_adj, coarse_weights

        if len(recent) == REDUCTION_WINDOW and np.prod(recent) > MIN_REDUCTION:
            break

    levels.append((adj, weights, None))
    return levels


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


class MultilevelMixin:
    """What :func:`multilevel_layout` asks of an estimator.

    An algorithm joins the multilevel scheme by answering four questions:
    what its force model and optimizer are *at a given level*, how much
    conservative the refinement of an inherited layout should be, and what
    the per-node weights mean on a coarsened graph.

    The defaults describe the spring-electrical algorithms, where the natural
    spring length is the per-level parameter and grows by :data:`GAMMA` at
    each coarser level -- Walshaw's rule, which Hu adopts. An algorithm with
    no such parameter overrides :attr:`level_scale_ratio` to 1 and lets its
    own force balance set the size of each level.
    """

    #: The layout class the run returns.
    layout_class = None
    #: How much the per-level scale grows at each coarser level.
    level_scale_ratio = GAMMA

    def level_scale(self, n_samples):
        """The per-level parameter at the finest level."""
        raise NotImplementedError

    def build_model(self, scale, n_samples):
        """The force model at a given level."""
        raise NotImplementedError

    def build_optimizer(self, scale):
        """The step rule for a level laid out from scratch."""
        raise NotImplementedError

    def build_refiner(self, scale):
        """The step rule for a level inherited from a coarser one.

        The layout it starts from is already globally right, so the rule that
        refines it must not be free to escape a minimum: a step large enough
        to leave one is large enough to destroy the answer the coarser levels
        worked out.
        """
        raise NotImplementedError

    def jitter_scale(self, scale, embedding, n_fine):
        """How far a prolongated node is nudged off its group's position.

        A hundredth of the natural spring length, which is Hu's rule. An
        algorithm with no such length overrides this; see
        :func:`typical_spacing`.
        """
        return 0.01 * scale

    def level_weights(self, adj, aggregated, model):
        """The per-node weights on a coarsened graph.

        ``aggregated`` counts how many original nodes each coarse node stands
        for, which is what Hu's repulsion wants. A model whose weights are a
        property of the graph rather than a count -- ForceAtlas2's degrees --
        takes them from the coarse graph instead.
        """
        return aggregated


def multilevel_layout(estimator, adj, initialization=None):
    """Lay out a graph by coarsening, laying out, and refining downwards.

    ``estimator`` is anything implementing :class:`MultilevelMixin`.
    """
    rng = check_random_state(estimator.random_state)
    adj = _base.check_adjacency(adj)
    n_samples = adj.shape[0]

    # Every level is laid out in the graph's own dtype. On a graph of a few
    # million nodes the difference between float32 and float64 is not a
    # rounding detail: it is half the memory and roughly twice the kernel
    # throughput, paid at every level of the hierarchy.
    dtype = adj.dtype if adj.dtype == np.float32 else np.float64
    counts = np.ones(n_samples, dtype=dtype)
    levels = build_hierarchy(
        adj, counts, scheme=estimator.coarsening, random_state=rng
    )
    n_levels = len(levels)

    if estimator.verbose:
        sizes = " -> ".join(f"{a.shape[0]:,}" for a, _, _ in levels)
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
    coarse_adj, coarse_counts, _ = levels[-1]
    if coarse_adj.shape[0] == n_samples:
        embedding = _base.resolve_initialization(
            "random" if initialization is None else initialization,
            coarse_adj,
            estimator.n_components,
            rng,
            estimator.verbose,
        )
    else:
        embedding = initialization_scheme.random(
            coarse_adj.shape[0], estimator.n_components, random_state=rng
        )
    embedding = np.ascontiguousarray(embedding, dtype=dtype)

    embedding = _run_level(
        estimator, coarse_adj, coarse_counts, embedding, scale_by_level[-1],
        refine=False,
    )

    # ...and back down, one level at a time.
    for level in range(n_levels - 2, -1, -1):
        fine_adj, fine_counts, step = levels[level]
        embedding = prolongate(
            step,
            embedding,
            scale=estimator.jitter_scale(
                scale_by_level[level], embedding, fine_adj.shape[0]
            ),
            random_state=rng,
        )
        embedding = _run_level(
            estimator, fine_adj, fine_counts, embedding, scale_by_level[level],
            refine=True,
        )

    model = estimator.build_model(scale_fine, n_samples)
    mass = estimator.level_weights(adj, counts, model)
    layout = estimator.layout_class(
        embedding,
        adj.astype(embedding.dtype, copy=False),
        np.ascontiguousarray(mass, dtype=embedding.dtype),
        model,
        estimator.build_optimizer(scale_fine),
        callbacks=estimator.callbacks,
        callbacks_every_iters=estimator.callbacks_every_iters,
        n_jobs=estimator.n_jobs,
        verbose=estimator.verbose,
    )
    layout.optimization_iters_ = estimator.n_iter
    return layout


def _run_level(estimator, adj, counts, embedding, scale, refine):
    """Optimize one level of the hierarchy in place."""
    n = adj.shape[0]
    embedding = np.ascontiguousarray(embedding)
    model = estimator.build_model(scale, n)
    mass = np.ascontiguousarray(
        estimator.level_weights(adj, counts, model), dtype=embedding.dtype
    )

    optimizer = (
        estimator.build_refiner(scale) if refine else estimator.build_optimizer(scale)
    )

    _base.run_layout(
        embedding=embedding,
        adj=adj.astype(embedding.dtype, copy=False),
        mass=mass,
        model=model,
        optimizer=optimizer,
        n_iter=estimator.n_iter,
        n_jobs=estimator.n_jobs,
        verbose=False,
    )
    return embedding
