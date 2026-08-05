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

from openFA2 import _base
from openFA2 import coarsening as coarsening_schemes
from openFA2 import initialization as initialization_scheme
from openFA2.optimizers import GeometricCooling
from openFA2.utils import check_random_state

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
    adj, weights, scheme="hybrid", random_state=None, min_size=MIN_COARSE_SIZE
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


def prolongate(coarsening, coarse_embedding, scale=1.0, random_state=None):
    """Push a coarse layout down to the finer graph.

    Every fine node lands where its group ended up, then gets a small random
    perturbation. The perturbation is not cosmetic: under edge collapsing the
    two nodes of a pair land on the identical point, where the displacement
    between them is zero and so is the repulsion meant to separate them.
    """
    fine = coarsening.prolongation() @ coarse_embedding
    fine = np.ascontiguousarray(fine, dtype=coarse_embedding.dtype)
    # An absolute scale, because a group's nodes land on exactly one point
    # and a jitter measured as a fraction of the spread would be zero for
    # precisely the layouts that need it most.
    return initialization_scheme.jitter(
        fine, absolute_scale=scale, inplace=True, random_state=random_state
    )


def multilevel_layout(estimator, adj, initialization=None):
    """Lay out a graph by coarsening, laying out, and refining downwards.

    ``estimator`` supplies the force model, the optimizer and the parameters;
    it must provide ``build_model(k, n)`` and ``build_optimizer(k)`` so that
    both can be rebuilt at each level's own spring length. :class:`YifanHu`
    is the algorithm this was written for.
    """
    rng = check_random_state(estimator.random_state)
    adj = _base.check_adjacency(adj)
    n_samples = adj.shape[0]

    from openFA2.fruchterman_reingold import default_k

    k_fine = default_k(n_samples) if estimator.K is None else estimator.K

    weights = np.ones(n_samples)
    levels = build_hierarchy(
        adj, weights, scheme=estimator.coarsening, random_state=rng
    )

    if estimator.verbose:
        sizes = " -> ".join(str(a.shape[0]) for a, _, _ in levels)
        print(f"Multilevel hierarchy: {sizes}")

    # The natural spring length grows as the graphs get coarser, by one
    # factor of gamma per level, so that the coarsest layout is spread over
    # the room its own node count needs.
    n_levels = len(levels)
    k_by_level = [k_fine * GAMMA ** level for level in range(n_levels)]

    # The coarsest level: a random layout refined with the algorithm's own
    # optimizer, which at this size has few enough minima to find a good one.
    #
    # A caller-supplied initialization describes the original graph, so it
    # only applies when nothing was coarsened away. Otherwise the coarsest
    # graph starts from random positions, which is the whole premise -- at
    # two or three nodes there is nothing a better starting point could buy.
    coarse_adj, coarse_weights, _ = levels[-1]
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

    embedding = _run_level(
        estimator,
        coarse_adj,
        coarse_weights,
        embedding,
        k_by_level[-1],
        refine=False,
    )

    # ...and back down, one level at a time.
    for level in range(n_levels - 2, -1, -1):
        fine_adj, fine_weights, step = levels[level]
        k = k_by_level[level]
        embedding = prolongate(step, embedding, scale=0.01 * k, random_state=rng)
        embedding = _run_level(
            estimator, fine_adj, fine_weights, embedding, k, refine=True
        )

    from openFA2.yifan_hu import HuLayout

    model = estimator.build_model(k_fine, n_samples)
    layout = HuLayout(
        embedding,
        adj.astype(embedding.dtype, copy=False),
        np.ascontiguousarray(weights, dtype=embedding.dtype),
        model,
        estimator.build_optimizer(k_fine),
        callbacks=estimator.callbacks,
        callbacks_every_iters=estimator.callbacks_every_iters,
        n_jobs=estimator.n_jobs,
        verbose=estimator.verbose,
    )
    layout.optimization_iters_ = estimator.n_iter
    return layout


def _run_level(estimator, adj, weights, embedding, k, refine):
    """Optimize one level of the hierarchy in place."""
    n = adj.shape[0]
    embedding = np.ascontiguousarray(embedding, dtype=np.float64)
    mass = np.ascontiguousarray(weights, dtype=embedding.dtype)
    model = estimator.build_model(k, n)

    if refine:
        # The layout inherited from the coarser graph is already globally
        # right and needs only local adjustment, so the step may shrink but
        # must not grow.
        optimizer = GeometricCooling(step_length=k, cooling=0.9, tol=estimator.tol, k=k)
    else:
        optimizer = estimator.build_optimizer(k)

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
