"""Noack's ``(a, r)`` energy-model layout (Noack 2007).

Noack's *Energy Models for Graph Clustering* observes that most
force-directed layouts are the same algorithm with two exponents changed.
Write an energy over the layout,

``U(a, r) = sum_E w_ij d_ij^a / a - sum_ij g_i g_j d_ij^r / r``,

read ``d^0 / 0`` as ``log d``, and descend it. Every published model in this
package falls out of a choice of `a` and `r`:

====================== ======= ======= ==================================
algorithm                  `a`     `r`  node weight `g`
====================== ======= ======= ==================================
Noack LinLog                 1       0  weighted degree plus one
ForceAtlas2                  2       0  weighted degree plus one
Fruchterman-Reingold         3       0  uniform
Yifan Hu                     3       0  aggregate counts
====================== ======= ======= ==================================

Noack writes `g` as the plain degree; this package adds the one ForceAtlas2
adds, so that an isolated node still repels, and normalizes the weights to a
mean of one -- see :meth:`~openGraphVis.models.NoackModel.node_weights` for
why the overall scale has to be pinned somewhere.


They differ only in how hard a long edge pulls. All four share ``r = 0``,
the logarithmic repulsion, which is why this package's Barnes-Hut summation
needed only one coefficient shape until now.

What the exponents buy is the trade Noack's paper is about. A large `a`
pulls hard on long edges and so produces the compact, evenly spread drawings
Fruchterman-Reingold is known for, at the cost of smearing clusters
together. ``a = 1`` pulls with a force that does not grow with distance, so a
cluster holds together while the space between clusters is free to open:
LinLog separates groups where ForceAtlas2 blends them, and Noack shows the
``(1, 0)`` energy minimum coincides with maximising graph modularity. Lowering
`r` below zero makes the repulsion fall off faster than the inverse distance,
which lets distant parts of a large graph ignore each other.

Two constraints come out of the energy rather than out of this
implementation. The layout only has a finite equilibrium when ``a > r``, and
there is no gravity, so a disconnected graph's components drift apart with
nothing to hold them -- the same as under Fruchterman-Reingold, and unlike
ForceAtlas2.

The price of leaving the exponents open is paid in the kernels: a runtime
exponent is a ``powf`` per interaction, and the f32 repulsion gives up its
vectorised inner loop because no intrinsic set offers a correctly rounded
power. Reach for :class:`~openGraphVis.forceatlas2.ForceAtlas2` or
:class:`~openGraphVis.yifan_hu.YifanHu` when their exponents are the ones you
want; reach for this when they are not.
"""

from openGraphVis import base
from openGraphVis.models import DISTANCE_FLOOR, NoackModel, default_k

from openGraphVis.optimizers import AdaptiveStepLength



class NoackLayout(base.LayoutEmbedding):
    """A Noack energy-model layout; see :class:`Noack`."""

    _PICKLE_SENTINEL = "__openGraphVis_NoackLayout__"
    label = "Noack"


class Noack(base.LayoutEstimator):
    """Noack's ``(a, r)`` energy-model graph layout (2007).

    The generalization of this package's other algorithms: see the module
    docstring for where each of them sits in the ``(a, r)`` plane. The
    defaults are Noack's LinLog, ``a = 1`` and ``r = 0``.

    Parameters
    ----------
    n_components: int
        The dimensionality of the layout.

    a: float
        The attraction's energy exponent, so an edge pulls with a force of
        magnitude ``w d^(a - 1)``. Larger values pull harder on long edges
        and give a more uniform drawing; smaller ones let clusters separate.
        Must exceed `r`.

    r: float
        The repulsion's energy exponent, so two nodes push apart with a force
        of magnitude ``g_i g_j d^(r - 1)``. Zero is the inverse-distance
        repulsion every other algorithm here uses.

    C: float
        The relative strength of the repulsion against the attraction, in
        units of `k`. The model's own coefficient is ``C * k ** (a - r)``,
        which is what makes a layout's size track `k` for any exponents:
        balancing the two forces puts neighbouring nodes at a distance
        proportional to `k` whatever `a` and `r` are.

    hub_repulsion: bool
        Whether a node's repulsion is scaled by its weighted degree plus one,
        Noack's `gamma`, or whether every node repels alike. With it on, a
        hub pushes its way into open space and the drawing resolves
        high-degree neighbourhoods; with it off, the repulsion sees only the
        geometry and dense regions stay dense. Noack's published model has it
        on, and it is what makes the ``(1, 0)`` energy a modularity measure.

    dist_floor: float
        The distance two nodes closer together than this are treated as
        being apart. Every repulsion here divides by a power of the
        distance, so something has to stop a coincident pair producing an
        infinite force; the other algorithms keep this fixed at
        :data:`~openGraphVis.models.DISTANCE_FLOOR`, and so does this one by
        default.

        It is a parameter here because at a negative `r` it stops being a
        guard and becomes part of the model: the repulsion between two nodes
        exactly a floor apart is what every closer pair feels as well, so
        the floor sets how hard the densest regions push back. Raising it
        loosens tight clusters; lowering it lets them collapse further.

    k: float, optional
        The target spacing between neighbouring nodes. ``None`` uses
        ``1 / sqrt(n)``, the same rule Fruchterman-Reingold uses for its
        spring length.


    tol: float
        Convergence tolerance. A run stops once one iteration moves the whole
        layout less than ``tol * k``.

    repulsion_method: str
        How the repulsive forces are computed: ``"exact"`` sums over every
        pair of nodes, ``"bh"`` approximates them with a Barnes-Hut tree, and
        ``"auto"`` picks between them by graph size. The tree stays exact in
        the masses for any `r`, but its opening criterion was calibrated for
        a repulsion that decays with distance, so ``r >= 1`` is outside what
        the default `theta` was chosen for.

    theta: float
        The Barnes-Hut opening angle.

    n_iter: int
        The maximum number of iterations *per level*. The run stops earlier
        if the optimizer's convergence criterion is met.

    initialization: Union[str, np.ndarray]
        The starting positions: one of ``"random"`` or ``"spectral"``, or an
        array with ``n_components`` columns.

    random_state: Union[int, np.random.RandomState, np.random.Generator, None]
        Seeds the initialization and the coarsening; the optimization itself
        is deterministic.

    n_jobs: int
        The number of threads the backend uses, following the scikit-learn
        convention: ``-1`` is every core, ``-2`` every core but one. The
        result is bitwise identical for every value.

    callbacks: Union[Callable, List[Callable]]
        Called every ``callbacks_every_iters`` iterations with an
        :class:`~openGraphVis.callbacks.IterationState` snapshot. A truthy
        return stops the run.

    callbacks_every_iters: int
        How often the callbacks are invoked.

    optimizer: Optimizer, optional
        The step rule. ``None`` uses
        :class:`~openGraphVis.optimizers.AdaptiveStepLength`, Yifan Hu's,
        which is driven by the layout's energy and a tolerance rather than by
        any particular force magnitude and so transfers across exponents.
        ForceAtlas2's :class:`~openGraphVis.optimizers.AdaptiveSpeed` is
        calibrated against ForceAtlas2's own forces and is a poorer default
        here, but nothing stops you passing it.

    multilevel: bool
        Whether to coarsen the graph and refine downwards.

    coarsening: str
        Which scheme builds the hierarchy. See
        :mod:`openGraphVis.coarsening`.

    verbose: bool

    """

    def __init__(
        self,
        n_components=2,
        a=1.0,
        r=0.0,
        C=1.0,
        hub_repulsion=True,
        dist_floor=DISTANCE_FLOOR,
        k=None,
        tol=0.01,

        repulsion_method="auto",
        theta=0.5,
        n_iter=500,
        initialization="random",
        random_state=None,
        n_jobs=1,
        callbacks=None,
        callbacks_every_iters=50,
        optimizer=None,
        multilevel=True,
        coarsening="matching",
        verbose=False,
    ):
        self.n_components = n_components
        self.a = a
        self.r = r
        self.C = C
        self.hub_repulsion = hub_repulsion
        self.dist_floor = dist_floor
        self.k = k

        self.tol = tol
        self.repulsion_method = repulsion_method
        self.theta = theta
        self.n_iter = n_iter
        self.initialization = initialization
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.callbacks = callbacks
        self.callbacks_every_iters = callbacks_every_iters
        self.optimizer = optimizer
        self.multilevel = multilevel
        self.coarsening = coarsening
        self.verbose = verbose

    layout_class = NoackLayout

    def level_scale(self, n_samples):
        """The target spacing between neighbouring nodes."""
        return default_k(n_samples) if self.k is None else self.k

    def build_model(self, scale, n_samples):
        """The force model at a given target spacing.

        The repulsion coefficient carries `scale` to the ``a - r``, which is
        the power that makes the two forces balance at a distance
        proportional to `scale`. That exponent is also where ``a > r`` stops
        being a remark about the energy and starts being arithmetic, so it is
        checked here -- the one method both the single-level and the
        multilevel path go through before any iteration runs.
        """
        if self.a <= self.r:
            raise ValueError(
                f"Noack's energy model needs `a` > `r` to have a finite "
                f"equilibrium, but got a={self.a} and r={self.r}; with "
                f"`a` <= `r` the repulsion dominates the attraction at every "
                f"distance and the layout expands without bound."
            )
        return NoackModel(
            a=self.a,
            r=self.r,
            repulsion_strength=self.C * scale ** (self.a - self.r),
            hub_repulsion=self.hub_repulsion,
            dist_floor=self.dist_floor,
            use_bh=self._use_bh(n_samples),
            theta=self.theta,
        )


    def build_optimizer(self, scale):
        """The step rule at a given target spacing."""
        if self.optimizer is not None:
            return self.optimizer.copy()
        return AdaptiveStepLength(tol=self.tol, k=scale)

    def build_refiner(self, scale):
        """The same adaptive step a fresh level gets, not a cooling schedule.

        Yifan Hu's refiner can only ever shrink the step, which suits his
        model because a coarse level already sits at roughly the right size
        and refinement has only to settle it. It does not suit this one. At
        ``a = 1`` the attraction does not grow with distance, so a layout
        reaches its equilibrium by *expanding*, and a refiner that cannot
        grow the step freezes whatever size the coarsest level happened to
        pick.

        Measured on a 70k-node MNIST nearest-neighbour graph at ``(1, 0)``,
        refining with geometric cooling reaches a scale-minimised energy of
        -5.46e8 where this reaches -5.83e8; on a planted partition it is the
        difference between a between/within distance ratio of 3.9 and 14.3.
        Exponents at or above ``a = 2`` are unmoved either way, their
        attraction already growing with distance, which is what makes this a
        plain improvement rather than a trade.
        """
        return self.build_optimizer(scale)


    def level_weights(self, adj, aggregated, model):
        """Degrees of the coarse graph, or the aggregate counts, with a mean
        of one either way.

        With hub repulsion the weight is a property of the graph a node sits
        in, so a coarsened level recomputes it, as ForceAtlas2 does. Without
        it the weight is a count of what a node stands for, which keeps a
        coarse node repelling like the fifty nodes it represents rather than
        like one.

        Both are normalized for the reason
        :meth:`~openGraphVis.models.NoackModel.node_weights` is: the counts
        roughly double at every level, and a repulsion carrying their product
        would otherwise grow fourfold per level against an optimizer whose
        step only grows by ``level_scale_ratio``.
        """
        if model.hub_repulsion:
            return model.node_weights(adj)
        return aggregated / aggregated.mean()



def noack(adj, initialization="random", **kwargs):
    """Lay out a graph with Noack's energy model; see the estimator."""
    return Noack(**kwargs).fit(adj, initialization=initialization)


def linlog(adj, initialization="random", **kwargs):
    """Lay out a graph with LinLog, the ``(1, 0)`` member of the family.

    Noack's own published model, and what the estimator's defaults already
    are; this pins the exponents so that a caller asking for LinLog by name
    gets it. Passing `a` or `r` here is an error rather than a different
    algorithm wearing the name.
    """
    return Noack(a=1.0, r=0.0, **kwargs).fit(adj, initialization=initialization)

