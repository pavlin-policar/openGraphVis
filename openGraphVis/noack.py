"""Noack's ``(a, r)`` energy-model layout (Noack 2007).

Noack's *Energy Models for Graph Clustering* observes that most
force-directed layouts are the same algorithm with two exponents changed.
Every edge pulls its endpoints together with a force of magnitude
``w_ij d_ij^a``, every pair of nodes pushes apart with ``g_i g_j d_ij^r``, and
the layout settles where the two balance. That is the negative gradient of
the energy

``U(a, r) = sum_E w_ij d_ij^(a+1) / (a+1) - sum_ij g_i g_j d_ij^(r+1) / (r+1)``,

reading ``d^0 / 0`` as ``log d``. The exponents are the *force* exponents,
as in Noack's paper, so LinLog is ``(0, -1)``. Every published model in this
package falls out of a choice of `a` and `r`:

====================== ======= ======= ==================================
algorithm                  `a`     `r`  node weight `g`
====================== ======= ======= ==================================
Noack LinLog                 0      -1  weighted degree plus one
ForceAtlas2                  1      -1  weighted degree plus one
Fruchterman-Reingold         2      -1  uniform
Yifan Hu                     2      -1  aggregate counts
====================== ======= ======= ==================================

Noack writes `g` as the plain degree; this package adds the one ForceAtlas2
adds, so that an isolated node still repels, and normalizes the weights to a
mean of one -- see :meth:`~openGraphVis.models.NoackModel.node_weights` for
why the overall scale has to be pinned somewhere.


They differ only in how hard a long edge pulls. All four share ``r = -1``,
the inverse-distance repulsion, which is why this package's Barnes-Hut
summation needed only one coefficient shape until now.

What the exponents buy is the trade Noack's paper is about. A large `a`
pulls hard on long edges and so produces the compact, evenly spread drawings
Fruchterman-Reingold is known for, at the cost of smearing clusters
together. ``a = 0`` pulls with a force that does not grow with distance, so a
cluster holds together while the space between clusters is free to open:
LinLog separates groups where ForceAtlas2 blends them, and Noack shows the
LinLog energy minimum coincides with maximising graph modularity. Lowering
`r` below ``-1`` makes the repulsion fall off faster than the inverse
distance, which lets distant parts of a large graph ignore each other.

Two constraints come out of the energy rather than out of this
implementation. The layout only has a stable equilibrium when ``a > r`` --
other exponents run, with a warning, and expand or collapse without settling
-- and there is no gravity, so a disconnected graph's components drift apart
with nothing to hold them -- the same as under Fruchterman-Reingold, and
unlike ForceAtlas2.

The price of leaving the exponents open is paid in the kernels: a runtime
exponent is a ``powf`` per interaction, and the f32 repulsion gives up its
vectorised inner loop because no intrinsic set offers a correctly rounded
power. Reach for :class:`~openGraphVis.forceatlas2.ForceAtlas2` or
:class:`~openGraphVis.yifan_hu.YifanHu` when their exponents are the ones you
want; reach for this when they are not.
"""

from openGraphVis import base
from openGraphVis.models import DISTANCE_FLOOR, NoackModel, default_k

from openGraphVis.optimizers import DeltaBarDelta



class NoackLayout(base.LayoutEmbedding):
    """A Noack energy-model layout; see :class:`Noack`."""

    _PICKLE_SENTINEL = "__openGraphVis_NoackLayout__"
    label = "Noack"


class Noack(base.LayoutEstimator):
    """Noack's ``(a, r)`` energy-model graph layout (2007).

    The generalization of this package's other algorithms: see the module
    docstring for where each of them sits in the ``(a, r)`` plane. The
    defaults are Noack's LinLog, ``a = 0`` and ``r = -1``.

    Parameters
    ----------
    n_components: int
        The dimensionality of the layout.

    a: float
        The attraction's force exponent: an edge pulls with a force of
        magnitude ``w d^a``. Larger values pull harder on long edges and give
        a more uniform drawing; smaller ones let clusters separate. A layout
        only settles when it exceeds `r`; ``a <= r`` warns.

    r: float
        The repulsion's force exponent: two nodes push apart with a force of
        magnitude ``g_i g_j d^r``. ``-1`` is the inverse-distance repulsion
        every other algorithm here uses.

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
        The distance below which a pair's force coefficient stops growing,
        in units of `k`: the floor the kernels apply is ``dist_floor * k``.
        Every repulsion here divides by a power of the distance, so something
        has to stop a coincident pair producing an infinite force, and it must
        be positive. A
        ``dist_floor`` passed to :meth:`~openGraphVis.base.LayoutEmbedding.optimize`
        on a fitted layout is in the same units, since the layout's
        :class:`~openGraphVis.models.NoackModel` carries `k` alongside it.

        It is measured in `k` for the same reason the repulsion strength is:
        a floor in absolute units means a different thing at every layout
        size, and `k` is what sets that size. Scaled this way, `C` and the
        floor together rescale the layout exactly, so a run at ``k = 1``
        is a run at the default `k` enlarged by ``1 / k``.

        It is a parameter because below ``r = -1`` it stops being a guard
        and becomes part of the model. The coefficient is held at its value
        a floor apart, so inside the floor a pair's repulsion falls linearly
        to zero as they meet; a floor comparable to the spacing of
        neighbouring nodes switches off the short-range push and lets dense
        regions collapse.

    k: float, optional
        The target spacing between neighbouring nodes. ``None`` uses
        ``1 / sqrt(n)``, the same rule Fruchterman-Reingold uses for its
        spring length. ``1`` makes `C` the repulsion strength itself, the
        convention Noack's paper writes the energy in, and gives a layout
        ``sqrt(n)`` times larger than the default.


    repulsion_method: Union[str, NegativeSampler]
        How the repulsive forces are computed: ``"exact"`` sums over every
        pair of nodes, ``"bh"`` approximates them with a Barnes-Hut tree, and
        ``"auto"`` picks between them by graph size. The tree stays exact in
        the masses for any `r`, but its opening criterion was calibrated for
        a repulsion that decays with distance, so ``r >= 0`` is outside what
        the default `theta` was chosen for.
        ``"sampled"`` estimates the repulsion from a few negatives drawn per
        edge, in ``O(|E|)``, and a
        :class:`~openGraphVis.sampling.NegativeSampler` instance chooses how
        they are drawn; see :mod:`openGraphVis.sampling`. ``"auto"`` never
        samples.

    theta: float
        The Barnes-Hut opening angle.

    n_iter: int
        The number of iterations *per level*. The default step rule runs all
        of them rather than stopping early, and spends the last quarter
        letting the learning rate decay, so this is the budget, not a ceiling.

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
        How often the callbacks are invoked, in iterations of the whole run:
        the count carries on across ``optimize`` calls and down a multilevel
        hierarchy.

    optimizer: Optimizer, optional
        The step rule. ``None`` uses
        :class:`~openGraphVis.optimizers.DeltaBarDelta`, openTSNE's per-node
        adaptive gains with a step cap, ending in a phase of decaying rate.
        Noack's paper says nothing about descending its energy, so this is a
        choice rather than the paper's, made by measuring every step rule in
        the package across the family: it is the only one that stays stable
        at ``a = 2``, where ForceAtlas2's
        :class:`~openGraphVis.optimizers.AdaptiveSpeed` diverges, and also
        comes to rest at ``a = 0``, where any fixed rate keeps oscillating.
        Yifan Hu's :class:`~openGraphVis.optimizers.AdaptiveStepLength` stops
        itself while large layouts are still moving.
        Each fit starts from a new copy of it, without the state of any
        earlier run. A `k` it leaves unset is taken
        from this estimator.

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
        a=0.0,
        r=-1.0,
        C=1.0,
        hub_repulsion=True,
        dist_floor=DISTANCE_FLOOR,
        k=None,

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
        proportional to `scale`, and `scale` is the model's `k`, the length
        its `dist_floor` is measured in. Together they make the whole field
        rescale with `scale`. With ``a <= r`` the layout has no stable size
        for that scaling to set, and
        :class:`~openGraphVis.models.NoackModel` warns when it is constructed,
        which this method does before any iteration runs.
        """
        return NoackModel(
            a=self.a,
            r=self.r,
            C=self.C,
            hub_repulsion=self.hub_repulsion,
            dist_floor=self.dist_floor,
            k=scale,
            **self._repulsion(n_samples),
            theta=self.theta,
        )


    def build_optimizer(self, scale):
        """The step rule for a level laid out from scratch.

        It needs no spacing: it sets its own rate and step cap from the
        layout it is handed, so the same rule fits every exponent pair,
        whose layouts settle at sizes orders of magnitude apart.
        """
        if self.optimizer is not None:
            return self._own_optimizer(k=scale)
        return DeltaBarDelta()

    def build_refiner(self, scale):
        """The same step rule a fresh level gets, not a cooling schedule.

        A refiner that can only shrink its step, as Yifan Hu's does, suits a
        model whose coarse levels already sit at roughly the right size. This
        one's do not: at ``a = 0`` a layout reaches its equilibrium by
        expanding, and a shrinking-only refiner freezes whatever size the
        coarsest level happened to pick. The default rule sets its rate from
        the layout it is given, so a refinement level gets a step suited to
        where that level actually is.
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
    """Lay out a graph with LinLog, the ``(0, -1)`` member of the family.

    Noack's own published model, and what the estimator's defaults already
    are; this pins the exponents so that a caller asking for LinLog by name
    gets it. Passing `a` or `r` here is an error rather than a different
    algorithm wearing the name.
    """
    return Noack(a=0.0, r=-1.0, **kwargs).fit(adj, initialization=initialization)

