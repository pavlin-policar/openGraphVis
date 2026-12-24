"""Fruchterman and Reingold's spring-electrical layout (1991).

The algorithm everyone reaches for first, and what ``networkx.spring_layout``
implements. Every edge behaves as a spring pulling its endpoints together
with force ``d^2 / k``, every pair of nodes repels with ``k^2 / d``, and a
temperature caps how far any node may move in one iteration, cooling to zero
over the run so that late iterations only refine what the early ones roughed
out.

Two defaults are worth stating because implementations disagree:

* ``k``, the natural spring length, defaults to ``sqrt(area / n)`` with
  ``area = 1``, giving ``1 / sqrt(n)``. This is the paper's ``C sqrt(area/|V|)``
  at ``C = 1``, and coincides with what networkx uses.
* The step is the paper's ``min(|disp|, t)`` along the unit displacement,
  which *caps* a node's movement at the temperature. networkx instead
  normalises, moving every node exactly ``t``. See
  :class:`~openGraphVis.optimizers.LinearCooling`.

Fruchterman-Reingold defines no gravity, so a disconnected graph's components
drift apart with nothing to hold them; the cooling schedule is what makes the
run terminate rather than any equilibrium being reached.
"""

from openGraphVis import base
from openGraphVis.models import SpringElectrical, default_k
from openGraphVis.optimizers import GeometricCooling, LinearCooling


class FRLayout(base.LayoutEmbedding):
    """A Fruchterman-Reingold layout; see :class:`FruchtermanReingold`."""

    _PICKLE_SENTINEL = "__openGraphVis_FRLayout__"
    label = "Fruchterman-Reingold"


class FruchtermanReingold(base.LayoutEstimator):
    """Fruchterman-Reingold graph layout (1991).

    Parameters
    ----------
    n_components: int
        The dimensionality of the layout.

    k: float, optional
        The natural spring length. ``None`` uses ``1 / sqrt(n)``.

    temperature: float, optional
        The starting temperature, capping how far a node may move in the
        first iteration. ``None`` uses one tenth of the initial layout's
        largest extent. Ignored if ``optimizer`` is given.

    repulsion_method: Union[str, NegativeSampler]
        How the repulsive forces are computed: ``"exact"`` sums over every
        pair of nodes, ``"bh"`` approximates them with a Barnes-Hut tree, and
        ``"auto"`` picks between them by graph size, always taking ``"exact"``
        for a layout with more than 8 components, where the tree is not
        affordable. See :data:`~openGraphVis.base.BARNES_HUT_THRESHOLD` for
        where the crossover sits and why.
        ``"sampled"`` estimates the repulsion from a few negatives drawn per
        edge, in ``O(|E|)``, and a
        :class:`~openGraphVis.sampling.NegativeSampler` instance chooses how
        they are drawn; see :mod:`openGraphVis.sampling`. ``"auto"`` never
        samples.

    theta: float
        The Barnes-Hut opening angle. Smaller is more accurate and slower.

    n_iter: int
        How many iterations :meth:`fit` runs. The temperature is scheduled to
        reach zero at the end of this many iterations, so it is part of the
        algorithm rather than only a budget.

    initialization: Union[str, np.ndarray]
        The starting positions: one of ``"random"`` or ``"spectral"``, or an
        array with ``n_components`` columns. :meth:`fit` overrides this for a
        single call.

    random_state: Union[int, np.random.RandomState, np.random.Generator, None]
        Seeds the initialization; the optimization itself is deterministic.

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
        :class:`~openGraphVis.optimizers.LinearCooling`, which is the schedule
        the algorithm was published with. Any optimizer works; the pairing is
        a default, not a requirement.
        Each fit starts from a new copy of it, without the state of any
        earlier run. A `k` or `tol` it leaves unset is
        taken from this estimator.

    multilevel: bool
        Lay out a coarsened graph and refine downwards rather than laying out
        the graph directly. Fruchterman and Reingold's paper predates the
        multilevel schemes and defines nothing of the sort, which is why this
        is off by default -- but their model is Yifan Hu's model, so the
        scheme applies unchanged, and on a mesh large enough for a
        single-level run to tangle it is the difference between a distance
        correlation of 0.24 and 0.98.

    coarsening: str
        Which scheme builds the hierarchy; see :mod:`openGraphVis.coarsening`.
        Ignored unless ``multilevel``.

    tol: float
        How small a step the refinement of an inherited layout may shrink to
        before that level is considered settled. Ignored unless
        ``multilevel``.

    verbose: bool

    """

    def __init__(
        self,
        n_components=2,
        k=None,
        temperature=None,
        repulsion_method="auto",
        theta=0.5,
        n_iter=500,
        initialization="random",
        random_state=None,
        n_jobs=1,
        callbacks=None,
        callbacks_every_iters=50,
        optimizer=None,
        multilevel=False,
        coarsening="matching",
        tol=0.01,
        verbose=False,
    ):
        self.n_components = n_components
        self.k = k
        self.temperature = temperature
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
        self.tol = tol
        self.verbose = verbose

    layout_class = FRLayout

    def level_scale(self, n_samples):
        """The natural spring length."""
        return default_k(n_samples) if self.k is None else self.k

    def build_model(self, scale, n_samples):
        """The force model at a given natural spring length."""
        return SpringElectrical(
            # Fruchterman-Reingold's repulsion is exactly k^2, which is the
            # model's default C of 1.
            k=scale,
            **self._repulsion(n_samples),
            theta=self.theta,
        )

    def build_optimizer(self, scale):
        """The step rule for a level laid out from scratch."""
        if self.optimizer is not None:
            return self._own_optimizer(k=scale, tol=self.tol)
        return LinearCooling(temperature=self.temperature)

    def build_refiner(self, scale):
        """Geometric cooling, which can only ever shrink the step.

        Not the linear cooling the paper specifies: that schedule is written
        to reach zero at the end of a run started from random positions, and
        a refinement level does not start from random positions.
        """
        if self.optimizer is not None:
            return self._own_optimizer(k=scale, tol=self.tol)
        return GeometricCooling(step_length=scale, cooling=0.9, tol=self.tol, k=scale)


def fruchterman_reingold(adj, initialization="random", **kwargs):
    """Lay out a graph with Fruchterman-Reingold; see the estimator."""
    return FruchtermanReingold(**kwargs).fit(adj, initialization=initialization)


#: The name networkx gives this algorithm.
spring_layout = fruchterman_reingold
