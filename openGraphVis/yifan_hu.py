"""Yifan Hu's multilevel spring-electrical layout (2005).

Hu's paper, *Efficient and High Quality Force-Directed Graph Drawing*,
combines three things. The force model is Fruchterman and Reingold's with a
strength coefficient added, so it is the same
:class:`~openGraphVis.models.SpringElectrical` this package already has. The
optimizer is his adaptive step length, which can *grow* the step when the
system energy keeps falling and is what lets a run climb out of a local
minimum. And the whole thing runs multilevel, laying out a coarsened graph
first and refining downwards.

The defaults follow the paper: ``C = 0.2`` (taken in turn from Walshaw),
``t = 0.9`` for the step-length update, and ``tol = 0.01`` for convergence.
The spring length has no universal default -- Hu notes that it and ``C`` only
scale the layout rather than change it -- so it is derived from the graph the
same way Fruchterman-Reingold derives its ``k``, and carries the same name
here even though the paper writes it ``K``.

One deliberate divergence from the paper. Hu's Algorithm 1 updates each
vertex the moment its force is computed, so later vertices in an iteration
see earlier ones already moved; he reports this Gauss-Seidel ordering
converging better than the Jacobi alternative. openGraphVis computes every
force first and then applies them all, because the Gauss-Seidel form makes a
row's result depend on which rows were processed before it, and that is
irreconcilable with the bitwise ``n_jobs`` determinism this project
guarantees. The cost is some convergence rate; the benefit is that a layout
does not depend on the thread count.
"""

from openGraphVis import base
from openGraphVis.models import SpringElectrical, default_k
from openGraphVis.optimizers import AdaptiveStepLength, GeometricCooling

#: Hu's `C`, the relative strength of repulsion against attraction.
DEFAULT_C = 0.2


class HuLayout(base.LayoutEmbedding):
    """A Yifan Hu layout; see :class:`YifanHu`."""

    _PICKLE_SENTINEL = "__openGraphVis_HuLayout__"
    label = "Yifan Hu"


class YifanHu(base.LayoutEstimator):
    """Yifan Hu's spring-electrical graph layout (2005).

    What Graphviz and graph-tool call ``sfdp``.

    Parameters
    ----------
    n_components: int
        The dimensionality of the layout.

    k: float, optional
        The natural spring length, the paper's ``K``. ``None`` uses
        ``1 / sqrt(n)``.

    C: float
        The relative strength of the repulsion. The repulsion coefficient is
        ``C * k^2``.

    tol: float
        Convergence tolerance. A run stops once one iteration moves the whole
        layout less than ``tol * k``.

    repulsion_method: Union[str, NegativeSampler]
        How the repulsive forces are computed: ``"exact"`` sums over every
        pair of nodes, ``"bh"`` approximates them with a Barnes-Hut tree, and
        ``"auto"`` picks between them by graph size. See
        :data:`~openGraphVis.base.BARNES_HUT_THRESHOLD` for where the
        crossover sits and why.
        ``"sampled"`` estimates the repulsion from a few negatives drawn per
        edge, in ``O(|E|)``, and a
        :class:`~openGraphVis.sampling.NegativeSampler` instance chooses how
        they are drawn; see :mod:`openGraphVis.sampling`. ``"auto"`` never
        samples.

    theta: float
        The Barnes-Hut opening angle. Hu recommends 1.2, but his ``d_S`` is
        the width of the square holding a cell where openGraphVis's is the
        cell's own side, so his value does not transfer; the package default
        is used.

    n_iter: int
        The maximum number of iterations *per level*. The run stops earlier
        if the optimizer's convergence criterion is met, which for a graph
        that settles is the usual outcome; the count is a ceiling rather than
        a schedule.

    initialization: Union[str, np.ndarray]
        The starting positions: one of ``"random"`` or ``"spectral"``, or an
        array with ``n_components`` columns. Under ``multilevel`` this only
        applies if nothing was coarsened away, since it describes the
        original graph rather than a coarse one.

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
        :class:`~openGraphVis.optimizers.AdaptiveStepLength`, which is what
        the paper specifies. Any optimizer works; the pairing is a default,
        not a requirement.
        Each fit starts from a new copy of it, without the state of any
        earlier run. A `k` or `tol` it leaves unset is
        taken from this estimator.

    multilevel: bool
        Whether to coarsen the graph and refine downwards. This is the part
        of Hu's algorithm that escapes local minima on large graphs; turning
        it off leaves the single-level spring-electrical model with an
        adaptive step, which the paper calls SE.

    coarsening: str
        Which scheme builds the hierarchy. Defaults to ``"matching"``, not
        to the ``"hybrid"`` the paper specifies; see
        :mod:`openGraphVis.coarsening` for why.

    verbose: bool

    """

    def __init__(
        self,
        n_components=2,
        k=None,
        C=DEFAULT_C,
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
        self.k = k
        self.C = C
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

    layout_class = HuLayout

    def level_scale(self, n_samples):
        """The natural spring length; the paper's `K`."""
        return default_k(n_samples) if self.k is None else self.k

    def build_model(self, scale, n_samples):
        """The force model at a given natural spring length."""
        return SpringElectrical(
            k=scale,
            C=self.C,
            **self._repulsion(n_samples),
            theta=self.theta,
        )

    def build_optimizer(self, scale):
        """The step rule at a given natural spring length."""
        if self.optimizer is not None:
            return self._own_optimizer(k=scale, tol=self.tol)
        return AdaptiveStepLength(tol=self.tol, k=scale)

    def build_refiner(self, scale):
        """Plain geometric cooling, which can only ever shrink the step."""
        if self.optimizer is not None:
            return self._own_optimizer(k=scale, tol=self.tol)
        return GeometricCooling(step_length=scale, cooling=0.9, tol=self.tol, k=scale)


def yifan_hu(adj, initialization="random", **kwargs):
    """Lay out a graph with Yifan Hu's algorithm; see the estimator."""
    return YifanHu(**kwargs).fit(adj, initialization=initialization)


#: The name Graphviz and graph-tool give this algorithm.
sfdp = yifan_hu
