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
``K`` has no universal default -- Hu notes that ``K`` and ``C`` only scale
the layout rather than change it -- so it is derived from the graph the same
way Fruchterman-Reingold derives its ``k``.

One deliberate divergence from the paper. Hu's Algorithm 1 updates each
vertex the moment its force is computed, so later vertices in an iteration
see earlier ones already moved; he reports this Gauss-Seidel ordering
converging better than the Jacobi alternative. openGraphVis computes every force
first and then applies them all, because the Gauss-Seidel form makes a row's
result depend on which rows were processed before it, and that is
irreconcilable with the bitwise ``n_jobs`` determinism this project
guarantees. The cost is some convergence rate; the benefit is that a layout
does not depend on the thread count.
"""

import numpy as np
from sklearn.base import BaseEstimator

from openGraphVis import _base
from openGraphVis.fruchterman_reingold import BARNES_HUT_THRESHOLD, default_k
from openGraphVis.models import SpringElectrical
from openGraphVis.multilevel import MultilevelMixin
from openGraphVis.optimizers import AdaptiveStepLength, GeometricCooling
from openGraphVis.utils import check_random_state

#: Hu's `C`, the relative strength of repulsion against attraction.
DEFAULT_C = 0.2


class HuLayout(_base.LayoutEmbedding):
    """A Yifan Hu layout; see :class:`YifanHu`."""

    _PICKLE_SENTINEL = "__openGraphVis_HuLayout__"
    label = "Yifan Hu"


class YifanHu(MultilevelMixin, BaseEstimator):
    """Yifan Hu's spring-electrical graph layout.

    Parameters
    ----------
    n_components: int
        The dimensionality of the layout.

    n_iter: int
        The maximum number of iterations. The run stops earlier if the
        optimizer's convergence criterion is met, which for a graph that
        settles is the usual outcome; the count is a ceiling rather than a
        schedule.

    K: float, optional
        The natural spring length. ``None`` uses ``1 / sqrt(n)``.

    C: float
        The relative strength of the repulsion. The repulsion coefficient is
        ``C * K^2``.

    tol: float
        Convergence tolerance. A run stops once one iteration moves the whole
        layout less than ``tol * K``.

    multilevel: bool
        Whether to coarsen the graph and refine downwards. This is the part
        of Hu's algorithm that escapes local minima on large graphs; turning
        it off leaves the single-level spring-electrical model with an
        adaptive step, which the paper calls SE.

    coarsening: str
        Which coarsening scheme to use when ``multilevel``. Defaults to
        ``"matching"``, not to the ``"hybrid"`` Hu's paper specifies; see
        :mod:`openGraphVis.coarsening` for why.

    repulsion_method: str
        ``"auto"``, ``"exact"`` or ``"bh"``.

    theta: float
        The Barnes-Hut opening angle. Hu recommends 1.2, but his `d_S` is the
        width of the square holding a cell where openGraphVis's is the cell's own
        side, so his value does not transfer; the package default is used.

    """

    def __init__(
        self,
        n_components=2,
        n_iter=500,
        K=None,
        C=DEFAULT_C,
        tol=0.01,
        multilevel=True,
        coarsening="matching",
        repulsion_method="auto",
        theta=0.5,
        initialization="random",
        random_state=None,
        n_jobs=1,
        callbacks=None,
        callbacks_every_iters=50,
        optimizer=None,
        verbose=False,
    ):
        self.n_components = n_components
        self.n_iter = n_iter
        self.K = K
        self.C = C
        self.tol = tol
        self.multilevel = multilevel
        self.coarsening = coarsening
        self.repulsion_method = repulsion_method
        self.theta = theta
        self.initialization = initialization
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.callbacks = callbacks
        self.callbacks_every_iters = callbacks_every_iters
        self.optimizer = optimizer
        self.verbose = verbose

    def _use_bh(self, n_samples):
        return _base.resolve_repulsion_method(
            self.repulsion_method, n_samples, self.n_components
        )

    layout_class = HuLayout

    def level_scale(self, n_samples):
        """The natural spring length; the paper's `K`."""
        return default_k(n_samples) if self.K is None else self.K

    def build_refiner(self, k):
        """Plain geometric cooling, which can only ever shrink the step."""
        return GeometricCooling(step_length=k, cooling=0.9, tol=self.tol, k=k)

    def build_model(self, k, n_samples):
        """The force model at a given natural spring length."""
        return SpringElectrical(
            k=k,
            repulsion_strength=self.C * k * k,
            use_bh=self._use_bh(n_samples),
            theta=self.theta,
        )

    def build_optimizer(self, k):
        """The step rule at a given natural spring length."""
        if self.optimizer is not None:
            return self.optimizer.copy()
        return AdaptiveStepLength(tol=self.tol, k=k)

    def prepare_initial(self, adj, initialization=None):
        """Build an unoptimized layout, so the run can be driven by hand."""
        adj = _base.check_adjacency(adj)
        n_samples = adj.shape[0]

        embedding = _base.resolve_initialization(
            self.initialization if initialization is None else initialization,
            adj,
            self.n_components,
            check_random_state(self.random_state),
            self.verbose,
        )

        k = self.level_scale(n_samples)
        model = self.build_model(k, n_samples)
        mass = np.ascontiguousarray(model.node_weights(adj), dtype=embedding.dtype)

        return HuLayout(
            embedding,
            adj.astype(embedding.dtype, copy=False),
            mass,
            model,
            self.build_optimizer(k),
            callbacks=self.callbacks,
            callbacks_every_iters=self.callbacks_every_iters,
            n_jobs=self.n_jobs,
            verbose=self.verbose,
        )

    def fit(self, adj, initialization=None):
        """Lay out a symmetric graph.

        Returns
        -------
        HuLayout

        """
        if self.multilevel:
            from openGraphVis.multilevel import multilevel_layout

            return multilevel_layout(self, adj, initialization=initialization)

        embedding = self.prepare_initial(adj, initialization=initialization)
        return embedding.optimize(self.n_iter, inplace=True)


def yifan_hu(adj, initialization="random", **kwargs):
    """Lay out a graph with Yifan Hu's algorithm; see the estimator."""
    return YifanHu(**kwargs).fit(adj, initialization=initialization)


#: The name Graphviz and graph-tool give this algorithm.
sfdp = yifan_hu
