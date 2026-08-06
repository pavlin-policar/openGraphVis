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

import numpy as np
from sklearn.base import BaseEstimator

from openGraphVis import _base
from openGraphVis.models import SpringElectrical
from openGraphVis.multilevel import GAMMA, MultilevelMixin
from openGraphVis.optimizers import GeometricCooling, LinearCooling
from openGraphVis.utils import check_random_state

#: Re-exported from `_base`, where every algorithm reads it.
BARNES_HUT_THRESHOLD = _base.BARNES_HUT_THRESHOLD


def default_k(n_samples, area=1.0):
    """The paper's optimal distance, ``C sqrt(area / |V|)`` at ``C = 1``."""
    return np.sqrt(area / max(n_samples, 1))


class FRLayout(_base.LayoutEmbedding):
    """A Fruchterman-Reingold layout; see :class:`FruchtermanReingold`."""

    _PICKLE_SENTINEL = "__openGraphVis_FRLayout__"
    label = "Fruchterman-Reingold"


class FruchtermanReingold(MultilevelMixin, BaseEstimator):
    """Fruchterman-Reingold graph layout.

    Parameters
    ----------
    n_components: int
        The dimensionality of the layout.

    n_iter: int
        How many iterations :meth:`fit` runs. The temperature is scheduled to
        reach zero at the end of this many iterations, so it is part of the
        algorithm rather than only a budget.

    k: float, optional
        The natural spring length. ``None`` uses ``1 / sqrt(n)``.

    temperature: float, optional
        The starting temperature, capping how far a node may move in the
        first iteration. ``None`` uses one tenth of the initial layout's
        largest extent.

    repulsion_method: str
        ``"auto"``, ``"exact"`` or ``"bh"``. ``"auto"`` takes Barnes-Hut above
        10 000 nodes, and always for a layout with more than 8 components,
        where the tree is not affordable.

    theta: float
        The Barnes-Hut opening angle. Smaller is more accurate and slower.

    initialization: str or np.ndarray
        ``"random"``, ``"spectral"``, or starting coordinates.

    random_state: int, np.random.Generator or None

    n_jobs: int
        Worker threads, following the scikit-learn convention. The result is
        bitwise identical for every value.

    optimizer: Optimizer, optional
        The step rule. ``None`` uses
        :class:`~openGraphVis.optimizers.LinearCooling`, which is the schedule the
        algorithm was published with. Any optimizer works; the pairing is a
        default, not a requirement.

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

    """

    def __init__(
        self,
        n_components=2,
        n_iter=500,
        k=None,
        temperature=None,
        repulsion_method="auto",
        theta=0.5,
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
        self.n_iter = n_iter
        self.k = k
        self.temperature = temperature
        self.repulsion_method = repulsion_method
        self.theta = theta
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
    level_scale_ratio = GAMMA

    def level_scale(self, n_samples):
        """The natural spring length."""
        return default_k(n_samples) if self.k is None else self.k

    def build_model(self, k, n_samples):
        """The force model at a given natural spring length."""
        return SpringElectrical(
            # Fruchterman-Reingold's repulsion is exactly k^2; Yifan Hu's adds
            # a strength coefficient in front of it.
            k=k,
            repulsion_strength=k * k,
            use_bh=self._use_bh(n_samples),
            theta=self.theta,
        )

    def build_optimizer(self, k):
        """The step rule for a level laid out from scratch."""
        if self.optimizer is not None:
            return self.optimizer.copy()
        return LinearCooling(temperature=self.temperature)

    def build_refiner(self, k):
        """Geometric cooling, which can only ever shrink the step.

        Not the linear cooling the paper specifies: that schedule is written
        to reach zero at the end of a run started from random positions, and
        a refinement level does not start from random positions.
        """
        return GeometricCooling(step_length=k, cooling=0.9, tol=self.tol, k=k)

    def _use_bh(self, n_samples):
        return _base.resolve_repulsion_method(
            self.repulsion_method, n_samples, self.n_components
        )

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
        adj = adj.astype(embedding.dtype, copy=False)

        return FRLayout(
            embedding,
            adj,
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
        FRLayout
            The layout, which can be optimized further with
            :meth:`~openGraphVis._base.LayoutEmbedding.optimize`.

        """
        if self.multilevel:
            from openGraphVis.multilevel import multilevel_layout

            return multilevel_layout(self, adj, initialization=initialization)

        embedding = self.prepare_initial(adj, initialization=initialization)
        return embedding.optimize(self.n_iter, inplace=True)


def fruchterman_reingold(adj, initialization="random", **kwargs):
    """Lay out a graph with Fruchterman-Reingold; see the estimator."""
    return FruchtermanReingold(**kwargs).fit(adj, initialization=initialization)


#: The name networkx gives this algorithm.
spring_layout = fruchterman_reingold
