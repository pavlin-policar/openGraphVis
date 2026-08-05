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
  :class:`~openFA2.optimizers.LinearCooling`.

Fruchterman-Reingold defines no gravity, so a disconnected graph's components
drift apart with nothing to hold them; the cooling schedule is what makes the
run terminate rather than any equilibrium being reached.
"""

import numpy as np
from sklearn.base import BaseEstimator

from openFA2 import _base
from openFA2.models import SpringElectrical
from openFA2.optimizers import LinearCooling
from openFA2.utils import check_random_state

#: ``negative_gradient_method="auto"`` switches to Barnes-Hut at this size.
BARNES_HUT_THRESHOLD = 10_000


def default_k(n_samples, area=1.0):
    """The paper's optimal distance, ``C sqrt(area / |V|)`` at ``C = 1``."""
    return np.sqrt(area / max(n_samples, 1))


class FRLayout(_base.LayoutEmbedding):
    """A Fruchterman-Reingold layout; see :class:`FruchtermanReingold`."""

    _PICKLE_SENTINEL = "__openFA2_FRLayout__"
    label = "Fruchterman-Reingold"


class FruchtermanReingold(BaseEstimator):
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

    negative_gradient_method: str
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
        :class:`~openFA2.optimizers.LinearCooling`, which is the schedule the
        algorithm was published with. Any optimizer works; the pairing is a
        default, not a requirement.

    """

    def __init__(
        self,
        n_components=2,
        n_iter=500,
        k=None,
        temperature=None,
        negative_gradient_method="auto",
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
        self.k = k
        self.temperature = temperature
        self.negative_gradient_method = negative_gradient_method
        self.theta = theta
        self.initialization = initialization
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.callbacks = callbacks
        self.callbacks_every_iters = callbacks_every_iters
        self.optimizer = optimizer
        self.verbose = verbose

    def _use_bh(self, n_samples):
        method = self.negative_gradient_method
        if method == "exact":
            return False
        if method == "bh":
            if self.n_components > 8:
                raise ValueError(
                    f"Barnes-Hut needs 2^d children per cell and is capped at "
                    f"8 components, but n_components is {self.n_components}. "
                    f"Use negative_gradient_method='exact'."
                )
            return True
        if method == "auto":
            return n_samples >= BARNES_HUT_THRESHOLD and self.n_components <= 8
        raise ValueError(
            f"Unrecognized negative_gradient_method {method!r}; expected "
            f"'auto', 'exact' or 'bh'."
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

        k = default_k(n_samples) if self.k is None else self.k
        model = SpringElectrical(
            k=k,
            # Fruchterman-Reingold's repulsion is exactly k^2; Yifan Hu's adds
            # a strength coefficient in front of it.
            repulsion_strength=k * k,
            use_bh=self._use_bh(n_samples),
            theta=self.theta,
        )
        mass = np.ascontiguousarray(model.node_weights(adj), dtype=embedding.dtype)
        adj = adj.astype(embedding.dtype, copy=False)

        optimizer = (
            LinearCooling(temperature=self.temperature)
            if self.optimizer is None
            else self.optimizer.copy()
        )

        return FRLayout(
            embedding,
            adj,
            mass,
            model,
            optimizer,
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
            :meth:`~openFA2._base.LayoutEmbedding.optimize`.

        """
        embedding = self.prepare_initial(adj, initialization=initialization)
        return embedding.optimize(self.n_iter, inplace=True)


def fruchterman_reingold(adj, initialization="random", **kwargs):
    """Lay out a graph with Fruchterman-Reingold; see the estimator."""
    return FruchtermanReingold(**kwargs).fit(adj, initialization=initialization)


#: The name networkx gives this algorithm.
spring_layout = fruchterman_reingold
