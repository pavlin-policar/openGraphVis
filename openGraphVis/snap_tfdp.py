"""SNAP-tFDP: t-FDP laid out by negative sampling (Chen et al.).

SNAP-tFDP (*Massively Scalable Graph Layouts via Sparse Negative Sampling*)
makes two moves. It weights t-FDP's repulsion (Zhong et al. 2023) by
``(d_i + d_j) / (2 (|V| - 1))``, which pulls low-degree nodes in to their
hubs, leaves a weak repulsion between them so that a community keeps its
inner structure, and spaces communities by how many edges join them. And it
computes that repulsion in ``O(|E|)`` by negative sampling: along every edge
it draws ``k`` other nodes uniformly and pushes them apart. The paper's
observation is that the two are one move, because sampling uniformly along
edges *is* that degree weighting in expectation.

Here the weighting is the model, :class:`~openGraphVis.models.TFDPModel`,
with its own frozen specification, and the sampling is one of the ways its
repulsion can be computed, :class:`~openGraphVis.sampling.UniformSampler`.
The sampler's estimate is unbiased, so the field the layout follows is the
paper's expected field exactly.

Three things differ from the paper's own code, all for the same reason --
every result here is bitwise identical for any number of threads:

* A node draws its own negatives and moves only itself, where the paper's
  edge loop pushes the drawn node back too. The pushed-back half is drawn
  from the other side instead, in proportion to degree, which gives the
  same expected force.
* The forces of an iteration are summed and then applied, where the paper
  moves both nodes the moment each force is drawn. The sequential update
  makes the result depend on the order edges are visited in, which cannot
  coexist with determinism across threads -- the same reason Yifan Hu's
  Gauss-Seidel order is not implemented either.
* Summed forces need a different step rule. Visited one at a time, a hub's
  hundred edges each move it a little, and each sees where the last left
  it; summed, they arrive at once, a hundred times larger than any one of
  them. The default step rule is therefore UMAP 0.6's, which faced the same
  change and answered it with :class:`~openGraphVis.optimizers.Adam`, not
  the paper's decaying step size.
"""

from openGraphVis import base
from openGraphVis.models import TFDPModel
from openGraphVis.optimizers import Adam


class SnapTFDPLayout(base.LayoutEmbedding):
    """A SNAP-tFDP layout; see :class:`SnapTFDP`."""

    _PICKLE_SENTINEL = "__openGraphVis_SnapTFDPLayout__"
    label = "SNAP-tFDP"


class SnapTFDP(base.LayoutEstimator):
    """SNAP-tFDP: degree-weighted t-FDP with a sampled repulsion.

    Parameters
    ----------
    n_components: int
        The dimensionality of the layout.

    alpha: float
        The attraction's strength, t-FDP's ``alpha``.

    beta: float
        The attraction's extra pull at short range, t-FDP's ``beta``.

    negative_samples: int
        Negatives drawn per edge, the paper's ``k``. It also sets the
        repulsion's strength unless `repulsion_strength` is given, because
        in the paper the two are one number: drawing ``k`` negatives per edge
        is what makes the expected repulsion ``k`` times the weighted sum.
        The paper settles on ``k = 3``: fewer over-contract communities, and
        more change little but cost proportionally more.

    repulsion_strength: float, optional
        The repulsion's coefficient. ``None`` uses `negative_samples`, as the
        paper does; set it to vary the number of draws without changing the
        force they estimate.

    degree_weighting: bool
        Whether the repulsion carries SNAP-tFDP's ``(d_i + d_j) / (2 (|V| - 1))``
        or is plain t-FDP's.

    repulsion_method: Union[str, NegativeSampler]
        ``"sampled"`` draws negatives uniformly, as the paper does;
        ``"exact"`` sums over every pair, which on a small graph gives the
        field the sampler estimates without the noise. A
        :class:`~openGraphVis.sampling.NegativeSampler` instance chooses the
        sampler, for example UMAP's hard-negative
        :class:`~openGraphVis.sampling.ProjectionSampler`; its
        ``negative_samples`` then takes precedence over this estimator's.
        There is no Barnes-Hut option: the repulsion's additive weight does
        not summarise over tree cells.

    n_iter: int
        The number of iterations, the paper's epochs.

    initialization: Union[str, np.ndarray]
        The starting positions: one of ``"random"`` or ``"spectral"``, or an
        array with ``n_components`` columns. The paper starts from pivot MDS.

    random_state: Union[int, np.random.RandomState, np.random.Generator, None]
        Seeds the initialization and the negative draws.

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
        The step rule. ``None`` uses :class:`~openGraphVis.optimizers.Adam`,
        UMAP 0.6's rule for summed sampled forces. Measured on com-dblp from
        a random start, it reaches a better silhouette than
        :class:`~openGraphVis.optimizers.DeltaBarDelta` at 50 and at 200
        iterations, and the paper's own step size, applied to summed forces
        and damped by degree to stay stable, falls well behind both.
        Each fit starts from a new copy of it, without the state of any
        earlier run.

    verbose: bool

    """

    #: SNAP-tFDP lays out the graph it is given, without a hierarchy.
    multilevel = False

    def __init__(
        self,
        n_components=2,
        alpha=0.1,
        beta=8.0,
        negative_samples=3,
        repulsion_strength=None,
        degree_weighting=True,
        repulsion_method="sampled",
        n_iter=50,
        initialization="random",
        random_state=None,
        n_jobs=1,
        callbacks=None,
        callbacks_every_iters=50,
        optimizer=None,
        verbose=False,
    ):
        self.n_components = n_components
        self.alpha = alpha
        self.beta = beta
        self.negative_samples = negative_samples
        self.repulsion_strength = repulsion_strength
        self.degree_weighting = degree_weighting
        self.repulsion_method = repulsion_method
        self.n_iter = n_iter
        self.initialization = initialization
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.callbacks = callbacks
        self.callbacks_every_iters = callbacks_every_iters
        self.optimizer = optimizer
        self.verbose = verbose

    layout_class = SnapTFDPLayout

    def level_scale(self, n_samples):
        """t-FDP's forces carry their own length scale -- the ``1`` in
        ``1 + d^2`` -- so there is no per-graph scale to choose."""
        return 1.0

    def _repulsion(self, n_samples):
        repulsion = super()._repulsion(n_samples)
        if repulsion["use_bh"]:
            raise ValueError(
                "SNAP-tFDP's repulsion weight is a sum of two masses, which does "
                "not summarise over Barnes-Hut cells. Use repulsion_method="
                "'sampled' or 'exact'."
            )
        sampler = repulsion["sampler"]
        if sampler is not None and self.repulsion_method == "sampled":
            sampler.negative_samples = self.negative_samples
        return repulsion

    def build_model(self, scale, n_samples):
        return TFDPModel(
            alpha=self.alpha,
            beta=self.beta,
            repulsion_strength=self.repulsion_strength,
            negative_samples=self.negative_samples,
            degree_weighting=self.degree_weighting,
            sampler=self._repulsion(n_samples)["sampler"],
        )

    def build_optimizer(self, scale):
        if self.optimizer is not None:
            return self._own_optimizer()
        return Adam()

    def build_refiner(self, scale):
        return self.build_optimizer(scale)


def snap_tfdp(adj, initialization="random", **kwargs):
    """Lay out a graph with SNAP-tFDP; see the estimator."""
    return SnapTFDP(**kwargs).fit(adj, initialization=initialization)
