"""Negative sampling: estimating the repulsion from a few pairs per node.

Every model here repels each node from every other. Summing that exactly
costs ``O(n^2)`` and Barnes-Hut ``O(n log n)``; a *sampler* instead draws a
handful of other nodes per node -- a few per edge, so the cost is
``O(|E|)`` -- and weights each draw so that the sum estimates the full one.
It is the repulsion of UMAP (McInnes et al. 2018) and of SNAP-tFDP (Chen et
al.), and it is a third way to compute a model's repulsion, next to the
exact sum and the tree:

    >>> from openGraphVis import ForceAtlas2
    >>> ForceAtlas2(repulsion_method="sampled")  # doctest: +SKIP
    >>> ForceAtlas2(repulsion_method=ProjectionSampler(negative_samples=5))  # doctest: +SKIP

A sampler changes how the force is *computed*, not which force it is: the
model's frozen specification still defines the field, and
:class:`UniformSampler` is an unbiased estimate of it.

Two samplers:

* :class:`UniformSampler` draws from the whole graph. Each draw is uniform or
  in proportion to node mass, in whatever share makes the estimate least
  noisy for the model's repulsion, and is weighted by the inverse of its
  probability. For t-FDP's additive weight that share reproduces exactly how
  SNAP-tFDP meets its negatives.
* :class:`ProjectionSampler` is UMAP 0.6's hard-negative mining. Nodes are
  ordered along a random direction, freshly drawn every iteration, and each
  node draws from the ``selection_range`` nodes nearest it in that order --
  a slab of the layout through it -- so that the draws land where the
  repulsion is not negligible. Each draw carries one constant scale, which
  UMAP calibrates against uniform draws during the first half of a run. The
  estimate is deliberately biased toward near pairs.

How many negatives a node draws
-------------------------------
A node with ``nnz_i`` stored edges draws ``k * nnz_i + ceil(k * nnz / n)``
negatives per iteration, ``k`` being ``negative_samples``. That is how many
repulsive interactions SNAP-tFDP gives a node per epoch: ``k`` along each of
its own edges, plus as many again on average as somebody else's negative.

Determinism
-----------
UMAP and SNAP-tFDP both apply each sampled push the moment it is drawn, to
both nodes, from whichever thread drew it, so their parallel runs depend on
the thread schedule. Here each node draws its own negatives and only moves
itself, as every kernel in this package does, and every draw is a hash of
``(seed, iteration, node, draw)``. The forces are bitwise identical for any
``n_jobs``, and a layout optimized in stages draws exactly what one run of
the same length would. :func:`sampled_repulsion` is a NumPy transcription of
the kernel, draws included, that the compiled one is verified against.
"""

import copy

import numpy as np

#: The golden-ratio increment of SplitMix64; the kernel's ``GOLDEN``.
GOLDEN = 0x9E3779B97F4A7C15

_MASK = (1 << 64) - 1

#: UMAP's lower bound on the window a projection sampler draws from.
MIN_SELECTION_RANGE = 200


def _mix(z):
    """The SplitMix64 finaliser over a ``uint64`` array; the kernel's ``mix``."""
    z = np.asarray(z, dtype=np.uint64)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def _stream(seed, iteration, rows):
    """The key of each row's draws in one iteration; the kernel's ``stream``."""
    base = (int(seed) + GOLDEN * (int(iteration) + 1)) & _MASK
    return _mix(_mix(np.array([base], dtype=np.uint64)) ^ np.asarray(rows, np.uint64))


def _uniform(keys, t):
    """Draw ``t`` of each stream, uniform on ``[0, 1)``; the kernel's ``uniform``."""
    t = np.asarray(t, dtype=np.uint64) * np.uint64(GOLDEN)
    bits = _mix(np.asarray(keys, np.uint64) ^ t) >> np.uint64(11)
    return bits.astype(np.float64) * (1.0 / (1 << 53))


def budgets(adj, negative_samples):
    """How many negatives each node draws in one iteration."""
    n = adj.shape[0]
    row_nnz = np.diff(adj.indptr).astype(np.int64)
    extra = -(-negative_samples * int(row_nnz.sum()) // n) if n else 0
    return negative_samples * row_nnz + extra


def projection_order(embedding, direction):
    """The nodes in order of their projection onto `direction`, and each
    node's position in that order.

    The projection is summed one component at a time, as the kernel sums it,
    rather than by a BLAS product that could fuse or reorder the arithmetic,
    so the two orders agree exactly. Ties are broken by index.
    """
    positions = np.asarray(embedding, dtype=np.float64)
    projection = np.zeros(positions.shape[0])
    for k, u in enumerate(direction):
        projection = projection + positions[:, k] * u
    projection = projection + 0.0
    order = np.lexsort((np.arange(positions.shape[0]), projection))
    rank = np.empty_like(order)
    rank[order] = np.arange(order.shape[0])
    return order, rank


class NegativeSampler:
    """Base class: how a model's repulsion is estimated from a few pairs.

    A sampler holds its parameters and, for a sampler that adapts, the state
    it adapts during a run. It is handed to a model as ``sampler`` -- or to
    an estimator as ``repulsion_method`` -- and the estimator gives it a
    ``seed`` derived from its ``random_state``.

    Parameters
    ----------
    negative_samples: int
        Negatives drawn per stored edge, SNAP-tFDP's and UMAP's ``k``. The
        cost of an iteration grows linearly with it and the noise in the
        repulsion falls as one over its square root.

    seed: int
        Seeds the draws. Estimators set it from their ``random_state``.

    """

    #: The sampler's name at the compiled boundary.
    backend_name = None

    def __init__(self, negative_samples=3, seed=0):
        if negative_samples < 1:
            raise ValueError(
                f"`negative_samples` must be at least 1, got {negative_samples}."
            )
        self.negative_samples = negative_samples
        self.seed = seed

    def with_seed(self, seed):
        """A copy of this sampler drawing from `seed`."""
        sampler = copy.deepcopy(self)
        sampler.seed = int(seed) & _MASK
        return sampler

    def prepare(self, n_iter):
        """Reset any adaptive state before a run of ``n_iter`` iterations."""

    def backend_knobs(self, model, adj, embedding, mass, iteration, run_iteration):
        """The compiled backend's sampling keywords for one iteration.

        ``iteration`` counts every iteration the layout has been through and
        seeds the draws; ``run_iteration`` counts from the start of the
        current run, which is what an adaptive schedule is laid out over.
        """
        return {
            "sampler": self.backend_name,
            "negative_samples": self.negative_samples,
            "seed": self.seed,
            "iteration": int(iteration),
        }

    def __repr__(self):
        fields = ", ".join(
            f"{k}={v!r}" for k, v in vars(self).items() if not k.startswith("_")
        )
        return f"{type(self).__name__}({fields})"


class UniformSampler(NegativeSampler):
    """Draw negatives from the whole graph, without bias.

    Each draw is taken uniformly with the probability the model's repulsion
    asks for and in proportion to node mass otherwise, and is weighted by
    the inverse of its probability, so the sampled repulsion averages to the
    exact one for every model. Which share is uniform only sets the noise: a
    repulsion carrying the pushing node's mass -- ForceAtlas2, Noack, the
    spring-electrical model -- is drawn in proportion to mass, and t-FDP's
    additive ``m_i + m_j`` in proportion to the pair weight, which is
    SNAP-tFDP's own sampling distribution.

    Parameters
    ----------
    negative_samples: int
        Negatives drawn per stored edge.

    seed: int
        Seeds the draws.

    """

    backend_name = "uniform"


class ProjectionSampler(NegativeSampler):
    """UMAP 0.6's hard-negative mining.

    Every iteration the nodes are ordered along a fresh random direction,
    and each node draws its negatives uniformly from the `selection_range`
    nodes around its own position in that order. In the layout that window
    is a slab through the node, so the draws concentrate where the
    repulsion is strong instead of being spread over a graph whose distant
    nodes contribute almost nothing.

    Each draw carries ``scale`` times the weight a uniform draw over the
    whole graph would. A scale of ``selection_range / n`` would make the
    window's own sum unbiased, ignoring everything outside it; UMAP starts
    from ``(selection_range / n) ** 0.75`` instead and, every ten
    iterations through the first half of a run, nudges it by how the
    resultant of uniform draws compares with that of window draws. The
    estimate is biased toward near pairs by design.

    The window is never narrower than 200 nodes, and when it covers the
    whole graph every draw is uniform at scale one, which is an unbiased
    estimate again.

    Parameters
    ----------
    negative_samples: int
        Negatives drawn per stored edge.

    selection_range: int
        How many nodes the window around each node holds. UMAP's default.

    sample_scale: float, optional
        The weight of a window draw relative to a uniform one. ``None``
        starts from UMAP's ``(range / n) ** 0.75``, or uses ``range / n``
        when adaptation is off.

    adaptation_samples: int
        How many nodes the calibration measures each time it runs, each
        with five uniform and five window draws. Zero turns it off.

    seed: int
        Seeds the draws.

    """

    backend_name = "projection"

    def __init__(
        self,
        negative_samples=3,
        selection_range=200_000,
        sample_scale=None,
        adaptation_samples=128,
        seed=0,
    ):
        super().__init__(negative_samples=negative_samples, seed=seed)
        if selection_range < 1:
            raise ValueError(
                f"`selection_range` must be positive, got {selection_range}."
            )
        self.selection_range = selection_range
        self.sample_scale = sample_scale
        self.adaptation_samples = adaptation_samples
        self._reset(0)

    def _reset(self, n_iter):
        self._n_iter = n_iter
        self._scale = None
        self._prior = None
        self._anchor = None

    def prepare(self, n_iter):
        """Restart the calibration, as UMAP does at the start of every run."""
        self._reset(n_iter)

    def effective_range(self, n_samples):
        """The window actually used on a graph of ``n_samples`` nodes."""
        return min(n_samples, max(MIN_SELECTION_RANGE, self.selection_range))

    def direction(self, iteration, n_components):
        """The unit direction nodes are ordered along in one iteration."""
        rng = np.random.default_rng([self.seed, int(iteration), 0])
        direction = rng.standard_normal(n_components)
        return direction / np.linalg.norm(direction)

    def scale(self, model, embedding, mass, iteration, run_iteration):
        """The weight of a window draw this iteration, calibrating first if
        the schedule calls for it."""
        n = embedding.shape[0]
        window = self.effective_range(n)
        if self._scale is None:
            if self.adaptation_samples > 0:
                prior = (
                    (window / n) ** 0.75
                    if self.sample_scale is None
                    else float(self.sample_scale)
                )
            else:
                prior = window / n if self.sample_scale is None else float(self.sample_scale)
            self._scale = self._prior = prior

        if (
            self.adaptation_samples > 0
            and window < n
            and 10 <= run_iteration <= self._n_iter // 2
            and run_iteration % 10 == 0
        ):
            ratio = self._force_ratio(model, embedding, mass, iteration, window)
            if self._anchor is None:
                self._anchor = self._scale / ratio
            else:
                raw = np.clip(self._anchor * ratio, 0.5 * self._prior, 2.0 * self._prior)
                change = np.clip(np.log(raw / self._scale), np.log(0.9), np.log(1.1))
                self._scale *= float(np.exp(0.1 * change))
        return self._scale

    def _force_ratio(self, model, embedding, mass, iteration, window):
        """How much larger the resultant of uniform draws is than that of
        window draws, as a trimmed geometric mean over a sample of nodes.

        UMAP's ``_sample_negative_force_ratio``, with the model's own
        repulsion in place of UMAP's.
        """
        positions = np.asarray(embedding, dtype=np.float64)
        n = positions.shape[0]
        rng = np.random.default_rng([self.seed, int(iteration), 1])
        order, _ = projection_order(positions, self.direction(iteration, positions.shape[1]))

        n_sources = min(self.adaptation_samples, n)
        source_ranks = rng.integers(0, n, size=n_sources)
        sources = order[source_ranks]
        starts = np.clip(source_ranks - window // 2, 0, n - window)
        local = starts[:, None] + rng.integers(0, window, size=(n_sources, 5))
        uniform = rng.integers(0, n, size=(n_sources, 5))
        masses = np.asarray(mass, dtype=np.float64)

        def resultants(ranks):
            candidates = order[ranks]
            delta = positions[sources, None, :] - positions[candidates]
            dist = np.sqrt(np.sum(delta * delta, axis=2))
            floored = np.maximum(dist, model.repulsion_floor)
            coefs = model.repulsion_coefficient(
                masses[sources, None], masses[candidates], floored * floored
            )
            return np.linalg.norm(np.sum(coefs[:, :, None] * delta, axis=1), axis=1)

        global_resultants = resultants(uniform)
        local_resultants = resultants(local)
        valid = (global_resultants > 0) & (local_resultants > 0)
        if not np.any(valid):
            return 1.0
        log_ratios = np.log(global_resultants[valid]) - np.log(local_resultants[valid])
        lower, upper = np.quantile(log_ratios, [0.1, 0.9])
        return float(np.exp(np.mean(np.clip(log_ratios, lower, upper))))

    def backend_knobs(self, model, adj, embedding, mass, iteration, run_iteration):
        knobs = super().backend_knobs(model, adj, embedding, mass, iteration, run_iteration)
        knobs["selection_range"] = self.effective_range(embedding.shape[0])
        knobs["sample_scale"] = self.scale(model, embedding, mass, iteration, run_iteration)
        knobs["direction"] = self.direction(iteration, embedding.shape[1]).tolist()
        return knobs


def resolve_sampler(method):
    """The sampler a ``repulsion_method`` names, or ``None`` if it names
    exact or Barnes-Hut repulsion."""
    if isinstance(method, NegativeSampler):
        return method
    if isinstance(method, str) and method == "sampled":
        return UniformSampler()
    return None


def derive_seed(random_state):
    """A 64-bit seed for the draws, from an estimator's ``random_state``.

    An integer is used as it is. A generator is drawn from once, which is the
    only way to get a seed out of one, and ``None`` draws from NumPy's global
    generator, so that ``np.random.seed`` governs it as it governs the
    initialization.
    """
    if random_state is None:
        random_state = np.random.mtrand._rand
    if isinstance(random_state, np.random.Generator):
        return int(random_state.integers(0, 2**63))
    if isinstance(random_state, np.random.RandomState):
        return int(random_state.randint(0, 2**63, dtype=np.int64))
    return int(random_state) & _MASK


def sampled_repulsion(model, adj, embedding, mass, knobs):
    """The sampled repulsion each node feels, as the compiled kernel draws it.

    The NumPy transcription of the kernel, including every draw: the same
    hash, the same budgets, the same window, the same weights. Given the
    keywords :meth:`NegativeSampler.backend_knobs` produced, it returns the
    ``(n, d)`` force the backend subtracts for the repulsion -- that is, the
    sampled counterpart of the repulsive part of ``model.exact_forces``,
    with the sign the forces carry. The rows are summed in NumPy's own order
    rather than the kernel's sequential one, so the two agree to rounding.

    A correctness reference, not a fast path.
    """
    x = np.asarray(embedding)
    dtype = x.dtype
    n, dim = x.shape
    m = np.asarray(mass)
    if n < 2:
        return np.zeros_like(x)

    budget = budgets(adj, knobs["negative_samples"])
    rows = np.repeat(np.arange(n), budget)
    draws = np.concatenate([np.arange(b) for b in budget]).astype(np.uint64)
    keys = _stream(knobs["seed"], knobs["iteration"], rows)
    per_row = budget[rows].astype(np.float64)

    if knobs["sampler"] == "uniform":
        masses = m.astype(np.float64)
        prefix = np.cumsum(masses)
        total = float(prefix[-1])
        if total > 0:
            share = model.uniform_share(masses, total / n)[rows]
        else:
            share = np.ones(rows.shape[0])
        pick = _uniform(keys, 2 * draws)
        u = _uniform(keys, 2 * draws + np.uint64(1))
        by_index = np.minimum((u * n).astype(np.int64), n - 1)
        by_mass = np.minimum(np.searchsorted(prefix, u * total, side="right"), n - 1)
        others = np.where(pick < share, by_index, by_mass)

        probability = share / n
        if total > 0:
            probability = probability + (1.0 - share) * masses[others] / total
        weight = (1.0 / per_row) / probability
    elif knobs["sampler"] == "projection":
        order, rank = projection_order(x, knobs["direction"])
        window = min(max(knobs["selection_range"], 1), n)
        starts = np.minimum(np.maximum(rank[rows] - window // 2, 0), n - window)
        u = _uniform(keys, draws)
        offsets = np.minimum((u * window).astype(np.int64), window - 1)
        others = order[starts + offsets]
        weight = knobs["sample_scale"] * n / per_row
    else:
        raise ValueError(f"Unknown sampler {knobs['sampler']!r}.")

    keep = others != rows
    rows, others, weight = rows[keep], others[keep], weight[keep]

    delta = x[others] - x[rows]
    dist = np.sqrt(np.sum(delta * delta, axis=1))
    floored = np.maximum(dist, dtype.type(model.repulsion_floor))
    coefs = model.repulsion_coefficient(m[rows], m[others], floored * floored)
    coefs = coefs * weight.astype(dtype)

    acc = np.zeros((n, dim), dtype=dtype)
    np.add.at(acc, rows, coefs[:, None] * delta)
    return -acc
