"""Force models: the rule turning a layout into a force on each node.

A model is the half of a force-directed algorithm that answers *which way
should this node go*. It takes the graph and the current positions and
returns the ``(n, d)`` net force on every node, which an
:mod:`~openGraphVis.optimizers` optimizer then turns into actual movement.

Four models live here, each stated as the coefficient its force multiplies
the displacement ``x_j - x_i`` by, which is one power of `d` below the force's
own magnitude:

============================ ============================= ===========================
model                        attraction                    repulsion
============================ ============================= ===========================
:class:`ForceAtlas2Model`    ``w`` or lin-log              ``s m_i m_j / d^2``
:class:`SpringElectrical`    ``w d / k``                   ``strength m_j / d^2``
:class:`NoackModel`          ``w d^(a - 1)``               ``C m_i m_j d^(r - 1)``
:class:`TFDPModel`           ``w a (1 + b / (1 + d^2))``   ``C (m_i + m_j) / (1 + d^2)^2``
============================ ============================= ===========================

Fruchterman-Reingold and Yifan Hu are both :class:`SpringElectrical`. Hu
presents his model as Fruchterman and Reingold's with a strength coefficient
`C` added, so the force laws are the same and the algorithms differ in how
`k` and the strength are chosen, in which optimizer drives them, and in
whether they run multilevel. Keeping one model rather than two is not a
shortcut: it is what the papers say, and it means a fix to the kernel cannot
land in one algorithm and miss the other.

:class:`NoackModel` is the family the first two are members of, with the
force exponents left open: ForceAtlas2 sits at ``(a, r) = (1, -1)`` and the
spring-electrical pair at ``(2, -1)``. It is a separate model rather than the
implementation of the other two, because a runtime exponent costs a ``powf``
per interaction and gives up the vectorised repulsion, and neither published
algorithm should pay that to reach a formula it already has in closed form.

:class:`TFDPModel` is t-FDP's force (Zhong et al. 2023) under SNAP-tFDP's
additive degree weight. Its repulsion is bounded at short range where the
others diverge, and its weight is a sum of two masses where theirs is a
product.

How the repulsion is computed is a model parameter too: exactly over every
pair, with a Barnes-Hut tree (``use_bh``), or from a few sampled pairs per
node (``sampler``; see :mod:`openGraphVis.sampling`). The three compute one
force -- the specification is the same -- and differ in cost and accuracy.

Each model also carries the ``node_weights`` its algorithm defines, because
the weights are part of the model rather than of the graph: ForceAtlas2 uses
the weighted degree plus one, the spring-electrical algorithms use unit
weights on a flat graph and aggregate counts on a coarsened one, and Noack's
model takes either depending on whether its repulsion is meant to see hubs.


The ``*_exact_forces`` functions at the bottom are the pure-NumPy
specifications the compiled kernels are verified against. They materialise
``(n, n)`` intermediates, so they are correctness references and not fast
paths.
"""

import copy
import warnings

import numpy as np
import scipy.sparse as sp

from openGraphVis import _backend

#: Pairwise distances below this are treated as this, in every kernel that
#: divides by a distance. Matches `Scalar::dist_floor` in the Rust core.
DISTANCE_FLOOR = 0.01


def default_k(n_samples, area=1.0):
    """The spring-electrical natural length, ``C sqrt(area / |V|)`` at ``C = 1``.

    Fruchterman and Reingold's rule, and what networkx uses. Yifan Hu's `K`
    has no universal default -- he notes it only scales the layout -- so it
    is derived the same way.
    """
    return np.sqrt(area / max(n_samples, 1))


class ForceModel:
    """Base class: the force each node feels, given the layout."""

    #: The name the compiled backend knows this model by.
    backend_name = None

    #: The distance a pair closer than this repels as though it were at.
    repulsion_floor = DISTANCE_FLOOR

    #: The negative sampler estimating the repulsion, if any.
    sampler = None

    def forces(self, adj, embedding, mass, n_jobs=1, iteration=0, run_iteration=0):
        """The ``(n, d)`` net force on each node.

        ``iteration`` counts every iteration the layout has been through and
        ``run_iteration`` those of the current run. Only a sampled repulsion
        reads them: the first seeds its draws, so that every iteration draws
        afresh and a run in stages draws what one run would, and the second
        drives a sampler that adapts over a run.
        """
        knobs = self.backend_knobs()
        sampler = knobs.pop("sampler", None)
        if sampler is not None:
            knobs.update(
                sampler.backend_knobs(
                    self, adj, embedding, mass, iteration, run_iteration
                )
            )
        return _backend.update(
            adj,
            embedding,
            mass,
            model=self.backend_name,
            n_jobs=n_jobs,
            **knobs,
        )

    def prepare(self, n_iter):
        """Set up for a run of ``n_iter`` iterations.

        Called once before every run, like
        :meth:`~openGraphVis.optimizers.Optimizer.prepare`. A model has no
        state of its own; an adaptive sampler restarts its schedule here.
        """
        if self.sampler is not None:
            self.sampler.prepare(n_iter)

    def repulsion_coefficient(self, m_i, m_j, d_sq):
        """The repulsion coefficient of each pair, in NumPy.

        The coefficient the force multiplies the displacement ``x_j - x_i``
        by, from the masses and the squared, already floored distance -- the
        compiled law's ``pair_coef``, element for element. The sampled
        repulsion's reference and UMAP's calibration both need it pair by
        pair, which the full specification does not offer.
        """
        raise NotImplementedError

    def uniform_share(self, m_i, mean_mass):
        """The share of each node's negatives a
        :class:`~openGraphVis.sampling.UniformSampler` draws uniformly
        rather than by mass; the compiled law's ``uniform_share``."""
        return np.zeros(np.shape(m_i))

    def knobs(self):
        """The model's parameters, as the constructor's keyword arguments.

        These double as the backend's arguments for every parameter the
        kernels read, which is what makes :meth:`with_overrides` possible.
        """
        raise NotImplementedError

    def backend_knobs(self):
        """The subset of :meth:`knobs` the compiled backend accepts.

        Usually all of them. A parameter that shapes the *masses* rather than
        the force -- Noack's hub repulsion -- never reaches the kernels,
        which are handed the finished masses, and so is dropped here, as is
        one the kernels have no use for, like Noack's `k`.
        """
        return self.knobs()

    def _knobs_without(self, *names):
        """:meth:`knobs` minus the parameters called `names`."""
        knobs = self.knobs()
        for name in names:
            del knobs[name]
        return knobs


    @staticmethod
    def _check_repulsion(use_bh, sampler):
        if use_bh and sampler is not None:
            raise ValueError(
                "A sampler replaces the Barnes-Hut repulsion; pass `use_bh=True` "
                "or a `sampler`, not both."
            )

    def with_overrides(self, **overrides):
        """A copy of this model with some parameters replaced."""
        knobs = self.knobs()
        count = overrides.get("negative_samples")
        if count is not None:
            if count < 1:
                raise ValueError(
                    f"`negative_samples` must be at least 1, got {count}."
                )
            if "negative_samples" not in knobs:
                del overrides["negative_samples"]
            sampler = overrides.get("sampler", self.sampler)
            if sampler is not None:
                sampler = copy.copy(sampler)
                sampler.negative_samples = count
                overrides["sampler"] = sampler
            elif "negative_samples" not in knobs:
                raise TypeError(
                    "Only a sampled repulsion draws negatives; pass "
                    "`repulsion_method='sampled'` with `negative_samples`."
                )
        unknown = set(overrides) - set(knobs)
        if unknown:
            raise TypeError(
                f"{type(self).__name__} has no parameters {sorted(unknown)}."
            )
        return type(self)(**{**knobs, **overrides})

    def node_weights(self, adj):
        """The per-node weights this model's repulsion is scaled by."""
        raise NotImplementedError

    def exact_forces(self, adj, embedding, mass):
        """The same force, computed by the NumPy specification."""
        raise NotImplementedError

    def __repr__(self):
        fields = ", ".join(f"{k}={v!r}" for k, v in sorted(self.knobs().items()))
        return f"{type(self).__name__}({fields})"


class _DerivedStrength(ForceModel):
    """A model whose repulsion strength follows from its other parameters.

    ``repulsion_strength`` is computed on every access rather than stored, so
    that overriding `C`, `k` or an exponent carries through to the force. A
    strength that was passed in explicitly stands until `C` is overridden.
    """

    _repulsion_strength = None

    def __setstate__(self, state):
        # Older pickles hold the strength under its public name.
        if "repulsion_strength" in state:
            state["_repulsion_strength"] = state.pop("repulsion_strength")
        self.__dict__.update(state)

    @property
    def repulsion_strength(self):
        if self._repulsion_strength is None:
            return self._derived_strength()
        return self._repulsion_strength

    @repulsion_strength.setter
    def repulsion_strength(self, value):
        self._repulsion_strength = value

    def _derived_strength(self):
        raise NotImplementedError

    def knobs(self):
        # `None` rather than the derived number, so that a model rebuilt from
        # its knobs goes on deriving it.
        return {"repulsion_strength": self._repulsion_strength}

    def with_overrides(self, **overrides):
        if "C" in overrides:
            if overrides.get("repulsion_strength") is not None:
                raise TypeError(
                    "Pass `C` or `repulsion_strength`, not both: the second "
                    "replaces what the first would derive."
                )
            overrides["repulsion_strength"] = None
        return super().with_overrides(**overrides)


class ForceAtlas2Model(ForceModel):
    """ForceAtlas2 (Jacomy et al. 2014).

    See :func:`~openGraphVis.forceatlas2.exact_forces`, which is this model's
    frozen specification. `use_bh` approximates the repulsion with a
    Barnes-Hut tree at opening angle `theta`, and a `sampler` estimates it
    from sampled pairs instead (see :mod:`openGraphVis.sampling`); the two
    are exclusive.
    """

    backend_name = "fa2"

    def __init__(
        self,
        scaling_ratio=2.0,
        dissuade_hubs=False,
        gravity=1.0,
        strong_gravity=False,
        lin_log=False,
        use_bh=False,
        theta=0.5,
        sampler=None,
    ):
        self._check_repulsion(use_bh, sampler)
        self.scaling_ratio = scaling_ratio
        self.dissuade_hubs = dissuade_hubs
        self.gravity = gravity
        self.strong_gravity = strong_gravity
        self.lin_log = lin_log
        self.use_bh = use_bh
        self.theta = theta
        self.sampler = sampler

    def knobs(self):
        return {
            "scaling_ratio": self.scaling_ratio,
            "dissuade_hubs": self.dissuade_hubs,
            "gravity": self.gravity,
            "strong_gravity": self.strong_gravity,
            "lin_log": self.lin_log,
            "use_bh": self.use_bh,
            "theta": self.theta,
            "sampler": self.sampler,
        }

    def node_weights(self, adj):
        """Weighted degree plus one, so an isolated node still repels."""
        return np.ravel(adj.sum(axis=0)) + 1

    def repulsion_coefficient(self, m_i, m_j, d_sq):
        return self.scaling_ratio * m_j * m_i / d_sq

    def exact_forces(self, adj, embedding, mass):
        from openGraphVis.forceatlas2 import exact_forces

        return exact_forces(
            adj,
            embedding,
            mass,
            scaling_ratio=self.scaling_ratio,
            dissuade_hubs=self.dissuade_hubs,
            gravity=self.gravity,
            strong_gravity=self.strong_gravity,
            lin_log=self.lin_log,
        )


class SpringElectrical(_DerivedStrength):
    """The spring-electrical model of Fruchterman-Reingold and Yifan Hu.

    Every edge pulls with a force of magnitude ``w d^2 / k`` and every pair of
    nodes pushes with ``strength * m_j / d``, which along the unit
    displacement are coefficients of ``w d / k`` and ``strength m_j / d^2``.

    The repulsion carries the weight of the node doing the pushing but not of
    the one being pushed -- Hu writes the force from a group of vertices as
    ``|S| C K^2 / d``, with the receiving vertex's own weight absent. On a
    graph with unit weights this is indistinguishable from ForceAtlas2's
    ``m_i m_j``, which is why the distinction only shows up once coarsening
    starts producing nodes of different weights.

    Parameters
    ----------
    k: float
        The natural spring length: roughly the distance an isolated pair of
        connected nodes settles at, up to the strength coefficient.

    repulsion_strength: float, optional
        The repulsion's coefficient. ``None`` derives it as ``C * k**2``:
        ``C = 1`` reproduces Fruchterman-Reingold and ``C = 0.2`` Yifan Hu's
        default.

    use_bh: bool
        Whether the repulsion is approximated with a Barnes-Hut tree.

    theta: float
        The Barnes-Hut opening angle.

    sampler: NegativeSampler, optional
        Estimates the repulsion from sampled pairs instead; see
        :mod:`openGraphVis.sampling`. Not together with `use_bh`.

    C: float
        Hu's relative strength of repulsion, read only while
        `repulsion_strength` is ``None``.

    """

    backend_name = "spring_electrical"

    #: For a model pickled before it held a `C`.
    C = 1.0

    def __init__(
        self,
        k=1.0,
        repulsion_strength=None,
        use_bh=False,
        theta=0.5,
        sampler=None,
        C=1.0,
    ):
        self._check_repulsion(use_bh, sampler)
        self.k = k
        self.C = C
        self.repulsion_strength = repulsion_strength
        self.use_bh = use_bh
        self.theta = theta
        self.sampler = sampler

    def _derived_strength(self):
        return self.C * self.k * self.k

    def backend_knobs(self):
        knobs = self._knobs_without("C")
        knobs["repulsion_strength"] = self.repulsion_strength
        return knobs

    def knobs(self):
        return {
            **super().knobs(),
            "C": self.C,
            "k": self.k,
            "use_bh": self.use_bh,
            "theta": self.theta,
            "sampler": self.sampler,
        }

    def repulsion_coefficient(self, m_i, m_j, d_sq):
        return self.repulsion_strength * m_j / d_sq

    def node_weights(self, adj):
        """Unit weights.

        A flat graph has one original vertex per node. A coarsened one does
        not, and the multilevel driver supplies the aggregate counts itself
        rather than deriving them here.
        """
        return np.ones(adj.shape[0])

    def exact_forces(self, adj, embedding, mass):
        return spring_exact_forces(
            adj,
            embedding,
            mass,
            k=self.k,
            repulsion_strength=self.repulsion_strength,
        )


class NoackModel(_DerivedStrength):
    """Noack's ``(a, r)`` energy model (Noack 2007).

    An attraction of magnitude ``w d^a`` along each edge and a repulsion of
    magnitude ``C g_i g_j d^r`` between every pair of nodes, with ``g`` the
    node weight this package calls mass. They are the negative gradient of
    Noack's energy

    ``U(a, r) = sum_E w_ij d_ij^(a+1) / (a+1) - C sum_ij g_i g_j d_ij^(r+1) / (r+1)``,

    reading ``d^0 / 0`` as ``log d``. `a` and `r` are the *force* exponents,
    as in Noack's paper. Stated the way the kernels want them -- as
    coefficients on the displacement -- the forces are ``w d^(a - 1)`` and
    ``C g_i g_j d^(r - 1)``.

    Both of this package's other models are members of the family. ForceAtlas2
    is ``(1, -1)`` with hub-weighted masses, Fruchterman-Reingold and Yifan Hu
    are ``(2, -1)``, and Noack's own LinLog -- linear attraction energy,
    logarithmic repulsion energy -- is ``(0, -1)``. ForceAtlas2's lin-log
    attraction is *not* in the family: ``w log(1 + d) / d`` is not a power of
    the distance, though it approaches the ``a = 0`` coefficient from above as
    the distance grows.

    Two things follow from the energy. The layout only has a stable
    equilibrium when ``a > r``. Along a uniform rescaling of any equilibrium
    the energy's curvature is ``a - r`` times a positive factor, so with
    ``a < r`` every equilibrium is a maximum in the layout's size: one that
    starts larger than it expands without bound, and one that starts smaller
    collapses towards the distance floor. With ``a = r`` both forces scale
    alike under a rescaling, so no size is preferred and the layout keeps
    expanding or collapsing unless they balance exactly. The constructor
    builds such a model, since watching it fail is part of studying the
    family, but warns, so that every path to one -- an estimator, or a
    per-call override through
    :meth:`~openGraphVis.base.LayoutEmbedding.optimize` -- says so. And there
    is no gravity -- Noack defines none -- so a layout under this model is
    recentred rather than pulled to the origin, exactly as the
    spring-electrical model is.

    Parameters
    ----------
    a: float
        The attraction's force exponent.

    r: float
        The repulsion's force exponent. Below `a` for a layout that settles;
        ``r >= a`` warns.

    repulsion_strength: float, optional
        The coefficient the repulsion's power is scaled by. ``None`` derives
        it as ``C * k**(a - r)``: it carries the dimensions of a length to the
        ``a - r``, which is what sets the size of a level.

    hub_repulsion: bool
        Whether ``node_weights`` returns the weighted degree plus one, so that
        well-connected nodes push harder -- Noack's `gamma`, and what
        ForceAtlas2 does -- or unit weights, so that the repulsion sees only
        the geometry. Note that this scales the *repulsion*, where
        ForceAtlas2's ``dissuade_hubs`` divides a node's *attraction* by its
        own mass; the two are different knobs with similar names.

        It never reaches the backend: the kernels are handed finished masses,
        and on a coarsened graph the driver overrides them either way.

    dist_floor: float
        The distance below which a pair's force coefficient stops growing,
        in units of `k`: the floor the kernels apply is ``dist_floor * k``,
        which :attr:`repulsion_floor` reports. It is measured in `k` so that
        it means the same thing as :class:`~openGraphVis.noack.Noack`'s
        `dist_floor`, whether it is set on the estimator or overridden for
        one :meth:`~openGraphVis.base.LayoutEmbedding.optimize` call. Must be
        positive.

    k: float
        The length `dist_floor` is measured in, and the spacing a derived
        `repulsion_strength` balances the two forces at. The estimator sets it
        to its target spacing at each level; it never reaches the backend,
        which is handed the floor and the strength already scaled.

    use_bh: bool
        Whether the repulsion is approximated with a Barnes-Hut tree. The
        tree summarises a cell by its summed mass, which stays exact for any
        exponent because the far node's mass enters the coefficient linearly.
        Its opening criterion is calibrated for a repulsion that decays, so
        ``r >= 0`` is outside what the default `theta` was chosen for.

    theta: float
        The Barnes-Hut opening angle.

    sampler: NegativeSampler, optional
        Estimates the repulsion from sampled pairs instead; see
        :mod:`openGraphVis.sampling`. Not together with `use_bh`.

    C: float
        Noack's `C`, read only while `repulsion_strength` is ``None``.

    """

    backend_name = "noack"

    #: A model pickled without a `k` held its floor in absolute units, which
    #: is what a unit `k` reproduces.
    k = 1.0
    C = 1.0

    def __init__(
        self,
        a=0.0,
        r=-1.0,
        repulsion_strength=None,
        hub_repulsion=True,
        dist_floor=DISTANCE_FLOOR,
        k=1.0,
        use_bh=False,
        theta=0.5,
        sampler=None,
        C=1.0,
    ):
        self._check_repulsion(use_bh, sampler)
        if not dist_floor > 0:
            raise ValueError(f"`dist_floor` must be positive, got {dist_floor}.")
        if a <= r:
            warnings.warn(
                f"Noack's energy model has no stable equilibrium unless "
                f"`a` > `r`, but got a={a} and r={r}. "
                + (
                    "With `a` = `r` both forces scale alike when the layout "
                    "is rescaled, so no size is preferred: it keeps "
                    "expanding or collapsing unless they balance exactly."
                    if a == r
                    else "With `a` < `r` every equilibrium is a maximum in "
                    "the layout's size: the layout expands without bound if "
                    "it starts larger than that size and collapses towards "
                    "the distance floor if it starts smaller."
                ),
                UserWarning,
                stacklevel=2,
            )
        self.a = a
        self.r = r
        self.C = C
        self.repulsion_strength = repulsion_strength
        self.hub_repulsion = hub_repulsion
        self.dist_floor = dist_floor
        self.k = k
        self.use_bh = use_bh
        self.theta = theta
        self.sampler = sampler

    def knobs(self):
        return {
            **super().knobs(),
            "C": self.C,
            "a": self.a,
            "r": self.r,
            "hub_repulsion": self.hub_repulsion,
            "dist_floor": self.dist_floor,
            "k": self.k,
            "use_bh": self.use_bh,
            "theta": self.theta,
            "sampler": self.sampler,
        }

    @property
    def repulsion_floor(self):
        """The floor in absolute units, ``dist_floor * k``."""
        return self.dist_floor * self.k

    def _derived_strength(self):
        return self.C * self.k ** (self.a - self.r)

    def repulsion_coefficient(self, m_i, m_j, d_sq):
        # The kernel raises the squared distance to half of the energy
        # exponent less two, and the energy exponent is one above `r`.
        half_exponent = ((self.r + 1) - 2) / 2
        return self.repulsion_strength * m_j * m_i * d_sq ** half_exponent


    def backend_knobs(self):
        """Everything but the hub flag, which only ever shapes the masses,
        and `k`, which only ever scales the floor. The floor is handed over
        in absolute units and the exponents as the energy exponents the
        kernels are written in."""
        knobs = self._knobs_without("hub_repulsion", "k", "C")
        knobs["repulsion_strength"] = self.repulsion_strength
        knobs["dist_floor"] = self.repulsion_floor
        knobs["a"] = self.a + 1
        knobs["r"] = self.r + 1
        return knobs

    def node_weights(self, adj):
        """Noack's ``gamma``: weighted degree plus one, or unit weights,
        normalized to a mean of one.

        The plus one is ForceAtlas2's, and is there for the same reason: an
        isolated node has degree zero and would otherwise neither push nor be
        pushed, collapsing onto whatever else sits at the origin.

        The normalization is what makes `repulsion_strength` mean the same
        thing on every graph. The repulsion carries the product of two
        weights, so leaving degrees raw puts the equilibrium spacing a factor
        of the mean degree squared away from where the estimator's `k` says
        it is -- on a graph of mean degree 12, a hundred and fifty times. The
        layout's *shape* survives that, since an equilibrium rescales into
        another equilibrium, but the optimizer's step and its convergence
        tolerance are both absolute multiples of `k`, so a run whose
        equilibrium sits far outside them stops long before reaching it.
        Dividing by the mean leaves the relative weighting -- which is the
        whole content of hub repulsion -- untouched.
        """
        if self.hub_repulsion:
            weights = np.ravel(adj.sum(axis=0)) + 1
            return weights / weights.mean()
        return np.ones(adj.shape[0])


    def exact_forces(self, adj, embedding, mass):
        return noack_exact_forces(
            adj,
            embedding,
            mass,
            a=self.a,
            r=self.r,
            repulsion_strength=self.repulsion_strength,
            dist_floor=self.repulsion_floor,
        )



class TFDPModel(_DerivedStrength):
    """t-FDP under an additive degree weight, the model SNAP-tFDP lays out.

    Zhong et al.'s t-force (2023) pulls each edge together with
    ``w alpha (d + beta d / (1 + d^2))`` and pushes every pair apart with
    ``C (m_i + m_j) d / (1 + d^2)^2``; as coefficients on the displacement,
    ``w alpha (1 + beta / (1 + d^2))`` and ``C (m_i + m_j) / (1 + d^2)^2``.
    Unlike the power laws the others use, both are bounded at short range:
    two nearby nodes are neither flung apart nor pulled through each other,
    which is what keeps dense communities compact rather than inflated.
    Both are finite at zero distance, so neither takes a floor.

    The repulsion weight is SNAP-tFDP's (Chen et al.): the pair weight is the
    *sum* of two masses, and with ``degree_weighting`` the masses are
    ``degree / (2 (|V| - 1))``, so that a pair is weighted by
    ``(d_i + d_j) / (2 (|V| - 1))``. That is the weight a uniform negative
    sampler drawing ``C`` negatives per edge imposes on its own -- the
    paper's observation -- and it is what pulls low-degree nodes in to their
    hubs while still pushing unconnected hubs apart. Without it every mass is
    one half and the pair weight is one, which is plain t-FDP.

    The exponent of the repulsion is fixed at t-FDP's ``gamma = 2``, which is
    also what SNAP-tFDP's code uses. A sum of masses does not factor into a
    part for the pushed node and a part for a tree cell, so there is no
    Barnes-Hut repulsion: exact for small graphs, sampled for large ones.

    Parameters
    ----------
    alpha: float
        The attraction's strength.

    beta: float
        The attraction's extra pull at short range.

    repulsion_strength: float, optional
        The repulsion's coefficient ``C``. ``None`` takes SNAP-tFDP's, its
        number of negatives per edge.

    degree_weighting: bool
        Whether the masses are SNAP-tFDP's normalised degrees or uniform. It
        never reaches the backend: it shapes the masses, which the kernels
        are handed.

    sampler: NegativeSampler, optional
        Estimates the repulsion from sampled pairs instead of summing it
        exactly; see :mod:`openGraphVis.sampling`.

    negative_samples: int
        Negatives per edge, read only while `repulsion_strength` is ``None``.

    """

    backend_name = "tfdp"
    repulsion_floor = 0.0
    negative_samples = 3

    def __init__(
        self,
        alpha=0.1,
        beta=8.0,
        repulsion_strength=None,
        degree_weighting=True,
        sampler=None,
        negative_samples=3,
    ):
        self.alpha = alpha
        self.beta = beta
        self.repulsion_strength = repulsion_strength
        self.degree_weighting = degree_weighting
        self.sampler = sampler
        self.negative_samples = negative_samples

    def _derived_strength(self):
        return self.negative_samples

    def knobs(self):
        return {
            **super().knobs(),
            "alpha": self.alpha,
            "beta": self.beta,
            "negative_samples": self.negative_samples,
            "degree_weighting": self.degree_weighting,
            "sampler": self.sampler,
        }

    def backend_knobs(self):
        """Everything but the weighting flag, which only shapes the masses,
        and `negative_samples`, which the sampler holds for itself."""
        knobs = self._knobs_without("degree_weighting", "negative_samples")
        knobs["repulsion_strength"] = self.repulsion_strength
        return knobs

    def node_weights(self, adj):
        """``degree / (2 (|V| - 1))``, or one half for every node.

        Either way the pair weight is the sum of two of these: SNAP-tFDP's
        ``(d_i + d_j) / (2 (|V| - 1))``, or one. The degree is the weighted
        degree, as for every model here; on SNAP-tFDP's unweighted graphs
        the two coincide.
        """
        n = adj.shape[0]
        if self.degree_weighting:
            return np.ravel(adj.sum(axis=0)) / (2 * max(n - 1, 1))
        return np.full(n, 0.5)

    def repulsion_coefficient(self, m_i, m_j, d_sq):
        q = 1 + d_sq
        return self.repulsion_strength * (m_i + m_j) / (q * q)

    def uniform_share(self, m_i, mean_mass):
        """Draw a pair in proportion to its weight ``m_i + m_j``.

        That is a mixture: uniformly in proportion to ``n m_i`` and by mass
        in proportion to ``sum m``. It is also how SNAP-tFDP meets its
        negatives -- uniformly along its own edges, and in proportion to the
        other node's degree along everyone else's.
        """
        m_i = np.asarray(m_i, dtype=np.float64)
        total = m_i + mean_mass
        return np.where(total > 0, m_i / np.where(total > 0, total, 1.0), 1.0)

    def exact_forces(self, adj, embedding, mass):
        return tfdp_exact_forces(
            adj,
            embedding,
            mass,
            alpha=self.alpha,
            beta=self.beta,
            repulsion_strength=self.repulsion_strength,
        )


def spring_exact_forces(

    adj,
    embedding: np.ndarray,
    mass: np.ndarray,
    k: float = 1.0,
    repulsion_strength: float = None,
) -> np.ndarray:
    """The net spring-electrical force on every node.

    This is the canonical specification of the spring-electrical force model,
    in the sense :func:`~openGraphVis.forceatlas2.exact_forces` is for
    ForceAtlas2: the compiled backend is verified against it and never the
    reverse. It materializes ``(n, n)`` intermediates, so it is a correctness
    reference, not a fast path. Works for any embedding dimensionality.

    Two details worth stating, because both are easy to get backwards:

    * The repulsion is weighted by the mass of the node doing the pushing
      only. A fixture with uniform masses cannot tell that apart from
      ForceAtlas2's product of both masses.
    * The attraction distance is **not** floored, while the repulsion
      distance is. Flooring the attraction would leave two coincident nodes
      attracting each other, which is the one configuration where the
      attraction must vanish.

    """
    if repulsion_strength is None:
        repulsion_strength = k * k
    if sp.issparse(adj):
        adj = adj.toarray()

    # delta[i, j] = x_i - x_j
    delta = embedding[:, np.newaxis, :] - embedding[np.newaxis, :, :]
    dists = np.linalg.norm(delta, axis=-1)

    # Repulsion divides by the distance, so it takes the floor. The sum runs
    # over the first index, so the pushing node is `i` and it is `mass[i]`
    # that scales the force.
    repulsion_dists = np.clip(dists, DISTANCE_FLOOR, None)
    F_rep = repulsion_strength * mass[:, None] / repulsion_dists ** 2
    np.fill_diagonal(F_rep, 0)  # Nodes don't interact with themselves
    F_rep = np.sum(F_rep[:, :, np.newaxis] * delta, axis=0)

    # Attraction is finite at zero distance and is left unfloored. A
    # self-loop contributes a zero delta and so drops out on its own.
    coefs = adj * dists / k
    F_attr = np.sum(coefs[:, :, np.newaxis] * delta, axis=0)

    return F_attr - F_rep


def noack_exact_forces(
    adj,
    embedding: np.ndarray,
    mass: np.ndarray,
    a: float = 0.0,
    r: float = -1.0,
    repulsion_strength: float = 1.0,
    dist_floor: float = DISTANCE_FLOOR,
) -> np.ndarray:

    """The net force on every node under Noack's ``(a, r)`` energy model.

    This is the canonical specification of the model, in the sense
    :func:`~openGraphVis.forceatlas2.exact_forces` is for ForceAtlas2 and
    :func:`spring_exact_forces` for the spring-electrical pair: the compiled
    backend is verified against it and never the reverse. It materializes
    ``(n, n)`` intermediates, so it is a correctness reference, not a fast
    path. Works for any embedding dimensionality.

    Four details worth stating:

    * The repulsion carries the mass of both nodes, Noack's
      ``gamma_i gamma_j``. Whether those masses encode degrees is
      :class:`NoackModel`'s business, not this function's.
    * `a` and `r` are force exponents: an edge pulls with ``w d^a`` and a
      pair pushes with ``C g_i g_j d^r``.
    * The attraction distance is floored only when ``a < 1``, which is
      exactly when the coefficient diverges at zero. Flooring it at or above
      ``a = 1`` would leave two coincident nodes attracting, and ``d ** 0``
      is already ``1`` at zero distance.
    * The repulsion distance is always floored, since ``r < 1`` for every
      exponent that produces a layout. The floor holds the *coefficient* at
      its value a floor apart, so inside it the force falls linearly to
      zero with the displacement.

    """
    if sp.issparse(adj):
        adj = adj.toarray()

    # delta[i, j] = x_i - x_j
    delta = embedding[:, np.newaxis, :] - embedding[np.newaxis, :, :]
    dists = np.linalg.norm(delta, axis=-1)

    # The sum runs over the first index, so the node being pushed is `j` and
    # the product of masses is symmetric in the two.
    repulsion_dists = np.clip(dists, dist_floor, None)
    F_rep = repulsion_strength * np.outer(mass, mass) * repulsion_dists ** (r - 1)

    np.fill_diagonal(F_rep, 0)  # Nodes don't interact with themselves
    F_rep = np.sum(F_rep[:, :, np.newaxis] * delta, axis=0)

    # A self-loop contributes a zero delta and drops out on its own, floored
    # distance or not.
    attraction_dists = np.clip(dists, dist_floor, None) if a < 1 else dists

    coefs = adj * attraction_dists ** (a - 1)
    F_attr = np.sum(coefs[:, :, np.newaxis] * delta, axis=0)

    return F_attr - F_rep


def tfdp_exact_forces(
    adj,
    embedding: np.ndarray,
    mass: np.ndarray,
    alpha: float = 0.1,
    beta: float = 8.0,
    repulsion_strength: float = 3.0,
) -> np.ndarray:
    """The net force on every node under t-FDP with an additive pair weight.

    This is the canonical specification of :class:`TFDPModel`, in the sense
    :func:`~openGraphVis.forceatlas2.exact_forces` is for ForceAtlas2: the
    compiled backend is verified against it and never the reverse. It
    materializes ``(n, n)`` intermediates, so it is a correctness reference,
    not a fast path. Works for any embedding dimensionality.

    Three details worth stating:

    * The repulsion weight is ``m_i + m_j``, a sum, where every other model
      here multiplies the masses. SNAP-tFDP's degree weighting is a choice of
      masses, made by :class:`TFDPModel`, not by this function.
    * Neither distance is floored. Both coefficients are finite at zero, and
      a floor would leave coincident nodes pushing and pulling at each other.
    * The repulsion's exponent is ``gamma = 2``: the coefficient is
      ``C (m_i + m_j) / (1 + d^2)^2``.

    """
    if sp.issparse(adj):
        adj = adj.toarray()

    # delta[i, j] = x_i - x_j
    delta = embedding[:, np.newaxis, :] - embedding[np.newaxis, :, :]
    d_sq = np.linalg.norm(delta, axis=-1) ** 2

    q = 1 + d_sq
    F_rep = repulsion_strength * (mass[:, None] + mass[None, :]) / (q * q)
    np.fill_diagonal(F_rep, 0)  # Nodes don't interact with themselves
    F_rep = np.sum(F_rep[:, :, np.newaxis] * delta, axis=0)

    # A self-loop contributes a zero delta and drops out on its own.
    coefs = adj * (alpha * (1 + beta / (1 + d_sq)))
    F_attr = np.sum(coefs[:, :, np.newaxis] * delta, axis=0)

    return F_attr - F_rep
