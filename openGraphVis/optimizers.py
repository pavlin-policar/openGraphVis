"""Optimizers: the rule turning per-node forces into per-node movement.

A force model answers *which way should this node go, and how hard is it
being pushed*. It says nothing about how far the node actually moves, and the
published force-directed algorithms differ as much in that second question as
they do in the first. ForceAtlas2 scales every step by a global speed that
adapts to how much the graph is oscillating; Fruchterman-Reingold caps each
step by a temperature that cools to zero; Yifan Hu moves every node a fixed
distance along its force and grows or shrinks that distance according to
whether the system energy fell.

Splitting the two apart is what lets them be mixed. An optimizer here takes
the ``(n, d)`` net force on every node and advances the positions, exactly as
a torch optimizer takes ``.grad`` and advances the parameters. Any optimizer
works with any model, and every algorithm accepts one:

    >>> from openGraphVis.optimizers import Momentum
    >>> ForceAtlas2(optimizer=Momentum(learning_rate=0.01))  # doctest: +SKIP

Each algorithm still defaults to the optimizer it was published with, because
the pairing is usually load-bearing: Hu's adaptive step length is what lets
his model escape local minima, and ForceAtlas2's speed is tuned against the
magnitudes its own forces produce. Noack's energy model was published without
one, and defaults to :class:`DeltaBarDelta`, the step rule openTSNE optimizes
t-SNE with, which sets its rate from the layout rather than from any model's
force magnitudes.

:class:`Adam` is UMAP 0.6's rule for forces summed from negative samples, and
SNAP-tFDP's default here for the same reason UMAP adopted it.

An optimizer owns its state, and that state is what makes a run resumable, so
every optimizer here is picklable and ``copy()``-able.
"""

import copy

import numpy as np

from openGraphVis import _backend

#: Below this the adaptive speed stops damping itself further.
MIN_SPEED_EFFICIENCY = 0.05


class Optimizer:
    """Base class: advance positions given the force on each node.

    Subclasses implement :meth:`step`. :meth:`prepare` is called once before
    a run and is where anything derived from the graph or the iteration budget
    is set up.
    """

    #: The attributes a run changes, which :meth:`fresh` puts back.
    _STATE = ()

    #: The attributes that are working state rather than parameters, which
    #: ``optimize`` therefore does not take as overrides.
    _INTERNAL = ()

    #: Their values before the first run, once there has been one.
    _pristine = None

    def _remember(self):
        """Record :attr:`_STATE`; called by every ``prepare`` that changes it."""
        if self._pristine is None:
            self._pristine = {
                name: copy.deepcopy(getattr(self, name)) for name in self._STATE
            }

    def _cast(self, dtype):
        """Bring the per-node state to `dtype`, for a layout converted to it."""
        for name, value in vars(self).items():
            if isinstance(value, np.ndarray):
                setattr(self, name, value.astype(dtype))

    def parameters(self):
        """The names of the parameters ``optimize`` can override."""
        return {
            name
            for name in vars(self)
            if not name.startswith("_") and name not in self._INTERNAL
        }

    def fresh(self):
        """A copy as it stood before its first run."""
        clone = self.copy()
        if clone._pristine is not None:
            clone.__dict__.update(clone._pristine)
            del clone._pristine
        return clone

    def prepare(self, positions, mass, n_iter):
        """Set up for a run of ``n_iter`` iterations.

        Called at the start of every
        :meth:`~openGraphVis.base.LayoutEmbedding.optimize` call, including
        resumed ones, so an optimizer whose schedule depends on the iteration
        budget restarts that schedule here.
        """

    def step(self, positions, forces):
        """Advance ``positions`` in place along ``forces``.

        Returns a dict of diagnostics for the caller to surface; the keys are
        optimizer-specific and are passed through to callbacks untouched.
        """
        raise NotImplementedError

    @property
    def converged(self):
        """Whether the optimizer considers the layout settled.

        Only the optimizers that define a convergence criterion ever return
        ``True``; the rest run for the iteration count they were given.
        """
        return False

    def copy(self):
        return copy.deepcopy(self)

    def __repr__(self):
        fields = ", ".join(
            f"{k}={v!r}"
            for k, v in vars(self).items()
            if not k.startswith("_") and not isinstance(v, np.ndarray)
        )
        return f"{type(self).__name__}({fields})"


class AdaptiveSpeed(Optimizer):
    """ForceAtlas2's adaptive speed (Jacomy et al. 2014).

    Each iteration the graph's *swinging* -- how much nodes reverse direction
    between iterations -- is measured against its *traction* -- how much they
    travel consistently. A graph that swings is being over-driven, so the
    global speed comes down; one with traction to spare is under-driven and
    the speed rises, though never by more than half per iteration.

    Per node the step is ``speed / (1 + sqrt(speed * swing))`` times the
    force, so a node that is itself oscillating is slowed even when the graph
    as a whole is not.

    This is also the state a ForceAtlas2 run resumes from, which is why the
    class carries the historical name :class:`OptimizerState` as an alias.

    Parameters
    ----------
    speed: float
        The global speed to start from.

    speed_efficiency: float
        The damping factor on the speed's response to swinging.

    update: np.ndarray, optional
        The previous iteration's forces, against which the next iteration's
        swinging is measured. ``None`` starts from rest.

    jitter_tolerance: float
        How much swinging is tolerated before the speed is reined in. Larger
        values converge faster but more erratically.

    """

    _STATE = ("speed", "speed_efficiency", "update")
    _INTERNAL = _STATE

    def __init__(
        self, speed=1.0, speed_efficiency=1.0, update=None, jitter_tolerance=1.0
    ):
        self.speed = speed
        self.speed_efficiency = speed_efficiency
        self.update = update
        self.jitter_tolerance = jitter_tolerance

    def prepare(self, positions, mass, n_iter):
        if self.jitter_tolerance <= 0:
            # A non-positive tolerance drives the speed negative, after which
            # the step scaling takes the square root of a negative number.
            raise ValueError(
                f"jitter_tolerance must be positive, got {self.jitter_tolerance}."
            )
        if self.update is not None and self.update.shape != positions.shape:
            raise ValueError(
                f"cannot resume optimization: the stored update has shape "
                f"{self.update.shape} but the embedding has shape "
                f"{positions.shape}. Slicing a layout's columns narrows "
                f"the layout while its optimizer state, masses and parameters "
                f"still describe the original one."
            )
        self._remember()
        self._mass = mass
        # `0.5 * mass` does not change between iterations.
        self._half_mass = 0.5 * mass

    def step(self, positions, forces):
        n_samples = positions.shape[0]

        previous_update = self.update
        if previous_update is None:
            previous_update = np.zeros_like(positions)
        update = forces

        # Both row norms and both mass weightings in one pass over the two
        # force arrays. As NumPy expressions this was six separate passes, and
        # the two norms alone were two thirds of everything the driver did.
        #
        # The sums stay here: the kernel returns the per-node terms, so
        # `np.sum` reduces the same values in the same pairwise order it
        # always did.
        point_swing, swing_term, traction_term = _backend.descent_terms(
            previous_update, update, self._mass, self._half_mass
        )
        global_swinging = np.sum(swing_term) / n_samples
        global_traction = np.sum(traction_term) / n_samples

        optimal_jitter_tol = 0.05 * np.sqrt(n_samples)
        jitter = self.jitter_tolerance * np.clip(
            optimal_jitter_tol * global_traction / (n_samples ** 2),
            a_min=np.sqrt(optimal_jitter_tol),
            a_max=10,
        )

        # Protective against erratic behavior
        if global_traction > 0 and global_swinging / global_traction > 2.0:
            if self.speed_efficiency > MIN_SPEED_EFFICIENCY:
                self.speed_efficiency *= 0.5
            jitter = max(jitter, self.jitter_tolerance)

        if global_swinging == 0:
            target_speed = np.inf
        else:
            target_speed = (
                jitter * self.speed_efficiency * global_traction / global_swinging
            )

        if global_swinging > jitter * global_traction:
            if self.speed_efficiency > MIN_SPEED_EFFICIENCY:
                self.speed_efficiency *= 0.7
        elif self.speed < 1000:
            self.speed_efficiency *= 1.3

        # But the speed shouldn't rise too much too quickly, since it would
        # make the convergence drop dramatically.
        max_rise = 0.5
        self.speed += min(target_speed - self.speed, max_rise * self.speed)

        factor = self.speed / (1 + np.sqrt(self.speed * point_swing))

        positions += factor[:, None] * update

        self.update = update
        return {
            "speed": self.speed,
            "speed_efficiency": self.speed_efficiency,
            "swinging": global_swinging,
            "traction": global_traction,
        }


class LinearCooling(Optimizer):
    """Fruchterman and Reingold's cooling schedule (1991).

    A node moves along its force by at most the current temperature, which
    falls linearly to zero over the run -- "the temperature starts at an
    initial value and is decreased each iteration", so late iterations only
    make the small adjustments the early ones left behind.

    The step is ``force * min(1, t / ||force||)``: the paper's
    ``min(|disp|, t)`` along the unit displacement. Note that this *caps* the
    step, where networkx's ``spring_layout`` normalises it, moving every node
    exactly ``t`` whether its force is large or small. The paper's form is
    used here; the difference shows up as networkx continuing to move nodes
    that have already settled.

    Parameters
    ----------
    temperature: float, optional
        The starting temperature. ``None`` takes one tenth of the initial
        layout's largest extent, the paper's "one tenth the width of the
        frame".

    cooling: float, optional
        The amount subtracted from the temperature each iteration. ``None``
        spreads the initial temperature evenly over the run, reaching
        approximately zero at the last iteration.

    Notes
    -----
    Both parameters describe the schedule, not where it has got to: they
    keep the values they were given, ``None`` included, and every run starts
    the schedule afresh from them. "The initial layout" and "the run" are
    therefore those of each
    :meth:`~openGraphVis.base.LayoutEmbedding.optimize` call, so a further
    ``optimize(n)`` on a fitted layout cools from one tenth of its current
    extent to zero over its own ``n`` iterations. Where the schedule has
    cooled to after each iteration is reported as the ``"temperature"``
    diagnostic.

    """

    def __init__(self, temperature=None, cooling=None):
        self.temperature = temperature
        self.cooling = cooling
        # The schedule as it stands, which `prepare` resets from the two
        # parameters above and `step` decays.
        self._temperature = temperature
        self._cooling = cooling

    def prepare(self, positions, mass, n_iter):
        temperature = self.temperature
        if temperature is None:
            extent = np.ptp(positions, axis=0).max() if positions.size else 0.0
            # A layout with no extent -- one node, or every node coincident --
            # still needs a temperature, or nothing can ever move.
            temperature = 0.1 * extent if extent > 0 else 0.1
        cooling = self.cooling
        if cooling is None:
            cooling = temperature / (n_iter + 1)
        self._temperature = temperature
        self._cooling = cooling

    def step(self, positions, forces):
        norms = np.linalg.norm(forces, axis=1)
        # A node with no force stays put; the guard is against 0/0, not
        # against a small force, which is meant to produce a small step.
        scale = np.where(norms > 0, np.minimum(1.0, self._temperature / np.where(norms > 0, norms, 1.0)), 0.0)

        positions += scale[:, None] * forces
        self._temperature = max(self._temperature - self._cooling, 0.0)
        return {"temperature": self._temperature}


class AdaptiveStepLength(Optimizer):
    """Yifan Hu's adaptive step length (2005, section 3.2).

    Every node moves the *same* distance -- the step length -- along its own
    force direction, and the step length is then adjusted by whether the
    system energy fell:

    * energy fell five times in a row: the step grows to ``step / t``
    * energy rose: the step shrinks to ``step * t``
    * otherwise: the step is left alone

    Growing the step is the point of the scheme. A schedule that only ever
    cools, as :class:`LinearCooling` does, cannot climb back out of a local
    minimum it has fallen into, and Hu shows a 936-vertex mesh that the simple
    schedule leaves tangled and this one untangles.

    Because every node moves the same distance regardless of how hard it is
    pushed, this optimizer discards the magnitude of the force and keeps only
    its direction.

    A resumed run carries the step length on from where the last one left it.
    If that run had converged, it starts again from :attr:`RESTART_STEP` times
    the initial step length instead.

    Parameters
    ----------
    step_length: float, optional
        The distance every node moves per iteration, to start with. ``None``
        uses the natural spring length ``k``.

    cooling: float
        Hu's ``t``, the factor the step length is multiplied by on failure
        and divided by after five consecutive successes.

    tol: float, optional
        Convergence tolerance: the run stops once one iteration moves the
        whole layout less than ``tol`` times the natural spring length.
        ``None`` is 0.01.

    k: float, optional
        The natural spring length, which sets both the default step length
        and the scale the convergence tolerance is measured against.

    An estimator given this optimizer fills an unset `k` with its own spring
    length, and an unset `tol` with its own `tol`, where it has them.

    """

    #: Consecutive energy decreases before the step length is allowed to grow.
    PROGRESS_BEFORE_GROWTH = 5

    #: The share of the initial step a run resumed after converging starts at.
    RESTART_STEP = 0.1

    _STATE = (
        "step_length",
        "tol",
        "k",
        "energy",
        "progress",
        "_converged",
        "_settled_step",
    )
    _INTERNAL = ("energy", "progress")

    def __init__(self, step_length=None, cooling=0.9, tol=None, k=None):
        self.step_length = step_length
        self.cooling = cooling
        self.tol = tol
        self.k = k
        self.energy = np.inf
        self.progress = 0
        self._converged = False
        # The step length a converged run stopped at.
        self._settled_step = None

    def prepare(self, positions, mass, n_iter):
        self._remember()
        if self.k is None:
            self.k = 1.0
        if self.tol is None:
            self.tol = 0.01
        if self.step_length is None:
            self.step_length = self.k
        elif self.step_length == self._settled_step:
            # A converged step is too short to move anything, so start a
            # small one afresh: the full initial step would undo the layout.
            # A step length overridden since then stands.
            initial = self._pristine["step_length"]
            self.step_length = self.RESTART_STEP * (self.k if initial is None else initial)
            self.energy = np.inf
            self.progress = 0
        self._settled_step = None
        self._converged = False

    @property
    def converged(self):
        return self._converged

    def update_step_length(self, energy):
        """Hu's ``update_steplength``, kept separate so it can be tested."""
        if energy < self.energy:
            self.progress += 1
            if self.progress >= self.PROGRESS_BEFORE_GROWTH:
                self.progress = 0
                self.step_length /= self.cooling
        else:
            self.progress = 0
            self.step_length *= self.cooling
        self.energy = energy

    def step(self, positions, forces):
        norms = np.linalg.norm(forces, axis=1)
        energy = float(np.sum(norms ** 2))

        # A node with no force has no direction to move in.
        safe = np.where(norms > 0, norms, 1.0)
        displacement = self.step_length * forces / safe[:, None]
        positions += displacement

        moved = float(np.linalg.norm(displacement))
        self.update_step_length(energy)
        self._converged = moved < self.k * self.tol
        if self._converged:
            self._settled_step = self.step_length

        return {
            "step_length": self.step_length,
            "energy": energy,
            "displacement": moved,
        }


class GeometricCooling(AdaptiveStepLength):
    """Hu's simple step-length schedule (2005, equation 6): ``step *= t``.

    The same fixed-distance move as :class:`AdaptiveStepLength`, but the step
    only ever shrinks. Hu uses this for the refinement levels of the
    multilevel algorithm and the adaptive scheme only at the coarsest level,
    and the asymmetry is deliberate: a refinement level starts from a layout
    that is already globally correct and needs local adjustment, so a step
    large enough to escape a local minimum is also large enough to destroy
    the structure inherited from the coarser graph.
    """

    def update_step_length(self, energy):
        self.step_length *= self.cooling
        self.energy = energy


class Momentum(Optimizer):
    """Plain gradient descent with momentum, as a baseline and a building block.

    Not a published graph-layout schedule. It exists because the optimizer
    interface is meant to be open -- this is the shortest thing that shows a
    model running under a rule its authors never proposed -- and because it is
    a useful reference point when judging whether one of the tuned schedules
    is earning its complexity.

    Parameters
    ----------
    learning_rate: float
        The step taken per unit of force.

    momentum: float
        How much of the previous step carries into the next.

    max_step: float, optional
        A cap on how far any node may move in one iteration. Force-directed
        forces are unbounded near coincident nodes, so without a cap a fixed
        learning rate can throw a node out of the layout entirely.

    """

    _STATE = ("velocity",)
    _INTERNAL = _STATE

    def __init__(self, learning_rate=0.01, momentum=0.9, max_step=None):
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.max_step = max_step
        self.velocity = None

    def prepare(self, positions, mass, n_iter):
        self._remember()
        if self.velocity is None or self.velocity.shape != positions.shape:
            self.velocity = np.zeros_like(positions)

    def step(self, positions, forces):
        self.velocity = self.momentum * self.velocity + self.learning_rate * forces

        if self.max_step is not None:
            norms = np.linalg.norm(self.velocity, axis=1)
            scale = np.minimum(1.0, self.max_step / np.where(norms > 0, norms, 1.0))
            self.velocity *= scale[:, None]

        positions += self.velocity
        return {"max_displacement": float(np.abs(self.velocity).max(initial=0.0))}


class DeltaBarDelta(Optimizer):
    """openTSNE's delta-bar-delta step, ending in a phase of decaying rate.

    Momentum descent in which every coordinate carries its own *gain*, the
    rule t-SNE has always been optimized with (Jacobs, 1988) as openTSNE
    implements it. A gain grows by ``gain_increase`` while its coordinate keeps
    moving with the force, and on an overshoot -- the force now pointing back
    against the last step -- falls to ``gain * gain_decay + min_gain``. So each
    coordinate speeds up along a consistent slope and brakes at a minimum, and
    the ``min_gain`` term means no gain ever reaches zero, so no coordinate can
    freeze in place.

    Three things are added around the step, two of them from openTSNE:

    * **A per-node step cap.** A step longer than ``max_step`` is shortened to
      it, and the stored velocity with it, so momentum cannot carry a node out
      of the layout. Forces that grow with distance -- the spring exponents,
      ``a = 2`` -- are what make this necessary.
    * **Re-centring** the layout on the origin after every step.
    * **A final phase of decaying rate.** Over the last ``decay_fraction`` of
      the iterations, the learning rate falls geometrically to ``final_rate``
      of itself. The gain floor keeps every coordinate moving at some minimum
      rate, which is right for a smooth energy but leaves a kinked one --
      Noack's ``a = 0``, an edge pulling equally hard at every length --
      stepping back and forth across its minimum forever. Shrinking the rate
      itself is what lets those settle.

    It runs the iterations it is given rather than stopping early.

    Its rate is set from the layout it starts on, which is what makes it
    independent of a model's force magnitudes -- and also why it settles
    fastest near that scale. A layout that has to grow far larger than its
    start gets there only gradually: ForceAtlas2 from a unit random start
    settles about a thousand times wider, and this rule takes thousands of
    iterations to follow where ForceAtlas2's own optimizer takes hundreds.
    Start it near the answer, or run multilevel, whose coarse levels settle
    the scale before the fine ones begin.


    Parameters
    ----------
    learning_rate: float, optional
        The step taken per unit of force and gain. ``None`` sets it at the
        first step of the first run so that the median node moves
        :attr:`INITIAL_STEP` times the layout's scale, which makes the rule
        independent of how large the model's forces happen to be. A resumed
        run keeps that rate, or takes a smaller one if its starting forces
        ask for it.

    momentum: float
        How much of the previous step carries into the next.

    gain_increase, gain_decay, min_gain: float
        The gain schedule; the defaults are t-SNE's.

    max_step: float, optional
        The longest step any node may take. ``None`` uses :attr:`MAX_STEP`
        times the layout's scale at the start of the run.

    decay_fraction: float
        The share of each run's iterations, at the end, over which the rate
        decays. ``0`` keeps the rate fixed throughout.

    final_rate: float
        What the rate has decayed to, as a fraction of itself, by the last
        iteration.

    Notes
    -----
    A layout's *scale* here is the mean of its per-axis standard deviations.
    The two defaults expressed in it were set on a PCA start of a 70 000-node
    k-NN graph, where the median edge is 0.345 of that scale: a first step of
    a tenth of an edge, and a cap of five edges.

    """

    _STATE = ("update", "gains", "calibrated_rate")
    _INTERNAL = _STATE

    #: The median node's first step, in units of the layout's scale.
    INITIAL_STEP = 0.035

    #: The default step cap, in units of the layout's scale.
    MAX_STEP = 1.7

    def __init__(
        self,
        learning_rate=None,
        momentum=0.8,
        gain_increase=0.2,
        gain_decay=0.8,
        min_gain=0.01,
        max_step=None,
        decay_fraction=0.25,
        final_rate=1e-3,
    ):
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.gain_increase = gain_increase
        self.gain_decay = gain_decay
        self.min_gain = min_gain
        self.max_step = max_step
        self.decay_fraction = decay_fraction
        self.final_rate = final_rate
        self.update = None
        self.gains = None
        self.calibrated_rate = None

    def prepare(self, positions, mass, n_iter):
        # Gains and velocity carry over into a resumed run, as they do in
        # openTSNE; the decay schedule starts again.
        self._remember()
        if self.update is None or self.update.shape != positions.shape:
            self.update = np.zeros_like(positions)
            self.gains = np.ones_like(positions)
            self.calibrated_rate = None

        scale = float(np.mean(np.std(positions, axis=0)))
        self._scale = scale if scale > 0 else 1.0
        self._cap = self.max_step if self.max_step is not None else self.MAX_STEP * self._scale

        n_decay = int(round(self.decay_fraction * n_iter))
        self._decay_start = n_iter - n_decay
        self._decay = self.final_rate ** (1.0 / n_decay) if n_decay > 0 else 1.0
        self._iteration = 0
        self._rate = None

    def _calibrate(self, forces):
        """The rate for a run starting under `forces`.

        The first run sets it from them. A later one takes the smaller of that
        and what its own forces ask for: forces nearly vanish at an
        equilibrium, where a rate set from them would throw the layout apart,
        while forces that grew -- an overridden exponent -- ask for less.
        """
        typical = float(np.median(np.linalg.norm(forces, axis=1)))
        rate = self.INITIAL_STEP * self._scale / typical if typical > 0 else 0.0
        if self.calibrated_rate is None:
            self.calibrated_rate = rate or None
            return rate
        return min(rate or self.calibrated_rate, self.calibrated_rate)

    def step(self, positions, forces):
        if self._rate is None:
            if self.learning_rate is not None:
                self._rate = self.learning_rate
            else:
                self._rate = self._calibrate(forces)

        # The step runs along the force, so an overshoot is the force turning
        # to point back against the last step.
        overshoot = np.sign(self.update) == -np.sign(forces)
        self.gains[~overshoot] += self.gain_increase
        self.gains[overshoot] = self.gains[overshoot] * self.gain_decay + self.min_gain

        self.update *= self.momentum
        self.update += self._rate * self.gains * forces

        norms = np.linalg.norm(self.update, axis=1)
        too_long = norms > self._cap
        self.update[too_long] *= (self._cap / norms[too_long])[:, None]

        positions += self.update
        positions -= positions.mean(axis=0)

        # The last `n_decay` steps each run at a rate one decay factor lower
        # than the step before, so the final step lands on `final_rate`.
        rate = self._rate
        self._iteration += 1
        if self._iteration >= self._decay_start:
            self._rate *= self._decay


        return {
            "learning_rate": rate,
            "max_displacement": float(norms.max(initial=0.0)),
        }


class Adam(Optimizer):
    """Adam with UMAP 0.6's learning-rate schedule.

    UMAP 0.6 sums each epoch's sampled forces and steps with Adam (Kingma &
    Ba, 2015), where earlier versions applied every sampled force as it was
    drawn. The pairing is not incidental. A summed force is as large as the
    number of interactions behind it, so a node with a hundred edges is
    pushed a hundred times harder than a leaf, and a plain step size that
    suits one throws the other out of the layout. Adam divides each
    coordinate's step by the root mean square of its recent forces, which
    makes the step independent of how many interactions a node has; and a
    sampled force that only fluctuates around zero averages out of the first
    moment while still filling the second, so the noise of the sampling damps
    itself.

    The step is therefore about one learning rate long whatever the forces'
    magnitude, which makes the learning rate a distance in layout units.
    That suits a model with its own length scale, such as t-FDP's, whose
    forces change character at a distance of one; for a model whose layout
    size is set by a parameter instead, scale the learning rate with it.

    The schedule is UMAP's for a layout that does not start near its answer:
    over the first ``min(n_iter / 2, 100)`` iterations the rate falls
    quadratically from ``2 learning_rate`` towards 0.1, and over the rest
    linearly from 0.2 towards 0.05. It restarts, with fresh moments, at every
    run.

    Parameters
    ----------
    learning_rate: float
        UMAP's ``learning_rate``, which sets where the warm-up starts.

    beta1, beta2: float
        The decay rates of the first and second moments. UMAP's.

    epsilon: float
        Added to the root mean square before dividing. UMAP's, larger than
        the textbook ``1e-8`` because a node whose forces are tiny should
        barely move rather than take a full-length step.

    """

    _INTERNAL = ("first_moment", "second_moment")

    def __init__(self, learning_rate=1.0, beta1=0.9, beta2=0.99, epsilon=1e-4):
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.first_moment = None
        self.second_moment = None

    def prepare(self, positions, mass, n_iter):
        self.first_moment = np.zeros_like(positions)
        self.second_moment = np.zeros_like(positions)
        self._schedule = self.schedule(n_iter)
        self._iteration = 0

    def schedule(self, n_iter):
        """The learning rate at every iteration of a run of ``n_iter``."""
        n_warm = int(min(n_iter / 2, 100))
        warm = [
            (2.0 * self.learning_rate - 0.1) * (1.0 - n / n_warm) ** 2 + 0.1
            for n in range(n_warm)
        ]
        rest = [
            0.15 * (1.0 - (n - n_warm) / (n_iter - n_warm)) + 0.05
            for n in range(n_warm, n_iter)
        ]
        return np.asarray(warm + rest)

    def step(self, positions, forces):
        rate = float(self._schedule[min(self._iteration, len(self._schedule) - 1)])
        self._iteration += 1

        self.first_moment *= self.beta1
        self.first_moment += (1.0 - self.beta1) * forces
        self.second_moment *= self.beta2
        self.second_moment += (1.0 - self.beta2) * forces * forces

        first = self.first_moment / (1.0 - self.beta1**self._iteration)
        second = self.second_moment / (1.0 - self.beta2**self._iteration)
        update = rate * first / (np.sqrt(second) + self.epsilon)
        positions += update

        return {
            "learning_rate": rate,
            "max_displacement": float(np.abs(update).max(initial=0.0)),
        }


#: The name ForceAtlas2's resumable state has always had.
OptimizerState = AdaptiveSpeed

