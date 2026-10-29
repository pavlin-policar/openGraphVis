"""The delta-bar-delta step rule, and its place as Noack's default.

The unit tests pin the rule's arithmetic: the gain schedule, the step cap,
re-centring, the automatic rate and the final decay. The behavioural tests
pin why it is the default -- it stays finite where forces grow with
distance, and its decay phase brings layouts to rest that a fixed rate
leaves moving.
"""

import numpy as np
import pytest
import scipy.sparse as sp

import openGraphVis
from openGraphVis import FruchtermanReingold, ForceAtlas2, Noack, YifanHu
from openGraphVis.optimizers import DeltaBarDelta

from .test_layouts import iris_graph, knn_accuracy  # noqa: F401  (fixture)


def _cloud(n=64, d=2, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, d)), rng.normal(size=(n, d))


def _prepared(positions, n_iter=100, **kwargs):
    optimizer = DeltaBarDelta(**kwargs)
    optimizer.prepare(positions, None, n_iter)
    return optimizer


# -- the gain schedule --------------------------------------------------------


def test_gains_grow_while_a_coordinate_moves_with_the_force():
    x, f = _cloud()
    opt = _prepared(x, learning_rate=1e-3, max_step=np.inf)
    opt.step(x, f)
    opt.step(x, f)
    np.testing.assert_allclose(opt.gains, 1.4)


def test_gains_brake_on_an_overshoot():
    """The force turning to point back against the last step."""
    x, f = _cloud()
    opt = _prepared(x, learning_rate=1e-3, max_step=np.inf)
    opt.step(x, f)
    opt.step(x, -f)
    np.testing.assert_allclose(opt.gains, 1.2 * 0.8 + 0.01)


def test_no_gain_ever_reaches_zero():
    """Repeated overshoots settle on gain_decay's fixed point, not on zero.

    `g -> 0.8 g + 0.01` converges to 0.05. A gain of zero would freeze its
    coordinate, which is the failure the floor exists to rule out. Without
    momentum every step after the first is an overshoot when the force
    alternates, so this isolates the floor from the velocity.
    """
    x, f = _cloud()
    opt = _prepared(x, learning_rate=1e-3, max_step=np.inf, momentum=0.0)
    for i in range(200):
        opt.step(x, f if i % 2 == 0 else -f)
    assert opt.gains.min() > 0
    np.testing.assert_allclose(opt.gains, 0.05, rtol=1e-3)


# -- the step -----------------------------------------------------------------


def test_the_step_is_capped_and_the_velocity_with_it():
    """Capping the stored velocity, not just the move, is what stops momentum
    carrying a node out of the layout over the following steps."""
    x, f = _cloud()
    f[0] = [1e6, 0.0]
    opt = _prepared(x, learning_rate=1.0, max_step=0.3)
    opt.step(x, f)

    assert np.linalg.norm(opt.update, axis=1).max() == pytest.approx(0.3)
    assert np.linalg.norm(opt.update[0]) == pytest.approx(0.3)
    assert np.isfinite(x).all()


def test_the_layout_stays_centred():
    x, f = _cloud()
    f += 5.0                                   # a net push in one direction
    opt = _prepared(x)
    for _ in range(10):
        opt.step(x, f)
    np.testing.assert_allclose(x.mean(axis=0), 0.0, atol=1e-12)


def test_the_automatic_rate_sets_the_median_first_step():
    """Independent of how large the forces are -- the property that lets one
    rule serve exponents whose forces differ by orders of magnitude."""
    x, f = _cloud(n=500)
    scale = np.mean(np.std(x, axis=0))
    for magnitude in (1e-6, 1.0, 1e6):
        opt = _prepared(x.copy(), max_step=np.inf)
        opt.step(x.copy(), f * magnitude)
        median_step = np.median(np.linalg.norm(opt.update, axis=1))
        # The first gain is 1 + gain_increase.
        assert median_step == pytest.approx(1.2 * DeltaBarDelta.INITIAL_STEP * scale)


# -- the decay phase ----------------------------------------------------------


def test_the_rate_holds_then_decays_to_final_rate():
    x, f = _cloud()
    opt = _prepared(x, n_iter=100, decay_fraction=0.25, final_rate=1e-3)
    rates = [opt.step(x, f)["learning_rate"] for _ in range(100)]

    assert len(set(rates[:75])) == 1, "the rate moved before the decay phase"
    assert all(b < a for a, b in zip(rates[75:], rates[76:]))
    assert rates[-1] == pytest.approx(rates[0] * 1e-3)


def test_no_decay_fraction_keeps_the_rate_fixed():
    x, f = _cloud()
    opt = _prepared(x, n_iter=50, decay_fraction=0.0)
    rates = {opt.step(x, f)["learning_rate"] for _ in range(50)}
    assert len(rates) == 1


def test_a_resumed_run_restarts_the_schedule_but_keeps_its_gains():
    x, f = _cloud()
    opt = _prepared(x, n_iter=20)
    for _ in range(20):
        last = opt.step(x, f)["learning_rate"]
    gains = opt.gains.copy()

    opt.prepare(x, None, 20)
    first = opt.step(x, f)["learning_rate"]
    assert first > 100 * last, "the decayed rate leaked into the next run"
    assert np.all(opt.gains >= gains), "the gains were reset"


def test_it_copies_and_pickles_with_its_state():
    import pickle

    x, f = _cloud()
    opt = _prepared(x)
    opt.step(x, f)
    for clone in (opt.copy(), pickle.loads(pickle.dumps(opt))):
        np.testing.assert_array_equal(clone.gains, opt.gains)
        np.testing.assert_array_equal(clone.update, opt.update)
        assert clone.gains is not opt.gains


# -- as Noack's default -------------------------------------------------------


def _planted(n=400, k=4, seed=0):
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(k), n // k)
    p = np.where(labels[:, None] == labels[None, :], 0.12, 0.004)
    a = np.triu((rng.random((n, n)) < p).astype(float), 1)
    return sp.csr_matrix(a + a.T)


class _Snapshots(openGraphVis.Callback):
    def __init__(self):
        self.positions = []

    def __call__(self, state):
        self.positions.append(np.asarray(state.embedding).copy())
        return False


def _final_movement(estimator, adj):
    """Median node movement over the run's last 20 iterations, per span."""
    snaps = _Snapshots()
    estimator.set_params(callbacks=snaps, callbacks_every_iters=20)
    layout = estimator.fit(adj)
    x0, x1 = snaps.positions[-2], snaps.positions[-1]
    return layout, np.median(np.linalg.norm(x1 - x0, axis=1)) / np.ptp(x1, axis=0).max()


def test_it_is_noacks_default_at_every_level():
    estimator = Noack()
    assert isinstance(estimator.build_optimizer(1.0), DeltaBarDelta)
    assert isinstance(estimator.build_refiner(1.0), DeltaBarDelta)


@pytest.mark.parametrize("a,r", [(0.0, -1.0), (0.0, -2.0), (2.0, -1.0), (2.0, -2.0)])
def test_the_decay_brings_a_layout_to_rest(a, r):
    """Ten times stiller than the same rule at a fixed rate, at every
    exponent pair -- the kinked a = 0 energies and the stiff a = 2 ones.

    Measured on this fixture the gap is 30 to 90 times, so ten leaves room
    for platform noise without letting a regression through.
    """
    adj = _planted()
    common = dict(a=a, r=r, n_iter=600, multilevel=False, random_state=0)
    decaying, still = _final_movement(Noack(**common), adj)
    fixed, moving = _final_movement(
        Noack(optimizer=DeltaBarDelta(decay_fraction=0.0), **common), adj)

    assert np.isfinite(np.asarray(decaying)).all()
    assert np.isfinite(np.asarray(fixed)).all()
    assert still < moving / 10, f"decayed {still:.2e} vs fixed {moving:.2e}"


@pytest.mark.parametrize("estimator", [FruchtermanReingold, YifanHu, Noack])
def test_it_drives_other_algorithms(estimator, iris_graph):
    """Not a Noack-specific rule: it sets its rate from the layout, so it
    needs no tuning against any one model's force magnitudes."""
    adj, labels = iris_graph
    kwargs = {"multilevel": False} if estimator in (YifanHu, Noack) else {}
    embedding = estimator(n_iter=300, optimizer=DeltaBarDelta(), random_state=0,
                          **kwargs).fit(adj)
    assert np.isfinite(np.asarray(embedding)).all()
    assert knn_accuracy(embedding, labels) > 0.8


def test_it_drives_forceatlas2_from_a_start_at_its_scale(iris_graph):
    """ForceAtlas2 settles about a thousand times wider than a unit random
    start, and a rate set at the start reaches a layout that size only
    slowly -- 0.6 accuracy after a thousand iterations. Started at the scale
    ForceAtlas2 settles at, it does as well as ForceAtlas2's own optimizer.
    """
    adj, labels = iris_graph
    reference = np.asarray(ForceAtlas2(n_iter=300, random_state=0).fit(adj))
    start = np.random.default_rng(0).normal(size=reference.shape) * reference.std()

    embedding = ForceAtlas2(n_iter=300, optimizer=DeltaBarDelta(), random_state=0).fit(
        adj, initialization=np.ascontiguousarray(start))
    assert knn_accuracy(embedding, labels) >= knn_accuracy(reference, labels) - 0.02
