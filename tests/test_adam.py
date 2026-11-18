"""Adam with UMAP 0.6's schedule: what makes it suit summed sampled forces."""

import numpy as np
import pytest

from openGraphVis.optimizers import Adam


def test_the_schedule_is_umaps():
    """Warm-up falls quadratically from ``2 lr`` to 0.1 over
    ``min(n / 2, 100)`` iterations, then the rate falls linearly from 0.2
    to 0.05."""
    schedule = Adam(learning_rate=1.0).schedule(400)
    assert schedule[0] == pytest.approx(2.0)
    assert schedule[99] == pytest.approx(1.9 * (1 / 100) ** 2 + 0.1)
    assert schedule[100] == pytest.approx(0.2)
    assert schedule[-1] == pytest.approx(0.15 / 300 + 0.05)
    assert np.all(np.diff(schedule[:100]) < 0)
    assert np.all(np.diff(schedule[100:]) < 0)

    short = Adam().schedule(50)
    assert len(short) == 50
    assert short[25] == pytest.approx(0.2)


def test_the_step_does_not_depend_on_the_force_magnitude():
    """A node pushed a thousand times harder -- a hub summing a thousand
    edges -- takes the same step: Adam divides by the force's own scale."""
    rng = np.random.default_rng(0)
    # Bounded away from zero, where the stabilising epsilon would matter.
    forces = rng.uniform(0.5, 2.0, size=(50, 2)) * rng.choice([-1.0, 1.0], size=(50, 2))

    small = np.zeros((50, 2))
    large = np.zeros((50, 2))
    a, b = Adam(), Adam()
    a.prepare(small, None, 10)
    b.prepare(large, None, 10)
    for _ in range(5):
        a.step(small, forces)
        b.step(large, 1000.0 * forces)
    np.testing.assert_allclose(small, large, rtol=1e-3)


def test_noise_around_zero_moves_a_node_less_than_a_steady_force():
    """A force that only fluctuates averages out of the first moment while
    still filling the second, so the sampling noise damps itself."""
    rng = np.random.default_rng(1)
    steady = np.zeros((1, 2))
    noisy = np.zeros((1, 2))
    a, b = Adam(), Adam()
    a.prepare(steady, None, 100)
    b.prepare(noisy, None, 100)
    for _ in range(100):
        a.step(steady, np.array([[1.0, 0.0]]))
        b.step(noisy, rng.choice([-1.0, 1.0], size=(1, 2)))
    assert np.linalg.norm(noisy) < 0.25 * np.linalg.norm(steady)


def test_every_run_starts_afresh():
    positions = np.zeros((3, 2))
    adam = Adam()
    adam.prepare(positions, None, 10)
    adam.step(positions, np.ones((3, 2)))
    adam.prepare(positions, None, 10)
    assert not adam.first_moment.any()
    assert not adam.second_moment.any()
    report = adam.step(positions, np.ones((3, 2)))
    assert report["learning_rate"] == pytest.approx(2.0)
