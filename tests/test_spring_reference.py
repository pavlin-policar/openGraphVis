"""Validation of the spring-electrical specification.

:func:`openGraphVis.models.spring_exact_gradient` is what the compiled kernels are
measured against, which leaves the question of what measures it. The
equivalence suite cannot: a specification and a kernel that share a mistake
agree with each other perfectly.

So the specification is pinned from two directions that share no code with it:

1. :func:`naive_spring_gradient` below transcribes the force law as a pair of
   nested loops over node pairs, with no broadcasting and no array
   arithmetic. The vectorized specification must reproduce it to near machine
   precision in every dimension.
2. Closed forms and conservation laws that follow from the force law itself,
   and would hold for any correct implementation of it.

The loop version is deliberately slow and deliberately duplicated. It must
never be refactored to share anything with the implementation it validates.
"""

import math

import numpy as np
import pytest
import scipy.sparse as sp

from openGraphVis.models import DISTANCE_FLOOR, spring_exact_gradient

from .conftest import make_decoupled_mass_graph

DIMS = [1, 2, 3, 5]


def naive_spring_gradient(adj, embedding, mass, k, repulsion_strength):
    """The spring-electrical force, transcribed as loops over node pairs.

    Every edge pulls its endpoints together along the unit displacement with
    magnitude ``w d / k``, and every ordered pair pushes apart with
    ``strength m_i / d^2``, carrying the mass of the pushing node alone. The
    repulsion distance is floored and the attraction distance is not.
    """
    if sp.issparse(adj):
        adj = adj.toarray()

    n, dim = embedding.shape
    force = np.zeros((n, dim))

    for j in range(n):
        for i in range(n):
            if i == j:
                continue

            delta = [embedding[i, c] - embedding[j, c] for c in range(dim)]
            dist = math.sqrt(sum(component * component for component in delta))
            floored = max(dist, DISTANCE_FLOOR)

            attraction = adj[i, j] * dist / k
            repulsion = repulsion_strength * mass[i] / (floored * floored)

            for c in range(dim):
                force[j, c] += (attraction - repulsion) * delta[c]

    return force


@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("k,strength", [(1.0, 1.0), (0.25, 2.5), (3.5, 0.0)])
def test_the_specification_matches_a_loop_transcription(dim, strength, k):
    graph = make_decoupled_mass_graph(n=25, dim=dim, seed=dim)

    for adj in (graph.adj, graph.adj.toarray()):
        expected = naive_spring_gradient(
            adj, graph.embedding, graph.mass, k, strength
        )
        actual = spring_exact_gradient(
            adj, graph.embedding, graph.mass, k=k, repulsion_strength=strength
        )
        kind = "sparse" if sp.issparse(adj) else "dense"
        np.testing.assert_allclose(
            actual, expected, rtol=1e-13, atol=1e-13,
            err_msg=f"dim={dim} k={k} strength={strength} {kind}",
        )


@pytest.mark.parametrize("dim", DIMS)
def test_the_loop_transcription_sees_the_near_coincident_floor(dim):
    """The two agree where the repulsion is clamped and the attraction is not.

    Pairs inside the floor are the one place the two distances diverge, so a
    transcription that floored both would pass everywhere else.
    """
    rng = np.random.default_rng(3)
    embedding = np.repeat(rng.normal(size=(6, dim)), 2, axis=0)
    embedding[1::2] += rng.uniform(-1e-3, 1e-3, size=(6, dim))
    mass = rng.uniform(0.5, 4.0, size=12)
    adj = sp.random(12, 12, density=0.3, random_state=rng, format="csr")
    adj.data = rng.lognormal(0.0, 1.0, size=adj.data.shape)
    adj = (adj + adj.T).tocsr()

    expected = naive_spring_gradient(adj, embedding, mass, 1.3, 0.7)
    actual = spring_exact_gradient(
        adj, embedding, mass, k=1.3, repulsion_strength=0.7
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("dim", DIMS)
def test_the_attraction_conserves_momentum(dim):
    """Attraction is pairwise antisymmetric, so the total force vanishes."""
    graph = make_decoupled_mass_graph(n=60, dim=dim, seed=dim + 10)
    update = spring_exact_gradient(
        graph.adj, graph.embedding, graph.mass, k=1.4, repulsion_strength=0.0
    )
    assert np.abs(update.sum(axis=0)).max() < 1e-12 * np.abs(update).sum()


@pytest.mark.parametrize("dim", DIMS)
def test_the_repulsion_conserves_momentum_exactly_when_the_masses_agree(dim):
    """The asymmetry of the repulsion is visible in the total force.

    The push node ``i`` gives node ``j`` carries ``m_i`` and the push back
    carries ``m_j``, so the pair cancels only when the two masses are equal.
    Under ForceAtlas2's product of both masses it would cancel always, which
    makes this the property that separates the two models globally rather
    than pair by pair.
    """
    rng = np.random.default_rng(dim + 20)
    embedding = rng.normal(size=(40, dim))
    adj = sp.csr_matrix((40, 40))

    uniform = np.full(40, 1.7)
    update = spring_exact_gradient(adj, embedding, uniform, k=1.0)
    assert np.abs(update.sum(axis=0)).max() < 1e-12 * np.abs(update).sum()

    varied = rng.uniform(0.5, 4.0, size=40)
    update = spring_exact_gradient(adj, embedding, varied, k=1.0)
    assert np.abs(update.sum(axis=0)).max() > 1e-6 * np.abs(update).sum()


@pytest.mark.parametrize("dim", [1, 3, 5])
def test_the_repulsion_is_linear_in_the_strength(dim):
    graph = make_decoupled_mass_graph(n=40, dim=dim, seed=dim + 30)
    empty = sp.csr_matrix(graph.adj.shape)

    base = spring_exact_gradient(empty, graph.embedding, graph.mass, repulsion_strength=1.0)
    scaled = spring_exact_gradient(empty, graph.embedding, graph.mass, repulsion_strength=3.5)
    np.testing.assert_allclose(scaled, 3.5 * base, rtol=1e-12)


@pytest.mark.parametrize("dim", DIMS)
def test_two_body_closed_form(dim):
    """Two nodes, one edge: the whole force is available in closed form.

    The force on node 0 is ``(w d / k - strength m_1 / d^2)`` along the
    displacement towards node 1 -- note ``m_1``, the mass of the *other*
    node, which is what makes the repulsion asymmetric.
    """
    rng = np.random.default_rng(dim + 40)
    embedding = rng.normal(size=(2, dim))
    mass = np.array([0.8, 2.9])
    w, k, strength = 1.6, 1.3, 0.7
    adj = np.array([[0.0, w], [w, 0.0]])

    towards = embedding[1] - embedding[0]
    dist = np.linalg.norm(towards)
    assert dist > DISTANCE_FLOOR, "the closed form assumes the floor is inactive"

    update = spring_exact_gradient(
        adj, embedding, mass, k=k, repulsion_strength=strength
    )
    expected_0 = (w * dist / k - strength * mass[1] / dist ** 2) * towards
    expected_1 = (w * dist / k - strength * mass[0] / dist ** 2) * -towards
    np.testing.assert_allclose(update[0], expected_0, rtol=1e-13)
    np.testing.assert_allclose(update[1], expected_1, rtol=1e-13)


@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("k", [0.4, 1.0, 2.7])
def test_an_isolated_pair_settles_at_the_spring_length(dim, k):
    """Fruchterman-Reingold's `k` is the distance a connected pair rests at.

    With unit weights and masses the two terms are ``d / k`` and ``k^2 / d^2``,
    which cancel exactly at ``d = k``. This is what makes ``repulsion_strength
    = k**2`` the definition of the algorithm rather than a tuning choice.
    """
    direction = np.zeros(dim)
    direction[0] = 1.0
    embedding = np.vstack([np.zeros(dim), k * direction])
    adj = np.array([[0.0, 1.0], [1.0, 0.0]])
    mass = np.ones(2)

    update = spring_exact_gradient(adj, embedding, mass, k=k, repulsion_strength=k * k)
    np.testing.assert_allclose(update, np.zeros((2, dim)), atol=1e-14)


@pytest.mark.parametrize("C", [0.05, 0.2, 1.0])
def test_yifan_hus_strength_moves_the_resting_distance(C):
    """Hu's `C` scales the resting distance by its cube root.

    Balancing ``d / k`` against ``C k^2 / d^2`` gives ``d = k C^(1/3)``, so
    the default ``C = 0.2`` packs a graph to roughly 0.58 of the spring
    length rather than to the spring length itself.
    """
    k = 1.5
    resting = k * C ** (1 / 3)
    embedding = np.array([[0.0, 0.0], [resting, 0.0]])
    adj = np.array([[0.0, 1.0], [1.0, 0.0]])

    update = spring_exact_gradient(
        adj, embedding, np.ones(2), k=k, repulsion_strength=C * k * k
    )
    np.testing.assert_allclose(update, np.zeros((2, 2)), atol=1e-14)


def test_the_repulsion_saturates_below_the_floor_and_the_attraction_does_not():
    """Inside the floor the two distances part company.

    Halving an already-sub-floor separation leaves the repulsion coefficient
    untouched and halves the attraction coefficient, so the forces do not
    simply scale together.
    """
    adj = np.array([[0.0, 1.0], [1.0, 0.0]])
    mass = np.ones(2)
    near = DISTANCE_FLOOR / 4

    close = spring_exact_gradient(
        np.zeros((2, 2)), np.array([[0.0, 0.0], [near, 0.0]]), mass,
        k=1.0, repulsion_strength=1.0,
    )
    closer = spring_exact_gradient(
        np.zeros((2, 2)), np.array([[0.0, 0.0], [near / 2, 0.0]]), mass,
        k=1.0, repulsion_strength=1.0,
    )
    # Repulsion: the coefficient is clamped, so only the displacement it
    # multiplies shrinks, and it shrinks in proportion.
    np.testing.assert_allclose(closer[1, 0], close[1, 0] / 2, rtol=1e-14)

    # Attraction: the coefficient carries an unfloored distance as well, so
    # the force falls with the square of the separation.
    close = spring_exact_gradient(
        adj, np.array([[0.0, 0.0], [near, 0.0]]), mass, k=1.0, repulsion_strength=0.0
    )
    closer = spring_exact_gradient(
        adj, np.array([[0.0, 0.0], [near / 2, 0.0]]), mass, k=1.0, repulsion_strength=0.0
    )
    np.testing.assert_allclose(closer[1, 0], close[1, 0] / 4, rtol=1e-14)
