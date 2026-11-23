"""The Fruchterman-Reingold and Yifan Hu estimators, end to end.

These check that the algorithms lay graphs out rather than that their kernels
are correct; the kernels are pinned against their specification in
``test_spring_equivalence.py``. What matters here is that the estimator
surface behaves like the ForceAtlas2 one, that the published defaults are the
ones actually used, and that the layouts recover structure a random start
does not have.
"""

import pickle

import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier

import openGraphVis
from openGraphVis import base as _base
from openGraphVis import multilevel
from openGraphVis.base import LayoutEmbedding
from openGraphVis.fruchterman_reingold import FRLayout, FruchtermanReingold
from openGraphVis.models import default_k
from openGraphVis.optimizers import (
    AdaptiveSpeed,
    AdaptiveStepLength,
    GeometricCooling,
    LinearCooling,
    Momentum,
)
from openGraphVis.yifan_hu import HuLayout, YifanHu

ESTIMATORS = [FruchtermanReingold, YifanHu]


@pytest.fixture(scope="module")
def iris_graph():
    from sklearn import datasets, neighbors

    iris = datasets.load_iris()
    adj = neighbors.kneighbors_graph(iris.data, n_neighbors=30)
    return ((adj + adj.T) > 0).astype(np.float64), iris.target


def knn_accuracy(embedding, labels, n_neighbors=10):
    embedding = np.asarray(embedding)
    knn = KNeighborsClassifier(n_neighbors=n_neighbors).fit(embedding, labels)
    return accuracy_score(labels, knn.predict(embedding))


def grid_graph(m=16):
    """A square mesh, whose minimum-energy layout is the mesh itself.

    Any tangle in the result is therefore unambiguously a local minimum
    rather than a defensible alternative arrangement.
    """
    index = lambda r, c: r * m + c  # noqa: E731
    rows, cols = [], []
    for r in range(m):
        for c in range(m):
            if r + 1 < m:
                rows += [index(r, c), index(r + 1, c)]
                cols += [index(r + 1, c), index(r, c)]
            if c + 1 < m:
                rows += [index(r, c), index(r, c + 1)]
                cols += [index(r, c + 1), index(r, c)]
    n = m * m
    adj = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    truth = np.array([[r, c] for r in range(m) for c in range(m)], dtype=float)
    return adj, truth


def grid_fidelity(embedding, truth):
    """How well a layout's pairwise distances track the mesh's own."""
    from scipy.spatial.distance import pdist
    from scipy.stats import pearsonr

    return pearsonr(pdist(np.asarray(embedding)), pdist(truth))[0]


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_a_layout_recovers_knn_structure(estimator, iris_graph):
    adj, labels = iris_graph

    # The threshold only means something if the starting point fails it.
    start = openGraphVis.initialization.random(adj.shape[0], 2, random_state=0)
    assert knn_accuracy(start, labels) < 0.6

    embedding = estimator(n_iter=200, random_state=0).fit(adj)
    assert knn_accuracy(embedding, labels) > 0.9


@pytest.mark.parametrize("estimator", ESTIMATORS)
@pytest.mark.parametrize("n_components", [1, 2, 3])
def test_the_layout_has_the_requested_shape(estimator, n_components, iris_graph):
    adj, _ = iris_graph
    embedding = estimator(
        n_components=n_components, n_iter=20, random_state=0
    ).fit(adj)
    assert embedding.shape == (adj.shape[0], n_components)
    assert np.all(np.isfinite(np.asarray(embedding)))


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_a_run_is_reproducible(estimator, iris_graph):
    adj, _ = iris_graph
    a = estimator(n_iter=30, random_state=42).fit(adj)
    b = estimator(n_iter=30, random_state=42).fit(adj)
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_a_layout_survives_a_pickle_round_trip(estimator, iris_graph):
    adj, _ = iris_graph
    embedding = estimator(n_iter=20, random_state=0).fit(adj)
    restored = pickle.loads(pickle.dumps(embedding))

    np.testing.assert_array_equal(np.asarray(restored), np.asarray(embedding))
    assert restored.optimization_iters_ == embedding.optimization_iters_
    assert restored.model.knobs() == embedding.model.knobs()
    # And the restored layout is still resumable, which is the point of
    # carrying the graph and the optimizer along with the positions.
    assert restored.optimize(5).optimization_iters_ > restored.optimization_iters_


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_optimizing_further_accumulates_iterations(estimator, iris_graph):
    adj, _ = iris_graph
    embedding = estimator(n_iter=20, multilevel=False, random_state=0).fit(adj)
    assert embedding.optimization_iters_ == 20

    further = embedding.optimize(15)
    assert further.optimization_iters_ == 35
    # A non-inplace call leaves the original where it was.
    assert embedding.optimization_iters_ == 20


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_a_multilevel_run_counts_every_levels_iterations(estimator, iris_graph):
    """The count is what was spent, not the per-level budget.

    Every level moved these nodes -- the coarse ones through the nodes this
    layout was prolongated from -- so a hierarchy of `L` levels costs up to
    `L * n_iter`, and less wherever a level converged early.
    """
    adj, _ = iris_graph
    n_levels = len(
        multilevel.build_hierarchy(
            _base.check_adjacency(adj), np.ones(adj.shape[0]), scheme="matching",
            random_state=0,
        )
    )
    assert n_levels > 1, "the fixture must actually coarsen for this to mean anything"

    embedding = estimator(n_iter=20, multilevel=True, random_state=0).fit(adj)

    assert 20 <= embedding.optimization_iters_ <= 20 * n_levels
    assert embedding.optimize(15).optimization_iters_ == (
        embedding.optimization_iters_ + 15
    )


def test_fruchterman_reingold_uses_the_papers_optimal_distance():
    """`k = C sqrt(area / |V|)` at C = 1 and unit area, as networkx also uses."""
    assert default_k(100) == pytest.approx(0.1)
    assert default_k(10_000) == pytest.approx(0.01)


def test_fruchterman_reingolds_repulsion_is_k_squared(iris_graph):
    adj, _ = iris_graph
    layout = FruchtermanReingold(random_state=0).prepare_initial(adj)
    k = default_k(adj.shape[0])
    assert layout.model.k == pytest.approx(k)
    assert layout.model.repulsion_strength == pytest.approx(k * k)


def test_yifan_hu_scales_its_repulsion_by_c(iris_graph):
    """Hu's C = 0.2, taken in turn from Walshaw."""
    adj, _ = iris_graph
    layout = YifanHu(C=0.2, multilevel=False, random_state=0).prepare_initial(adj)
    k = default_k(adj.shape[0])
    assert layout.model.repulsion_strength == pytest.approx(0.2 * k * k)


def test_the_published_optimizers_are_the_defaults(iris_graph):
    adj, _ = iris_graph
    fr = FruchtermanReingold(random_state=0).prepare_initial(adj)
    hu = YifanHu(multilevel=False, random_state=0).prepare_initial(adj)
    assert isinstance(fr.optimizer, LinearCooling)
    assert isinstance(hu.optimizer, AdaptiveStepLength)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_any_optimizer_can_drive_any_model(estimator, iris_graph):
    """The model/optimizer split is only real if the pairings are free."""
    adj, labels = iris_graph
    kwargs = {"multilevel": False} if estimator is YifanHu else {}

    embedding = estimator(
        n_iter=150,
        optimizer=Momentum(learning_rate=0.05, momentum=0.9, max_step=0.05),
        random_state=0,
        **kwargs,
    ).fit(adj)

    assert np.all(np.isfinite(np.asarray(embedding)))
    assert knn_accuracy(embedding, labels) > 0.8


def test_force_atlas2_can_be_driven_by_another_optimizer(iris_graph):
    """And the traffic runs the other way too.

    The temperature has to suit the model: ForceAtlas2's forces carry the
    product of two masses and a scaling ratio, so they are orders of
    magnitude larger than Fruchterman-Reingold's and a temperature tuned for
    one throttles the other. That is the cost of mixing a pairing the
    published algorithms do not use, and it is why each algorithm still
    defaults to the optimizer it came with.
    """
    adj, labels = iris_graph
    model = openGraphVis.models.ForceAtlas2Model(scaling_ratio=2.0, gravity=1.0)
    mass = model.node_weights(adj)
    positions = openGraphVis.initialization.random(adj.shape[0], 2, random_state=0)

    optimizer = LinearCooling(temperature=2.0)
    optimizer.prepare(positions, mass, 300)
    for _ in range(300):
        optimizer.step(positions, model.forces(adj, positions, mass))

    assert np.all(np.isfinite(positions))
    assert knn_accuracy(positions, labels) > 0.9


def test_multilevel_escapes_the_minima_a_single_level_falls_into():
    """The whole justification for coarsening, on Hu's own kind of test case.

    A mesh has one obviously correct layout and a great many tangled ones. A
    single-level run started from random positions reliably lands in a
    tangle; the multilevel run decides the global arrangement on a graph
    small enough that there is nothing to get wrong.

    The mesh has to be big enough for the problem to bite. At 16x16 a
    single-level run still lands the mesh perhaps a third of the time, so a
    one-seed comparison there measures luck; by 20x20 it fails on every seed
    tried. Three seeds, because the claim is that coarsening wins reliably
    and not that it won once.
    """
    adj, truth = grid_graph(m=20)

    for seed in range(3):
        multilevel = grid_fidelity(
            YifanHu(n_iter=150, random_state=seed).fit(adj), truth
        )
        single = grid_fidelity(
            YifanHu(n_iter=150, multilevel=False, random_state=seed).fit(adj), truth
        )

        assert multilevel > 0.95, (
            f"seed {seed}: multilevel did not recover the mesh ({multilevel:.3f})"
        )
        assert multilevel > single + 0.1, (
            f"seed {seed}: multilevel {multilevel:.3f} is no better than "
            f"single-level {single:.3f}, so coarsening is buying nothing"
        )


@pytest.mark.parametrize("scheme", sorted(openGraphVis.coarsening.SCHEMES))
def test_every_coarsening_scheme_lays_out_a_mesh(scheme):
    adj, truth = grid_graph(m=12)
    embedding = YifanHu(n_iter=100, coarsening=scheme, random_state=0).fit(adj)
    assert np.all(np.isfinite(np.asarray(embedding)))
    assert grid_fidelity(embedding, truth) > 0.8


class TestEveryAlgorithmCanRunMultilevel:
    """The scheme belongs to the driver, not to Yifan Hu.

    Hu's paper is where it comes from and his is the only one of the three
    that runs it by default, but nothing in the coarsening, the prolongation
    or the refinement is specific to his force model.
    """

    ESTIMATORS = [openGraphVis.ForceAtlas2, FruchtermanReingold, YifanHu]

    @pytest.mark.parametrize("estimator", ESTIMATORS)
    def test_it_recovers_a_mesh(self, estimator):
        adj, truth = grid_graph(m=24)
        multi = grid_fidelity(
            estimator(n_iter=100, multilevel=True, random_state=0).fit(adj), truth
        )
        assert multi > 0.95, f"{estimator.__name__}: multilevel got {multi:.3f}"

    def test_force_atlas2_needs_it_once_the_mesh_is_large_enough(self):
        """ForceAtlas2 is the algorithm that least looks like it needs this.

        Its gravity and adaptive speed carry a small mesh on their own -- at
        24x24 a single-level run already reaches 0.98, which is why the test
        above does not claim a gap -- but the local minima win in the end
        like they do for the others. Fruchterman-Reingold at this size is
        0.73 single against 0.97 multilevel; Yifan Hu, 0.65 against 0.98.
        """
        adj, truth = grid_graph(m=40)

        single = grid_fidelity(
            openGraphVis.ForceAtlas2(n_iter=500, random_state=0).fit(adj), truth
        )
        multi = grid_fidelity(
            openGraphVis.ForceAtlas2(n_iter=100, multilevel=True, random_state=0).fit(adj),
            truth,
        )

        assert single < 0.9, f"single level already recovers the mesh ({single:.3f})"
        assert multi > 0.95, f"multilevel got {multi:.3f}"

    @pytest.mark.parametrize("lin_log", [False, True])
    def test_force_atlas2_in_both_attraction_modes(self, lin_log):
        adj, truth = grid_graph(m=24)
        embedding = openGraphVis.ForceAtlas2(
            n_iter=100, multilevel=True, lin_log=lin_log, random_state=0
        ).fit(adj)
        assert grid_fidelity(embedding, truth) > 0.95

    @pytest.mark.parametrize("estimator", ESTIMATORS)
    def test_the_result_is_the_algorithms_own_layout_class(self, estimator):
        adj, _ = grid_graph(m=10)
        embedding = estimator(n_iter=20, multilevel=True, random_state=0).fit(adj)
        assert isinstance(embedding, estimator.layout_class)
        # ...and is still resumable, which a multilevel run has to hand back
        # as carefully as a single-level one.
        assert embedding.optimize(5).optimization_iters_ > embedding.optimization_iters_

    @pytest.mark.parametrize("estimator", ESTIMATORS)
    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_it_lays_every_level_out_in_the_graphs_dtype(self, estimator, dtype):
        """On a graph of a few million nodes this is half the memory and
        roughly twice the kernel throughput, paid at every level."""
        adj, _ = grid_graph(m=12)
        embedding = estimator(
            n_iter=20, multilevel=True, random_state=0
        ).fit(adj.astype(dtype))
        assert embedding.dtype == dtype
        assert embedding.adj.dtype == dtype
        assert embedding.mass.dtype == dtype

    def test_force_atlas2_takes_its_masses_from_the_coarse_graph(self):
        """ForceAtlas2's mass is a weighted degree, not a count of what a
        coarse node stands for, so it is recomputed at every level."""
        adj, _ = grid_graph(m=10)
        estimator = openGraphVis.ForceAtlas2(n_iter=5, multilevel=True, random_state=0)
        coarsening = openGraphVis.coarsening.coarsen(
            adj, np.ones(adj.shape[0]), "matching", random_state=0
        )
        coarse_adj, counts = coarsening.coarsen(adj, np.ones(adj.shape[0]))

        model = estimator.build_model(2.0, coarse_adj.shape[0])
        weights = estimator.level_weights(coarse_adj, counts, model)

        np.testing.assert_array_equal(
            weights, np.ravel(coarse_adj.sum(axis=0)) + 1
        )
        assert not np.array_equal(weights, counts)

    def test_yifan_hu_takes_its_masses_from_the_aggregate_counts(self):
        adj, _ = grid_graph(m=10)
        estimator = YifanHu(n_iter=5, random_state=0)
        counts = np.array([3.0, 1.0, 2.0])
        assert estimator.level_weights(None, counts, None) is counts


class TestRepulsionMethod:
    """`repulsion_method` resolves the same way for all three algorithms."""

    ESTIMATORS = [openGraphVis.ForceAtlas2, FruchtermanReingold, YifanHu]

    @pytest.mark.parametrize("estimator", ESTIMATORS)
    @pytest.mark.parametrize(
        "n_samples,expected",
        [
            (openGraphVis.base.BARNES_HUT_THRESHOLD - 1, "exact"),
            (openGraphVis.base.BARNES_HUT_THRESHOLD, "bh"),
        ],
    )
    def test_auto_switches_at_the_threshold(self, estimator, n_samples, expected):
        assert (
            openGraphVis.base.resolve_repulsion_method("auto", n_samples, 2) == expected
        )

    def test_the_threshold_sits_past_the_measured_crossover(self):
        """The exact kernel is O(n^2) against the tree's O(n log n), and they
        cross between 400 and 700 nodes depending on the thread count. The
        threshold has to be past that, and not by three orders of magnitude:
        at 10 000 nodes the exact kernel was 10-15x slower."""
        assert 700 <= openGraphVis.base.BARNES_HUT_THRESHOLD <= 2_000

    @pytest.mark.parametrize("estimator", ESTIMATORS)
    def test_auto_falls_back_to_exact_beyond_eight_components(self, estimator):
        """A cell has 2^d children, so the tree runs out past eight
        dimensions. Asking for it explicitly is an error; `auto` is a request
        for whatever works."""
        n_samples = openGraphVis.base.BARNES_HUT_THRESHOLD * 2
        assert openGraphVis.base.resolve_repulsion_method("auto", n_samples, 9) == "exact"
        with pytest.raises(ValueError, match="capped at 8 components"):
            openGraphVis.base.resolve_repulsion_method("bh", n_samples, 9)

    @pytest.mark.parametrize("estimator", ESTIMATORS)
    def test_an_unknown_method_is_rejected(self, estimator, iris_graph):
        adj, _ = iris_graph
        with pytest.raises(ValueError, match="Unrecognized repulsion_method"):
            estimator(n_iter=1, repulsion_method="fmm").fit(adj)


class TestTheHierarchyKeepsGoing:
    """The stopping rule judges a window of levels, not a single one.

    Coarsening a graph with a heavy degree-1 tail strands isolated nodes --
    collapsing an edge clears it, so a node whose only edge went to its
    partner can never match again -- and the per-level reduction creeps
    towards one while the graph is still shrinking usefully.
    """

    @staticmethod
    def caterpillar(spine=400, legs=3):
        """A path with pendant leaves: the shape that strands isolated nodes."""
        rows, cols = [], []
        for i in range(spine - 1):
            rows += [i, i + 1]
            cols += [i + 1, i]
        leaf = spine
        for i in range(spine):
            for _ in range(legs):
                rows += [i, leaf]
                cols += [leaf, i]
                leaf += 1
        n = leaf
        return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))

    def test_it_reaches_a_genuinely_coarse_graph(self):
        adj = self.caterpillar()
        levels = openGraphVis.multilevel.build_hierarchy(
            adj, np.ones(adj.shape[0]), "matching", random_state=0
        )
        coarsest = levels[-1].n_samples
        assert coarsest < 0.02 * adj.shape[0], (
            f"coarsening stopped at {coarsest} of {adj.shape[0]} nodes"
        )

    def test_a_single_slow_level_does_not_end_the_descent(self):
        """The window is the whole point: one level above the threshold, with
        good levels either side, must not abort the hierarchy."""
        adj = self.caterpillar()
        levels = openGraphVis.multilevel.build_hierarchy(
            adj, np.ones(adj.shape[0]), "matching", random_state=0
        )
        reductions = [level.coarsening.reduction for level in levels[:-1]]
        assert max(reductions) > openGraphVis.multilevel.MIN_REDUCTION, (
            "this fixture is meant to have a level above the threshold"
        )
        assert len(reductions) > 5

    def test_a_scheme_that_removes_nothing_stops_at_once(self):
        """A graph with no edges cannot be coarsened, and the run must not
        spend the whole level budget discovering that."""
        adj = sp.csr_matrix((50, 50))
        levels = openGraphVis.multilevel.build_hierarchy(
            adj, np.ones(50), "matching", random_state=0
        )
        assert len(levels) == 1

    def test_the_coarsest_level_is_never_a_single_node(self):
        for scheme in sorted(openGraphVis.coarsening.SCHEMES):
            adj = self.caterpillar(spine=100)
            levels = openGraphVis.multilevel.build_hierarchy(
                adj, np.ones(adj.shape[0]), scheme, random_state=0
            )
            assert levels[-1].n_samples >= openGraphVis.multilevel.MIN_COARSE_SIZE, scheme


def test_landmark_coarsening_assigns_isolated_nodes_and_every_component():
    """The landmark set is maximal, so each component -- an isolated node
    included -- holds a landmark and the search reaches every node."""
    rows = [0, 1, 2, 5, 6]
    cols = [1, 2, 3, 6, 7]
    weights = [1.0, 2.0, 0.5, 3.0, 1.5]
    adj = sp.coo_matrix((weights, (rows, cols)), shape=(10, 10))
    adj = (adj + adj.T).tocsr()  # nodes 4, 8, 9 are isolated

    coarsening = openGraphVis.coarsening.landmark_coarsening(adj)
    assignment = coarsening.assignment
    assert np.all(assignment >= 0)
    assert np.all(assignment < coarsening.n_coarse)
    assert len(np.unique(assignment)) == coarsening.n_coarse
    for isolated in (4, 8, 9):
        assert np.sum(assignment == assignment[isolated]) == 1


def test_an_unknown_coarsening_scheme_is_rejected(iris_graph):
    adj, _ = iris_graph
    with pytest.raises(ValueError, match="Unrecognized coarsening scheme"):
        YifanHu(n_iter=5, coarsening="nonesuch", random_state=0).fit(adj)


class Recorder(openGraphVis.Callback):
    """Records every state it is handed, and can ask to stop at a level."""

    def __init__(self, stop_at=None, signal=True):
        self.stop_at = stop_at
        self.signal = signal
        self.n_starts = 0
        self.states = []

    def optimization_about_to_start(self):
        self.n_starts += 1

    def __call__(self, state):
        self.states.append(state)
        if self.stop_at is not None and state.level == self.stop_at:
            return self.signal
        return False

    def levels(self):
        return [state.level for state in self.states]


@pytest.mark.parametrize("estimator", ESTIMATORS)
class TestMultilevelCallbacks:
    """Callbacks watch a multilevel fit the same way they watch any run."""

    def fit(self, estimator, adj, callback, n_iter=20, every=10, **kwargs):
        return estimator(
            n_iter=n_iter,
            multilevel=True,
            callbacks=callback,
            callbacks_every_iters=every,
            random_state=0,
            **kwargs,
        ).fit(adj)

    def test_they_fire_during_the_fit(self, estimator, iris_graph):
        adj, _ = iris_graph
        recorder = Recorder()

        layout = self.fit(estimator, adj, recorder)

        assert recorder.states, "no callback fired during the multilevel fit"
        assert set(recorder.levels()) == set(range(len(layout.hierarchy_))), (
            "every level of the hierarchy should have been seen"
        )

    def test_the_start_hook_fires_once_for_the_whole_descent(
        self, estimator, iris_graph
    ):
        """A fit is one run, however many levels it takes to do it.

        A callback that clears its history in this hook would otherwise keep
        only the finest level's.
        """
        adj, _ = iris_graph
        recorder = Recorder()

        layout = self.fit(estimator, adj, recorder)

        assert len(layout.hierarchy_) > 1, "the fixture must actually coarsen"
        assert recorder.n_starts == 1

    def test_the_iteration_counter_restarts_at_every_level(
        self, estimator, iris_graph
    ):
        adj, _ = iris_graph
        recorder = Recorder()

        self.fit(estimator, adj, recorder, n_iter=20, every=10)

        by_level = {}
        for state in recorder.states:
            by_level.setdefault(state.level, []).append(state.iteration)
        # Every level that ran its budget fires on the same schedule, rather
        # than at offsets left over from wherever the previous level stopped.
        assert all(seen == [10, 20] for seen in by_level.values()), by_level

    def test_the_snapshot_counter_accumulates_down_the_hierarchy(
        self, estimator, iris_graph
    ):
        adj, _ = iris_graph
        recorder = Recorder()

        layout = self.fit(estimator, adj, recorder)

        counts = [s.embedding.optimization_iters_ for s in recorder.states]
        assert counts == sorted(counts), "the running total must not go backwards"
        assert counts[-1] <= layout.optimization_iters_

    def test_the_snapshot_is_the_current_levels_graph(self, estimator, iris_graph):
        adj, _ = iris_graph
        recorder = Recorder()

        layout = self.fit(estimator, adj, recorder)

        for state in recorder.states:
            level = layout.hierarchy_[state.level]
            assert state.embedding.shape[0] == level.n_samples
            assert state.forces.shape == state.embedding.shape
        # Level 0 is the graph the caller passed in, whatever else it is.
        assert layout.hierarchy_[0].n_samples == adj.shape[0]

    def test_the_state_locates_itself_in_the_hierarchy(self, estimator, iris_graph):
        adj, _ = iris_graph
        recorder = Recorder()

        layout = self.fit(estimator, adj, recorder)

        n_levels = len(layout.hierarchy_)
        assert all(s.n_levels == n_levels for s in recorder.states)
        assert all(s.hierarchy is layout.hierarchy_ for s in recorder.states)
        # Levels are laid out coarsest first.
        assert recorder.levels() == sorted(recorder.levels(), reverse=True)

    def test_a_single_level_run_reports_level_zero(self, estimator, iris_graph):
        adj, _ = iris_graph
        recorder = Recorder()

        estimator(
            n_iter=20,
            multilevel=False,
            callbacks=recorder,
            callbacks_every_iters=10,
            random_state=0,
        ).fit(adj)

        assert [s.level for s in recorder.states] == [0, 0]
        assert all(s.n_levels == 1 for s in recorder.states)
        assert all(s.hierarchy is None for s in recorder.states)


@pytest.mark.parametrize("estimator", ESTIMATORS)
class TestStoppingAMultilevelRun:
    def coarse_level(self, adj, estimator):
        """A level partway up the hierarchy, coarser than the graph itself."""
        layout = estimator(n_iter=1, multilevel=True, random_state=0).fit(adj)
        return len(layout.hierarchy_) // 2

    def test_a_truthy_return_ends_the_whole_run(self, estimator, iris_graph):
        adj, _ = iris_graph
        stop_at = self.coarse_level(adj, estimator)
        recorder = Recorder(stop_at=stop_at, signal=True)

        layout = estimator(
            n_iter=50, multilevel=True, callbacks=recorder,
            callbacks_every_iters=10, random_state=0,
        ).fit(adj)

        # Nothing below the level that asked to stop was ever optimized.
        assert min(recorder.levels()) == stop_at
        assert all(
            level.n_iter == 0 for level in layout.hierarchy_[:stop_at]
        )

    def test_the_interrupted_layout_describes_the_original_graph(
        self, estimator, iris_graph
    ):
        """A coarse layout is not an answer to the question that was asked."""
        adj, _ = iris_graph
        stop_at = self.coarse_level(adj, estimator)

        layout = estimator(
            n_iter=50, multilevel=True, callbacks=Recorder(stop_at=stop_at),
            callbacks_every_iters=10, random_state=0,
        ).fit(adj)

        assert layout.shape == (adj.shape[0], 2)
        assert np.all(np.isfinite(layout))
        assert layout.hierarchy_[stop_at].n_samples < adj.shape[0], (
            "the run must really have been stopped on a coarse level"
        )

    def test_the_interrupted_layout_resumes(self, estimator, iris_graph):
        adj, _ = iris_graph
        stop_at = self.coarse_level(adj, estimator)

        layout = estimator(
            n_iter=50, multilevel=True, callbacks=Recorder(stop_at=stop_at),
            callbacks_every_iters=10, random_state=0,
        ).fit(adj)
        resumed = layout.optimize(10, callbacks=None)

        assert np.all(np.isfinite(resumed))
        assert resumed.optimization_iters_ == layout.optimization_iters_ + 10

    def test_prolongated_nodes_are_still_separated(self, estimator, iris_graph):
        """The jitter is not skipped on the way down from an interrupt.

        Coincident nodes have zero displacement between them, so the
        repulsion that should separate them is zero: a layout handed back
        with welded pairs could not be optimized out of it.
        """
        adj, _ = iris_graph
        stop_at = self.coarse_level(adj, estimator)

        layout = estimator(
            n_iter=50, multilevel=True, callbacks=Recorder(stop_at=stop_at),
            callbacks_every_iters=10, random_state=0,
        ).fit(adj)

        unique = np.unique(np.asarray(layout), axis=0)
        assert unique.shape[0] == adj.shape[0]

    def test_this_level_descends_instead_of_ending_the_run(
        self, estimator, iris_graph
    ):
        adj, _ = iris_graph

        class CapEveryLevel(Recorder):
            def __call__(self, state):
                self.states.append(state)
                return openGraphVis.StopSignal.THIS_LEVEL

        capped = CapEveryLevel()
        layout = estimator(
            n_iter=500, multilevel=True, callbacks=capped,
            callbacks_every_iters=5, random_state=0,
        ).fit(adj)

        n_levels = len(layout.hierarchy_)
        assert set(capped.levels()) == set(range(n_levels)), (
            "the run should have reached every level, not stopped at the first"
        )
        assert all(level.n_iter == 5 for level in layout.hierarchy_)
        assert layout.optimization_iters_ == 5 * n_levels

    def test_the_strongest_signal_wins(self, estimator, iris_graph):
        adj, _ = iris_graph
        stop_at = self.coarse_level(adj, estimator)
        lenient = Recorder(stop_at=stop_at, signal=openGraphVis.StopSignal.THIS_LEVEL)
        strict = Recorder(stop_at=stop_at, signal=openGraphVis.StopSignal.WHOLE_RUN)

        layout = estimator(
            n_iter=50, multilevel=True, callbacks=[lenient, strict],
            callbacks_every_iters=10, random_state=0,
        ).fit(adj)

        assert layout.hierarchy_[stop_at].stopped_by is openGraphVis.StopSignal.WHOLE_RUN
        assert min(lenient.levels()) == stop_at

    def test_the_interrupt_is_available_to_a_direct_caller(
        self, estimator, iris_graph
    ):
        """`fit` returns a layout, but the driver underneath it still raises.

        Which is what lets `fit` tell an interrupted run from a complete one.
        """
        adj, _ = iris_graph
        stop_at = self.coarse_level(adj, estimator)
        instance = estimator(
            n_iter=50, multilevel=True, callbacks=Recorder(stop_at=stop_at),
            callbacks_every_iters=10, random_state=0,
        )

        with pytest.raises(openGraphVis.OptimizationInterrupt) as info:
            multilevel.multilevel_layout(instance, adj)

        assert info.value.signal is openGraphVis.StopSignal.WHOLE_RUN
        assert info.value.final_embedding.shape == (adj.shape[0], 2)


@pytest.mark.parametrize("estimator", ESTIMATORS)
class TestTheHierarchyRecord:
    """What a finished multilevel fit leaves on `layout.hierarchy_`."""

    @pytest.fixture
    def layout(self, estimator, iris_graph):
        adj, _ = iris_graph
        return estimator(n_iter=20, multilevel=True, random_state=0).fit(adj)

    def test_a_single_level_fit_records_nothing(self, estimator, iris_graph):
        adj, _ = iris_graph
        embedding = estimator(n_iter=10, multilevel=False, random_state=0).fit(adj)
        assert embedding.hierarchy_ is None

    def test_every_level_is_laid_out(self, layout):
        assert len(layout.hierarchy_) > 1
        for level in layout.hierarchy_:
            assert level.embedding is not None
            assert level.embedding.shape == (level.n_samples, 2)
            assert np.all(np.isfinite(level.embedding))
            assert level.n_iter > 0

    def test_the_levels_are_indexed_finest_first(self, layout, iris_graph):
        adj, _ = iris_graph
        sizes = layout.hierarchy_.sizes

        assert [level.index for level in layout.hierarchy_] == list(range(len(sizes)))
        assert sizes[0] == adj.shape[0]
        assert sizes == sorted(sizes, reverse=True)

    def test_the_counts_agree_with_the_layout(self, layout):
        assert layout.hierarchy_.optimization_iters_ == layout.optimization_iters_

    def test_each_level_records_what_ended_it(self, layout):
        assert all(
            level.stopped_by in ("converged", "budget") for level in layout.hierarchy_
        )

    def test_a_coarse_level_is_a_layout_of_its_own_graph(self, layout):
        """A level carries its own graph and model, so it can be continued."""
        coarse = layout.hierarchy_[-1].embedding

        assert coarse.adj.shape == (layout.hierarchy_[-1].n_samples,) * 2
        further = coarse.optimize(5)
        assert np.all(np.isfinite(further))
        assert further.shape == coarse.shape

    def test_the_finest_level_is_not_aliased_by_the_returned_layout(self, layout):
        """The record is a record: optimizing on top of it must not rewrite it."""
        recorded = layout.hierarchy_[0].embedding
        before = np.copy(recorded)

        layout.optimize(10, inplace=True)

        np.testing.assert_array_equal(np.asarray(recorded), before)

    def test_the_record_survives_a_round_trip(self, layout):
        restored = pickle.loads(pickle.dumps(layout))

        assert restored.hierarchy_ is not None
        assert restored.hierarchy_.sizes == layout.hierarchy_.sizes
        assert restored.hierarchy_.optimization_iters_ == (
            layout.hierarchy_.optimization_iters_
        )

    def test_it_follows_a_layout_through_optimize(self, layout):
        assert layout.optimize(5).hierarchy_ is layout.hierarchy_


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_an_asymmetric_graph_is_rejected(estimator):
    adj = sp.csr_matrix(np.array([[0.0, 1.0], [0.0, 0.0]]))
    with pytest.raises(ValueError, match="symmetric"):
        estimator(n_iter=5).fit(adj)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_callbacks_receive_the_optimizers_diagnostics(estimator, iris_graph):
    adj, _ = iris_graph
    seen = []

    # Single-level, so the run is one sweep of `n_iter` and the fires land on
    # exactly the schedule asserted below.
    kwargs = {"multilevel": False} if estimator is YifanHu else {}
    estimator(
        n_iter=20,
        callbacks=lambda state: seen.append(state),
        callbacks_every_iters=5,
        random_state=0,
        **kwargs,
    ).fit(adj)

    assert len(seen) == 4
    assert [s.iteration for s in seen] == [5, 10, 15, 20]
    assert all(s.diagnostics for s in seen), "the optimizer reported nothing"
    # The ForceAtlas2-specific fields stay empty for these algorithms rather
    # than being filled with something that is not a ForceAtlas2 speed.
    assert all(s.speed is None for s in seen)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_a_callback_can_stop_a_run(estimator, iris_graph):
    adj, _ = iris_graph
    # Single-level, so the iterations the stop leaves behind are the whole
    # count rather than one level's share of it.
    kwargs = {"multilevel": False} if estimator is YifanHu else {}
    embedding = estimator(
        n_iter=100,
        callbacks=lambda state: state.iteration >= 10,
        callbacks_every_iters=5,
        random_state=0,
        **kwargs,
    ).fit(adj)
    assert embedding.optimization_iters_ == 10


def test_yifan_hu_stops_once_it_has_converged(iris_graph):
    """The iteration count is a ceiling, not a schedule."""
    adj, _ = iris_graph
    embedding = YifanHu(
        n_iter=5000, tol=0.5, multilevel=False, random_state=0
    ).fit(adj)
    assert embedding.optimization_iters_ < 5000


class TestOneEmbeddingClass:
    """Every algorithm's layout is the same class with a different name.

    The three subclasses differ only in their pickle sentinel and the name
    verbose output gives them; the resumable-layout behaviour is implemented
    once in :class:`~openGraphVis.base.LayoutEmbedding`.
    """

    LAYOUT_CLASSES = [
        openGraphVis.FA2Layout,
        FRLayout,
        HuLayout,
    ]

    @pytest.mark.parametrize("cls", LAYOUT_CLASSES)
    def test_every_layout_is_a_layout_embedding(self, cls):
        assert issubclass(cls, LayoutEmbedding)
        assert cls.optimize is LayoutEmbedding.optimize

    def test_the_pickle_sentinels_are_distinct(self):
        sentinels = {cls._PICKLE_SENTINEL for cls in self.LAYOUT_CLASSES}
        assert len(sentinels) == len(self.LAYOUT_CLASSES)

    @pytest.mark.parametrize(
        "estimator", [openGraphVis.ForceAtlas2, FruchtermanReingold, YifanHu]
    )
    def test_every_layout_carries_the_same_attributes(self, estimator, iris_graph):
        adj, _ = iris_graph
        kwargs = {"multilevel": False} if estimator is YifanHu else {}
        embedding = estimator(n_iter=10, random_state=0, **kwargs).fit(adj)

        assert embedding.adj.shape == adj.shape
        assert embedding.mass.shape == (adj.shape[0],)
        assert embedding.model.knobs()
        assert embedding.optimizer is not None
        assert embedding.optimization_iters_ == 10


class TestOptimizeOverrides:
    """`optimize()` accepts a parameter of the model, the optimizer or the run.

    Which of the three owns a name is an implementation detail the caller
    should not have to know, so the override is routed by name.
    """

    def test_a_model_parameter_applies_to_the_call_only(self, iris_graph):
        adj, _ = iris_graph
        embedding = FruchtermanReingold(n_iter=10, random_state=0).fit(adj)

        overridden = embedding.optimize(10, repulsion_strength=50.0)
        default = embedding.optimize(10)

        assert not np.allclose(overridden, default)
        # The model is stateless configuration, so the embedding keeps its own.
        assert embedding.model.repulsion_strength != 50.0

    def test_an_optimizer_parameter_sticks(self, iris_graph):
        """An optimizer's parameters are its schedule, so an override is
        written into the live optimizer and stays for later calls."""
        adj, _ = iris_graph
        embedding = FruchtermanReingold(n_iter=10, random_state=0).fit(adj)

        embedding.optimize(1, temperature=10.0, inplace=True)
        assert embedding.optimizer.temperature == 10.0

        # A later call with no override cools from the overridden value, a
        # third of it per iteration over a two-iteration budget.
        temperatures = []
        embedding.optimize(
            2,
            inplace=True,
            callbacks=lambda s: temperatures.append(s.diagnostics["temperature"]),
            callbacks_every_iters=1,
        )
        assert temperatures == pytest.approx([10.0 - 10.0 / 3, 10.0 - 20.0 / 3])

    def test_a_run_parameter_applies_to_the_call_only(self, iris_graph):
        adj, _ = iris_graph
        embedding = FruchtermanReingold(n_iter=10, random_state=0).fit(adj)

        seen = []
        embedding.optimize(
            10,
            callbacks=lambda s: seen.append(s.iteration),
            callbacks_every_iters=5,
        )
        assert seen == [5, 10]
        assert embedding.params["callbacks"] is None

    def test_yifan_hus_spring_length_reaches_both_owners(self, iris_graph):
        """`k` is one quantity the model and the optimizer both hold.

        Routing it to whichever owner is checked first would leave the two
        describing different graphs, so it goes to both.
        """
        adj, _ = iris_graph
        embedding = YifanHu(n_iter=10, random_state=0, multilevel=False).fit(adj)
        assert "k" in embedding.model.knobs()
        assert hasattr(embedding.optimizer, "k")

        embedding.optimize(5, k=0.75, inplace=True)
        assert embedding.optimizer.k == 0.75

    @pytest.mark.parametrize(
        "estimator", [openGraphVis.ForceAtlas2, FruchtermanReingold, YifanHu]
    )
    def test_an_unknown_parameter_names_the_ones_that_exist(
        self, estimator, iris_graph
    ):
        adj, _ = iris_graph
        kwargs = {"multilevel": False} if estimator is YifanHu else {}
        embedding = estimator(n_iter=5, random_state=0, **kwargs).fit(adj)

        with pytest.raises(TypeError, match="Unrecognized optimization parameters"):
            embedding.optimize(5, no_such_parameter=1)

        try:
            embedding.optimize(5, no_such_parameter=1)
        except TypeError as error:
            message = str(error)
        assert "n_jobs" in message and "theta" in message


class TestLinearCoolingRestarts:
    """Every ``optimize`` call runs Fruchterman-Reingold's schedule afresh.

    ``LinearCooling``'s parameters describe the schedule -- a tenth of the
    starting layout's extent, spread evenly over the run -- so a further call
    starts from the layout it is given and cools over its own budget, rather
    than inheriting the temperature an earlier call spent.
    """

    @staticmethod
    def run(layout, n_iter, **overrides):
        """Optimize a copy, returning it and the temperature after each step."""
        seen = []
        result = layout.optimize(
            n_iter,
            callbacks=lambda s: seen.append(s.diagnostics["temperature"]),
            callbacks_every_iters=1,
            **overrides,
        )
        assert len(seen) == n_iter
        return result, seen

    @staticmethod
    def starting_temperature(layout):
        return 0.1 * np.ptp(np.asarray(layout), axis=0).max()

    def test_a_fitted_layout_cools_over_the_new_budget(self, graph):
        adj = graph().adj
        fitted = FruchtermanReingold(n_iter=20, random_state=0).fit(adj)
        assert fitted.optimizer.temperature is None
        assert fitted.optimizer.cooling is None
        start = self.starting_temperature(fitted)

        results = {}
        for n_iter in (1, 2, 50):
            results[n_iter], seen = self.run(fitted, n_iter)
            assert seen[0] == pytest.approx(start - start / (n_iter + 1))
            assert seen[-1] == pytest.approx(start / (n_iter + 1))

        assert not np.allclose(np.asarray(results[1]), np.asarray(results[2]))
        assert not np.allclose(np.asarray(results[2]), np.asarray(results[50]))
        # Fifty iterations cooling from a tenth of the extent travel further
        # than one step at that temperature could.
        moved = np.linalg.norm(
            np.asarray(results[50]) - np.asarray(fitted), axis=1
        )
        assert moved.max() > start

    def test_a_cooling_override_takes_effect(self, graph):
        adj = graph().adj
        fitted = FruchtermanReingold(n_iter=20, random_state=0).fit(adj)
        start = self.starting_temperature(fitted)

        cooled, _ = self.run(fitted, 10)
        held, seen = self.run(fitted, 10, cooling=0.0)

        assert seen == pytest.approx([start] * 10)
        assert not np.allclose(np.asarray(held), np.asarray(cooled))

    def test_splitting_a_run_restarts_the_schedule(self, graph):
        adj = graph().adj
        layout = FruchtermanReingold(random_state=0).prepare_initial(adj)

        whole, _ = self.run(layout, 6)
        first, first_seen = self.run(layout, 3)
        second, second_seen = self.run(first, 3)

        # The second call reheats to a tenth of the extent it starts from.
        restart = self.starting_temperature(first)
        assert second_seen[0] == pytest.approx(restart - restart / 4)
        assert second_seen[0] > first_seen[-1]
        assert not np.allclose(np.asarray(second), np.asarray(whole))


class TestOptimizers:
    def test_the_adaptive_step_grows_only_after_five_good_iterations(self):
        """Hu's update_steplength, checked against the paper's rule."""
        optimizer = AdaptiveStepLength(step_length=1.0, cooling=0.9, k=1.0)

        # Four consecutive falls leave the step alone...
        for energy in (10.0, 9.0, 8.0, 7.0):
            optimizer.update_step_length(energy)
        assert optimizer.step_length == pytest.approx(1.0)

        # ...the fifth grows it.
        optimizer.update_step_length(6.0)
        assert optimizer.step_length == pytest.approx(1.0 / 0.9)

        # A rise shrinks it and resets the counter.
        optimizer.update_step_length(100.0)
        assert optimizer.step_length == pytest.approx(1.0)
        assert optimizer.progress == 0

    def test_geometric_cooling_only_ever_shrinks(self):
        """The refinement schedule must not be able to escape a minimum."""
        optimizer = GeometricCooling(step_length=1.0, cooling=0.9, k=1.0)
        for energy in (10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0):
            optimizer.update_step_length(energy)
        assert optimizer.step_length < 1.0

    def test_cooling_caps_the_step_rather_than_normalising_it(self):
        """The paper's `min(|disp|, t)`, not networkx's normalisation.

        A node whose force is smaller than the temperature moves by its
        force; under normalisation it would move by the temperature instead,
        which keeps settled nodes drifting.
        """
        optimizer = LinearCooling(temperature=1.0, cooling=0.0)
        positions = np.zeros((2, 2))
        forces = np.array([[0.1, 0.0], [10.0, 0.0]])
        optimizer.step(positions, forces)

        np.testing.assert_allclose(positions[0], [0.1, 0.0])  # capped by force
        np.testing.assert_allclose(positions[1], [1.0, 0.0])  # capped by t

    def test_cooling_reaches_zero_at_the_end_of_the_run(self):
        optimizer = LinearCooling(temperature=1.0)
        optimizer.prepare(np.zeros((4, 2)), np.ones(4), n_iter=10)
        for _ in range(10):
            report = optimizer.step(np.zeros((4, 2)), np.zeros((4, 2)))
        assert report["temperature"] == pytest.approx(0.0, abs=0.1)
        # The parameter is the schedule's starting point, not its progress.
        assert optimizer.temperature == 1.0

    def test_linear_cooling_carries_its_progress_through_copies(self):
        """The working temperature is private, but it is still state.

        A copy or a pickle taken midway through a run must continue the run
        from where it was, not from the parameters it was built with.
        """
        optimizer = LinearCooling(temperature=1.0)
        optimizer.prepare(np.zeros((4, 2)), np.ones(4), n_iter=10)
        for _ in range(4):
            optimizer.step(np.zeros((4, 2)), np.zeros((4, 2)))
        expected = optimizer.copy().step(np.zeros((4, 2)), np.zeros((4, 2)))

        restored = pickle.loads(pickle.dumps(optimizer))
        assert restored.step(np.zeros((4, 2)), np.zeros((4, 2))) == expected
        assert expected["temperature"] == pytest.approx(1.0 - 5.0 / 11)

    def test_an_optimizer_round_trips_through_a_pickle(self):
        optimizer = AdaptiveSpeed(speed=3.0, speed_efficiency=0.5)
        restored = pickle.loads(pickle.dumps(optimizer))
        assert restored.speed == 3.0
        assert restored.speed_efficiency == 0.5

    def test_copying_an_optimizer_detaches_its_state(self):
        optimizer = AdaptiveStepLength(step_length=1.0, k=1.0)
        clone = optimizer.copy()
        clone.step_length = 99.0
        assert optimizer.step_length == 1.0
