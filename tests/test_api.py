"""The behaviour of the public API: staging, callbacks, and validation."""

import pickle

import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.base import clone

from openGraphVis import (
    Callback,
    FA2Layout,
    ForceAtlas2,
    FruchtermanReingold,
    IterationState,
    Noack,
    OptimizationInterrupt,
    SnapTFDP,
    StopSignal,
    YifanHu,
    _backend,
    base,
    forceatlas2,
)
from openGraphVis.utils import check_random_state


@pytest.fixture
def adj():
    """A symmetric, weighted, connected graph with non-uniform degrees."""
    rng = np.random.default_rng(0)
    matrix = sp.random(60, 60, density=0.1, random_state=rng, format="csr")
    matrix.data = rng.lognormal(0.0, 1.0, size=matrix.data.shape)
    # A ring keeps the graph connected, so no node is left to gravity alone
    ring = sp.diags([np.ones(59)], [1], shape=(60, 60), format="csr")
    return (matrix + matrix.T + ring + ring.T).tocsr()


#: The estimators that can run multilevel; SNAP-tFDP has no hierarchy.
MULTILEVEL_ESTIMATORS = [ForceAtlas2, FruchtermanReingold, YifanHu, Noack]

#: Every estimator on every path it has.
RUNS = [
    pytest.param(estimator, multilevel, id=f"{estimator.__name__}-ml{multilevel}")
    for estimator in [*MULTILEVEL_ESTIMATORS, SnapTFDP]
    for multilevel in (False, True)
    if not (multilevel and estimator is SnapTFDP)
]


def several_level_graph(n=400, seed=0):
    """A weighted graph large enough to coarsen into several levels."""
    rng = np.random.default_rng(seed)
    matrix = sp.random(n, n, density=4 / n, random_state=rng, format="csr")
    matrix.data = rng.lognormal(0.0, 1.0, size=matrix.data.shape)
    ring = sp.diags([np.ones(n - 1)], [1], shape=(n, n), format="csr")
    return (matrix + matrix.T + ring + ring.T).tocsr()


class RecordingCallback(Callback):
    """Records every invocation and optionally stops at a given iteration."""

    def __init__(self, stop_at=None):
        self.stop_at = stop_at
        self.n_starts = 0
        self.states = []

    def optimization_about_to_start(self):
        self.n_starts += 1

    def __call__(self, state):
        self.states.append(state)
        return self.stop_at is not None and state.iteration >= self.stop_at

    @property
    def iterations(self):
        return [state.iteration for state in self.states]

    @property
    def embeddings(self):
        return [state.embedding for state in self.states]


class TestStagedOptimization:
    def test_not_inplace_leaves_the_original_intact(self, adj):
        embedding = ForceAtlas2(n_iter=20, random_state=0).fit(adj)
        before = np.copy(embedding)

        result = embedding.optimize(20)

        assert result is not embedding
        np.testing.assert_array_equal(embedding, before)
        assert not np.allclose(result, before)

    def test_not_inplace_leaves_the_original_resumable(self, adj):
        embedding = ForceAtlas2(n_iter=20, random_state=0).fit(adj)

        first = embedding.optimize(20)
        second = embedding.optimize(20)

        # Both branches resume from the same optimizer state, so they take the
        # same trajectory
        np.testing.assert_array_equal(first, second)

    def test_inplace_returns_the_same_object(self, adj):
        embedding = ForceAtlas2(n_iter=20, random_state=0).fit(adj)
        before = np.copy(embedding)

        result = embedding.optimize(20, inplace=True)

        assert result is embedding
        assert not np.allclose(result, before)

    def test_staged_run_matches_a_single_run(self, adj):
        single = ForceAtlas2(n_iter=60, random_state=0).fit(adj)
        staged = ForceAtlas2(n_iter=20, random_state=0).fit(adj).optimize(40)

        # The adaptive speed carries across the split, so splitting a run
        # changes nothing about the arithmetic
        np.testing.assert_allclose(np.asarray(staged), np.asarray(single))

    def test_overrides_apply_to_a_single_call(self, adj):
        embedding = ForceAtlas2(n_iter=10, random_state=0).fit(adj)

        overridden = embedding.optimize(10, gravity=50.0)
        default = embedding.optimize(10)

        assert not np.allclose(overridden, default)
        assert embedding.model.gravity == 1.0

    def test_unknown_override_is_rejected(self, adj):
        embedding = ForceAtlas2(n_iter=10, random_state=0).fit(adj)

        with pytest.raises(TypeError, match="learning_rate"):
            embedding.optimize(10, learning_rate=100)

    def test_views_do_not_crash(self, adj):
        embedding = ForceAtlas2(n_iter=10, random_state=0).fit(adj)

        assert isinstance(embedding[:5], FA2Layout)
        assert np.asarray(embedding).shape == embedding.shape
        assert float(embedding.sum()) == pytest.approx(float(np.asarray(embedding).sum()))


class TestReproducibility:
    def test_repeated_fits_agree(self, adj):
        first = ForceAtlas2(n_iter=30, random_state=42, n_jobs=1).fit(adj)
        second = ForceAtlas2(n_iter=30, random_state=42, n_jobs=1).fit(adj)

        np.testing.assert_array_equal(np.asarray(first), np.asarray(second))

    def test_different_seeds_disagree(self, adj):
        first = ForceAtlas2(n_iter=30, random_state=0).fit(adj)
        second = ForceAtlas2(n_iter=30, random_state=1).fit(adj)

        assert not np.allclose(first, second)


class TestCallbacks:
    def test_invoked_on_schedule(self, adj):
        callback = RecordingCallback()
        embedding = ForceAtlas2(
            n_iter=30, callbacks=callback, callbacks_every_iters=10, random_state=0
        ).fit(adj)

        assert callback.n_starts == 1
        assert callback.iterations == [10, 20, 30]
        for recorded in callback.embeddings:
            assert recorded.shape == embedding.shape
        # Each snapshot is taken at its own iteration, so they diverge
        assert not np.allclose(callback.embeddings[0], callback.embeddings[-1])
        np.testing.assert_array_equal(callback.embeddings[-1], np.asarray(embedding))

    def test_counts_iterations_within_each_call(self, adj):
        callback = RecordingCallback()
        embedding = ForceAtlas2(
            n_iter=20, callbacks=callback, callbacks_every_iters=10, random_state=0
        ).fit(adj)
        embedding.optimize(20)

        assert callback.n_starts == 2
        assert callback.iterations == [10, 20, 10, 20]

    def test_truthy_return_stops_optimization(self, adj):
        callback = RecordingCallback(stop_at=20)
        embedding = ForceAtlas2(
            n_iter=100, callbacks=callback, callbacks_every_iters=10, random_state=0
        ).fit(adj)

        assert callback.iterations == [10, 20]
        assert isinstance(embedding, FA2Layout)
        assert np.all(np.isfinite(embedding))

    def test_propagated_interrupt_carries_the_embedding(self, adj):
        embedding = ForceAtlas2(n_iter=10, random_state=0).fit(adj)

        with pytest.raises(OptimizationInterrupt) as info:
            embedding.optimize(
                100,
                propagate_exception=True,
                callbacks=lambda state: state.iteration >= 20,
                callbacks_every_iters=10,
            )

        final = info.value.final_embedding
        assert isinstance(final, FA2Layout)
        assert final.shape == embedding.shape
        # The interrupted embedding is a complete layout and resumes cleanly
        assert np.all(np.isfinite(final))
        assert np.all(np.isfinite(final.optimize(10)))

    def test_interrupted_embedding_is_the_returned_one(self, adj):
        embedding = ForceAtlas2(n_iter=10, random_state=0).fit(adj)

        with pytest.raises(OptimizationInterrupt) as info:
            embedding.optimize(
                100,
                inplace=True,
                propagate_exception=True,
                callbacks=lambda state: True,
                callbacks_every_iters=5,
            )

        assert info.value.final_embedding is embedding

    def test_bare_callable_is_accepted(self, adj):
        seen = []
        ForceAtlas2(
            n_iter=20,
            callbacks=lambda state: seen.append(state.iteration),
            callbacks_every_iters=10,
            random_state=0,
        ).fit(adj)

        assert seen == [10, 20]

    def test_list_of_callbacks_is_accepted(self, adj):
        first, second = RecordingCallback(), RecordingCallback()
        ForceAtlas2(
            n_iter=20,
            callbacks=[first, second],
            callbacks_every_iters=10,
            random_state=0,
        ).fit(adj)

        assert first.iterations == second.iterations == [10, 20]

    def test_every_callback_runs_before_stopping(self, adj):
        stopper = RecordingCallback(stop_at=10)
        observer = RecordingCallback()
        ForceAtlas2(
            n_iter=100,
            callbacks=[stopper, observer],
            callbacks_every_iters=10,
            random_state=0,
        ).fit(adj)

        assert observer.iterations == [10]

    def test_non_callable_is_rejected(self, adj):
        with pytest.raises(ValueError, match="not callable"):
            ForceAtlas2(n_iter=10, callbacks=["not a callback"]).fit(adj)

    @pytest.mark.parametrize("every", [0, -1])
    def test_a_non_positive_interval_is_rejected(self, adj, every):
        with pytest.raises(ValueError, match=rf"callbacks_every_iters.*{every}"):
            ForceAtlas2(
                n_iter=5,
                callbacks=lambda state: None,
                callbacks_every_iters=every,
                random_state=0,
            ).fit(adj)

    def test_a_non_positive_interval_is_rejected_by_optimize(self, adj):
        embedding = ForceAtlas2(n_iter=5, random_state=0).fit(adj)
        with pytest.raises(ValueError, match=r"callbacks_every_iters.*0"):
            embedding.optimize(
                5, callbacks=lambda state: None, callbacks_every_iters=0
            )

    def test_wrong_arity_is_rejected(self, adj):
        with pytest.raises(TypeError, match="IterationState"):
            ForceAtlas2(n_iter=10, callbacks=lambda a, b, c: None).fit(adj)

    def test_var_positional_callable_is_accepted(self, adj):
        seen = []
        ForceAtlas2(
            n_iter=20,
            callbacks=lambda *args: seen.append(args[0].iteration),
            callbacks_every_iters=10,
            random_state=0,
        ).fit(adj)

        assert seen == [10, 20]


class TestStopSignal:
    """The signals mean the same thing wherever a callback returns one.

    A single-level run has one level, so both signals end it; what differs
    is only which of them a multilevel driver would act on.
    """

    @pytest.mark.parametrize(
        "signal", [True, StopSignal.THIS_LEVEL, StopSignal.WHOLE_RUN]
    )
    def test_any_of_them_stops_a_single_level_run(self, adj, signal):
        seen = []

        embedding = ForceAtlas2(
            n_iter=100,
            callbacks=lambda state: seen.append(state.iteration) or signal,
            callbacks_every_iters=10,
            random_state=0,
        ).fit(adj)

        assert seen == [10]
        assert embedding.optimization_iters_ == 10

    def test_the_interrupt_carries_the_signal(self, adj):
        embedding = ForceAtlas2(n_iter=10, random_state=0).fit(adj)

        with pytest.raises(OptimizationInterrupt) as info:
            embedding.optimize(
                100,
                propagate_exception=True,
                callbacks=lambda state: StopSignal.THIS_LEVEL,
                callbacks_every_iters=5,
            )

        assert info.value.signal is StopSignal.THIS_LEVEL

    def test_a_bare_true_is_the_whole_run(self, adj):
        embedding = ForceAtlas2(n_iter=10, random_state=0).fit(adj)

        with pytest.raises(OptimizationInterrupt) as info:
            embedding.optimize(
                100,
                propagate_exception=True,
                callbacks=lambda state: True,
                callbacks_every_iters=5,
            )

        assert info.value.signal is StopSignal.WHOLE_RUN

    def test_falsy_returns_let_the_run_continue(self, adj):
        for falsy in (None, False, 0, ""):
            embedding = ForceAtlas2(
                n_iter=20,
                callbacks=lambda state, value=falsy: value,
                callbacks_every_iters=5,
                random_state=0,
            ).fit(adj)
            assert embedding.optimization_iters_ == 20, falsy

    def test_no_member_reads_as_a_request_to_continue(self):
        """Enum members are truthy by default, so a `CONTINUE` would stop."""
        assert all(bool(member) for member in StopSignal)


class TestIterationState:
    def test_reports_the_state_of_the_run(self, adj):
        callback = RecordingCallback()
        embedding = ForceAtlas2(
            n_iter=20, callbacks=callback, callbacks_every_iters=10, random_state=0
        ).fit(adj)

        state = callback.states[-1]
        assert isinstance(state, IterationState)
        assert state.iteration == 20
        assert state.forces.shape == embedding.shape
        assert np.all(np.isfinite(state.forces))
        assert state.speed > 0
        assert state.speed_efficiency > 0
        assert state.swinging >= 0
        assert state.traction > 0

    def test_the_gradient_is_the_specified_force(self, adj):
        """`state.forces` is what `exact_forces` computes for that step."""
        from openGraphVis.forceatlas2 import exact_forces

        callback = RecordingCallback()
        ForceAtlas2(
            n_iter=1,
            callbacks=callback,
            callbacks_every_iters=1,
            random_state=0,
            scaling_ratio=2.0,
        ).fit(adj)

        state = callback.states[0]
        initial = ForceAtlas2(random_state=0).prepare_initial(adj)
        expected = exact_forces(
            initial.adj, np.asarray(initial), initial.mass, scaling_ratio=2.0
        )

        np.testing.assert_allclose(state.forces, expected, rtol=1e-12, atol=1e-12)

    def test_the_embedding_snapshot_is_detached(self, adj):
        callback = RecordingCallback()
        ForceAtlas2(
            n_iter=30, callbacks=callback, callbacks_every_iters=10, random_state=0
        ).fit(adj)

        # Every snapshot survives the iterations that followed it
        first, last = callback.states[0].embedding, callback.states[-1].embedding
        assert not np.allclose(first, last)
        assert isinstance(first, FA2Layout)

    def test_the_snapshot_carries_the_cumulative_count(self, adj):
        callback = RecordingCallback()
        embedding = ForceAtlas2(
            n_iter=20, callbacks=callback, callbacks_every_iters=10, random_state=0
        ).fit(adj)
        embedding.optimize(20, inplace=True)

        assert callback.iterations == [10, 20, 10, 20]
        assert [s.embedding.optimization_iters_ for s in callback.states] == [
            10,
            20,
            30,
            40,
        ]


class TestLegacyCallbacks:
    def test_two_argument_callable_still_runs(self, adj):
        seen = []

        with pytest.warns(FutureWarning, match="deprecated"):
            ForceAtlas2(
                n_iter=20,
                callbacks=lambda iteration, embedding: seen.append(iteration),
                callbacks_every_iters=10,
                random_state=0,
            ).fit(adj)

        assert seen == [10, 20]

    def test_two_argument_callable_can_still_stop_the_run(self, adj):
        seen = []

        with pytest.warns(FutureWarning):
            ForceAtlas2(
                n_iter=100,
                callbacks=lambda iteration, embedding: seen.append(iteration) or True,
                callbacks_every_iters=10,
                random_state=0,
            ).fit(adj)

        assert seen == [10]

    def test_the_start_hook_survives_the_wrapping(self, adj):
        class Legacy(Callback):
            def __init__(self):
                self.n_starts = 0

            def __call__(self, iteration, embedding):
                return False

        callback = Legacy()
        with pytest.warns(FutureWarning):
            ForceAtlas2(
                n_iter=10, callbacks=callback, callbacks_every_iters=5, random_state=0
            ).fit(adj)

        # `Callback.optimization_about_to_start` is a no-op, so reaching it
        # through the wrapper without raising is the assertion
        assert callback.n_starts == 0


class TestIterationCounter:
    def test_starts_at_zero(self, adj):
        assert ForceAtlas2().prepare_initial(adj).optimization_iters_ == 0

    def test_accumulates_across_calls(self, adj):
        embedding = ForceAtlas2(n_iter=20, random_state=0).fit(adj)
        assert embedding.optimization_iters_ == 20

        embedding.optimize(15, inplace=True)
        assert embedding.optimization_iters_ == 35

    def test_a_copy_resumes_the_count(self, adj):
        embedding = ForceAtlas2(n_iter=20, random_state=0).fit(adj)

        further = embedding.optimize(15)

        assert further.optimization_iters_ == 35
        assert embedding.optimization_iters_ == 20

    def test_an_interrupted_run_counts_what_it_completed(self, adj):
        embedding = ForceAtlas2(n_iter=10, random_state=0).fit(adj)

        embedding.optimize(
            100,
            inplace=True,
            callbacks=lambda state: state.iteration >= 30,
            callbacks_every_iters=10,
        )

        assert embedding.optimization_iters_ == 40


class TestCallbackSchedule:
    """``callbacks_every_iters`` counts the iterations of the whole run.

    The period is taken on ``optimization_iters_``, which runs on across
    ``optimize`` calls and down a hierarchy, so neither a level nor a call
    shorter than the period can hide every firing.
    """

    @pytest.mark.parametrize("estimator", MULTILEVEL_ESTIMATORS)
    def test_levels_shorter_than_the_period_still_fire(self, estimator):
        fired = []
        layout = estimator(
            n_iter=7,
            multilevel=True,
            callbacks=fired.append,
            callbacks_every_iters=10,
            random_state=0,
        ).fit(several_level_graph())

        assert len(layout.hierarchy_) >= 3, "the fixture must coarsen"
        assert layout.optimization_iters_ >= 20
        # One firing per multiple of the period the run passed through.
        assert [s.embedding.optimization_iters_ for s in fired] == list(
            range(10, layout.optimization_iters_ + 1, 10)
        )
        # `iteration` keeps counting within the level.
        assert all(1 <= s.iteration <= 7 for s in fired)

    def test_a_split_run_fires_where_one_call_does(self, adj):
        whole, split = RecordingCallback(), RecordingCallback()

        layout = ForceAtlas2(random_state=0).prepare_initial(adj)
        layout.optimize(30, inplace=True, callbacks=whole, callbacks_every_iters=10)

        parts = ForceAtlas2(random_state=0).prepare_initial(adj)
        for n_iter in (7, 11, 12):
            parts.optimize(
                n_iter, inplace=True, callbacks=split, callbacks_every_iters=10
            )

        assert [s.embedding.optimization_iters_ for s in whole.states] == [10, 20, 30]
        assert [s.embedding.optimization_iters_ for s in split.states] == [10, 20, 30]
        # Each call counts `iteration` from its own start.
        assert whole.iterations == [10, 20, 30]
        assert split.iterations == [3, 2, 12]
        # ForceAtlas2's adaptive speed carries over between calls, so the
        # snapshots are the same layouts, not only the same counts.
        for a, b in zip(whole.embeddings, split.embeddings):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    def test_a_fit_shorter_than_the_period_fires_in_the_next_call(self, adj):
        fired = []
        layout = ForceAtlas2(
            n_iter=30, callbacks=fired.append, callbacks_every_iters=50,
            random_state=0,
        ).fit(adj)
        assert fired == []

        layout.optimize(30, inplace=True)
        assert [s.embedding.optimization_iters_ for s in fired] == [50]
        assert [s.iteration for s in fired] == [20]


class TestPickling:
    def test_round_trip_preserves_the_positions(self, adj):
        embedding = ForceAtlas2(n_iter=20, random_state=0).fit(adj)

        restored = pickle.loads(pickle.dumps(embedding))

        assert isinstance(restored, FA2Layout)
        np.testing.assert_array_equal(np.asarray(restored), np.asarray(embedding))

    def test_round_trip_preserves_the_graph_and_parameters(self, adj):
        embedding = ForceAtlas2(
            n_iter=20, gravity=3.5, lin_log=True, random_state=0
        ).fit(adj)

        restored = pickle.loads(pickle.dumps(embedding))

        np.testing.assert_array_equal(restored.adj.toarray(), embedding.adj.toarray())
        np.testing.assert_array_equal(restored.mass, embedding.mass)
        assert restored.model.knobs() == embedding.model.knobs()
        assert restored.params == embedding.params
        assert restored.optimization_iters_ == 20

    def test_a_restored_embedding_resumes_identically(self, adj):
        embedding = ForceAtlas2(n_iter=20, random_state=0).fit(adj)

        restored = pickle.loads(pickle.dumps(embedding))

        np.testing.assert_array_equal(
            np.asarray(restored.optimize(20)), np.asarray(embedding.optimize(20))
        )

    def test_the_adaptive_speed_survives(self, adj):
        embedding = ForceAtlas2(n_iter=20, random_state=0).fit(adj)

        restored = pickle.loads(pickle.dumps(embedding))

        assert restored.optimizer.speed == embedding.optimizer.speed
        assert (
            restored.optimizer.speed_efficiency
            == embedding.optimizer.speed_efficiency
        )
        np.testing.assert_array_equal(
            restored.optimizer.update, embedding.optimizer.update
        )

    def test_a_future_pickle_version_is_rejected(self, adj):
        embedding = ForceAtlas2(n_iter=5, random_state=0).fit(adj)
        reconstruct, args, state = embedding.__reduce__()
        state[-1]["_version"] = FA2Layout._PICKLE_VERSION + 1

        with pytest.raises(ValueError, match="newer openGraphVis"):
            reconstruct(*args).__setstate__(state)


class TestPrepareInitial:
    def test_runs_no_iterations(self, adj):
        estimator = ForceAtlas2(n_iter=50, random_state=0)

        prepared = estimator.prepare_initial(adj)

        assert isinstance(prepared, FA2Layout)
        assert prepared.optimization_iters_ == 0
        np.testing.assert_array_equal(
            np.asarray(prepared),
            base.resolve_initialization(
                "random", prepared.adj, 2, check_random_state(0), False
            ),
        )

    def test_carries_the_graph_and_masses(self, adj):
        prepared = ForceAtlas2(random_state=0).prepare_initial(adj)

        np.testing.assert_allclose(
            prepared.mass, np.ravel(prepared.adj.sum(axis=0)) + 1
        )
        assert prepared.adj.shape == adj.shape

    def test_optimizing_it_matches_fit(self, adj):
        estimator = ForceAtlas2(n_iter=30, random_state=0)

        staged = estimator.prepare_initial(adj).optimize(30, inplace=True)
        fitted = estimator.fit(adj)

        np.testing.assert_array_equal(np.asarray(staged), np.asarray(fitted))

    def test_honours_an_initialization_override(self, adj):
        estimator = ForceAtlas2(random_state=0)

        assert not np.allclose(
            estimator.prepare_initial(adj, "spectral"),
            estimator.prepare_initial(adj, "random"),
        )


class TestInitializationParameter:
    def test_the_constructor_scheme_is_used_by_fit(self, adj):
        from_constructor = ForceAtlas2(
            n_iter=10, initialization="spectral", random_state=0
        ).fit(adj)
        from_fit = ForceAtlas2(n_iter=10, random_state=0).fit(adj, "spectral")

        np.testing.assert_array_equal(
            np.asarray(from_constructor), np.asarray(from_fit)
        )

    def test_fit_overrides_the_constructor_scheme(self, adj):
        estimator = ForceAtlas2(n_iter=10, initialization="spectral", random_state=0)

        overridden = estimator.fit(adj, "random")
        default = estimator.fit(adj)

        assert not np.allclose(overridden, default)

    def test_it_round_trips_through_get_params(self):
        estimator = ForceAtlas2(initialization="spectral")

        assert estimator.get_params()["initialization"] == "spectral"
        assert clone(estimator).initialization == "spectral"

    @pytest.mark.parametrize("estimator", [ForceAtlas2, FruchtermanReingold, YifanHu])
    def test_a_multilevel_run_uses_the_constructor_scheme(self, estimator):
        """A multilevel run reads `initialization` the way a flat one does.

        It reaches only the coarsest level, and only when nothing was
        coarsened away -- below that the premise of the scheme is that random
        positions are enough. An edgeless graph has nothing to match, so it
        coarsens to a single level and the initialization applies in full.
        """
        edgeless = sp.csr_matrix((10, 10))
        start = np.linspace(-1.0, 1.0, 20).reshape(10, 2)
        settings = {"multilevel": True, "n_iter": 5, "random_state": 0}

        from_constructor = estimator(initialization=start, **settings).fit(edgeless)
        from_fit = estimator(**settings).fit(edgeless, start)
        from_random = estimator(**settings).fit(edgeless, "random")

        np.testing.assert_array_equal(
            np.asarray(from_constructor), np.asarray(from_fit)
        )
        assert not np.allclose(from_constructor, from_random)

    @pytest.mark.parametrize("estimator", [ForceAtlas2, FruchtermanReingold, YifanHu])
    def test_an_array_is_checked_against_n_components(self, estimator):
        """The check fires at fit time, not construction time.

        scikit-learn requires that a constructor only record its arguments,
        so that ``clone`` and ``get_params`` round-trip; validating there
        would also mean each estimator validating separately.
        """
        wrong_width = estimator(n_components=2, initialization=np.zeros((10, 3)))

        with pytest.raises(ValueError, match="n_components"):
            wrong_width.fit(sp.csr_matrix((10, 10)))


class TestDtype:
    """A layout is laid out in its graph's dtype: float32 for a float32
    graph, float64 for any other. The single-level path started from an
    array is the one exception, and keeps the array's dtype."""

    @pytest.mark.parametrize("initialization", ["random", "spectral"])
    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize("estimator,multilevel", RUNS)
    def test_a_named_initialization_follows_the_graph(
        self, adj, estimator, multilevel, dtype, initialization
    ):
        instance = estimator(n_iter=2, random_state=0)
        instance.multilevel = multilevel

        layout = instance.fit(adj.astype(dtype), initialization)

        assert layout.dtype == dtype
        assert layout.adj.dtype == dtype
        assert layout.mass.dtype == dtype
        assert np.all(np.isfinite(layout))

    @pytest.mark.parametrize("estimator,multilevel", RUNS)
    def test_an_integer_graph_is_laid_out_in_float64(self, adj, estimator, multilevel):
        instance = estimator(n_iter=2, random_state=0)
        instance.multilevel = multilevel

        layout = instance.fit((adj > 0).astype(np.int32))

        assert layout.dtype == np.float64
        assert layout.adj.dtype == np.float64

    def test_prepare_initial_follows_the_graph(self, adj):
        prepared = ForceAtlas2(random_state=0).prepare_initial(adj.astype(np.float32))

        assert prepared.dtype == prepared.adj.dtype == prepared.mass.dtype == np.float32

    @pytest.mark.parametrize(
        "graph_dtype,array_dtype", [(np.float64, np.float32), (np.float32, np.float64)]
    )
    def test_a_single_level_fit_keeps_an_arrays_dtype(
        self, adj, graph_dtype, array_dtype
    ):
        start = np.random.default_rng(0).normal(size=(adj.shape[0], 2))

        layout = ForceAtlas2(n_iter=2, multilevel=False, random_state=0).fit(
            adj.astype(graph_dtype), start.astype(array_dtype)
        )

        assert layout.dtype == layout.adj.dtype == array_dtype

    def test_a_multilevel_fit_casts_an_array_to_the_graphs_dtype(self):
        """Every level is laid out in the graph's dtype. An edgeless graph
        coarsens to one level, so the array is what the run starts from."""
        edgeless = sp.csr_matrix((10, 10), dtype=np.float32)
        start = np.linspace(-1.0, 1.0, 20).reshape(10, 2)

        layout = ForceAtlas2(n_iter=2, multilevel=True, random_state=0).fit(
            edgeless, start
        )

        assert layout.dtype == layout.adj.dtype == np.float32


class TestFunctionalWrapperInitialization:
    def test_the_deprecated_init_alias_still_works(self, adj):
        with pytest.warns(FutureWarning, match="renamed to `initialization`"):
            from_alias = forceatlas2(adj, n_iter=10, init="spectral", random_state=0)

        expected = forceatlas2(adj, "spectral", n_iter=10, random_state=0)
        np.testing.assert_array_equal(np.asarray(from_alias), np.asarray(expected))

    def test_the_new_name_does_not_warn(self, adj):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            forceatlas2(adj, initialization="spectral", n_iter=10, random_state=0)


class TestSklearnWrapper:
    def test_fit_transform_returns_a_plain_array(self, adj):
        from openGraphVis.sklearn import ForceAtlas2 as SklearnForceAtlas2

        estimator = SklearnForceAtlas2(n_iter=20, random_state=0)
        positions = estimator.fit_transform(adj)

        assert type(positions) is np.ndarray
        assert positions.shape == (adj.shape[0], 2)
        np.testing.assert_array_equal(
            positions, np.asarray(ForceAtlas2(n_iter=20, random_state=0).fit(adj))
        )

    def test_fit_returns_the_estimator_and_stores_the_embedding(self, adj):
        from openGraphVis.sklearn import ForceAtlas2 as SklearnForceAtlas2

        estimator = SklearnForceAtlas2(n_iter=20, random_state=0)

        assert estimator.fit(adj) is estimator
        assert isinstance(estimator.embedding_, FA2Layout)
        assert estimator.embedding_.optimization_iters_ == 20

    def test_it_clones(self, adj):
        from openGraphVis.sklearn import ForceAtlas2 as SklearnForceAtlas2

        estimator = SklearnForceAtlas2(n_iter=20, gravity=3.0, random_state=0)
        cloned = clone(estimator)

        assert isinstance(cloned, SklearnForceAtlas2)
        assert cloned.get_params() == estimator.get_params()


class TestEstimatorInterface:
    def test_get_params_round_trips(self):
        estimator = ForceAtlas2(gravity=2.5, lin_log=True, n_components=3)
        params = estimator.get_params()

        assert params["gravity"] == 2.5
        assert params["lin_log"] is True
        assert params["n_components"] == 3
        assert ForceAtlas2(**params).get_params() == params

    def test_set_params(self):
        estimator = ForceAtlas2()
        estimator.set_params(gravity=7.0, repulsion_method="bh")

        assert estimator.gravity == 7.0
        assert estimator.repulsion_method == "bh"

    def test_clone(self):
        estimator = ForceAtlas2(
            gravity=2.5, lin_log=True, theta=0.25, jitter_tolerance=0.5
        )
        cloned = clone(estimator)

        assert cloned is not estimator
        assert cloned.get_params() == estimator.get_params()


class TestValidation:
    def test_initialization_components_must_match(self, adj):
        with pytest.raises(ValueError, match="n_components"):
            ForceAtlas2(n_components=2).fit(adj, np.zeros((adj.shape[0], 3)))

    def test_initialization_length_must_match(self, adj):
        with pytest.raises(ValueError, match="nodes"):
            ForceAtlas2().fit(adj, np.zeros((adj.shape[0] + 1, 2)))

    def test_unknown_initialization_scheme(self, adj):
        with pytest.raises(ValueError, match="Unrecognized initialization"):
            ForceAtlas2().fit(adj, "pca")

    def test_asymmetric_adjacency_is_rejected(self, adj):
        asymmetric = adj.tolil()
        asymmetric[0, 3] = asymmetric[3, 0] + 1.0

        with pytest.raises(ValueError, match="symmetric"):
            ForceAtlas2(n_iter=1).fit(asymmetric.tocsr())

    def test_non_square_adjacency_is_rejected(self):
        with pytest.raises(ValueError, match="square"):
            ForceAtlas2(n_iter=1).fit(np.zeros((4, 5)))

    def test_unknown_repulsion_method(self, adj):
        with pytest.raises(ValueError, match="Unrecognized repulsion_method"):
            ForceAtlas2(n_iter=1, repulsion_method="fmm").fit(adj)


class TestNegativeGradientMethod:
    @staticmethod
    def capture_use_bh(monkeypatch):
        """Record the ``use_bh`` flag of every backend call."""
        captured = []
        original = _backend.update

        def spy(adj, embedding, mass, **kwargs):
            captured.append(kwargs["use_bh"])
            return original(adj, embedding, mass, **kwargs)

        monkeypatch.setattr(_backend, "update", spy)
        return captured

    def test_auto_picks_exact_for_small_graphs(self, adj, monkeypatch):
        captured = self.capture_use_bh(monkeypatch)
        ForceAtlas2(n_iter=3, repulsion_method="auto", random_state=0).fit(adj)

        assert captured == [False, False, False]

    def test_explicit_bh_is_honoured(self, adj, monkeypatch):
        captured = self.capture_use_bh(monkeypatch)
        ForceAtlas2(n_iter=3, repulsion_method="bh", random_state=0).fit(adj)

        assert captured == [True, True, True]

    def test_bh_lays_out_a_comparable_embedding(self, adj):
        # The per-step accuracy of the approximation is pinned in
        # test_bh_convergence; here the two only need to agree on the scale of
        # the layout, since the iteration amplifies small differences
        exact = ForceAtlas2(n_iter=20, random_state=0).fit(adj)
        approximate = ForceAtlas2(
            n_iter=20, random_state=0, repulsion_method="bh", theta=0.05
        ).fit(adj)

        assert np.all(np.isfinite(approximate))
        assert np.std(approximate) == pytest.approx(np.std(exact), rel=0.1)


class TestDimensionality:
    @pytest.mark.parametrize("n_components", [1, 2, 3])
    def test_end_to_end(self, adj, n_components):
        embedding = forceatlas2(
            adj, n_components=n_components, n_iter=30, random_state=0
        )

        assert embedding.shape == (adj.shape[0], n_components)
        assert np.all(np.isfinite(embedding))
        assert np.std(embedding) > 0

    def test_barnes_hut_rejects_high_dimensions(self, adj):
        with pytest.raises(ValueError, match="Barnes-Hut"):
            forceatlas2(adj, n_components=9, repulsion_method="bh", n_iter=1)


class TestFunctionalWrapper:
    def test_matches_the_estimator(self, adj):
        from_function = forceatlas2(adj, n_iter=25, gravity=2.0, random_state=7)
        from_estimator = ForceAtlas2(n_iter=25, gravity=2.0, random_state=7).fit(adj)

        np.testing.assert_array_equal(
            np.asarray(from_function), np.asarray(from_estimator)
        )

    def test_accepts_an_initialization_scheme(self, adj):
        embedding = forceatlas2(adj, "spectral", n_iter=10)

        assert embedding.shape == (adj.shape[0], 2)
        assert np.all(np.isfinite(embedding))

    def test_returns_an_optimizable_embedding(self, adj):
        embedding = forceatlas2(adj, n_iter=10, random_state=0)

        assert isinstance(embedding, FA2Layout)
        assert isinstance(embedding.optimize(10), FA2Layout)
