"""Bitwise pins on the force fields the kernels produce.

The equivalence suites check the compiled kernels against their NumPy
specifications to a tolerance. This file checks something narrower and
stricter: that the exact bit pattern the kernels produce today is the one
they produced when the goldens were recorded.

That distinction matters whenever the kernels are restructured rather than
respecified. A refactor that keeps every value within 1e-13 of the oracle has
still changed the summation order, and the project treats summation order as
part of the contract -- it fixes the layout every existing caller gets. These
tests fail on a one-ulp move, so a refactor either preserves the arithmetic
exactly or declares that it did not.

A golden is only as reproducible as the fixture it was recorded on, which is
why the graphs in `conftest.py` are built from arithmetic that lands on the
same float on every host. The near-coincident fixture is the sharp case: the
clamped inverse-square repulsion multiplies a displacement of 1e-3 by a
coefficient of 1/1e-4, so the last bit of a coordinate reaches the last bits
of a force of magnitude 1e3.

One file per force model, so that recording a model's goldens for the first
time cannot disturb another's. Regenerate a model deliberately, never to make
a red test green:

    python -m tests.test_golden --regenerate spring
"""

import pathlib

import numpy as np
import pytest

from openGraphVis import _backend

from .conftest import make_decoupled_mass_graph, make_graph, make_near_coincident_graph

DATA = pathlib.Path(__file__).parent / "data"

GRAPH_BUILDERS = {
    "degree_mass": make_graph,
    "decoupled_mass": make_decoupled_mass_graph,
    "near_coincident": make_near_coincident_graph,
}

#: ForceAtlas2 flag combinations, each paired with the knobs it needs to be
#: reachable.
FA2_PARAMS = [
    ("plain", {}),
    ("lin_log", {"lin_log": True}),
    ("dissuade_hubs", {"dissuade_hubs": True}),
    ("strong_gravity", {"strong_gravity": True}),
    ("lin_log_dissuade", {"lin_log": True, "dissuade_hubs": True}),
    ("no_gravity", {"gravity": 0.0}),
]

#: Spring-electrical parameter sets. The model has no flags, so what varies
#: is the balance between the two terms: the published constants of both
#: algorithms, and each term in isolation.
SPRING_PARAMS = [
    ("unit", {"k": 1.0, "repulsion_strength": 1.0}),
    ("fruchterman_reingold", {"k": 0.25, "repulsion_strength": 0.0625}),
    ("yifan_hu", {"k": 1.5, "repulsion_strength": 0.45}),
    ("attraction_only", {"k": 1.7, "repulsion_strength": 0.0}),
    ("repulsion_dominant", {"k": 3.5, "repulsion_strength": 12.25}),
]

MODELS = {
    "fa2": (FA2_PARAMS, {"scaling_ratio": 2.0, "gravity": 1.0}),
    "spring_electrical": (SPRING_PARAMS, {}),
}


def _cases(model):
    """Every (name, graph, knobs) triple the goldens for ``model`` cover.

    Dimensions 1, 2 and 3 take the monomorphised kernels and 5 takes the
    runtime-dimension twin, so both paths are pinned. Barnes-Hut is exercised
    only where it is reachable, which is every dimension up to the cap.
    """
    param_sets, defaults = MODELS[model]
    for graph_name, builder in GRAPH_BUILDERS.items():
        for dim in (1, 2, 3, 5):
            for dtype_name in ("float32", "float64"):
                graph = builder(dim=dim).astype(np.dtype(dtype_name))
                for param_name, params in param_sets:
                    for method in ("exact", "bh"):
                        knobs = {
                            "model": model,
                            "theta": 0.5,
                            "use_bh": method == "bh",
                            "n_jobs": 1,
                            **defaults,
                            **params,
                        }
                        name = (
                            f"{graph_name}/{dim}d/{dtype_name}/{param_name}/{method}"
                        )
                        yield name, graph, knobs


def _path(model):
    return DATA / f"golden_{model}.npz"


def _compute(graph, knobs):
    return _backend.update(graph.adj, graph.embedding, graph.mass, **knobs)


def _load(model):
    path = _path(model)
    if not path.exists():
        pytest.fail(
            f"{path} is missing; regenerate it with "
            f"`python -m tests.test_golden --regenerate {model}`"
        )
    with np.load(path) as data:
        return {name: data[name] for name in data.files}


def regenerate(model):
    DATA.mkdir(parents=True, exist_ok=True)
    recorded = {name: _compute(graph, knobs) for name, graph, knobs in _cases(model)}
    np.savez_compressed(_path(model), **recorded)
    print(f"wrote {len(recorded)} cases to {_path(model)}")


@pytest.fixture(scope="module")
def goldens():
    return {model: _load(model) for model in MODELS}


ALL_CASES = [(model, case) for model in MODELS for case in _cases(model)]
CASE_IDS = [f"{model}/{case[0]}" for model, case in ALL_CASES]


@pytest.mark.parametrize("model,case", ALL_CASES, ids=CASE_IDS)
def test_forces_are_bit_identical_to_the_recorded_field(model, case, goldens):
    name, graph, knobs = case
    golden = goldens[model]
    assert name in golden, f"no golden recorded for {model}/{name}"
    want = golden[name]
    got = _compute(graph, knobs)

    assert got.dtype == want.dtype
    assert got.shape == want.shape
    # Raw bytes rather than ==, which reports -0.0 and 0.0 as equal and any
    # NaN as unequal. Neither is the question being asked here.
    assert got.tobytes() == want.tobytes(), (
        f"{model}/{name}: force field differs from the recorded one; "
        f"largest absolute difference {np.abs(got - want).max():.3e}"
    )


@pytest.mark.parametrize("model", sorted(MODELS))
def test_the_goldens_cover_every_case(model, goldens):
    assert set(goldens[model]) == {name for name, _, _ in _cases(model)}


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 3 and sys.argv[1] == "--regenerate":
        model = sys.argv[2]
        if model not in MODELS:
            raise SystemExit(f"unknown model {model!r}; expected one of {sorted(MODELS)}")
        regenerate(model)
    else:
        print(__doc__)
