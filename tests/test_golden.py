"""Pins on the force fields the kernels produce.

The equivalence suites check the compiled kernels against their NumPy
specifications, which answers whether the kernels compute the right force
today. This file answers a different question: whether they compute the same
force they computed when the goldens were recorded. A model whose formula
drifts stays self-consistent with a specification that drifted with it, and
silently moves every existing caller's layout; a recorded field is what
notices.

The comparison is to a few units in the last place of the field's own largest
component, not to the bit. Three things below the kernels round differently
between hosts and none is the library's to fix: lin-log attraction reaches
the system `log1p` and Noack's power laws reach `powf`, where macOS, glibc
and MSVC disagree in the last bit, while NumPy's own draws vary the same way,
so the fixture a golden was recorded on is not quite the same float
everywhere either. Measured across Linux, macOS and Windows, the `log1p` and
fixture effects stay under one eps of the field scale; `powf` was measured on
macOS only, and a host that exceeds the bound on the Noack goldens is a
finding to diagnose rather than a reason to raise it.


What that buys and what it costs: a changed force law, a misapplied mass
factor or a mangled Barnes-Hut traversal all move the field far more than
`TOLERANCE_EPS` and still fail here. A one-ulp move does not, so summation
order is no longer pinned by these tests -- a refactor that reassociates a sum
has to be argued on its own terms rather than caught here.

One file per force model, so that recording a model's goldens for the first
time cannot disturb another's. Regenerate a model deliberately, never to make
a red test green:

    python -m tests.test_golden --regenerate spring_electrical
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

#: Noack exponent pairs, as the backend takes them: the energy exponents, one
#: above the force exponents the Python API uses. What varies is the shape of
#: the force law itself, so the set covers the three published members of the
#: family, a repulsion that decays faster than the inverse distance, a pair
#: integral in neither term, and one case where the repulsion dominates.
NOACK_PARAMS = [
    ("linlog", {"a": 1.0, "r": 0.0}),
    ("forceatlas2_exponents", {"a": 2.0, "r": 0.0}),
    ("spring_exponents", {"a": 3.0, "r": 0.0}),
    ("fast_decay", {"a": 1.0, "r": -1.0}),
    ("fractional", {"a": 1.5, "r": -0.5}),
    ("strong_repulsion", {"a": 2.0, "r": 0.0, "repulsion_strength": 9.0}),
]

#: t-FDP parameter sets: SNAP-tFDP's constants, the attraction dominating,
#: and each term alone.
TFDP_PARAMS = [
    ("snap_defaults", {"alpha": 0.1, "beta": 8.0, "repulsion_strength": 3.0}),
    ("strong_attraction", {"alpha": 1.3, "beta": 2.5, "repulsion_strength": 0.4}),
    ("attraction_only", {"alpha": 0.7, "beta": 4.0, "repulsion_strength": 0.0}),
    ("repulsion_only", {"alpha": 0.0, "beta": 8.0, "repulsion_strength": 2.0}),
]

MODELS = {
    "fa2": (FA2_PARAMS, {"scaling_ratio": 2.0, "gravity": 1.0}),
    "spring_electrical": (SPRING_PARAMS, {}),
    "noack": (NOACK_PARAMS, {"repulsion_strength": 1.0}),
    "tfdp": (TFDP_PARAMS, {}),
}

#: How each model's repulsion is computed in its goldens. t-FDP's additive
#: weight has no Barnes-Hut form; its two samplers are pinned instead, which
#: also pins their draws, since a sampled field is a fixed function of its
#: seed and iteration.
METHODS = {
    "fa2": ("exact", "bh"),
    "spring_electrical": ("exact", "bh"),
    "noack": ("exact", "bh"),
    "tfdp": ("exact", "uniform", "projection"),
}


def _method_knobs(method, dim):
    """The backend keywords that select a repulsion method."""
    if method in ("exact", "bh"):
        return {"use_bh": method == "bh"}
    knobs = {"sampler": method, "negative_samples": 3, "seed": 7, "iteration": 2}
    if method == "projection":
        # A direction that is the same float on every host: a square root
        # and a division, both correctly rounded.
        direction = np.arange(1.0, dim + 1.0)
        knobs.update(
            selection_range=9,
            sample_scale=0.6,
            direction=(direction / np.sqrt(np.sum(direction**2))).tolist(),
        )
    return knobs


#: How far a field may sit from its recorded value, in multiples of the
#: dtype's eps times the field's largest component. The worst deviation
#: observed across Linux, macOS and Windows is 0.8; this leaves twenty times
#: that, and stays a hundred times tighter than the 1e-13 the equivalence
#: suites allow against the oracle.
TOLERANCE_EPS = 16


def _cases(model):
    """Every (name, graph, knobs) triple the goldens for ``model`` cover.

    Dimensions 1, 2 and 3 take the monomorphised kernels and 5 takes the
    runtime-dimension twin, so both paths are pinned. Barnes-Hut is exercised
    only where it is reachable, which is every dimension up to the cap, and
    only for the models that have it.
    """
    param_sets, defaults = MODELS[model]
    for graph_name, builder in GRAPH_BUILDERS.items():
        for dim in (1, 2, 3, 5):
            for dtype_name in ("float32", "float64"):
                graph = builder(dim=dim).astype(np.dtype(dtype_name))
                for param_name, params in param_sets:
                    for method in METHODS[model]:
                        knobs = {
                            "model": model,
                            "theta": 0.5,
                            "n_jobs": 1,
                            **_method_knobs(method, dim),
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


def _deviation(got, want):
    """The largest disagreement, as a fraction of the field's own scale.

    A force field spans several orders of magnitude within one array -- the
    near-coincident pairs carry forces a thousand times the rest -- so a
    per-element relative error would be dominated by whichever component
    happens to sit nearest zero. The field is one object and is compared as
    one, against the size of its largest entry.
    """
    diff = np.abs(got.astype(np.float64) - want.astype(np.float64)).max()
    return diff / np.abs(want).max()


@pytest.mark.parametrize("model,case", ALL_CASES, ids=CASE_IDS)
def test_forces_match_the_recorded_field(model, case, goldens):
    name, graph, knobs = case
    golden = goldens[model]
    assert name in golden, f"no golden recorded for {model}/{name}"
    want = golden[name]
    got = _compute(graph, knobs)

    assert got.dtype == want.dtype
    assert got.shape == want.shape
    assert np.isfinite(got).all(), f"{model}/{name}: force field is not finite"

    eps = np.finfo(want.dtype).eps
    deviation = _deviation(got, want)
    assert deviation <= TOLERANCE_EPS * eps, (
        f"{model}/{name}: force field differs from the recorded one by "
        f"{deviation / eps:.2f} eps of its scale, over the {TOLERANCE_EPS} "
        f"allowed"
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
