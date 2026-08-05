"""Bitwise pins on the ForceAtlas2 force field.

The equivalence suite checks the compiled kernels against the NumPy
specification to a tolerance. This file checks something narrower and
stricter: that the exact bit pattern the kernels produce today is the one
they produced when the goldens were recorded.

That distinction matters whenever the kernels are restructured rather than
respecified. A refactor that keeps every value within 1e-13 of the oracle has
still changed the summation order, and the project treats summation order as
part of the contract -- it fixes the layout every existing caller gets. These
tests fail on a one-ulp move, so a refactor either preserves the arithmetic
exactly or declares that it did not.

Regenerate deliberately, never to make a red test green:

    python -m tests.test_golden --regenerate
"""

import pathlib

import numpy as np
import pytest

from openFA2 import _backend

from .conftest import make_decoupled_mass_graph, make_graph, make_near_coincident_graph

GOLDEN = pathlib.Path(__file__).parent / "data" / "golden_fa2.npz"

#: Flag combinations, each paired with the knobs it needs to be reachable.
FLAG_SETS = [
    ("plain", {}),
    ("lin_log", {"lin_log": True}),
    ("dissuade_hubs", {"dissuade_hubs": True}),
    ("strong_gravity", {"strong_gravity": True}),
    ("lin_log_dissuade", {"lin_log": True, "dissuade_hubs": True}),
    ("no_gravity", {"gravity": 0.0}),
]

GRAPH_BUILDERS = {
    "degree_mass": make_graph,
    "decoupled_mass": make_decoupled_mass_graph,
    "near_coincident": make_near_coincident_graph,
}


def _cases():
    """Every (name, graph, knobs) triple the goldens cover.

    Dimensions 1, 2 and 3 take the monomorphised kernels and 5 takes the
    runtime-dimension twin, so both paths are pinned. Barnes-Hut is exercised
    only where it is reachable, which is every dimension up to the cap.
    """
    for graph_name, builder in GRAPH_BUILDERS.items():
        for dim in (1, 2, 3, 5):
            for dtype_name in ("float32", "float64"):
                graph = builder(dim=dim).astype(np.dtype(dtype_name))
                for flag_name, flags in FLAG_SETS:
                    for method in ("exact", "bh"):
                        knobs = {
                            "scaling_ratio": 2.0,
                            "gravity": 1.0,
                            "theta": 0.5,
                            "use_bh": method == "bh",
                            "n_jobs": 1,
                            **flags,
                        }
                        name = f"{graph_name}/{dim}d/{dtype_name}/{flag_name}/{method}"
                        yield name, graph, knobs


def _compute(graph, knobs):
    return _backend.update(graph.adj, graph.embedding, graph.mass, **knobs)


def regenerate():
    GOLDEN.parent.mkdir(parents=True, exist_ok=True)
    recorded = {name: _compute(graph, knobs) for name, graph, knobs in _cases()}
    np.savez_compressed(GOLDEN, **recorded)
    print(f"wrote {len(recorded)} cases to {GOLDEN}")


@pytest.fixture(scope="module")
def golden():
    if not GOLDEN.exists():
        pytest.fail(
            f"{GOLDEN} is missing; regenerate it with "
            f"`python -m tests.test_golden --regenerate`"
        )
    with np.load(GOLDEN) as data:
        return {name: data[name] for name in data.files}


@pytest.mark.parametrize(
    "name,graph,knobs", list(_cases()), ids=[case[0] for case in _cases()]
)
def test_forces_are_bit_identical_to_the_recorded_field(name, graph, knobs, golden):
    assert name in golden, f"no golden recorded for {name}"
    want = golden[name]
    got = _compute(graph, knobs)

    assert got.dtype == want.dtype
    assert got.shape == want.shape
    # Raw bytes rather than ==, which reports -0.0 and 0.0 as equal and any
    # NaN as unequal. Neither is the question being asked here.
    assert got.tobytes() == want.tobytes(), (
        f"{name}: force field differs from the recorded one; "
        f"largest absolute difference {np.abs(got - want).max():.3e}"
    )


def test_the_goldens_cover_every_case(golden):
    assert set(golden) == {name for name, _, _ in _cases()}


if __name__ == "__main__":
    import sys

    if "--regenerate" in sys.argv:
        regenerate()
    else:
        print(__doc__)
