# Mutation check

This directory attacks the test suite rather than the code. It substitutes a
deliberately broken update step for the compiled backend and runs the real
suite against it. A mutant the suite fails to notice marks a formula nothing
constrains.

Each defect is one a ForceAtlas2 implementation has plausibly shipped: the
lin-log argument swap, the missing hub compensation, the unscaled strong
gravity, a dropped distance floor, masses lost in the repulsion term, a
distorted Barnes-Hut tree, and a gravity sign flip.

## Running it

```bash
.venv/bin/python tests/adversarial/mutation/run_mutation_check.py
```

One pytest subprocess per mutant, roughly 8 s each and about 70 s in total.
The runner is not named `test_*`, so ordinary collection ignores it.

Useful flags:

- `--all-failures` drops `-x`, so the report names every test that catches a
  defect instead of only the first. Costs nothing here; the suite is fast.
- `--show-tests` lists failing test ids rather than their files.
- `--mutants NAME ...` runs a subset. `--targets PATH ...` narrows the suite,
  which is how the second table below was produced.

To reproduce a single mutant by hand:

```bash
OPENGRAPHVIS_MUTANT=gravity_sign_flip .venv/bin/python -m pytest tests/ -x -q \
    --ignore=tests/adversarial -p tests.adversarial.mutation.inject_plugin
```

## How the defect is delivered

`inject_plugin.py` replaces `openGraphVis._backend.update` and the two extension
entry points it dispatches to, during `pytest_configure` — before any test
module imports the package.

A mutant returns `real_backend(...) + (mutant_forces - faithful_forces)`.
Both force evaluations come from the same code with one knob flipped, so the
difference is exactly the defect and the returned value is the defective one.
Routing through the real backend keeps the extension's argument validation
(which the suite pins separately from the arithmetic), keeps the genuine
Barnes-Hut approximation error, and makes the null mutant bit-identical to an
unpatched run. The `control` entry exists to prove that last property: if it
is not green, no kill is attributable to a defect.

## Results

Baseline, unmutated: **255 passed**. `control` reproduces it exactly.

Whole suite, `--all-failures`; the count is how many tests failed in that file.

| mutant | verdict | killed by |
| --- | --- | --- |
| `control` | green | — |
| `lin_log_inside` | killed | `test_equivalence.py` (66) |
| `hubs_no_mean` | killed | `test_equivalence.py` (64) |
| `strong_gravity_unscaled` | killed | `test_equivalence.py` (64) |
| `no_distance_clamp` | killed | `test_equivalence.py` (36) |
| `repulsion_unit_mass` | killed | `test_bh_convergence.py` (3), `test_equivalence.py` (155) |
| `bh_coarsened_tree` | killed | `test_bh_convergence.py` (8) |
| `gravity_sign_flip` | killed | `test_correctness.py` (4), `test_equivalence.py` (149) |
| `attraction_transposed` | **survived** | — |

Two mutants are worth calling out because they are no-ops on the wrong input
and the suite still caught them. `lin_log_inside` is algebraically identical
to the reference on an unweighted graph — `log1p(1·d) == 1·log1p(d)` — so
catching it required a weighted lin-log case, and the suite has one.
`no_distance_clamp` is invisible unless two nodes come within 0.01 of each
other, which random initialization never produces; the kill came from
`TestNearCoincidentPoints`.

`attraction_transposed` is expected to survive. Reducing over `coefs.T`
changes the result only for an asymmetric adjacency (verified: 3.07 max
deviation asymmetric, exactly 0 symmetric), and `_check_adjacency` rejects
those before the backend sees them. Its survival confirms the symmetric-input
contract the backend documents rather than indicting the suite.

### Where the detection actually lives

The same mutants against the suite minus `test_equivalence.py`:

| mutant | verdict | killed by |
| --- | --- | --- |
| `lin_log_inside` | **survived** | — |
| `hubs_no_mean` | **survived** | — |
| `strong_gravity_unscaled` | **survived** | — |
| `no_distance_clamp` | **survived** | — |
| `repulsion_unit_mass` | killed | `test_bh_convergence.py` (3) |
| `bh_coarsened_tree` | killed | `test_bh_convergence.py` (8) |
| `gravity_sign_flip` | killed | `test_correctness.py` (4) |

Four of the seven defects are detected by oracle comparison and by nothing
else. The behavioural tests pin gravity's direction and the repulsion's mass
weighting, but no test outside `test_equivalence.py` observes any consequence
of `lin_log`, `dissuade_hubs`, `use_strong_gravity` or the distance floor.
That is a defensible design — the oracle is the specification — but it means
those four flags have exactly one line of defence, and a weakened tolerance
or a dropped parametrisation there is unguarded.

## Adding a mutant

Add a knob to `_forces_impl` in `mutants.py` with its faithful value as the
default, then register `lambda real: _make_update(real, knob=<defect>)` in
`MUTANTS`. Confirm the new mutant actually deviates on some input the suite
could reach — a mutant that is algebraically equivalent to the reference
teaches nothing by surviving.
