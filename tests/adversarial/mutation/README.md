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

One pytest subprocess per mutant, a few minutes in total and about 20 with
`--all-failures`. The runner is not named `test_*`, so ordinary collection ignores it.
It exits non-zero if the control run fails or a detectable mutant survives,
and CI runs it on every change to master.

Useful flags:

- `--all-failures` drops `-x`, so the report names every test that catches a
  defect instead of only the first.
- `--show-tests` lists failing test ids rather than their files.
- `--mutants NAME ...` runs a subset. `--targets PATH ...` narrows the suite,
  which is how the second table below was produced.

To reproduce a single mutant by hand:

```bash
OPENGRAPHVIS_MUTANT=gravity_sign_flip .venv/bin/python -m pytest tests/ -x -q \
    --ignore=tests/adversarial -p tests.adversarial.mutation.inject_plugin
```

## How the defect is delivered

The defects are ForceAtlas2's, so calls for any other model, and sampled
repulsion, pass through untouched.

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

`control` is green. Whole suite, `--all-failures`; the count is how many tests
failed in that file.

| mutant | verdict | killed by |
| --- | --- | --- |
| `control` | green | — |
| `lin_log_inside` | killed | `test_equivalence.py` (66), `test_golden.py` (96) |
| `hubs_no_mean` | killed | `test_equivalence.py` (64), `test_golden.py` (96) |
| `strong_gravity_unscaled` | killed | `test_equivalence.py` (64), `test_golden.py` (48) |
| `no_distance_clamp` | killed | `test_api.py` (1), `test_equivalence.py` (36), `test_golden.py` (144) |
| `repulsion_unit_mass` | killed | `test_api.py` (1), `test_bh_convergence.py` (2), `test_delta_bar_delta.py` (1), `test_equivalence.py` (155), `test_golden.py` (288), `test_layouts.py` (2) |
| `bh_coarsened_tree` | killed | `test_bh_convergence.py` (9), `test_golden.py` (144) |
| `gravity_sign_flip` | killed | `test_api.py` (1), `test_correctness.py` (4), `test_equivalence.py` (149), `test_golden.py` (240), `test_layouts.py` (1) |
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

The same mutants against the suite minus `test_equivalence.py` and
`test_golden.py`, the two that compare force fields:

| mutant | verdict | killed by |
| --- | --- | --- |
| `lin_log_inside` | **survived** | — |
| `hubs_no_mean` | **survived** | — |
| `strong_gravity_unscaled` | **survived** | — |
| `no_distance_clamp` | killed | `test_api.py` (1) |
| `repulsion_unit_mass` | killed | `test_api.py` (1), `test_bh_convergence.py` (2), `test_delta_bar_delta.py` (1), `test_layouts.py` (2) |
| `bh_coarsened_tree` | killed | `test_bh_convergence.py` (9) |
| `gravity_sign_flip` | killed | `test_api.py` (1), `test_correctness.py` (4), `test_layouts.py` (1) |

Three of the seven defects are detected by force-field comparison and by
nothing else: no behavioural test observes a consequence of `lin_log`'s
formula, `dissuade_hubs` or `strong_gravity`. That is a defensible design --
the oracle is the specification -- but a weakened tolerance or a dropped
parametrisation there is guarded only by the goldens.

## Adding a mutant

Add a knob to `_forces_impl` in `mutants.py` with its faithful value as the
default, then register `lambda real: _make_update(real, knob=<defect>)` in
`MUTANTS`. Confirm the new mutant actually deviates on some input the suite
could reach — a mutant that is algebraically equivalent to the reference
teaches nothing by surviving.
