# Contributing to openFA2

## Setting up

You need a Rust toolchain ([rustup](https://rustup.rs)) and Python ≥ 3.10.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## The two test suites

The Rust core is tested on its own, and the Python API is tested against the
compiled extension. Both must be green.

```bash
cargo test --workspace       # no Python needed
maturin develop              # rebuild the extension after any Rust change
pytest tests/
cargo fmt && cargo clippy --workspace --all-targets -- -D warnings
```

`maturin develop --release` before benchmarking — a debug build of the kernels
is 10–50× slower.

## The frozen specification

The pure-NumPy `exact_gradient` in `openFA2/forceatlas2.py` defines the force
model. The Rust backend is verified against it, never the reverse:
`tests/test_equivalence.py` holds the two to ~1e-13. Changing `exact_gradient`
is a specification change and needs a deliberate decision, not a bug fix.

Two rules follow from this and are not negotiable in a pull request:

- **Never weaken a test to make it pass.** No lowered tolerances, no skips or
  xfails, no searching for a seed that happens to work.
- **No fast-math in the kernels.** No `mul_add`/FMA, no reassociation; inner
  sums run sequentially in ascending index order and parallelism is over
  output rows only. This is what makes oracle equivalence and bitwise
  determinism across `n_jobs` hold.

Test fixtures use weighted edges and non-uniform masses. A 0/1 adjacency with
`mass = ones` is degenerate and hides formula errors.

## Documentation

`context/` holds the architecture documentation. Keep it in sync with the
change — it is written as a description of the system as it currently stands,
not as a changelog. Notable user-facing changes also go in `CHANGELOG.md`
under `Unreleased`.
