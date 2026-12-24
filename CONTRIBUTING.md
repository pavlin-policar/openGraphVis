# Contributing to openGraphVis

## Setting up

You need a Rust toolchain 1.88 or newer ([rustup](https://rustup.rs)) and Python ≥ 3.10.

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

The pure-NumPy `exact_forces` in `openGraphVis/forceatlas2.py` defines the force
model. The Rust backend is verified against it, never the reverse:
`tests/test_equivalence.py` holds the two to ~1e-13. Changing `exact_forces`
is a specification change and needs a deliberate decision, not a bug fix.

Two rules follow from this and are not negotiable in a pull request:

- **Never weaken a test to make it pass.** No lowered tolerances, no skips or
  xfails, no searching for a seed that happens to work.
- **No fast-math in the kernels.** No `mul_add`/FMA; parallelism is over
  output rows only. A change of summation order (reassociation) has to be
  justified by a measurement and mirrored bit for bit into the
  runtime-dimension kernels. Oracle equivalence and bitwise determinism across
  `n_jobs` must hold.

Test fixtures use weighted edges and non-uniform masses. A 0/1 adjacency with
`mass = ones` is degenerate and hides formula errors.

## Documentation

Notable user-facing changes go in `CHANGELOG.md` under `Unreleased`.

The Sphinx sources live in `docs/`. Autodoc imports the package, so the
extension has to be built before the docs are:

```bash
pip install -e ".[docs]"
maturin develop
make -C docs html          # build/html/index.html
```

A public class or function reached from `openGraphVis` belongs on a page under
`docs/source/api/`; a new page goes in that directory's `index.rst` toctree.
