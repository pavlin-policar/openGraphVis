# openFA2

A fast, open-source implementation of the **ForceAtlas2** graph-layout
algorithm (Jacomy et al., 2014) with a Rust core and an
[openTSNE](https://github.com/pavlin-policar/openTSNE)-style Python API.

- Exact O(n²) and Barnes–Hut O(n log n) repulsion
- Any embedding dimensionality (`n_components ≥ 1`; Barnes–Hut up to 8)
- Lin-log mode, hub dissuasion, gravity and strong gravity
- Parallel via rayon — results are **bitwise identical for any `n_jobs`**
- Verified against a frozen NumPy reference implementation at ~1e-13

## Usage

```python
import openFA2

embedding = openFA2.ForceAtlas2(n_components=2, n_iter=100).fit(adjacency)

# ...or keep optimizing where fit left off:
embedding = embedding.optimize(n_iter=100)
```

`adjacency` is a symmetric scipy sparse (or dense) matrix — e.g. a KNN graph
from `sklearn.neighbors.kneighbors_graph`. A functional shorthand is also
available:

```python
embedding = openFA2.forceatlas2(adjacency, init="spectral", lin_log=True)
```

Callbacks fire during optimization and can stop it early:

```python
class Snapshot(openFA2.Callback):
    def __call__(self, iteration, embedding):
        print(iteration, embedding.std())

openFA2.ForceAtlas2(callbacks=Snapshot(), callbacks_every_iters=25).fit(adjacency)
```

## Installation

Building from source requires a Rust toolchain
([rustup](https://rustup.rs)) and Python ≥ 3.10:

```bash
pip install .
```

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy scipy scikit-learn pytest maturin

cargo test -p openfa2-core   # Rust unit tests (no Python needed)
maturin develop              # build the extension into the venv
pytest tests/                # full Python suite
```

The pure-NumPy `exact_gradient` in `openFA2/forceatlas2.py` is the frozen
specification of the force model; `tests/test_equivalence.py` holds the Rust
backend to it. See `context/` for architecture documentation.

## License

BSD-3-Clause
