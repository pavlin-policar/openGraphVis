# openFA2

[![Tests](https://github.com/pavlin-policar/openFA2/actions/workflows/test.yml/badge.svg)](https://github.com/pavlin-policar/openFA2/actions/workflows/test.yml)
[![PyPI](https://img.shields.io/pypi/v/openFA2.svg)](https://pypi.org/project/openFA2/)
[![Python versions](https://img.shields.io/pypi/pyversions/openFA2.svg)](https://pypi.org/project/openFA2/)

A fast, open-source implementation of the **ForceAtlas2** graph-layout
algorithm (Jacomy et al., 2014) with a Rust core and an
[openTSNE](https://github.com/pavlin-policar/openTSNE)-style Python API.

- Exact O(n²) and Barnes–Hut O(n log n) repulsion
- Any embedding dimensionality (`n_components ≥ 1`; Barnes–Hut up to 8)
- Lin-log mode, hub dissuasion, gravity and strong gravity
- Parallel via rayon — results are **bitwise identical for any `n_jobs`**
- Verified against a frozen NumPy reference implementation at ~1e-13

## A minimal example

Laying out a KNN graph of the handwritten digits, end to end:

```python
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.neighbors import kneighbors_graph

import openFA2

X, y = load_digits(return_X_y=True)

graph = kneighbors_graph(X, n_neighbors=15, mode="connectivity")
graph = graph.maximum(graph.T)  # ForceAtlas2 expects a symmetric graph

embedding = openFA2.ForceAtlas2(n_iter=500, n_jobs=4, random_state=0).fit(
    graph, initialization="spectral"
)

plt.scatter(*embedding.T, c=y, s=5, cmap="tab10")
plt.show()
```

`fit` returns an `FA2Embedding` — a numpy array that remembers the graph and
the optimizer state, so the layout can be continued:

```python
embedding = embedding.optimize(n_iter=100)
```

## Usage

`adjacency` is a symmetric scipy sparse (or dense) matrix. A functional
shorthand is also available:

```python
embedding = openFA2.forceatlas2(adjacency, initialization="spectral", lin_log=True)
```

Callbacks fire during optimization and can stop it early. Each is handed an
`IterationState` describing the run, and a truthy return stops it:

```python
class Snapshot(openFA2.Callback):
    def __call__(self, state):
        print(state.iteration, state.embedding.std(), state.speed)
        return state.swinging > 10 * state.traction

openFA2.ForceAtlas2(callbacks=Snapshot(), callbacks_every_iters=25).fit(adjacency)
```

## Installation

```bash
pip install openFA2
```

Wheels are published for Linux (x86_64, aarch64), macOS (Apple Silicon and
Intel) and Windows (x64), and cover every Python from 3.10 up. Installing from
source instead requires a Rust toolchain ([rustup](https://rustup.rs)):

```bash
pip install .
```

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

cargo test --workspace       # Rust unit tests (no Python needed)
maturin develop              # build the extension into the venv
pytest tests/                # full Python suite
```

The pure-NumPy `exact_gradient` in `openFA2/forceatlas2.py` is the frozen
specification of the force model; `tests/test_equivalence.py` holds the Rust
backend to it. See [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull
request.

## License

BSD-3-Clause
