# openGraphVis

[![Tests](https://github.com/pavlin-policar/openGraphVis/actions/workflows/test.yml/badge.svg)](https://github.com/pavlin-policar/openGraphVis/actions/workflows/test.yml)

Fast, open-source **force-directed graph layout** with a Rust core and an
[openTSNE](https://github.com/pavlin-policar/openTSNE)-style Python API.

| algorithm | | |
| --- | --- | --- |
| **ForceAtlas2** | Jacomy et al., 2014 | `ForceAtlas2` |
| **Fruchterman-Reingold** | 1991 | `FruchtermanReingold`, aka `spring_layout` |
| **Yifan Hu** | 2005 | `YifanHu`, aka `sfdp` |
| **Noack energy model** | 2007 | `Noack`, aka `linlog` |
| **SNAP-tFDP** | Chen et al. | `SnapTFDP`: t-FDP with a sampled repulsion |

- Exact O(n²), Barnes–Hut O(n log n) and sampled O(|E|) repulsion — uniform
  negative sampling, or UMAP 0.6's hard negatives (`SnapTFDP` has no
  Barnes–Hut)
- Multilevel coarsening, with five interchangeable schemes
- Any embedding dimensionality (`n_components ≥ 1`; Barnes–Hut up to 8)
- Force models and optimizers are separable and can be mixed
- `Noack` opens up the two exponents the other three are fixed points of
- One API across all five: shared run parameters, same layout object, same hooks

- Parallel via rayon — results are **bitwise identical for any `n_jobs`**,
  sampled repulsion included
- Every kernel verified against a frozen NumPy specification at ~1e-13

## A minimal example

Laying out a KNN graph of the handwritten digits, end to end:

```python
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.neighbors import kneighbors_graph

import openGraphVis

X, y = load_digits(return_X_y=True)

graph = kneighbors_graph(X, n_neighbors=15, mode="connectivity")
graph = graph.maximum(graph.T)  # openGraphVis lays out undirected graphs

embedding = openGraphVis.ForceAtlas2(n_iter=500, n_jobs=4, random_state=0).fit(
    graph, initialization="spectral"
)

plt.scatter(*embedding.T, c=y, s=5, cmap="tab10")
plt.show()
```

`fit` returns a numpy array that remembers the graph, the force model and the
optimizer's state, so the layout can be continued where it left off:

```python
embedding = embedding.optimize(n_iter=100)
```

`optimize` also takes any parameter of the model, the optimizer or the run,
so a stage can be given its own settings without rebuilding the estimator
(only a whole layout can be optimized, not a slice of one):

```python
embedding = embedding.optimize(n_iter=100, gravity=0.1, n_jobs=-1)
```

To drive the optimization by hand, `prepare_initial` builds the layout
without running any iterations:

```python
layout = openGraphVis.ForceAtlas2(random_state=0).prepare_initial(graph)
layout = layout.optimize(50, inplace=True)   # inspect between stages
```

## Usage

`adjacency` is a symmetric scipy sparse (or dense) matrix. A float32 matrix
is laid out in float32 and any other in float64, except that a single-level
fit started from an array of positions keeps that array's dtype.

### Choosing an algorithm

```python
openGraphVis.ForceAtlas2(n_iter=500).fit(adjacency)          # clustered layouts
openGraphVis.FruchtermanReingold(n_iter=500).fit(adjacency)  # the classic default
openGraphVis.YifanHu(n_iter=200).fit(adjacency)              # meshes, large graphs
openGraphVis.Noack(n_iter=500).fit(adjacency)                # exponents of your own
openGraphVis.SnapTFDP(n_iter=50).fit(adjacency)              # communities, at scale
```

The five differ only in their force law, their step rule and their published
defaults. Everything around those is shared, so anything below works on any
of them — and each has a functional shorthand taking the same keywords:

```python
openGraphVis.forceatlas2(adjacency, initialization="spectral", lin_log=True)
openGraphVis.fruchterman_reingold(adjacency)   # aka spring_layout
openGraphVis.yifan_hu(adjacency)               # aka sfdp
openGraphVis.noack(adjacency, a=0.5, r=-1.5)   # aka linlog at (0, -1)
openGraphVis.snap_tfdp(adjacency)
```

### One family, four algorithms

Noack's energy model is the family the other three are members of. Every
edge pulls with force `w d^a` and every pair of nodes pushes apart with
`g_i g_j d^r` — the gradient of the energy
`sum_E w d^(a+1) / (a+1) - sum_ij g_i g_j d^(r+1) / (r+1)`, reading `d^0 / 0`
as `log d` — and each named algorithm is a choice of the two force exponents,
as Noack's paper names them:

| | `a` | `r` | node weight `g` |
| --- | --- | --- | --- |
| `linlog` | 0 | -1 | weighted degree + 1 |
| `ForceAtlas2` | 1 | -1 | weighted degree + 1 |
| `FruchtermanReingold` | 2 | -1 | uniform |
| `YifanHu` | 2 | -1 | aggregate counts |

All four share `r = -1`; they differ in how hard a long edge pulls. `Noack`
leaves both open, and `hub_repulsion=False` turns off the degree weighting.
Noack's paper writes `g` as the plain degree; `Noack` adds the one
ForceAtlas2 adds, so that an isolated node still repels, and normalises the
weights to a mean of one so that `C` and `k` mean the same thing on every
graph:


```python
openGraphVis.Noack(a=1.0, r=-2.0).fit(adjacency)       # faster-decaying repulsion
openGraphVis.Noack(a=0.0, hub_repulsion=False).fit(adjacency)
```

`Noack`'s repulsion strength is `C k^(a - r)` and its `dist_floor` is
measured in units of `k`, so changing `k` only rescales the layout. `k=1`
makes `C` the strength itself, the convention Noack's paper writes the energy
in, and gives a layout `sqrt(n)` times larger than the default `k = 1/sqrt(n)`.
The fitted layout keeps `k`, so `layout.optimize(n, dist_floor=f)` is in the
same units as `Noack(dist_floor=f)`.

A layout only settles when `a > r`; other exponents run with a warning and
expand or collapse without settling. The price of a runtime exponent is a
power per interaction and no vectorised repulsion, so at the exponents above
the named algorithms are the faster route.


### Sampled repulsion

Repulsion acts between every pair of nodes. Instead of summing it, each node
can draw a few others per edge and be pushed by those alone, each draw
weighted so the pushes average to the full repulsion — UMAP's and
SNAP-tFDP's way of reaching millions of nodes, in O(|E|) per iteration:

```python
openGraphVis.ForceAtlas2(repulsion_method="sampled").fit(adjacency)
openGraphVis.SnapTFDP(repulsion_method=openGraphVis.ProjectionSampler()).fit(adjacency)
```

`"sampled"` draws uniformly and is an unbiased estimate of the exact field.
`ProjectionSampler` is UMAP 0.6's hard-negative mining: it draws from each
node's neighbourhood along a random direction and scales the draws by a
calibrated constant, biased toward the near pairs that matter. Draws are
seeded from `random_state`, and the result is bitwise identical for any
`n_jobs`: each node draws its own negatives from a hash of the seed, the
iteration and the node, and moves only itself.

`SnapTFDP` is built around it: t-FDP's bounded force with SNAP-tFDP's
degree weight `(d_i + d_j) / (2 (|V| - 1))`, which is exactly what uniform
sampling along edges imposes in expectation, stepped by UMAP 0.6's Adam.

### Multilevel coarsening

A large graph started from random positions settles into a tangle that no
amount of further iteration undoes. Coarsening decides the global structure
on a graph small enough to get right, then hands that answer down:

```python
openGraphVis.FruchtermanReingold(multilevel=True).fit(adjacency)
openGraphVis.ForceAtlas2(multilevel=True, coarsening="algebraic").fit(adjacency)
```

`YifanHu` and `Noack` run multilevel by default; `ForceAtlas2` and
`FruchtermanReingold` default to off, since their papers predate the scheme,
and `SnapTFDP` has no multilevel mode.
 On a 20×20 mesh, `YifanHu` recovers a distance correlation of 0.98–0.99 over
ten seeds, where its single-level run manages 0.64–0.98 (median 0.76). Pick the coarsening with `coarsening=`,
one of `"matching"` (the default), `"mivs"`, `"hybrid"` (Yifan Hu's default),
`"algebraic"` or `"landmark"`.

### Models and optimizers

A force model says which way each node should move; an optimizer decides how
far. They are separate objects, every algorithm takes an `optimizer=`, and
any pairing works:

```python
from openGraphVis.optimizers import GeometricCooling, Momentum

openGraphVis.FruchtermanReingold(optimizer=Momentum(learning_rate=0.05)).fit(adjacency)
openGraphVis.ForceAtlas2(optimizer=GeometricCooling(step_length=0.1)).fit(adjacency)
```

Each algorithm defaults to the optimizer it was published with, because the
pairing is usually load-bearing — Yifan Hu's adaptive step length is what
lets his model escape local minima, and ForceAtlas2's speed is tuned against
the magnitudes its own forces produce. Mixing works, but an optimizer's
scale has to suit the model it is driving.

Callbacks fire during optimization and can stop it early. Each is handed an
`IterationState` describing the run, and a truthy return stops it:

```python
class Snapshot(openGraphVis.Callback):
    def __call__(self, state):
        print(state.iteration, state.embedding.std(), state.speed)
        return state.swinging > 10 * state.traction

openGraphVis.ForceAtlas2(callbacks=Snapshot(), callbacks_every_iters=25).fit(adjacency)
```

A multilevel fit fires them every `callbacks_every_iters` iterations of the
whole descent, at whichever levels those fall in, and the layout a callback is
handed is that level's own — above `state.level == 0` it has fewer nodes than
the graph you passed in, so anything indexed by node has to check the level
first. Returning `True` ends the whole run; return `StopSignal.THIS_LEVEL` to
end just the level being watched and descend to the next. Whichever it is,
what comes back is a layout of the graph you passed in, and the levels the run
went through are kept as `layout.hierarchy_`.

### scikit-learn pipelines

`openGraphVis.sklearn` mirrors all five estimators as transformers whose

`fit_transform` returns a plain array, keeping the full layout as
`embedding_`:

```python
from openGraphVis.sklearn import YifanHu

model = YifanHu(n_iter=200)
positions = model.fit_transform(adjacency)  # np.ndarray
model.embedding_                            # the resumable HuLayout
```

## Installation

```bash
pip install openGraphVis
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

Each force model has a pure-NumPy function that is its frozen specification,
and the compiled kernels are verified against it and never the reverse:
`exact_forces` in `openGraphVis/forceatlas2.py` for ForceAtlas2, and
`spring_exact_forces` in `openGraphVis/models.py` for the spring-electrical model
that Fruchterman-Reingold and Yifan Hu share. `tests/test_equivalence.py` and
`tests/test_spring_equivalence.py` hold the Rust backend to them. See
[CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.

## License

BSD-3-Clause
