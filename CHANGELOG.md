# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

The public API is brought back in line with openTSNE, which has moved on since
openFA2 was modelled on it.

### Added

- `IterationState`, the per-iteration snapshot callbacks now receive. It
  carries the iteration number, copies of the embedding and gradient, the
  adaptive speed and its efficiency, and the graph's swinging and traction.
- `FA2Embedding.optimization_iters_`, the number of iterations an embedding has
  been through, accumulated across consecutive `optimize` calls.
- `ForceAtlas2.prepare_initial`, which builds an unoptimized embedding so the
  optimization can be driven by hand.
- `initialization` as a `ForceAtlas2` constructor parameter; `fit` overrides it
  for a single call.
- `openFA2.sklearn.ForceAtlas2`, a transformer whose `fit_transform` returns a
  plain array and which keeps the full embedding as `embedding_`.
- `initialization.jitter`, for separating exactly coincident points.
- A `target_std` parameter on `initialization.rescale`.

### Changed

- Callbacks are invoked as `callback(state)` rather than
  `callback(iteration, embedding)`. The two-argument form still works and now
  emits a `FutureWarning`.
- `n_jobs` follows the scikit-learn convention throughout: `-1` is every core,
  `-2` every core but one, and so on. Previously anything below `-1` was an
  error.
- `forceatlas2`'s `init` parameter is now `initialization`, matching
  `ForceAtlas2.fit`. The old name still works and emits a `FutureWarning`.
- `initialization.random` takes a node count rather than an adjacency matrix.
- `OptimizationInterrupt` is defined in `openFA2.forceatlas2` and re-exported
  from `openFA2.callbacks`, where it used to live.

### Fixed

- `FA2Embedding` survives pickling. It previously lost the graph, the masses,
  the parameters and the optimizer state, and accessing any of them on a
  restored embedding raised `AttributeError`.
- `n_jobs=0` no longer silently runs on every core. It warns and falls back to
  a single job, as scikit-learn does.

## [0.1.0] - 2026-08-04

First public release.

### Added

- `ForceAtlas2` estimator and the `forceatlas2` functional shorthand, with an
  openTSNE-shaped API: `fit` returns an `FA2Embedding` that can `optimize`
  further.
- Exact O(n²) and Barnes–Hut O(n log n) repulsion, in any number of embedding
  dimensions (Barnes–Hut up to 8).
- Lin-log mode, hub dissuasion, gravity and strong gravity.
- Spectral and random initialization.
- Callbacks that fire during optimization and can stop it early.
- Rust core parallelised with rayon, giving bitwise identical results for any
  `n_jobs`.
- Verification against the frozen NumPy reference implementation at ~1e-13.

[Unreleased]: https://github.com/pavlin-policar/openFA2/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/pavlin-policar/openFA2/releases/tag/v0.1.0
