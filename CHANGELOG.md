# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-08-04

First public release.

### Added

- `ForceAtlas2` estimator and the `forceatlas2` functional shorthand, with an
  openTSNE-shaped API: `fit` returns an `FA2Embedding` that can `optimize`
  further.
- Exact O(n²) and Barnes–Hut O(n log n) repulsion, in any number of embedding
  dimensions (Barnes–Hut up to 8).
- Lin-log mode, hub dissuasion, gravity and strong gravity.
- Spectral, random and PCA initialization.
- Callbacks that fire during optimization and can stop it early.
- Rust core parallelised with rayon, giving bitwise identical results for any
  `n_jobs`.
- Verification against the frozen NumPy reference implementation at ~1e-13.

[Unreleased]: https://github.com/pavlin-policar/openFA2/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/pavlin-policar/openFA2/releases/tag/v0.1.0
