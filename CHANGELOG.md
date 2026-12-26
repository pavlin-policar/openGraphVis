# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

openGraphVis becomes a library of force-directed layout algorithms rather than one
algorithm. ForceAtlas2 is joined by Fruchterman-Reingold, Yifan Hu,
Noack's energy model and SNAP-tFDP, the first four sharing the Barnes–Hut
core, and a force model is now separable from the optimizer that drives it.
Every model's repulsion can also be estimated by negative sampling, in
`O(|E|)`, without giving up bitwise determinism across threads.


The public API is also brought back in line with openTSNE, which has moved on
since openGraphVis was modelled on it.

### Added

- **Fruchterman-Reingold** (1991), the algorithm `networkx.spring_layout`
  implements, as `FruchtermanReingold` / `fruchterman_reingold`, with
  `spring_layout` as an alias. Defaults follow the paper: `k = C sqrt(area/n)`
  at `C = 1`, and a step that caps a node's movement at the temperature.
- **Yifan Hu** (2005), what Graphviz and graph-tool call `sfdp`, as `YifanHu` /
  `yifan_hu`, with `sfdp` as an alias. Runs multilevel by default, with
  `C = 0.2` and `tol = 0.01` from the paper.
- **Noack's `(a, r)` energy model** (2007), as `Noack` / `noack`, with `linlog`
  pinning the `(0, -1)` member. The family the other three algorithms are
  points in: `a` and `r` are the force exponents, so an edge pulls with force
  `w d^a` and two nodes push apart with `g_i g_j d^r`, as in Noack's paper.
  ForceAtlas2 is `(1, -1)`, Fruchterman-Reingold and Yifan Hu are `(2, -1)`,
  and `Noack` reaches everything between and outside. `hub_repulsion`
  chooses between degree-weighted and uniform `g`. A layout only settles when
  `a > r`; `NoackModel` warns about any other pair wherever a model is built,
  including a per-call override through `optimize`, and runs it, so the
  layout expands or collapses without settling. Runs multilevel by default. The
  repulsion strength is `C k^(a - r)`, so a layout's size tracks `k`; `k=1`
  makes `C` the strength itself, as Noack's paper writes it. `dist_floor`
  sets, in units of `k`, the distance below which a pair's force stops
  growing, must be positive, and means the same on the estimator and in
  `optimize`, since the layout's `NoackModel` carries `k`; the other algorithms
  keep an absolute floor of 0.01, but below `r = -1` the floor sets how hard
  the densest regions push back, so here it is a parameter, and measuring it
  in `k` keeps a change of `k` an exact rescaling of the layout. Its paper
  specifies no step rule, so it defaults to `DeltaBarDelta`: across the
  family it is the only optimizer in the package that stays stable where
  ForceAtlas2's diverges (`a = 2`) and comes to rest where any fixed rate
  keeps oscillating (`a = 0`). It runs every iteration it is given rather
  than stopping early, so a fit takes about twice as long as one under a
  rule that stops early would.

- **Multilevel coarsening** (`openGraphVis.multilevel`), which lays out a coarsened

  graph and refines downwards. On a 20×20 mesh Yifan Hu recovers a
  distance correlation of 0.98–0.99 over ten seeds, against 0.64–0.98
  (median 0.76) single-level.
- **Five coarsening schemes** (`openGraphVis.coarsening`): heavy-edge `matching`
  (the default), `mivs`, Hu's `hybrid` of the two, plus `algebraic`, which
  matches on random-walk affinity rather than edge weight, and `landmark`,
  which grows Voronoi cells around nodes chosen on the walk's stationary
  measure.
- **Composable optimizers** (`openGraphVis.optimizers`). A force model produces
  the `(n, d)` net force on every node and an optimizer turns it into
  movement, the way a torch optimizer consumes `.grad`. `AdaptiveSpeed`
  (ForceAtlas2), `LinearCooling`
  (Fruchterman-Reingold), `AdaptiveStepLength` and `GeometricCooling` (Yifan
  Hu), `Momentum`, and `DeltaBarDelta` -- openTSNE's per-coordinate-gain
  rule with a step cap, ending in a phase of decaying rate -- are
  interchangeable; every algorithm defaults to the optimizer it was
  published with, and any of them accepts another via `optimizer=`.
- **Force models** (`openGraphVis.models`) as objects, with
  `spring_exact_forces` the frozen NumPy specification of the
  spring-electrical model, alongside `exact_forces` for ForceAtlas2.
- `IterationState.diagnostics`, carrying whatever the driving optimizer
  reports each iteration. The ForceAtlas2-specific `speed`,
  `speed_efficiency`, `swinging` and `traction` fields remain and are `None`
  under any other optimizer.
- `initialization.jitter` takes `absolute_scale`, for layouts with no spread
  to take a fraction of.
- `ForceModel.with_overrides`, which copies a model with some of its
  parameters replaced.
- **`layout.hierarchy_`**, the levels a multilevel fit went through, as a
  `multilevel.Hierarchy` of `multilevel.Level` objects indexed finest-first.
  Each level carries its graph, the layout it finished on, how many
  iterations it took and what ended it, so the coarse layouts where a run's
  global structure was actually decided can be inspected, plotted or
  optimized further rather than being discarded. Coarsening is geometric, so
  keeping them costs about what one more copy of the graph and its layout
  do, whatever the depth of the hierarchy.
- `callbacks.StopSignal`, which says how much of a multilevel run a callback
  wants stopped: `THIS_LEVEL` ends the current level and descends to the
  next, `WHOLE_RUN` ends the run. Returning plain `True` is `WHOLE_RUN`.
- `IterationState.level`, `n_levels` and `hierarchy`, which say where in a
  multilevel run an iteration sits. `level` numbers the finest graph -- the
  one the caller passed in -- as 0, so `state.level == 0` identifies it in
  single-level and multilevel runs alike.

- `IterationState`, the per-iteration snapshot callbacks now receive. It
  carries the iteration number, copies of the layout and the forces, the
  adaptive speed and its efficiency, and the graph's swinging and traction.
- `FA2Layout.optimization_iters_`, the number of iterations an embedding has
  been through, accumulated across consecutive `optimize` calls.
- `ForceAtlas2.prepare_initial`, which builds an unoptimized embedding so the
  optimization can be driven by hand.
- `initialization` as a `ForceAtlas2` constructor parameter; `fit` overrides it
  for a single call.
- `openGraphVis.sklearn.ForceAtlas2`, a transformer whose `fit_transform` returns a
  plain array and which keeps the full embedding as `embedding_`, joined by
  `FruchtermanReingold` and `YifanHu` transformers.
- `initialization.jitter`, for separating exactly coincident points.
- A `target_std` parameter on `initialization.rescale`.
- `openGraphVis.base`, holding `LayoutEstimator` -- the base every algorithm
  subclasses -- alongside `LayoutEmbedding` and the `run_layout` loop. An
  algorithm is now a force model, an optimizer and a set of published
  defaults; validation, initialization, the exact-versus-Barnes-Hut
  decision, `fit`, `prepare_initial` and the multilevel hooks all come from
  the base.
- `optimizer=` on `ForceAtlas2`, which alone among the published algorithms
  did not accept one, though `openGraphVis.optimizers` documents
  `ForceAtlas2(optimizer=Momentum(...))` as its example. A user-supplied
  optimizer is also honoured when refining a multilevel level, where every
  algorithm previously substituted geometric cooling without saying so.
- `multilevel` and `coarsening` are reachable through `forceatlas2()`, which
  spelled out every keyword and had fallen behind its estimator. Every
  functional wrapper now passes `**kwargs` through.
- **Sphinx documentation** in `docs/`, covering installation and the full API:
  the four algorithms, the shared base, force models, optimizers, multilevel
  coarsening, initialization, callbacks and the scikit-learn transformers. A
  `docs` extra installs what building it needs.

- **A user guide**: usage, the five coarsening schemes and what each does to a
  graph, animating a run, advanced use, and benchmarks. `docs/scripts/`
  regenerates every figure and number; nothing is measured during a build.
- **SNAP-tFDP** (Chen et al.), as `SnapTFDP` / `snap_tfdp`: t-FDP's bounded
  force (Zhong et al. 2023) with the linearly normalised degree weight
  `(d_i + d_j) / (2 (|V| - 1))` on its repulsion, which a sampled repulsion
  estimates in `O(|E|)`. Defaults are the paper's: `alpha = 0.1`, `beta = 8`,
  `k = 3` negatives per edge, 50 iterations, no multilevel. Three things
  differ from the paper's code, all so that a layout is bitwise identical
  for any `n_jobs`: each node draws its own negatives and moves only itself,
  recovering the pushed-back half by drawing in proportion to degree, which
  gives the paper's expected force exactly; an iteration's forces are summed
  before they are applied; and summed forces are stepped by `Adam` rather
  than the paper's decaying step size, which on summed forces either throws
  hubs out of the layout or, damped by degree, falls far behind.
- **`TFDPModel`** and its frozen NumPy specification `tfdp_exact_forces`,
  with its golden file `golden_tfdp.npz` (288 fields, sampled ones
  included). The repulsion weight is a sum of two masses, which has no
  Barnes-Hut form, so the model offers exact and sampled repulsion only.
- **Negative sampling** (`openGraphVis.sampling`) as a third way to compute
  any model's repulsion: `repulsion_method="sampled"` on every estimator,
  or `sampler=` on every model. `UniformSampler` draws over the whole graph,
  uniformly or by mass in the share each model's repulsion asks for, and
  weights each draw by its inverse probability, so it is an unbiased
  estimate of the model's exact field. `ProjectionSampler` is UMAP 0.6's
  hard-negative mining: draws come from a window around each node along a
  fresh random direction, weighted by a constant UMAP calibrates against
  uniform draws during the first half of a run. Each draw is a hash of
  `(seed, iteration, node, draw)`, so forces are bitwise identical for any
  `n_jobs` and a layout optimized in stages draws exactly what one run
  does. `sampled_repulsion` transcribes the kernel, draws included, in NumPy.
- **`optimizers.Adam`**, with UMAP 0.6's learning-rate schedule: the step
  rule for forces summed from negative samples, whose size grows with a
  node's degree.
- `ForceModel.prepare`, called before every run, and `iteration` /
  `run_iteration` arguments to `ForceModel.forces`, which seed a sampled
  repulsion and drive an adaptive one.
- `openGraphVis.sklearn.SnapTFDP`, and `openGraphVis.sklearn.Noack` in the
  API reference, where it was missing.

### Changed

- `base.resolve_repulsion_method` returns the method's name -- `"exact"`,
  `"bh"` or `"sampled"` -- rather than a `use_bh` flag, and
  `LayoutEstimator._use_bh` is replaced by `_repulsion`, which also hands
  the model a sampler seeded from `random_state`.
- In the Rust core, the per-pair half of `RepulsionLaw` is split out as
  `PairLaw`, which the exact and sampled kernels take, so that a law with
  no Barnes-Hut form can still be summed exactly. `ForceParams` carries an
  optional `sampling`. No existing force field moves: every golden is
  unchanged.

- **The package is renamed `openGraphVis`.** `openFA2` named the one algorithm
  it started as and no longer describes a library holding three. Imports
  become `import openGraphVis`, the crates are `opengraphvis-core` and
  `opengraphvis-py`, and the compiled extension is `openGraphVis._core`
  rather than `openFA2._libfa2`. Names belonging to the *algorithm* rather
  than the package are untouched: `ForceAtlas2`, `FA2Layout`,
  `forceatlas2()` and the `"fa2"` backend model all still say FA2, because
  ForceAtlas2 is still one of the algorithms.
- Callbacks are invoked as `callback(state)` rather than
  `callback(iteration, embedding)`. The two-argument form still works and now
  emits a `FutureWarning`.
- `n_jobs` follows the scikit-learn convention throughout: `-1` is every core,
  `-2` every core but one, and so on. Previously anything below `-1` was an
  error.
- `forceatlas2`'s `init` parameter is now `initialization`, matching
  `ForceAtlas2.fit`. The old name still works and emits a `FutureWarning`.
- `initialization.random` takes a node count rather than an adjacency matrix.
- **The library speaks of forces rather than gradients.** Nothing here
  descends the gradient of a stated energy; every kernel sums attraction and
  repulsion. `ForceModel.gradient` is `forces`, `exact_gradient` is
  `exact_forces`, `spring_exact_gradient` is `spring_exact_forces`,
  `IterationState.gradient` is `forces`, and the Rust core's `gradient`
  module is `update` with `Fa2Error` becoming `LayoutError`.
- **Names that meant one thing had one spelling per algorithm, and now have
  one.** `ForceAtlas2.use_strong_gravity` is `strong_gravity`, matching the
  model and what `optimize()` already accepted; `YifanHu.K` is `k`, matching
  Fruchterman-Reingold's name for the same spring length; `FA2Embedding` is
  `FA2Layout`, matching `FRLayout` and `HuLayout`. No aliases: the rename of
  the package itself already breaks every 0.1.0 import.
- `IterationState`, `OptimizationInterrupt` and the callback adaptation live
  in `openGraphVis.callbacks` rather than `openGraphVis.forceatlas2`, which
  the generic driver had been importing from in order to run any algorithm.
- `optimization_iters_` after a multilevel run is the number of iterations
  actually spent across every level, where it was previously the per-level
  budget regardless of the depth of the hierarchy or of early convergence.
- `multilevel.build_hierarchy` returns a `Hierarchy` of `Level` objects
  rather than a list of `(adj, weights, coarsening)` triples. The levels were
  already this data; naming it is what lets the run write its results back
  onto them.
- `LayoutEmbedding` pickles are at version 3, carrying `hierarchy_`. A
  pickle written by an earlier version raises rather than restoring a layout
  with the attribute missing.
- `verbose` reports the same things for every algorithm -- the estimator
  banner, the per-run timer, the per-iteration diagnostics -- and a
  multilevel run reports each level rather than printing the hierarchy and
  then falling silent.
- `gradient_descent` is removed. It had become an adapter around
  `base.run_layout` with no counterpart in the other two algorithms.
- `OptimizerState` is now an alias for `optimizers.AdaptiveSpeed`. ForceAtlas2's
  optimizer and its resumable state are the same object, so they are one class.
- Every algorithm's layout is a `LayoutEmbedding`; `FA2Layout` is one of
  three thin subclasses of it and no longer a class of its own. An embedding
  now carries its force model and optimizer as `model` and `optimizer`, where
  ForceAtlas2 layouts previously carried `gradient_descent_params` and
  `optimizer_state`. `optimize()` is unchanged in behaviour and produces
  bit-identical layouts.
- `optimize()` accepts a parameter of the model, the optimizer or the run,
  routed by name, where it previously took only the parameters its algorithm's
  driver was called with. A model override applies to that call; an
  optimizer override persists, since an optimizer's parameters are part of a
  schedule it is midway through. `repulsion_method`, `negative_samples` and
  `C` are taken as the estimators take them, the repulsion strength follows an
  override of `C`, `k`, `a` or `r`, and an optimizer's working state is not a
  parameter. Other overrides now use the model's names:
  `strong_gravity` rather than `use_strong_gravity`.
- **`negative_gradient_method` is now `repulsion_method`.** The old name came
  from openTSNE, where the repulsion really is t-SNE's negative gradient; here
  it only ever selected how the repulsive force is computed. No alias: the
  parameter has not appeared in a published release.
- **`repulsion_method="auto"` approximates above 1 000 nodes rather than
  10 000**, which is where the measurement puts the crossover. The exact
  kernel and the tree cross at roughly 400 nodes on one thread and 700 on all
  of them, and by 10 000 nodes the exact kernel is 10-15x slower; the old
  threshold cost a multilevel run most of its speed, since every intermediate
  level fell below it. Layouts of graphs between 1 000 and 10 000 nodes now
  differ, being approximate where they were exact. Pass
  `repulsion_method="exact"` for the old behaviour.
- **`auto` no longer raises above eight components**, where the Barnes-Hut
  tree runs out of children per cell; it falls back to the exact kernel.
  Asking for `"bh"` explicitly still raises. Fruchterman-Reingold and Yifan Hu
  already behaved this way and ForceAtlas2 did not.
- **The default coarsening scheme is `matching` rather than Hu's `hybrid`.**
  `hybrid` redoes any level where matching underperforms with `mivs`, and
  `mivs` is the one scheme that genuinely plateaus, so the fallback buys one
  good level and forfeits the rest of the hierarchy. Under the windowed
  stopping rule `matching` coarsens 7-10x further on every SNAP graph
  measured: `com-dblp.ungraph` reaches 0.97% of its nodes against `hybrid`'s
  9.90%, `cit-Patents` 0.34% against 2.37%, `com-lj` 1.45% against 9.50%.
  Pass `coarsening="hybrid"` for the old behaviour.
- **Coarsening keeps going until the graph stops shrinking over a window of
  three levels**, rather than stopping at the first level to fall below the
  reduction threshold. Collapsing an edge clears it, so a node whose only edge
  went to its partner is isolated in the coarse graph and never matches again;
  on a graph with a heavy degree-1 tail the per-level ratio creeps upwards
  while the scheme is still making progress. On `com-dblp.ungraph` the
  coarsest level goes from 15% of the nodes to 0.97% under `matching` and
  0.22% under `algebraic`.
- `IterationState.speed`, `speed_efficiency`, `swinging` and `traction` read
  out of `diagnostics` rather than being separate fields. They still return
  `None` under an optimizer that does not report them.
- Both specifications are now pinned against a naive loop transcription of
  their force law in every dimension, so a mistake shared by a specification
  and its kernel can no longer pass, and the spring-electrical force field is
  recorded and pinned alongside ForceAtlas2's.
- The Rust kernels are parameterised by a force law rather than hardcoding
  ForceAtlas2's, so a model reuses the Barnes–Hut tree, its blocked descent and
  its vector summation. The ForceAtlas2 force field is bit-for-bit unchanged
  and every kernel measures within 0.4% of the previous build.
- `initialization.spectral` warns with a `UserWarning` when the graph has more
  than one connected component. The leading eigenspace is spanned by the
  component indicators there, so every node in a component receives the same
  coordinates and the scheme separates nothing within one. The warning names
  `initialization="random"` as the alternative.
- `initialization.rescale` raises `ValueError` on a constant first column
  rather than dividing by its zero spread, which returned an infinity or a
  number orders of magnitude off scale. Neither is a starting layout.
- `n_iter` must be an integer of at least 1, in every estimator and in
  `LayoutEmbedding.optimize`; anything else raises `ValueError` naming it.
  Zero or a negative count used to return the initialization as if it were a
  finished layout.
- **Barnes-Hut stores only the cells that hold points.** Every split used to
  store all `2^d` children, empty ones included. A step now takes far less
  memory in high dimensions (1.6 GB to under 50 MB for 100 000 uniform points
  in eight) and less time there. The forces are bit-identical.

### Fixed

- **A resumed layout carries on from where it stopped.** A further `optimize`
  no longer throws a fitted Noack layout apart, stops a converged Yifan Hu
  layout after one iteration, or starts a multilevel fit's optimizer from
  nothing.
- A `optimizer=` object that had been run before no longer carries its state
  into a fit, and an unset `k` or `tol` on it comes from the estimator.
- `copy()` and `copy.deepcopy` of a layout no longer share its optimizer and
  model with the original.
- A permuted or sliced layout can no longer be optimized against the full
  graph; `optimize` raises `ValueError`. Reducing a layout returns a number,
  and a layout converted with `astype` can be optimized.
- **Barnes-Hut counted distinct points as one.** Points closer together than
  a Morton key resolves -- `64/d` bits per axis -- shared a leaf that was
  summed as a single body, each point's own mass included. Clusters in five or
  more dimensions, and any layout with a far outlier in two or three, got
  wrong forces at every `theta`, 0 included. Such cells are now keyed again
  over their own points, so only coincident points share a leaf. Layouts that
  never ran out of key bits are unchanged; the others are slower to compute.
- **Callbacks never fired during a multilevel fit**, and a callback asking to
  stop one was ignored outright. The per-level runs were driven without them,
  so a fit was invisible from the outside however often the callbacks were
  scheduled, and a run asked to stop on its first iteration went on to spend
  its entire budget. This affected `YifanHu` by default, which is multilevel
  out of the box, and the other two under `multilevel=True`. Callbacks now
  fire at every level, and a stop is honoured wherever it is asked for.

  Three things follow from a run being a hierarchy rather than one loop.
  `state.iteration` counts within the level, as it already counted within an
  `optimize` call, and `state.embedding.optimization_iters_` is the counter
  that runs on down the hierarchy. `callbacks_every_iters` is scheduled on
  that accumulated counter, so callbacks fire every that many iterations of
  the whole descent, even where each level is shorter than the period. `optimization_about_to_start` fires once for
  the whole descent rather than once per level, so a callback that clears its
  history there keeps the whole run rather than the finest level. And a stop
  on a coarse level prolongates the layout down to the graph the caller
  passed in before returning it -- a layout of a coarse graph has the wrong
  number of points to be an answer -- so what comes back is always complete,
  separated by the usual jitter, and can be optimized further.
- `FA2Layout` survives pickling. It previously lost the graph, the masses,
  the parameters and the optimizer state, and accessing any of them on a
  restored embedding raised `AttributeError`.
- `n_jobs=0` no longer silently runs on every core. It warns and falls back to
  a single job, as scikit-learn does.
- **ForceAtlas2 failed on its first iteration above three dimensions.** Its
  default step rule, `AdaptiveSpeed`, computes its swing and traction terms
  in a kernel that only accepted 1, 2 or 3 components, so
  `ForceAtlas2(n_components=4)` raised a `ValueError` before moving a node.
  Every `n_components >= 1` now runs; 1–3 keep their dedicated kernels and
  produce the same bits as before.
- **`callbacks_every_iters=0` raised `ZeroDivisionError`** from inside the
  iteration loop, and a negative value was silently treated as its absolute
  value. Anything but an integer of at least 1 is now a `ValueError` naming
  the parameter, from `fit` and `optimize` alike.
- **`callbacks_every_iters` restarted at every `optimize` call.** The period
  was counted within the call, so a run of fewer iterations than the period
  never invoked its callbacks, and splitting a run across calls moved where
  they fired. It is now counted on the layout's accumulated
  `optimization_iters_`: a run split across calls fires at the same points as
  one call. `state.iteration` still counts within the call.
- **A single-level fit of a `float32` graph ran in `float64`** whenever the
  initialization was `"random"`, copying the whole graph to do it, where a
  multilevel fit already kept `float32`. A named initialization now follows
  the graph: `float32` for a `float32` graph, `float64` for any other. A
  single-level fit started from an array still runs in the array's dtype.
- `initialization.jitter` added nothing at all when every point of a layout
  coincided, because it scaled its noise by the spread of the first component.
  That is the case it exists for; pass `absolute_scale` for it.
- **Fruchterman-Reingold and Yifan Hu accepted NaN and negative edge
  weights**, which only ForceAtlas2 rejected. A negative weight turns
  attraction repulsive, drives the adaptive speed into the square root of a
  negative swing, and gives Yifan Hu's step length a negative energy to
  compare against.
- **A `float32` initialization was silently upcast to `float64`** by
  Fruchterman-Reingold and Yifan Hu, where ForceAtlas2 preserved it. Passing
  float32 coordinates is how a caller asks for a float32 run, which on a
  large graph is half the memory and roughly twice the kernel throughput. An
  integer initialization is now coerced to `float64` rather than reaching the
  kernel and failing there with a message that never mentions
  `initialization`.
- **A multilevel run ignored the estimator's own `initialization`**,
  honouring only the argument passed to `fit`. It applies where the graph
  did not coarsen; below that the coarsest level starts from random
  positions by design.
- **`initialization="spectral"` was not reproducible**, and documented
  `random_state` as unused. It started the eigensolver from the constant
  vector, which is exactly the leading eigenvector of the problem it is
  solving; that collapses the Krylov space and leaves ARPACK to rebuild it
  from a process-global random state no seed can reach. On a graph whose
  spectrum is degenerate — a mesh, a ring, any symmetric graph — successive
  calls picked different bases of the degenerate eigenspace and returned
  different layouts. The starting vector is now drawn from `random_state`,
  as openTSNE does. **Spectral layouts change**, and now depend on the seed.
- **Spectral initialization laid bipartite graphs out as a checkerboard.** It
  asked for the eigenvalues largest in magnitude, but a diffusion coordinate
  is a slowly decaying mode and so wants the largest algebraically. The
  spectrum runs over [-1, 1], and -1 belongs to the mode alternating across
  every edge of a bipartite graph — a mesh, a lattice, a path, an even cycle,
  a hypercube, any tree — which by magnitude outranks every coordinate
  carrying structure. On a 12×12 lattice it left neighbouring nodes at 1.97×
  the distance between two nodes drawn at random, against 0.03× now.
  **Spectral layouts change on bipartite graphs**; k-NN affinity graphs are
  unaffected in layout and in runtime.
- **Spectral initialization scaled eigenvectors by the wrong eigenvalues.**
  The eigenvectors were sorted by decreasing eigenvalue but multiplied by the
  unsorted eigenvalues, so the diffusion map weighted each eigenvector by
  another one's eigenvalue.
- **Spectral initialization returned embeddings scaled by ~1e15 on
  disconnected graphs.** Each component contributes its own leading
  eigenvector at the same eigenvalue, so the constant one arrives in an
  arbitrary position among them; dropping the first by position left a
  near-constant column as the first component, and rescaling divided by that
  column's spread of ~1e-17. The constant vector is now identified by
  flatness — it is the only one whose spread vanishes against its own
  magnitude — which is what the eigenvalues cannot distinguish. The scheme
  still spends its coordinates separating the components on such a graph, and
  starts every node of a component on one point; it lays out the components,
  not their interiors, and now says so.
- **Spectral initialization failed obscurely on graphs it cannot handle.** A
  graph with no more nodes than components raised scipy's `TypeError` about
  `k >= N`, and a graph with an isolated node raised a bare `RuntimeError:
  Factor is exactly singular`. Both now raise `ValueError` naming the graph,
  the scheme and the alternative.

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

[Unreleased]: https://github.com/pavlin-policar/openGraphVis/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/pavlin-policar/openGraphVis/releases/tag/v0.1.0
