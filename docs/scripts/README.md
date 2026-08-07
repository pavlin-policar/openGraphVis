# Figure and benchmark scripts

Everything the documentation shows as a figure or a number is produced here.
None of it runs during a Sphinx build: the figures are committed as images and
the benchmark numbers as JSON, so building the docs needs neither matplotlib
nor a competing layout library.

## Coarsening figures

```bash
python docs/scripts/coarsening_figures.py
```

Writes `coarsening-schemes-grid.png` and `coarsening-shrink.png` into
`docs/source/images`. Needs matplotlib. Both inputs are built from scratch or
from a dataset bundled with scikit-learn, so there is nothing to download.

`coarsening-mechanisms.svg` alongside them is hand-drawn, not generated. Edit
the SVG directly.

## Benchmarks

Three steps: build the graphs, run the sweep, draw the figures.

```bash
python docs/scripts/bench_graphs.py 1000 2000 5000 10000 20000 50000
python docs/scripts/bench_sweep.py --out docs/source/data/benchmarks.json \
    --graph-tool-python ~/miniconda3/envs/ogv-bench/bin/python
python docs/scripts/benchmark_figures.py
```

`benchmark_figures.py` measures nothing — it reads the JSON the sweep wrote,
so the page and the data cannot drift apart.

### The competing libraries

Everything except `graph-tool` installs from PyPI:

```bash
pip install networkx igraph fa2_modified matplotlib
```

`graph-tool` is conda-only and links against its own Python, so it cannot
share an environment with the rest. Give it one:

```bash
conda create -y -n ogv-bench -c conda-forge graph-tool python=3.11 numpy scipy
conda run -n ogv-bench pip install <the openGraphVis wheel> scikit-learn
```

Build one wheel with `maturin build --release` and install *that same wheel*
into both environments, so every measurement runs bit-identical compiled code.
A debug build is 10–50× slower and will silently invalidate the whole sweep.

Without `--graph-tool-python` the sweep skips the `sfdp` comparison and records
the omission in the JSON's `skipped` list rather than dropping it quietly.

### Measurement rules

These are what make the numbers mean anything:

- **One library per process.** They cannot all be imported into one
  interpreter, and a fresh process keeps one library's allocator and imports
  from perturbing the next one's timings.
- **Every library gets the same cached graph and the same starting
  positions.** The cache is shared across processes for exactly this reason.
- **Early stopping is disabled everywhere.** networkx's default threshold
  stops it after a handful of iterations; leaving it on compares 100
  iterations against about five. On a 2,000-node graph that is the difference
  between 0.17 s and 11.2 s.
- **Multilevel is disabled everywhere.** Both openGraphVis and `sfdp` spend
  the iteration budget once per level and coarsen to different depths, so a
  shared `n_iter` would buy each a different amount of work.
- **Best of N, not the mean.** The distribution is a floor plus whatever else
  the machine is doing, and the floor is the thing being measured.
- **Nothing else may run on the machine.** Wall clock is the one measurement
  here that CPU contention invalidates. Do not build while timing.

`theta` is deliberately *not* matched across libraries. Both openGraphVis and
`fa2` accept a cell when `size / distance < theta`, but openGraphVis's `size`
is the side of the subdivided square while `fa2`'s is twice the largest
distance from a region's centre of mass to a node in it. The same number buys
different accuracy in each, so each library runs at its own default and the
page says so.
