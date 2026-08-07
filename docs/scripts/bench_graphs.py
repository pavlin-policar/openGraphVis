"""The graph every benchmarked library is handed.

A k-nearest-neighbor graph over Gaussian blobs: sparse, clustered, and the
shape of input these layouts are actually used on. It is built from
``sklearn.datasets.make_blobs`` rather than downloaded, so the benchmark
reproduces anywhere, and it is cached so that every library in a sweep reads
bit-identical input even though each runs in its own process.

    python docs/scripts/bench_graphs.py 50000
"""

import argparse
import os
from pathlib import Path

import numpy as np
import scipy.sparse as sp

#: Overridden by ``--cache``; every process in one sweep must share it.
CACHE = Path(os.environ.get("OPENGRAPHVIS_DOC_BENCH_CACHE", "/tmp/ogv-doc-bench"))

N_NEIGHBORS = 15
N_CENTERS = 12
N_FEATURES = 16
SEED = 0


def paths(n, cache=None):
    cache = Path(cache or CACHE)
    return cache / f"graph{n}.npz", cache / f"init{n}.npy"


def build(n, cache=None):
    """The graph and the starting layout for ``n`` nodes, cached on disk."""
    graph_path, init_path = paths(n, cache)
    if graph_path.exists() and init_path.exists():
        return sp.load_npz(graph_path).tocsr(), np.load(init_path)

    from sklearn.datasets import make_blobs
    from sklearn.neighbors import kneighbors_graph

    X, _ = make_blobs(
        n_samples=n, centers=N_CENTERS, n_features=N_FEATURES, random_state=SEED
    )
    adj = kneighbors_graph(X, n_neighbors=N_NEIGHBORS, mode="connectivity")
    adj = adj.maximum(adj.T).tocsr().astype(np.float64)
    adj.sort_indices()

    rng = np.random.default_rng(SEED)
    init = np.ascontiguousarray(rng.normal(scale=1e-4, size=(n, 2)))

    graph_path.parent.mkdir(parents=True, exist_ok=True)
    sp.save_npz(graph_path, adj.tocoo())
    np.save(init_path, init)
    return adj, init


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sizes", type=int, nargs="+")
    parser.add_argument("--cache")
    args = parser.parse_args()
    for n in args.sizes:
        adj, init = build(n, args.cache)
        print(f"n={n:>7,}  edges={adj.nnz // 2:>9,}  init={init.shape}")
