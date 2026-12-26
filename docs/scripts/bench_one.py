"""Time one library on one graph, one configuration per process.

Kept to a single library per process because they cannot all be imported into
one interpreter -- ``graph-tool`` is conda-only and lives in its own
environment -- and because a fresh process keeps one library's allocator and
imports from perturbing the next one's timings.

Every library is handed the same cached graph, the same starting positions and
the same iteration count, and every library's early-stopping rule is switched
off so that an iteration count means the same amount of work everywhere.
Without that last part the comparison is meaningless: networkx's default
threshold stops it after a handful of iterations, which on a 2,000-node graph
is the difference between 0.17 s and 11.2 s.

The multilevel schemes are switched off for the same reason -- both
openGraphVis and ``sfdp`` run the iteration budget once per level, and the two
coarsen to different depths, so a shared ``n_iter`` would buy each of them a
different amount of work.

    python docs/scripts/bench_one.py --lib opengraphvis-fa2 --n 20000
"""

import argparse
import json
import platform
import time

import numpy as np
import scipy.sparse as sp

import bench_graphs


def timed(call, repeat):
    """The best of ``repeat`` runs, and the spread across them.

    Best rather than mean: the distribution is a floor plus whatever else the
    machine is doing, and the floor is the thing being measured.

    The spread is returned because it is the only evidence in a single
    measurement that the machine was not quiet. A point whose repeats
    disagree by tens of percent is not a measurement of the library.
    """
    times = []
    result = None
    for _ in range(repeat):
        start = time.perf_counter()
        result = call()
        times.append(time.perf_counter() - start)
    best = min(times)
    spread = 100.0 * (max(times) - best) / best if best > 0 else 0.0
    return best, spread, result


# --------------------------------------------------------------------------
# Each builder returns (convert, layout), where `convert` turns the cached
# scipy matrix into whatever the library wants and `layout` runs the layout
# for a given iteration count. Splitting them keeps a library's import-format
# tax visible instead of hidden inside its layout time.
# --------------------------------------------------------------------------


def build_opengraphvis(kind, adj, init, n_jobs, repulsion="auto"):
    import openGraphVis

    common = dict(
        n_jobs=n_jobs, theta=0.5, random_state=0, n_components=2,
        repulsion_method=repulsion,
    )

    def estimator(iters):
        if kind == "fa2":
            return openGraphVis.ForceAtlas2(n_iter=iters, **common)
        if kind == "fr":
            return openGraphVis.FruchtermanReingold(n_iter=iters, tol=0.0, **common)
        # C matched to sfdp's default. Single-level, and with the convergence
        # test off, so the iteration budget is spent exactly once.
        return openGraphVis.YifanHu(
            n_iter=iters, multilevel=False, C=0.2, tol=0.0, **common
        )

    def layout(iters):
        # Zero iterations times the setup alone, which `fit` will not run.
        if iters == 0:
            return estimator(1).prepare_initial(adj, initialization=init.copy())
        return estimator(iters).fit(adj, initialization=init.copy())

    return (lambda: adj), layout


def build_fa2(adj, init, n_jobs):
    from fa2_modified import ForceAtlas2

    model = ForceAtlas2(
        outboundAttractionDistribution=False,
        linLogMode=False,
        adjustSizes=False,
        edgeWeightInfluence=1.0,
        jitterTolerance=1.0,
        barnesHutOptimize=True,
        barnesHutTheta=0.5,
        multiThreaded=False,  # the library documents this as unimplemented
        scalingRatio=2.0,
        strongGravityMode=False,
        gravity=1.0,
        verbose=False,
    )

    def layout(iters):
        return model.forceatlas2(adj, pos=init.astype(np.float64), iterations=iters)

    return (lambda: adj), layout


def build_networkx(method, adj, init, n_jobs):
    import networkx as nx

    graph = None

    def convert():
        nonlocal graph
        graph = nx.from_scipy_sparse_array(adj)
        return graph

    def layout(iters):
        start = {i: init[i] for i in range(init.shape[0])}
        return nx.spring_layout(
            graph, pos=start, iterations=iters, seed=0, method=method,
            threshold=0.0,
        )

    return convert, layout


def build_igraph(adj, init, n_jobs):
    import igraph

    graph = None

    def convert():
        nonlocal graph
        upper = sp.triu(adj, k=1).tocoo()
        graph = igraph.Graph(
            n=adj.shape[0], edges=list(zip(upper.row.tolist(), upper.col.tolist()))
        )
        return graph

    def layout(iters):
        return graph.layout_fruchterman_reingold(niter=iters, seed=init.tolist())

    return convert, layout


def build_graph_tool(adj, init, n_jobs):
    import graph_tool.all as gt

    graph, pos = None, None

    def convert():
        nonlocal graph, pos
        upper = sp.triu(adj, k=1).tocoo()
        graph = gt.Graph(directed=False)
        graph.add_vertex(adj.shape[0])
        graph.add_edge_list(np.column_stack([upper.row, upper.col]))
        pos = graph.new_vertex_property("vector<double>")
        pos.set_2d_array(init.T)
        return graph

    def layout(iters):
        return gt.sfdp_layout(
            graph,
            C=0.2,
            epsilon=0.0,
            multilevel=False,
            max_iter=iters,
            pos=graph.own_property(pos.copy()),
        )

    return convert, layout


BUILDERS = {
    "opengraphvis-fa2": lambda a, i, j: build_opengraphvis("fa2", a, i, j),
    "opengraphvis-fr": lambda a, i, j: build_opengraphvis("fr", a, i, j),
    "opengraphvis-hu": lambda a, i, j: build_opengraphvis("hu", a, i, j),
    # The O(n^2) repulsion igraph and networkx compute, so that the gap
    # against them can be split into algorithm and implementation.
    "opengraphvis-fr-exact": lambda a, i, j: build_opengraphvis(
        "fr", a, i, j, repulsion="exact"
    ),
    "fa2": build_fa2,
    "networkx-force": lambda a, i, j: build_networkx("force", a, i, j),
    "networkx-default": lambda a, i, j: build_networkx("auto", a, i, j),
    "igraph": build_igraph,
    "graph-tool": build_graph_tool,
}

#: Libraries whose setup cannot be isolated by running zero iterations.
#: ``sfdp`` reads ``max_iter=0`` as "run until it converges", and igraph
#: rejects a non-positive ``niter`` outright.
NO_ZERO_ITERATION = {"graph-tool", "igraph"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lib", choices=sorted(BUILDERS), required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--n-iter", type=int, default=100)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--cache")
    parser.add_argument("--json")
    args = parser.parse_args()

    adj, init = bench_graphs.build(args.n, args.cache)
    convert, layout = BUILDERS[args.lib](adj, init, args.n_jobs)

    convert_s, _, _ = timed(convert, args.repeat)
    layout_s, spread_pct, _ = timed(lambda: layout(args.n_iter), args.repeat)

    if args.lib in NO_ZERO_ITERATION:
        setup_s = float("nan")
    else:
        setup_s, _, _ = timed(lambda: layout(0), args.repeat)

    result = {
        "lib": args.lib,
        "n": args.n,
        "n_edges": int(adj.nnz // 2),
        "n_iter": args.n_iter,
        "n_jobs": args.n_jobs,
        "repeat": args.repeat,
        "convert_s": convert_s,
        "layout_s": layout_s,
        "spread_pct": spread_pct,
        "setup_s": setup_s,
        "total_s": convert_s + layout_s,
        "iters_s": layout_s - setup_s,
        "python": platform.python_version(),
    }
    if args.json:
        with open(args.json, "w") as handle:
            json.dump(result, handle, indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
