"""Figures for the coarsening-schemes page.

Two PNGs, written into ``docs/source/images``:

``coarsening-schemes-grid``
    What each of the five schemes does to one small graph. A grid is used
    because its groups are legible: matching produces dominoes, ``mivs``
    produces plus-shapes, ``landmark`` produces Voronoi cells, and the
    difference is visible rather than asserted.
``coarsening-shrink``
    How fast each scheme shrinks a real graph and what building the whole
    hierarchy costs, on the digits k-nearest-neighbor graph the user guide
    uses throughout.

Both inputs are built from scratch or from a dataset bundled with
scikit-learn, so the figures reproduce anywhere::

    python docs/scripts/coarsening_figures.py

Needs ``matplotlib`` on top of the package's own dependencies.
"""

import time
from pathlib import Path

import matplotlib
import numpy as np
import scipy.sparse as sp

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

from openGraphVis import coarsening, multilevel  # noqa: E402

IMAGES = Path(__file__).resolve().parents[1] / "source" / "images"
SCHEMES = ["matching", "mivs", "hybrid", "algebraic", "landmark"]
SEED = 0

# Enough contrast between neighbouring groups that a shared colour reads as a
# coincidence rather than a merge; the connecting spokes carry the grouping.
PALETTE = plt.get_cmap("tab20").colors


def grid_graph(rows, cols):
    """A rows x cols 4-connected grid, and the positions to draw it at."""
    index = np.arange(rows * cols).reshape(rows, cols)
    edges = []
    for r in range(rows):
        for c in range(cols):
            if c + 1 < cols:
                edges.append((index[r, c], index[r, c + 1]))
            if r + 1 < rows:
                edges.append((index[r, c], index[r + 1, c]))

    edges = np.asarray(edges)
    n = rows * cols
    adj = sp.csr_matrix(
        (np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n)
    )
    adj = adj + adj.T

    positions = np.column_stack(
        [np.tile(np.arange(cols), rows), np.repeat(np.arange(rows)[::-1], cols)]
    ).astype(float)
    return adj.tocsr(), positions


def draw_scheme(ax, adj, positions, result, title):
    """One panel: the graph, with each group's nodes tied to its centroid."""
    rows, cols = adj.nonzero()
    keep = rows < cols
    segments = np.stack([positions[rows[keep]], positions[cols[keep]]], axis=1)
    ax.add_collection(LineCollection(segments, colors="0.82", linewidths=1.0, zorder=1))

    for group in range(result.n_coarse):
        members = np.flatnonzero(result.assignment == group)
        if members.size == 0:
            continue
        colour = PALETTE[group % len(PALETTE)]
        centroid = positions[members].mean(axis=0)
        if members.size > 1:
            spokes = np.stack(
                [positions[members], np.repeat(centroid[None], members.size, axis=0)],
                axis=1,
            )
            ax.add_collection(
                LineCollection(spokes, colors=[colour], linewidths=3.2, zorder=2)
            )
        ax.scatter(
            *positions[members].T, s=46, color=colour, zorder=3,
            edgecolors="white", linewidths=0.8,
        )

    ax.set_title(
        f"{title}\n{result.n_fine} → {result.n_coarse} nodes "
        f"({result.reduction:.0%} kept)",
        fontsize=12, pad=10,
    )
    ax.set_aspect("equal")
    ax.axis("off")


def figure_grid():
    adj, positions = grid_graph(7, 6)
    weights = np.ones(adj.shape[0])

    fig, axes = plt.subplots(1, len(SCHEMES), figsize=(19, 4.4))
    for ax, scheme in zip(axes, SCHEMES):
        result = coarsening.coarsen(adj, weights, scheme, random_state=SEED)
        draw_scheme(ax, adj, positions, result, scheme)

    fig.suptitle(
        "One level of coarsening on a 7×6 grid, by scheme",
        fontsize=15, y=1.04,
    )
    fig.tight_layout()
    out = IMAGES / "coarsening-schemes-grid.png"
    fig.savefig(out, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")


def digits_graph():
    """The k-nearest-neighbor graph the user guide uses throughout."""
    from sklearn.datasets import load_digits
    from sklearn.neighbors import kneighbors_graph

    X, _ = load_digits(return_X_y=True)
    graph = kneighbors_graph(X, n_neighbors=15, mode="connectivity")
    return (graph.maximum(graph.T)).tocsr()


def figure_shrink():
    adj = digits_graph()
    weights = np.ones(adj.shape[0], dtype=np.float64)

    measured = {}
    for scheme in SCHEMES:
        start = time.perf_counter()
        levels = multilevel.build_hierarchy(
            adj, weights, scheme=scheme, random_state=SEED
        )
        elapsed = time.perf_counter() - start
        measured[scheme] = ([a.shape[0] for a, _, _ in levels], elapsed)

    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5))

    # The pair-based schemes trace the same curve, so a shared style would
    # hide all but the last one drawn.
    styles = ["-", "--", ":", "-.", (0, (3, 1, 1, 1))]
    for (scheme, (sizes, _)), style in zip(measured.items(), styles):
        left.plot(
            range(len(sizes)), sizes, marker="o", ms=5, lw=2.0,
            linestyle=style, label=scheme, alpha=0.9,
        )
    left.set_yscale("log")
    left.set_xlabel("level", fontsize=12)
    left.set_ylabel("nodes remaining", fontsize=12)
    left.set_title("How far each scheme coarsens", fontsize=13)
    left.grid(alpha=0.25)
    left.legend(frameon=False, fontsize=11)

    names = list(measured)
    levels = [len(measured[s][0]) for s in names]
    bars = right.barh(names, levels, color="#6b8cae", height=0.6)
    right.bar_label(
        bars,
        labels=[
            f"→ {measured[s][0][-1]} nodes, {1000 * measured[s][1]:.0f} ms"
            for s in names
        ],
        padding=5, fontsize=11,
    )
    right.set_xlabel("levels in the hierarchy", fontsize=12)
    right.set_title("How many levels, and what building them costs", fontsize=13)
    right.set_xlim(0, max(levels) * 1.75)
    right.invert_yaxis()
    for side in ("top", "right"):
        right.spines[side].set_visible(False)

    fig.suptitle(
        f"Coarsening the digits k-NN graph ({adj.shape[0]:,} nodes)",
        fontsize=15,
    )
    fig.tight_layout()
    out = IMAGES / "coarsening-shrink.png"
    fig.savefig(out, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")

    for scheme, (sizes, elapsed) in measured.items():
        print(f"{scheme:10s} {sizes[0]:>5} -> {sizes[-1]:<5} "
              f"levels={len(sizes):<3} {elapsed:.2f}s")


if __name__ == "__main__":
    IMAGES.mkdir(parents=True, exist_ok=True)
    figure_grid()
    figure_shrink()
