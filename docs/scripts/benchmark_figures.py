"""Figures for the benchmarks page, drawn from a sweep's JSON.

Reads what :mod:`bench_sweep` wrote and draws it; it measures nothing itself,
so the numbers on the page and the numbers in the file cannot drift apart.

    python docs/scripts/benchmark_figures.py \
        --data docs/source/data/benchmarks.json
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

IMAGES = Path(__file__).resolve().parents[1] / "source" / "images"

TITLES = {
    "forceatlas2": "ForceAtlas2",
    "fruchterman-reingold": "Fruchterman-Reingold",
    "yifan-hu": "Yifan Hu",
    "exact-repulsion": "Exact O(n\u00b2) repulsion on both sides",
}

LABELS = {
    "opengraphvis-fa2": "openGraphVis",
    "opengraphvis-fr": "openGraphVis",
    "opengraphvis-hu": "openGraphVis",
    "fa2": "fa2_modified",
    "igraph": "python-igraph",
    "networkx-force": "networkx (method='force')",
    "networkx-default": "networkx (default)",
    "graph-tool": "graph-tool sfdp",
    "opengraphvis-fr-exact": "openGraphVis (exact)",
}

# openGraphVis is the constant across panels, so it keeps one colour
# throughout and the competitors take their own.
COLOURS = {
    "opengraphvis-fa2": "#1f5c8b", "opengraphvis-fr": "#1f5c8b",
    "opengraphvis-hu": "#1f5c8b", "fa2": "#d97a3d",
    "igraph": "#d97a3d", "networkx-force": "#7a9e3f",
    "networkx-default": "#9c6bb0", "graph-tool": "#d97a3d",
    "opengraphvis-fr-exact": "#1f5c8b",
}


def series(records, group):
    """``{lib: (sizes, seconds)}`` for one comparison group, size-ordered."""
    out = {}
    for record in records:
        if record.get("group") != group:
            continue
        out.setdefault(record["lib"], []).append((record["n"], record["total_s"]))
    return {
        lib: tuple(np.array(v) for v in zip(*sorted(points)))
        for lib, points in out.items()
    }


def figure_groups(data, out):
    groups = [g for g in TITLES if any(r.get("group") == g for r in data["records"])]
    fig, axes = plt.subplots(1, len(groups), figsize=(6 * len(groups), 5), squeeze=False)

    for ax, group in zip(axes[0], groups):
        for lib, (sizes, seconds) in series(data["records"], group).items():
            ax.plot(
                sizes, seconds, marker="o", ms=6, lw=2,
                label=LABELS.get(lib, lib), color=COLOURS.get(lib),
                zorder=3 if lib.startswith("opengraphvis") else 2,
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("nodes", fontsize=12)
        ax.set_title(TITLES[group], fontsize=14)
        ax.grid(alpha=0.25, which="both")
        ax.legend(frameon=False, fontsize=11)

    axes[0][0].set_ylabel("seconds", fontsize=12)

    settings = data["settings"]
    fig.suptitle(
        f"{settings['n_iter']} iterations, one thread, "
        f"convergence and multilevel off — lower is better",
        fontsize=15,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")


def figure_threads(data, out):
    threads = sorted(data.get("threads", []), key=lambda r: r["n_jobs"])
    if not threads:
        print("no thread measurements in the data; skipping")
        return

    jobs = np.array([r["n_jobs"] for r in threads])
    seconds = np.array([r["total_s"] for r in threads])
    speedup = seconds[0] / seconds
    n = threads[0]["n"]

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6))

    left.plot(jobs, seconds, marker="o", ms=7, lw=2, color="#1f5c8b")
    left.set_xscale("log", base=2)
    left.set_xticks(jobs)
    left.set_xticklabels(jobs)
    left.set_xlabel("n_jobs", fontsize=12)
    left.set_ylabel("seconds", fontsize=12)
    left.set_title(f"ForceAtlas2 on {n:,} nodes", fontsize=13)
    left.grid(alpha=0.25)
    left.set_ylim(0, seconds.max() * 1.15)

    right.plot(jobs, speedup, marker="o", ms=7, lw=2, color="#1f5c8b", label="measured")
    right.plot(jobs, jobs, ls="--", lw=1.5, color="#9aabbd", label="linear")
    right.set_xscale("log", base=2)
    right.set_yscale("log", base=2)
    right.set_xticks(jobs)
    right.set_xticklabels(jobs)
    right.set_yticks(jobs)
    right.set_yticklabels(jobs)
    right.set_xlabel("n_jobs", fontsize=12)
    right.set_ylabel("speedup over one thread", fontsize=12)
    right.set_title("Scaling", fontsize=13)
    right.grid(alpha=0.25)
    right.legend(frameon=False, fontsize=11)

    fig.suptitle(
        "Threads change the runtime, not the layout: every one of these "
        "produces bit-identical coordinates",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")


def print_table(data):
    """The same numbers as text, for pasting into the page."""
    for group in TITLES:
        rows = series(data["records"], group)
        if not rows:
            continue
        print(f"\n{TITLES[group]}")
        for lib, (sizes, seconds) in rows.items():
            points = "  ".join(
                f"{n // 1000}k:{s:7.2f}s" for n, s in zip(sizes, seconds)
            )
            print(f"  {LABELS.get(lib, lib):26s} {points}")
        reference = next(
            (v for k, v in rows.items() if k.startswith("opengraphvis")), None
        )
        if reference is None:
            continue
        ref_sizes, ref_seconds = reference
        for lib, (sizes, seconds) in rows.items():
            if lib.startswith("opengraphvis"):
                continue
            shared = np.intersect1d(sizes, ref_sizes)
            ratios = [
                seconds[list(sizes).index(n)] / ref_seconds[list(ref_sizes).index(n)]
                for n in shared
            ]
            if ratios:
                print(
                    f"    {LABELS.get(lib, lib)}: "
                    f"{min(ratios):.1f}x–{max(ratios):.1f}x slower "
                    f"(at n={shared[int(np.argmax(ratios))]:,}: {max(ratios):.1f}x)"
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(
        Path(__file__).resolve().parents[1] / "source" / "data" / "benchmarks.json"
    ))
    args = parser.parse_args()

    with open(args.data) as handle:
        data = json.load(handle)

    IMAGES.mkdir(parents=True, exist_ok=True)
    figure_groups(data, IMAGES / "benchmark-groups.png")
    figure_threads(data, IMAGES / "benchmark-threads.png")
    print_table(data)
