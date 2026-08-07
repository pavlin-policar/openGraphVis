"""Figures for the benchmarks page, drawn from a sweep's JSON.

Reads what :mod:`bench_sweep` wrote and draws it; it measures nothing itself,
so the numbers on the page and the numbers in the file cannot drift apart.

One figure per comparison, on linear axes. Linear rather than logarithmic
because the page is read for "how much slower", which a linear axis shows
directly and a logarithmic one flattens into a constant offset. The cost is
that a curve near zero has no visible shape, so the fitted exponent is
reported in the caption line instead -- that is the thing log axes were
carrying.

    python docs/scripts/benchmark_figures.py \
        --data docs/source/data/benchmarks.json
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

import bench_stability

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

IMAGES = Path(__file__).resolve().parents[1] / "source" / "images"

GROUPS = {
    "forceatlas2": ("ForceAtlas2 against fa2_modified", "benchmark-forceatlas2.png"),
    "fruchterman-reingold": (
        "Fruchterman-Reingold against python-igraph and networkx",
        "benchmark-fruchterman-reingold.png",
    ),
    "yifan-hu": ("Yifan Hu against graph-tool's sfdp", "benchmark-yifan-hu.png"),
    "exact-repulsion": (
        "The same comparison with exact repulsion on both sides",
        "benchmark-exact.png",
    ),
}

LABELS = {
    "opengraphvis-fa2": "openGraphVis",
    "opengraphvis-fr": "openGraphVis",
    "opengraphvis-hu": "openGraphVis",
    "opengraphvis-fr-exact": "openGraphVis (exact)",
    "fa2": "fa2_modified",
    "igraph": "python-igraph",
    "networkx-force": "networkx (method='force')",
    "networkx-default": "networkx (default)",
    "graph-tool": "graph-tool sfdp",
}

# openGraphVis is the constant across figures, so it keeps one colour
# throughout and the competitors take their own.
COLOURS = {
    "opengraphvis-fa2": "#1f5c8b", "opengraphvis-fr": "#1f5c8b",
    "opengraphvis-hu": "#1f5c8b", "opengraphvis-fr-exact": "#1f5c8b",
    "fa2": "#d97a3d", "igraph": "#d97a3d", "graph-tool": "#d97a3d",
    "networkx-force": "#7a9e3f", "networkx-default": "#9c6bb0",
}


def series(records, group):
    """``{lib: (sizes, seconds)}`` for one comparison, size-ordered."""
    out = {}
    for record in records:
        if record.get("group") != group:
            continue
        out.setdefault(record["lib"], []).append((record["n"], record["total_s"]))
    return {
        lib: tuple(np.array(v) for v in zip(*sorted(points)))
        for lib, points in out.items()
    }


#: Sizes below this are dominated by fixed per-call overhead and by process
#: warm-up, so including them bends the fitted exponent towards 1 for every
#: library. The exponent is meant to describe the asymptotic end.
FIT_FROM = 5_000


def exponent(sizes, seconds):
    """The fitted `b` in `t ~ n^b`, over the sizes worth fitting.

    A library capped below ``FIT_FROM`` has too few large points to fit, so
    it falls back to its own three largest -- which for those libraries is
    the whole series. The exponent is then over a shorter range, and the
    quadratic ones are steep enough that this does not change the reading.
    """
    if len(sizes) < 2:
        return float("nan")
    keep = sizes >= FIT_FROM
    if keep.sum() < 2:
        keep = np.zeros(len(sizes), dtype=bool)
        keep[-3:] = True
    return float(np.polyfit(np.log(sizes[keep]), np.log(seconds[keep]), 1)[0])


def figure_group(data, group, title, out):
    rows = series(data["records"], group)
    if not rows:
        print(f"no records for {group}; skipping")
        return None

    fig, ax = plt.subplots(figsize=(9, 4.6))

    ordered = sorted(rows.items(), key=lambda kv: -kv[1][1].max())
    for lib, (sizes, seconds) in ordered:
        ax.plot(
            sizes / 1000, seconds, marker="o", ms=6, lw=2.2,
            label=LABELS.get(lib, lib), color=COLOURS.get(lib),
            zorder=3 if lib.startswith("opengraphvis") else 2,
        )
        # A capped competitor stops mid-axis; say so where it stops rather
        # than letting the line just end.
        if sizes.max() < max(r["n"] for r in data["records"]):
            ax.annotate(
                "not run beyond here",
                xy=(sizes.max() / 1000, seconds.max()),
                xytext=(6, 4), textcoords="offset points",
                fontsize=9, color=COLOURS.get(lib, "#5a6b7d"),
            )

    ax.set_xlabel("nodes (thousands)", fontsize=12)
    ax.set_ylabel("seconds", fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.grid(alpha=0.25)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=11)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")
    return rows


def figure_threads(data, out):
    threads = sorted(data.get("threads", []), key=lambda r: r["n_jobs"])
    if not threads:
        print("no thread measurements; skipping")
        return

    jobs = np.array([r["n_jobs"] for r in threads])
    seconds = np.array([r["total_s"] for r in threads])
    speedup = seconds[0] / seconds
    n = threads[0]["n"]

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.4))

    left.plot(jobs, seconds, marker="o", ms=7, lw=2.2, color="#1f5c8b")
    left.set_xticks(jobs)
    left.set_xlabel("n_jobs", fontsize=12)
    left.set_ylabel("seconds", fontsize=12)
    left.set_title(f"ForceAtlas2 on {n:,} nodes", fontsize=13)
    left.grid(alpha=0.25)
    left.set_ylim(0, seconds.max() * 1.15)
    left.set_xlim(0, jobs.max() * 1.08)

    right.plot(jobs, speedup, marker="o", ms=7, lw=2.2, color="#1f5c8b",
               label="measured")
    right.plot(jobs, jobs, ls="--", lw=1.5, color="#9aabbd", label="linear")
    right.set_xticks(jobs)
    right.set_xlabel("n_jobs", fontsize=12)
    right.set_ylabel("speedup over one thread", fontsize=12)
    right.set_title("Scaling", fontsize=13)
    right.grid(alpha=0.25)
    right.set_xlim(0, jobs.max() * 1.08)
    right.set_ylim(0, jobs.max() * 1.08)
    right.legend(frameon=False, fontsize=11)

    for ax in (left, right):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    fig.suptitle(
        "Threads change the runtime, not the layout: every one of these "
        "produces bit-identical coordinates",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")


def report(rows, group):
    """The numbers for the page's prose, including the fitted exponents."""
    print(f"\n=== {group} ===")
    reference = next(
        (kv for kv in rows.items() if kv[0].startswith("opengraphvis")), None
    )
    for lib, (sizes, seconds) in rows.items():
        points = "  ".join(
            f"{n // 1000}k:{s:.2f}s" for n, s in zip(sizes, seconds)
        )
        print(f"  {LABELS.get(lib, lib):26s} n^{exponent(sizes, seconds):.2f}  {points}")

    if reference is None:
        return
    ref_lib, (ref_sizes, ref_seconds) = reference
    for lib, (sizes, seconds) in rows.items():
        if lib == ref_lib:
            continue
        shared = np.intersect1d(sizes, ref_sizes)
        ratios = np.array([
            seconds[list(sizes).index(n)] / ref_seconds[list(ref_sizes).index(n)]
            for n in shared
        ])
        if ratios.size:
            print(
                f"    vs {LABELS.get(lib, lib)}: {ratios.min():.1f}x-{ratios.max():.1f}x"
                f"  (at n={shared[-1]:,}: {ratios[-1]:.1f}x)"
            )


def check(data):
    """Report measurements the machine, not the library, produced.

    Two signals, both learned the hard way. Repeats of one measurement that
    disagree materially mean something else was running. And a library that
    appears in two comparison groups at one size must produce the same number
    twice; when it does not, one of the two runs is not usable.
    """
    problems = [
        f"  {r['lib']} n={r['n']:,} ({r['group']}): repeats disagree by "
        f"{r['spread_pct']:.0f}% ({r['layout_s'] * r['spread_pct'] / 100:.2f} s)"
        for r in bench_stability.unstable_records(data)
    ]
    problems += [
        f"  {lib} n={n:,}: "
        + ", ".join(f"{g}={s:.2f}s" for g, s in by_group.items())
        + f" -- {ratio:.2f}x apart"
        for lib, n, by_group, ratio in bench_stability.disagreements(data)
    ]

    missing = [r for r in data["records"] if r.get("spread_pct") is None]
    if missing:
        problems.append(
            f"  {len(missing)} record(s) carry no spread data and cannot be "
            f"checked; re-run them with a current bench_one.py"
        )

    if problems:
        print("\nUNSTABLE MEASUREMENTS -- repair with "
              "`bench_sweep.py --repair <json>`:")
        print("\n".join(problems))
    else:
        print("\nstability check passed")
    return not problems


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(
        Path(__file__).resolve().parents[1] / "source" / "data" / "benchmarks.json"
    ))
    args = parser.parse_args()

    with open(args.data) as handle:
        data = json.load(handle)

    IMAGES.mkdir(parents=True, exist_ok=True)
    for group, (title, filename) in GROUPS.items():
        rows = figure_group(data, group, title, IMAGES / filename)
        if rows:
            report(rows, group)
    figure_threads(data, IMAGES / "benchmark-threads.png")
    check(data)
