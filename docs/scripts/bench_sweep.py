"""Drive :mod:`bench_one` across every library and size, into one JSON file.

Each measurement runs in its own process, and ``graph-tool`` runs under a
different interpreter from everything else, because it is conda-only. Point
``--graph-tool-python`` at that environment's ``python``; without it the
``sfdp`` comparison is skipped and the omission is recorded in the output.

Runs strictly one at a time. Wall clock is the one measurement here that
concurrency invalidates, so nothing else should be running on the machine.

    python docs/scripts/bench_sweep.py --out docs/source/data/benchmarks.json \
        --graph-tool-python ~/miniconda3/envs/ogv-bench/bin/python
"""

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import bench_graphs
import bench_stability

HERE = Path(__file__).resolve().parent

SIZES = [1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000, 200_000]

#: The largest graph each library is asked for. The exact-repulsion
#: implementations are quadratic and cannot reach the top of this range in
#: any reasonable time -- igraph already needs about 157 s at 50,000, so
#: 200,000 would be forty minutes for a single point. The caps are reported
#: in the output rather than left implicit.
MAX_N = {
    "networkx-force": 5_000,
    "networkx-default": 5_000,
    "igraph": 50_000,
    "fa2": 50_000,
}

GROUPS = {
    "forceatlas2": ["opengraphvis-fa2", "fa2"],
    "fruchterman-reingold": [
        "opengraphvis-fr", "igraph", "networkx-force", "networkx-default"
    ],
    "yifan-hu": ["opengraphvis-hu", "graph-tool"],
    # igraph and networkx have no Barnes-Hut option, so the panel above
    # compares O(n log n) against O(n^2) as much as it compares two
    # implementations. This repeats it with openGraphVis's exact repulsion,
    # which is the same asymptotics they are paying.
    "exact-repulsion": ["opengraphvis-fr-exact", "igraph", "networkx-force"],
}

#: The exact-repulsion panel is quadratic on both sides, so it stays small.
GROUP_SIZES = {"exact-repulsion": [1_000, 2_000, 5_000]}

GRAPH_TOOL_LIBS = {"graph-tool"}


def run(lib, n, n_iter, repeat, cache, interpreter, n_jobs=1):
    command = [
        interpreter, str(HERE / "bench_one.py"),
        "--lib", lib, "--n", str(n), "--n-iter", str(n_iter),
        "--repeat", str(repeat), "--n-jobs", str(n_jobs),
    ]
    if cache:
        command += ["--cache", cache]
    finished = subprocess.run(
        command, capture_output=True, text=True, cwd=HERE, check=False
    )
    if finished.returncode != 0:
        tail = finished.stderr.strip().splitlines()[-1:] or ["(no stderr)"]
        print(f"    FAILED: {tail[0]}", file=sys.stderr)
        return None
    return json.loads(finished.stdout.strip().splitlines()[-1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--n-iter", type=int, default=50)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--cache")
    parser.add_argument("--graph-tool-python")
    parser.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    parser.add_argument(
        "--threads", type=int, nargs="+", default=[1, 2, 4, 8],
        help="n_jobs values for the openGraphVis scaling measurement",
    )
    parser.add_argument(
        "--groups", nargs="+", choices=sorted(GROUPS), default=sorted(GROUPS),
        help="run only these comparison groups",
    )
    parser.add_argument(
        "--merge-into",
        help="an earlier sweep's JSON to fold these measurements into",
    )
    parser.add_argument(
        "--repair",
        help="re-measure only the unstable records in this JSON, in place",
    )
    args = parser.parse_args()

    if args.repair:
        return repair(args)

    for n in args.sizes:
        bench_graphs.build(n, args.cache)

    records, skipped, failed = [], [], []
    started = time.time()

    for group in args.groups:
        for lib in GROUPS[group]:
            interpreter = sys.executable
            if lib in GRAPH_TOOL_LIBS:
                if not args.graph_tool_python:
                    skipped.append(
                        {"lib": lib, "why": "no --graph-tool-python given"}
                    )
                    continue
                interpreter = args.graph_tool_python

            for n in GROUP_SIZES.get(group, args.sizes):
                if n > MAX_N.get(lib, float("inf")):
                    skipped.append(
                        {"lib": lib, "n": n, "why": f"above its {MAX_N[lib]:,} cap"}
                    )
                    continue
                print(f"  {group:22s} {lib:18s} n={n:<7,}", flush=True)
                record = run(
                    lib, n, args.n_iter, args.repeat, args.cache, interpreter
                )
                if record is None:
                    skipped.append({"lib": lib, "n": n, "why": "run failed"})
                    failed.append(f"{lib} n={n:,}")
                    continue
                record["group"] = group
                records.append(record)

    # How openGraphVis itself scales with threads, on the largest size.
    threads = []
    largest = max(args.sizes)
    for n_jobs in args.threads if not args.merge_into else []:
        print(f"  threads                opengraphvis-fa2   n_jobs={n_jobs}", flush=True)
        record = run(
            "opengraphvis-fa2", largest, args.n_iter, args.repeat, args.cache,
            sys.executable, n_jobs=n_jobs,
        )
        if record is None:
            failed.append(f"threads n_jobs={n_jobs}")
        else:
            threads.append(record)

    versions = collect_versions(args.graph_tool_python)
    output = {
        "measured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": time.time() - started,
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "python": platform.python_version(),
        },
        "settings": {
            "n_iter": args.n_iter,
            "repeat": args.repeat,
            "n_jobs": 1,
            "convergence": "disabled in every library",
            "multilevel": "disabled in every library",
        },
        "versions": versions,
        "records": records,
        "threads": threads,
        "skipped": skipped,
    }

    if args.merge_into:
        # Same machine, same session, same settings -- only the new group's
        # records and skips are folded in.
        with open(args.merge_into) as handle:
            existing = json.load(handle)
        groups = set(args.groups)
        existing["records"] = [
            r for r in existing["records"] if r.get("group") not in groups
        ] + records
        existing["skipped"] = [
            s for s in existing["skipped"] if s.get("lib") not in
            {lib for g in groups for lib in GROUPS[g]}
        ] + skipped
        output = existing

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as handle:
        json.dump(output, handle, indent=2)
    print(f"\nwrote {out}  ({len(records)} new measurements, {len(skipped)} skipped)")
    if failed:
        # A size cap or a missing interpreter is a skip; a crash is not.
        sys.exit("failed runs: " + ", ".join(failed))


def repair(args):
    """Re-measure exactly the records the stability rule rejects.

    Selection is by the rule in :mod:`bench_stability`, never by whether a
    number looked wrong -- re-running until a measurement is likeable is how
    a benchmark becomes fiction. A repaired record is re-run at more repeats
    and replaces the old one only when the new measurement is itself stable;
    otherwise it is left flagged for a human.
    """
    with open(args.repair) as handle:
        data = json.load(handle)

    unstable = bench_stability.unstable_records(data)
    if not unstable:
        print("nothing to repair")
        return

    repeat = max(args.repeat, 5)
    print(f"re-measuring {len(unstable)} record(s) at {repeat} repeats\n")

    by_key = {(r["lib"], r["n"], r["group"]): i for i, r in enumerate(data["records"])}
    still_bad, failed = [], []
    for record in unstable:
        lib, n = record["lib"], record["n"]
        interpreter = (
            args.graph_tool_python if lib in GRAPH_TOOL_LIBS else sys.executable
        )
        if interpreter is None:
            print(f"  {lib} n={n:,}: skipped, needs --graph-tool-python")
            continue

        print(f"  {lib:20s} n={n:<8,}", end="", flush=True)
        fresh = run(lib, n, record["n_iter"], repeat, args.cache, interpreter)
        if fresh is None:
            print("  FAILED")
            failed.append(f"{lib} n={n:,}")
            continue

        fresh["group"] = record["group"]
        if bench_stability.is_unstable(fresh):
            still_bad.append(f"{lib} n={n:,}")
            print(f"  still unstable ({fresh['spread_pct']:.0f}%) -- keeping it flagged")
            continue
        was, now = record["total_s"], fresh["total_s"]
        data["records"][by_key[(lib, n, record["group"])]] = fresh
        print(f"  {was:.3f}s -> {now:.3f}s  ({100 * (now - was) / was:+.0f}%)")

    data.setdefault("repairs", []).append(
        {"count": len(unstable), "repeat": repeat, "unresolved": still_bad}
    )
    with open(args.out, "w") as handle:
        json.dump(data, handle, indent=2)
    print(f"\nwrote {args.out}")
    if still_bad:
        print("still unstable, and not silently replaced: " + ", ".join(still_bad))
    if failed:
        sys.exit("failed runs: " + ", ".join(failed))


def collect_versions(graph_tool_python):
    versions = {}
    probe = (
        "import json,importlib;out={}\n"
        "for m in ['openGraphVis','networkx','igraph','fa2_modified','scipy','numpy']:\n"
        "    try: out[m]=getattr(importlib.import_module(m),'__version__','installed')\n"
        "    except Exception: pass\n"
        "print(json.dumps(out))"
    )
    got = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=False
    )
    if got.returncode == 0:
        versions.update(json.loads(got.stdout))

    if graph_tool_python:
        got = subprocess.run(
            [graph_tool_python, "-c",
             "import graph_tool;print(graph_tool.__version__.split()[0])"],
            capture_output=True, text=True, check=False,
        )
        if got.returncode == 0:
            versions["graph-tool"] = got.stdout.strip()
    return versions


if __name__ == "__main__":
    main()
