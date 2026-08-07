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

HERE = Path(__file__).resolve().parent

SIZES = [1_000, 2_000, 5_000, 10_000, 20_000, 50_000]

#: The largest graph each library is asked for. The dense-repulsion
#: implementations are capped so a sweep finishes in minutes rather than
#: hours; the cap is reported in the output rather than left implicit.
MAX_N = {
    "networkx-force": 5_000,
    "networkx-default": 5_000,
    "fa2": 20_000,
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
    args = parser.parse_args()

    for n in args.sizes:
        bench_graphs.build(n, args.cache)

    records, skipped = [], []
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
        if record is not None:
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
