#!/usr/bin/env python
"""Run the test suite once per mutant and report which defects it catches.

    .venv/bin/python tests/adversarial/mutation/run_mutation_check.py

Each mutant gets a fresh pytest subprocess with the injection plugin loaded,
so a mutated backend never leaks between runs. A run that ends green means
the defect slipped through: the suite does not constrain that formula.

Not named ``test_*``, so ordinary collection ignores it.
"""

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from tests.adversarial.mutation.mutants import MUTANTS  # noqa: E402

PLUGIN = "tests.adversarial.mutation.inject_plugin"
#: Mutants that are mathematically indistinguishable from the reference on the
#: inputs the public API accepts. Surviving is the correct outcome for these.
EXPECTED_SURVIVORS = {"control", "attraction_transposed"}


def run_suite(mutant, targets, timeout, exit_first=True):
    """Run pytest under one mutant; return (green, failing nodeids, seconds, run)."""
    env = dict(os.environ)
    env["OPENGRAPHVIS_MUTANT"] = mutant
    with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as handle:
        failures_path = handle.name
    env["OPENGRAPHVIS_MUTANT_FAILURES"] = failures_path

    command = [
        sys.executable, "-m", "pytest", *targets,
        "-q", "--ignore=tests/adversarial", "-p", PLUGIN,
    ]
    if exit_first:
        command.insert(command.index("-q"), "-x")
    start = time.monotonic()
    completed = subprocess.run(
        command, cwd=REPO_ROOT, env=env, capture_output=True, text=True,
        timeout=timeout,
    )
    elapsed = time.monotonic() - start

    failing = []
    try:
        text = Path(failures_path).read_text().strip()
        failing = [line for line in text.splitlines() if line]
    finally:
        Path(failures_path).unlink(missing_ok=True)

    return completed.returncode == 0, failing, elapsed, completed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", nargs="*", default=["tests/"],
                        help="pytest targets (default: the whole suite)")
    parser.add_argument("--mutants", nargs="*", default=list(MUTANTS),
                        help="subset of mutants to run")
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument(
        "--all-failures", action="store_true",
        help="drop -x, so the report names every test that catches the defect",
    )
    parser.add_argument("--show-tests", action="store_true",
                        help="list the failing tests, not just their files")
    args = parser.parse_args()

    results = []
    for mutant in args.mutants:
        description = MUTANTS[mutant][1]
        print(f"=== {mutant}: {description}", flush=True)
        green, failing, elapsed, completed = run_suite(
            mutant, args.targets, args.timeout, exit_first=not args.all_failures
        )
        if green and mutant == "control":
            verdict = "BASELINE GREEN"
        elif green:
            verdict = "SURVIVED"
        else:
            verdict = "killed"
        if not failing and not green:
            # A crash before any test ran leaves nothing to attribute.
            failing = ["<no test-level failure; see output>"]
            print(completed.stdout[-3000:], flush=True)
        shown = failing if args.show_tests else sorted(
            {nodeid.split("::")[0] for nodeid in failing}
        )
        print(f"    {verdict} in {elapsed:.1f}s"
              + (f" by {', '.join(shown)}" if shown else ""), flush=True)
        results.append((mutant, description, green, failing, elapsed))

    width = max(len(name) for name, *_ in results)
    print("\n" + "=" * 100)
    print(f"{'mutant'.ljust(width)}  {'verdict':9s}  killed by")
    print("-" * 100)
    unexpected = []
    for mutant, _, green, failing, _ in results:
        if green:
            verdict = "SURVIVED" if mutant != "control" else "GREEN"
            detail = "-"
            if mutant not in EXPECTED_SURVIVORS:
                unexpected.append(mutant)
        else:
            verdict = "killed"
            files = sorted({nodeid.split("::")[0] for nodeid in failing})
            detail = ", ".join(
                f"{name} ({sum(n.startswith(name) for n in failing)})"
                for name in files
            )
        print(f"{mutant.ljust(width)}  {verdict:9s}  {detail}")
    print("=" * 100)

    if unexpected:
        print("\nUnexpected survivors (coverage gaps): " + ", ".join(unexpected))
    else:
        print("\nEvery mutant that should be detectable was detected.")

    control_green = next((green for name, _, green, _, _ in results
                          if name == "control"), True)
    if not control_green:
        print("\nWARNING: the control run failed, so kills are not attributable "
              "to the injected defects.")
        return 2
    return 1 if unexpected else 0


if __name__ == "__main__":
    sys.exit(main())
