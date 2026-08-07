"""Which measurements the machine produced rather than the library.

Shared by :mod:`bench_sweep` (which re-runs them) and
:mod:`benchmark_figures` (which reports them), so the rule cannot drift
between the thing that checks and the thing that repairs.

A measurement is unstable when its repeats disagree by more than
``SPREAD_PCT`` **and** by more than ``SPREAD_FLOOR_S`` in absolute terms.
Both halves are needed. Relative alone flags every small graph: a 30 ms
measurement with 10 ms of process warm-up in it disagrees by 30% while being
a perfectly good estimate of a floor that is genuinely near 30 ms. Absolute
alone flags every large one, where 200 ms of jitter on a 150 s run is
nothing. What is worth re-running is a measurement that is off by a
meaningful fraction *of a meaningful amount of time*.
"""

#: Repeats disagreeing by more than this fraction, in percent.
SPREAD_PCT = 15.0
#: ...and by more than this many seconds.
SPREAD_FLOOR_S = 0.05
#: One library measured in two comparison groups at one size must agree
#: within this ratio; it is the same call on the same graph either way.
AGREEMENT_RATIO = 1.15


def is_unstable(record):
    """Whether one record's repeats disagree enough to be worth re-running."""
    spread_pct = record.get("spread_pct")
    if spread_pct is None:
        return False
    absolute = record["layout_s"] * spread_pct / 100.0
    return spread_pct > SPREAD_PCT and absolute > SPREAD_FLOOR_S


def unstable_records(data):
    """Every record whose repeats disagree too much."""
    return [r for r in data["records"] if is_unstable(r)]


def disagreements(data):
    """Libraries measured twice at one size that did not agree.

    Returns ``[(lib, n, {group: seconds}, ratio), ...]``.
    """
    from collections import defaultdict

    seen = defaultdict(dict)
    for record in data["records"]:
        seen[(record["lib"], record["n"])][record["group"]] = record["total_s"]

    out = []
    for (lib, n), by_group in sorted(seen.items()):
        if len(by_group) < 2:
            continue
        values = list(by_group.values())
        ratio = max(values) / min(values)
        if ratio > AGREEMENT_RATIO:
            out.append((lib, n, by_group, ratio))
    return out
