"""Pytest plugin that swaps the compiled update step for a mutant.

Activated with ``pytest -p tests.adversarial.mutation.inject_plugin`` and
selected with the ``OPENGRAPHVIS_MUTANT`` environment variable. Plugins load
before collection, so every test module imports a package whose backend is
already mutated.

Both the Python seam (``openGraphVis._backend.update``) and the extension
functions it dispatches to (``_core.update_dense`` / ``update_csr``) are
replaced, so a test reaching past the seam still meets the mutant.
"""

import os

import numpy as np
import scipy.sparse as sp

from tests.adversarial.mutation.mutants import MUTANTS


def _bind_real_update(libfa2):
    """The seam's dispatch, bound to the extension functions as they are now.

    A mutant delegating its Barnes-Hut path needs the compiled kernels, and
    reaching them through the module attributes would land back on the
    replacements installed below.
    """
    real_dense = libfa2.update_dense
    real_csr = libfa2.update_csr

    def real_update(adj, embedding, mass, **kwargs):
        if sp.issparse(adj):
            adj = adj.tocsr()
            data = adj.data
            if data.dtype != embedding.dtype:
                data = data.astype(embedding.dtype)
            return real_csr(
                adj.indptr, adj.indices, data, embedding, mass, **kwargs
            )
        adj = np.ascontiguousarray(adj, dtype=embedding.dtype)
        return real_dense(adj, embedding, mass, **kwargs)

    return real_update


def pytest_configure(config):
    name = os.environ.get("OPENGRAPHVIS_MUTANT")
    if not name:
        return
    if name not in MUTANTS:
        raise ValueError(f"Unknown mutant `{name}`. Known: {sorted(MUTANTS)}")

    from openGraphVis import _backend, _core

    factory, description = MUTANTS[name]
    mutant = factory(_bind_real_update(_core))

    def update_dense(adj, embedding, mass, **kwargs):
        return mutant(adj, embedding, mass, **kwargs)

    def update_csr(indptr, indices, data, embedding, mass, **kwargs):
        n = embedding.shape[0]
        adj = sp.csr_matrix((data, indices, indptr), shape=(n, n))
        return mutant(adj, embedding, mass, **kwargs)

    _backend.update = mutant
    _core.update_dense = update_dense
    _core.update_csr = update_csr

    config._opengraphvis_mutant = (name, description)


def pytest_report_header(config):
    marker = getattr(config, "_opengraphvis_mutant", None)
    if marker is None:
        return "openGraphVis mutation: backend NOT mutated"
    name, description = marker
    return f"openGraphVis mutation: {name} -- {description}"


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    """Record the failing tests, for the runner to attribute the kill."""
    path = os.environ.get("OPENGRAPHVIS_MUTANT_FAILURES")
    if not path:
        return

    nodeids = set()
    for outcome in ("failed", "error"):
        for report in terminalreporter.stats.get(outcome, []):
            nodeids.add(str(report.nodeid))

    with open(path, "w") as handle:
        handle.write("\n".join(sorted(nodeids)))
