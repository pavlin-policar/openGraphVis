"""Bridge between the Python driver and the Rust extension.

The Rust kernels accept plain arrays; this shim unpacks scipy sparse
matrices into their CSR components and dispatches on adjacency layout.
The adjacency must be symmetric: the kernels compute row-wise sums, which
equal the reference implementation's column sums only for symmetric input.
"""

import numpy as np
import scipy.sparse as sp


def update(adj, embedding, mass, **kwargs):
    # Imported lazily so the pure-NumPy reference implementation is usable
    # without a built extension.
    from openGraphVis import _core

    if sp.issparse(adj):
        adj = adj.tocsr()
        data = adj.data
        if data.dtype != embedding.dtype:
            data = data.astype(embedding.dtype)
        return _core.update_csr(
            adj.indptr, adj.indices, data, embedding, mass, **kwargs
        )

    adj = np.ascontiguousarray(adj, dtype=embedding.dtype)
    return _core.update_dense(adj, embedding, mass, **kwargs)


def descent_terms(previous, update, mass, half_mass):
    """Per-node swing, mass-weighted swing and traction terms, in one pass.

    Returns the terms rather than their sums so the caller's ``np.sum`` sees
    the same values, in the same order, that the array expressions produced.
    """
    from openGraphVis import _core

    return _core.descent_step_terms(previous, update, mass, half_mass)
