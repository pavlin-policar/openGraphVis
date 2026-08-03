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
    from openFA2 import _libfa2

    if sp.issparse(adj):
        adj = adj.tocsr()
        data = adj.data
        if data.dtype != embedding.dtype:
            data = data.astype(embedding.dtype)
        return _libfa2.update_csr(
            adj.indptr, adj.indices, data, embedding, mass, **kwargs
        )

    adj = np.ascontiguousarray(adj, dtype=embedding.dtype)
    return _libfa2.update_dense(adj, embedding, mass, **kwargs)
