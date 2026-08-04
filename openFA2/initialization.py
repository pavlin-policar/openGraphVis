import warnings

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from openFA2 import utils


def rescale(x, inplace=False):
    """Rescale an embedding so optimization will not have convergence issues.

    Parameters
    ----------
    x: np.ndarray

    inplace: bool

    Returns
    -------
    np.ndarray
        A scaled-down version of ``x``.

    Raises
    ------
    ValueError
        If the first column is constant, which gives nothing to scale by.

    """
    if not inplace:
        x = np.array(x, copy=True)

    scale = np.std(x[:, 0])
    if not scale > 0:
        raise ValueError(
            "The first column of the embedding is constant, so there is no "
            "scale to divide by."
        )
    x /= scale

    return x


def random(adj, n_components=2, random_state=None, verbose=False):
    """Initialize an embedding using samples from an isotropic Gaussian.

    Parameters
    ----------
    adj: np.ndarray
        The graph adjacency matrix.

    n_components: int
        The dimension of the embedding space.

    random_state: Union[int, np.random.RandomState, np.random.Generator, None]
        If the value is an int, random_state is the seed used by the random
        number generator. If the value is a generator instance, then it will be
        used as the random number generator. If the value is None, the random
        number generator is the RandomState instance used by `np.random`.

    verbose: bool

    Returns
    -------
    initialization: np.ndarray

    """
    random_state = utils.check_random_state(random_state)
    embedding = random_state.normal(0, 1, (adj.shape[0], n_components))
    return np.ascontiguousarray(embedding)


def spectral(
    adj, n_components=2, tol=1e-4, max_iter=None, random_state=None, verbose=False
):
    """Initialize an embedding using the spectral embedding of the KNN graph.
    Specifically, we initialize data points by computing the diffusion map on
    the random walk transition matrix of the weighted graph given by the affiniy
    matrix.

    Parameters
    ----------
    adj: Union[sp.csr_matrix, sp.csc_matrix, ...]
        The graph adjacency matrix.

    n_components: int
        The dimension of the embedding space.

    tol: float
        See scipy.sparse.linalg.eigsh documentation.

    max_iter: float
        See scipy.sparse.linalg.eigsh documentation.

    random_state: Any
        Unused, but kept for consistency between initialization schemes.

    verbose: bool

    Returns
    -------
    initialization: np.ndarray

    """
    if adj.ndim != 2:
        raise ValueError("The graph adjacency matrix must be a 2-dimensional matrix.")
    if adj.shape[0] != adj.shape[1]:
        raise ValueError("The graph adjacency matrix must be a square matrix.")

    timer = utils.Timer("Calculating spectral initialization...", verbose)
    timer.__enter__()

    D = sp.diags(np.ravel(np.sum(adj, axis=1)))

    # Find leading eigenvectors
    k = n_components + 1
    v0 = np.ones(adj.shape[0]) / np.sqrt(adj.shape[0])
    eigvals, eigvecs = sp.linalg.eigsh(
        adj, M=D, k=k, tol=tol, maxiter=max_iter, which="LM", v0=v0
    )
    # Sort the eigenvalues in decreasing order, each carrying its own vector
    order = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]

    # The trivial eigenvector is constant on each connected component, so a
    # graph with c components has c eigenvectors sharing the leading
    # eigenvalue and their order within it is arbitrary. Flatness identifies
    # the constant one where the eigenvalues cannot: it is the only one whose
    # spread vanishes against its own magnitude. Dropping any other leaves a
    # column with a standard deviation around 1e-10 for `rescale` to divide
    # by, which scales the whole embedding by its reciprocal.
    magnitude = np.abs(eigvecs).max(axis=0)
    spread = np.divide(
        eigvecs.std(axis=0), magnitude, out=np.zeros(k), where=magnitude > 0
    )
    trivial = int(np.argmin(spread))
    keep = [i for i in range(k) if i != trivial]

    # In diffusion maps, we multiply the eigenvectors by their eigenvalues
    embedding = eigvecs[:, keep] * eigvals[keep]

    n_parts = connected_components(adj, directed=False, return_labels=False)
    if n_parts > 1:
        warnings.warn(
            f"The graph has {n_parts} connected components. The leading "
            f"eigenspace is then spanned by their indicator vectors, so every "
            f"node in a component receives the same coordinates and the "
            f"spectral initialization separates nothing within one. Pass "
            f"`initialization='random'` or initialize each component "
            f"separately.",
            UserWarning,
            stacklevel=2,
        )

    rescale(embedding, inplace=True)

    timer.__exit__()

    return np.ascontiguousarray(embedding)
