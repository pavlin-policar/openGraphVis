import warnings

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from openGraphVis import utils


def rescale(x, inplace=False, target_std=1.0):
    """Rescale an embedding so optimization will not have convergence issues.

    Parameters
    ----------
    x: np.ndarray

    inplace: bool

    target_std: float
        The standard deviation of the first component after rescaling. Unlike
        t-SNE, ForceAtlas2 has no early-exaggeration phase to spread a tightly
        packed layout back out, so the scale it starts at is the scale it
        works from.

    Returns
    -------
    np.ndarray
        A rescaled version of ``x``.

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
    x /= scale / target_std

    return x


def jitter(x, inplace=False, scale=0.01, random_state=None, absolute_scale=None):
    """Add jitter with small standard deviation to avoid numerical problems
    when the points overlap exactly.

    Parameters
    ----------
    x: np.ndarray

    inplace: bool

    scale: float
        The jitter's standard deviation, as a fraction of the spread of the
        first component.

    random_state: Union[int, np.random.RandomState, np.random.Generator, None]

    absolute_scale: float, optional
        The jitter's standard deviation outright, ignoring the layout's
        spread. Needed whenever *every* point coincides, which is a layout
        with no spread to take a fraction of and so the one case a relative
        jitter cannot break up -- and also the case that most needs breaking
        up, since coincident points have a zero displacement between them and
        so feel no repulsion to separate them. Prolongating a coarse layout
        produces exactly that, which is why
        :func:`~openGraphVis.multilevel.prolongate` always passes this.

    Returns
    -------
    np.ndarray
        A jittered version of ``x``.

    """
    if not inplace:
        x = np.array(x, copy=True)

    if absolute_scale is not None:
        target_std = absolute_scale
    else:
        target_std = np.std(x[:, 0]) * scale
    random_state = utils.check_random_state(random_state)
    x += random_state.normal(0, target_std, x.shape)

    return x


def random(n_samples, n_components=2, random_state=None, verbose=False):
    """Initialize an embedding using samples from an isotropic Gaussian.

    Parameters
    ----------
    n_samples: int
        The number of nodes in the graph.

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
    embedding = random_state.normal(0, 1, (n_samples, n_components))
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

    random_state: Union[int, np.random.RandomState, np.random.Generator, None]
        Seeds the starting vector handed to the eigensolver, which is what
        makes the returned embedding reproducible. If the value is an int,
        random_state is the seed used by the random number generator. If the
        value is a generator instance, then it will be used as the random
        number generator. If the value is None, the random number generator is
        the RandomState instance used by `np.random`.

    verbose: bool

    Returns
    -------
    initialization: np.ndarray

    """
    if adj.ndim != 2:
        raise ValueError("The graph adjacency matrix must be a 2-dimensional matrix.")
    if adj.shape[0] != adj.shape[1]:
        raise ValueError("The graph adjacency matrix must be a square matrix.")

    n_samples = adj.shape[0]
    # The solver builds a Krylov basis of one more vector than it returns
    if n_samples <= n_components + 1:
        raise ValueError(
            f"Spectral initialization of {n_components} components needs a graph "
            f"of more than {n_components + 1} nodes, but this graph has "
            f"{n_samples}. Use initialization='random' for graphs this small."
        )

    degrees = np.ravel(np.sum(adj, axis=1))
    if np.any(degrees == 0):
        raise ValueError(
            "Spectral initialization requires every node to have at least one "
            "edge, because an isolated node has no random walk transition "
            f"probabilities. This graph has {int(np.sum(degrees == 0))} isolated "
            "node(s). Use initialization='random' instead."
        )

    timer = utils.Timer("Calculating spectral initialization...", verbose)
    timer.__enter__()

    D = sp.diags(degrees)

    # Find leading eigenvectors. The starting vector must not be an eigenvector
    # of the problem: the constant vector is exactly the leading eigenvector, so
    # starting there collapses the Krylov space and leaves ARPACK to rebuild it
    # from its own process-global random state, which no seed here can reach. A
    # generic vector spans the leading eigenspace and keeps the solve seeded.
    # Drawing it uniformly follows sklearn.utils._arpack._init_arpack_v0().
    k = n_components + 1
    random_state = utils.check_random_state(random_state)
    v0 = random_state.uniform(-1, 1, n_samples)
    # A diffusion coordinate is a slowly decaying mode, so the eigenvalues to
    # take are the largest algebraically, not the largest in magnitude. The
    # spectrum runs over [-1, 1], and -1 belongs to the mode that alternates
    # across every edge of a bipartite graph -- meshes, lattices, trees, even
    # cycles. It is the fastest decaying mode there is, and by magnitude it
    # outranks every real coordinate.
    eigvals, eigvecs = sp.linalg.eigsh(
        adj, M=D, k=k, tol=tol, maxiter=max_iter, which="LA", v0=v0
    )
    # Sort the eigenvalues in decreasing order, and the eigenvectors with them
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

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
