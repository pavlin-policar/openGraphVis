from typing import Union

import numpy as np
import scipy.sparse as sp
from sklearn.base import BaseEstimator

from openFA2 import libforceatlas2
from openFA2 import initialization as initialization_scheme

# Initialize helpful types for type checking
SparseMatrix = Union[sp.csr_matrix, sp.csc_matrix, sp.coo_matrix]
DenseMatrix = Union[np.ndarray]


class ForceAtlas2(BaseEstimator):
    def __init__(
        self,
        initialization: Union[str, np.ndarray] = "random",
        scaling_ratio: float = None,
        dissuade_hubs: bool = False,
        gravity: float = 1,
        use_strong_gravity: bool = False,
        lin_log: bool = False,
        prevent_overlap: bool = False,
        point_sizes: np.ndarray = None,
        n_iter: int = 100,
        n_jobs: int = 1,
        callbacks=None,
        callbacks_every_iters=50,
        random_state=None,
        verbose=False,
    ):
        if isinstance(initialization, np.ndarray):
            if initialization.shape[1] != 2:
                raise ValueError(
                    f"The provided initialization contains a {initialization.shape[1]}"
                    "components, however openFA2 currently supports only 2 dimensions."
                )
        self.initialization = initialization

        self.scaling_ratio = scaling_ratio
        self.dissuade_hubs = dissuade_hubs
        self.gravity = gravity
        self.use_strong_gravity = use_strong_gravity
        self.lin_log = lin_log
        self.prevent_overlap = prevent_overlap
        self.point_sizes = point_sizes
        self.n_iter = n_iter
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.verbose = verbose
        self.callbacks = callbacks
        self.callbacks_every_iters = callbacks_every_iters

    def fit(self, adj: Union[SparseMatrix, DenseMatrix]):

        n_samples = adj.shape[0]

        # Automatically determine repulsive scaling ratio
        if self.scaling_ratio is None:
            if n_samples >= 100:
                scaling_ratio = 2.0
            else:
                scaling_ratio = 10.0
        else:
            scaling_ratio = self.scaling_ratio

        # Get initial point positions
        if isinstance(self.initialization, np.ndarray):
            embedding = np.array(self.initialization, copy=True)
        elif self.initialization == "random":
            embedding = initialization_scheme.random(
                adj,
                n_components=2,
                random_state=self.random_state,
                verbose=self.verbose,
            )
        elif self.initialization == "spectral":
            embedding = initialization_scheme.spectral(
                adj,
                n_components=2,
                random_state=self.random_state,
                verbose=self.verbose,
            )
        else:
            raise ValueError(
                f"Unrecognized initialization scheme `{self.initialization}`."
            )

        optimizer_params = {
            "scaling_ratio": scaling_ratio,
            "dissuade_hubs": self.dissuade_hubs,
            "gravity": self.gravity,
            "use_strong_gravity": self.use_strong_gravity,
            "lin_log": self.lin_log,
            "prevent_overlap": self.prevent_overlap,
            "point_sizes": self.point_sizes,
            "n_jobs": self.n_jobs,
            "verbose": self.verbose,
            "callbacks": self.callbacks,
            "callbacks_every_iters": self.callbacks_every_iters,
        }


def forceatlas2(
    adj: Union[SparseMatrix, DenseMatrix],
    init: np.ndarray,
    scaling_ratio: float = None,
    dissuade_hubs: bool = False,
    gravity: float = 1,
    use_strong_gravity: bool = False,
    lin_log: bool = False,
    n_iter: int = 100,
    inplace: bool = False,
    prevent_overlap: bool = False,
    point_sizes: np.ndarray = None,
    use_cpp=True,
    use_bh=False,
    theta=0.5,
    n_jobs=1,
) -> np.ndarray:
    embedding = np.array(init, copy=not inplace)

    n_samples = adj.shape[0]
    jitter_tol = 1
    speed_efficiency = 1
    speed = 1

    # Automatically determine scaling ratio
    if scaling_ratio is None:
        if n_samples >= 100:
            scaling_ratio = 2
        else:
            scaling_ratio = 10

    degrees = np.ravel(np.sum(adj, axis=0))
    mass = degrees + 1

    gradient = np.zeros_like(embedding)
    for iteration in range(n_iter):
        previous_gradient = gradient
        if use_cpp:
            gradient = libforceatlas2.gradient(
                adj,
                np.ascontiguousarray(embedding),
                mass.astype(embedding.dtype),
                scaling_ratio=scaling_ratio,
                dissuade_hubs=dissuade_hubs,
                gravity=gravity,
                strong_gravity=use_strong_gravity,
                lin_log=lin_log,
                use_bh=use_bh,
                n_jobs=n_jobs,
                theta=theta,
                # prevent_overlap=self.prevent_overlap,
                # point_sizes=self.point_sizes,
            )
        else:
            gradient = exact_gradient(
                adj.toarray(),
                embedding,
                mass,
                scaling_ratio=scaling_ratio,
                dissuade_hubs=dissuade_hubs,
                gravity=gravity,
                use_strong_gravity=use_strong_gravity,
                lin_log=lin_log,
                prevent_overlap=prevent_overlap,
                point_sizes=point_sizes,
            )

        point_swing = np.linalg.norm(previous_gradient - gradient, axis=1)
        global_swinging = np.sum(mass * point_swing)
        global_traction = np.sum(
            0.5 * mass * np.linalg.norm(previous_gradient + gradient, axis=1)
        )

        optimal_jitter_tol = 0.05 * np.sqrt(n_samples)
        jitter = jitter_tol * np.clip(
            optimal_jitter_tol * global_traction / (n_samples ** 2),
            a_min=np.sqrt(optimal_jitter_tol),
            a_max=10,
        )

        min_speed_efficiency = 0.05

        # Protective against erratic behavior
        if global_swinging / global_traction:
            if speed_efficiency > min_speed_efficiency:
                speed_efficiency *= 0.5
            jitter = max(jitter, jitter_tol)

        if global_swinging == 0:
            target_speed = np.inf
        else:
            target_speed = (
                jitter * speed_efficiency * global_traction / global_swinging
            )

        if global_swinging > jitter * global_traction:
            if speed_efficiency > min_speed_efficiency:
                speed_efficiency *= 0.7
        elif speed < 1000:
            speed_efficiency *= 1.3

        # But the speed shouldn't rise too much too quickly, since it would
        # make the convergence drop dramatically.
        max_rise = 0.5
        speed += min(target_speed - speed, max_rise * speed)

        factor = speed / (1 + np.sqrt(speed * point_swing))

        embedding += factor[:, None] * gradient

    return embedding


def exact_gradient(
    adj: Union[SparseMatrix, DenseMatrix],
    embedding: np.ndarray,
    mass: np.ndarray,
    scaling_ratio: float = 2,
    dissuade_hubs: bool = False,
    gravity: float = 1,
    use_strong_gravity: bool = False,
    lin_log: bool = False,
    prevent_overlap: bool = False,
    point_sizes: np.ndarray = None,
) -> np.ndarray:
    """Calculate the update step."""
    dx = embedding[:, 0, np.newaxis] - embedding[:, 0]
    dy = embedding[:, 1, np.newaxis] - embedding[:, 1]
    delta = np.stack((dx, dy), axis=0)
    dists = np.linalg.norm(delta, axis=0)
    if prevent_overlap:
        if point_sizes is None:
            raise ValueError(
                "If `prevent_overlap=True`, then `point_sizes` must be specified."
            )
        dists = dists - point_sizes - point_sizes[:, None]
        overlap_mask = dists < 0
    else:
        overlap_mask = np.zeros(embedding.shape[0], dtype=bool)
    np.clip(dists, 0.01, None, out=dists)

    # Repulsive forces
    F_rep = np.where(
        overlap_mask,
        100 * scaling_ratio * mass * mass[:, None],
        scaling_ratio * mass * mass[:, None] / dists ** 2,
    )
    np.fill_diagonal(F_rep, 0)  # Nodes don't interact with themseleves
    F_rep = np.sum(F_rep * delta, axis=1).T

    # Attractive forces
    if lin_log:
        if sp.issparse(adj):
            F_attr = np.log1p(adj.multiply(dists)).multiply(1 / dists).multiply(delta)
        else:
            F_attr = np.log1p(adj * dists) / dists * delta
        # If points overlapping, their attraction is zero
        F_attr = np.where(overlap_mask, 0, F_attr)
    else:
        F_attr = np.where(
            overlap_mask, 0, adj.multiply(delta) if sp.issparse(adj) else adj * delta,
        )
    F_attr = np.sum(F_attr, axis=1).T
    if dissuade_hubs:
        F_attr /= mass[:, None]

    # Gravitational forces
    if use_strong_gravity:
        F_gravity = scaling_ratio * gravity * mass[:, None] * embedding
    else:
        norms = np.linalg.norm(embedding, axis=1)
        np.clip(norms, 0.01, None, out=norms)
        F_gravity = (gravity * mass / norms)[:, None] * embedding

    return F_attr - F_rep - F_gravity
