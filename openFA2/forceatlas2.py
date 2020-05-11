import numpy as np


def forceatlas2(
    A: np.ndarray,
    init: np.ndarray,
    scaling_ratio: float = 2,
    distributed_attraction: bool = False,
    gravity: float = 1,
    strong_gravity: bool = False,
    lin_log_mode: bool = False,
    n_iter: int = 1000,
    learning_rate: float = 0.01,
    inplace: bool = False,
) -> np.ndarray:
    embedding = np.array(init, copy=inplace)

    degrees = np.ravel(np.sum(A, axis=0))
    mass = degrees + 1

    for iteration in range(n_iter):
        dx = embedding[:, 0, np.newaxis] - embedding[:, 0]
        dy = embedding[:, 1, np.newaxis] - embedding[:, 1]
        delta = np.stack((dx, dy), axis=0)
        dists = np.linalg.norm(delta, axis=0)
        np.clip(dists, 0.01, None, out=norms)

        # Repulsive forces
        F_rep = scaling_ratio * mass * mass[:, None] / dists ** 2
        np.fill_diagonal(F_rep, 0)  # Nodes don't interact with themseleves
        F_rep = np.sum(F_rep * delta, axis=1).T

        # Attractive forces
        if lin_log_mode:
            F_attr = np.sum(np.log1p(A * dists) / dists * delta, axis=1).T
        else:
            F_attr = np.sum(A * delta, axis=1).T
        if distributed_attraction:
            F_attr /= mass[:, None]

        # Gravitational forces
        if strong_gravity:
            F_gravity = scaling_ratio * gravity * mass[:, None] * embedding
        else:
            norms = np.linalg.norm(embedding, axis=1)
            np.clip(norms, 0.01, None, out=norms)
            F_gravity = (gravity * mass / norms)[:, None] * embedding

        disp = F_attr - F_rep - F_gravity

        embedding += learning_rate * disp

    return embedding
