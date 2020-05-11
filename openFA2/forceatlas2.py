import numpy as np


def forceatlas2(
    A: np.ndarray,
    init: np.ndarray,
    scaling_ratio: float = None,
    distributed_attraction: bool = False,
    gravity: float = 1,
    strong_gravity: bool = False,
    lin_log_mode: bool = False,
    n_iter: int = 1000,
    inplace: bool = False,
) -> np.ndarray:
    embedding = np.array(init, copy=inplace)

    n_samples = A.shape[0]

    # Automatically determine scaling ratio
    if scaling_ratio is None:
        if n_samples >= 100:
            scaling_ratio = 2
        else:
            scaling_ratio = 10

    optimizer = fa2_optimizer(
        A=A,
        scaling_ratio=scaling_ratio,
        distributed_attraction=distributed_attraction,
        gravity=gravity,
        strong_gravity=strong_gravity,
        lin_log_mode=lin_log_mode,
    )
    return optimizer(embedding, n_iter=n_iter)


class fa2_optimizer:
    def __init__(
        self,
        A: np.ndarray,
        scaling_ratio: float = 2,
        distributed_attraction: bool = False,
        gravity: float = 1,
        strong_gravity: bool = False,
        lin_log_mode: bool = False,
        speed: float = 1,
        speed_efficiency: float = 1,
        jitter_tol: float = 1,
    ):
        self.A = A
        self.n_samples = A.shape[0]
        self.degrees = np.ravel(np.sum(A, axis=0))
        self.mass = self.degrees + 1

        self.scaling_ratio = scaling_ratio
        self.distributed_attraction = distributed_attraction
        self.gravity = gravity
        self.strong_gravity = strong_gravity
        self.lin_log_mode = lin_log_mode
        self.speed = speed
        self.speed_efficiency = speed_efficiency
        self.jitter_tol = jitter_tol

        self.previous_gradient = None

    def __call__(self, embedding, n_iter):
        gradient = np.zeros_like(embedding)
        for iteration in range(n_iter):
            previous_gradient = gradient
            gradient = exact_gradient(
                self.A,
                embedding,
                self.mass,
                scaling_ratio=self.scaling_ratio,
                distributed_attraction=self.distributed_attraction,
                gravity=self.gravity,
                strong_gravity=self.strong_gravity,
                lin_log_mode=self.lin_log_mode,
            )

            point_swing = np.linalg.norm(previous_gradient - gradient, axis=1)
            global_swinging = np.sum(self.mass * point_swing)
            global_traction = np.sum(
                0.5 * self.mass * np.linalg.norm(previous_gradient + gradient, axis=1)
            )

            optimal_jitter_tol = 0.05 * np.sqrt(self.n_samples)
            jitter = self.jitter_tol * np.clip(
                optimal_jitter_tol * global_traction / (self.n_samples ** 2),
                a_min=np.sqrt(optimal_jitter_tol),
                a_max=10,
            )

            min_speed_efficiency = 0.05

            # Protective against erratic behavior
            if global_swinging / global_traction:
                if self.speed_efficiency > min_speed_efficiency:
                    self.speed_efficiency *= 0.5
                jitter = max(jitter, self.jitter_tol)

            if global_swinging == 0:
                target_speed = np.inf
            else:
                target_speed = (
                    jitter * self.speed_efficiency * global_traction / global_swinging
                )

            if global_swinging > jitter * global_traction:
                if self.speed_efficiency > min_speed_efficiency:
                    self.speed_efficiency *= 0.7
            elif self.speed < 1000:
                self.speed_efficiency *= 1.3

            # But the speed shoudn't rise too much too quickly, since it would
            # make the convergence drop dramatically.
            max_rise = 0.5
            self.speed += min(target_speed - self.speed, max_rise * self.speed)

            factor = self.speed / (1 + np.sqrt(self.speed * point_swing))

            embedding += factor[:, None] * gradient

        return embedding


def exact_gradient(
    A: np.ndarray,
    embedding: np.ndarray,
    mass: np.ndarray,
    scaling_ratio: float = 2,
    distributed_attraction: bool = False,
    gravity: float = 1,
    strong_gravity: bool = False,
    lin_log_mode: bool = False,
) -> np.ndarray:
    """Calculate the update step."""
    dx = embedding[:, 0, np.newaxis] - embedding[:, 0]
    dy = embedding[:, 1, np.newaxis] - embedding[:, 1]
    delta = np.stack((dx, dy), axis=0)
    dists = np.linalg.norm(delta, axis=0)
    np.clip(dists, 0.01, None, out=dists)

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

    return F_attr - F_rep - F_gravity
