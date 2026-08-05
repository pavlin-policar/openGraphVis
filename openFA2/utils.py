import logging
import multiprocessing
from time import time

import numpy as np
import sklearn.utils

log = logging.getLogger(__name__)


class Timer:
    def __init__(self, message, verbose=False):
        self.message = message
        self.start_time = time()
        self.verbose = verbose

    def __enter__(self):
        if self.verbose:
            print("===>", self.message)

    def __exit__(self, *args):
        end_time = time()
        if self.verbose:
            print("   --> Time elapsed: %.2f seconds" % (end_time - self.start_time))


def check_random_state(random_state):
    """Coerce a seed into a NumPy random number generator.

    Parameters
    ----------
    random_state: Union[int, np.random.RandomState, np.random.Generator, None]
        An integer is used to seed a fresh ``np.random.RandomState``. A
        generator instance of either flavour is returned unchanged. ``None``
        selects the global ``np.random`` generator.

    Returns
    -------
    Union[np.random.RandomState, np.random.Generator]

    """
    if isinstance(random_state, (np.random.RandomState, np.random.Generator)):
        return random_state
    return sklearn.utils.check_random_state(random_state)


def resolve_n_jobs(n_jobs):
    """Resolve a scikit-learn worker count into a positive thread count.

    ``-1`` is every core, ``-2`` every core but one, and so on.
    """
    requested = n_jobs
    n_cores = multiprocessing.cpu_count()

    if n_jobs < 0:
        # -1 means every core, so the count is offset by one before negating
        n_jobs = n_cores + n_jobs + 1

    if n_jobs <= 0:
        log.warning(
            "`n_jobs` received the value %d, which resolves to %d threads on a "
            "machine with %d cores. Defaulting to a single job.",
            requested,
            n_jobs,
            n_cores,
        )
        n_jobs = 1

    return n_jobs
