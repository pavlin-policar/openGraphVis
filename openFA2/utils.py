from time import time

import numpy as np
import sklearn.utils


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
