"""Shared handling of ``random_state`` arguments."""

from typing import Optional, Union

import numpy as np

RandomState = Optional[Union[int, np.random.Generator, np.random.RandomState]]


def resolve_rng(random_state: RandomState):
    """Return an object with a NumPy-style ``choice`` method.

    ``None`` returns the ``numpy.random`` module, so draws come from NumPy's
    global generator and ``np.random.seed`` applies, as before this argument
    existed. An integer seeds a new ``numpy.random.Generator``. A
    ``Generator`` or ``RandomState`` is used as given.
    """
    if random_state is None:
        return np.random
    if isinstance(random_state, (np.random.Generator, np.random.RandomState)):
        return random_state
    if isinstance(random_state, (int, np.integer)):
        return np.random.default_rng(int(random_state))
    raise TypeError(
        "random_state must be None, an int, a numpy Generator or a RandomState, "
        f"got {type(random_state).__name__}"
    )
