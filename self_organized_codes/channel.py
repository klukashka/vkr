"""Binary symmetric channel."""

import numpy as np


def transmit(vector: np.ndarray, noise: float, rng: np.random.Generator) -> np.ndarray:
    """Send a binary vector through a binary symmetric channel.

    Each bit flips independently with probability ``noise``.

    :param vector: 1-D ``uint8`` array of zeros and ones; not modified.
    :param noise: per-bit flip probability.
    :param rng: random generator.
    :return: a new ``uint8`` array.
    """
    if noise == 0.0:
        return vector.copy()
    flips = rng.random(vector.shape[0]) < noise
    return vector ^ flips.astype(np.uint8)


def corrupt_label(role: int, n_roles: int, noise: float, rng: np.random.Generator) -> int:
    """Send a role label through a symmetric label channel.

    With probability ``noise`` the label is replaced by a role drawn uniformly from the other ``n_roles - 1`` roles;
    otherwise it is delivered unchanged. With a single role the label is always delivered unchanged. No random number
    is drawn when ``noise`` is zero, so a run with ``noise == 0`` reproduces one that does not corrupt labels at all.

    :param role: the true role index.
    :param n_roles: number of roles, ``R``.
    :param noise: probability that the label is corrupted.
    :param rng: random generator.
    :return: the delivered role label.
    """
    if noise <= 0.0 or n_roles < 2 or rng.random() >= noise:
        return role
    other = int(rng.integers(n_roles - 1))
    return other + 1 if other >= role else other


def random_vector(n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw a uniformly random binary vector.

    :param n: vector length.
    :param rng: random generator.
    :return: a new ``uint8`` array of length ``n``.
    """
    return rng.integers(0, 2, size=n, dtype=np.uint8)
