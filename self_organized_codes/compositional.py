"""Compositional (factorized) roles: scaling the message set by structure.

A flat model keeps ``R`` atomic words apart by local pairwise repulsion, which does not scale: as
``R`` grows the words fragment and roles are lost. Here a role is instead a tuple of ``m`` features,
each taking ``k`` values, so ``R = k ** m``. The vector is split into ``m`` blocks; feature ``b`` is
self-organized independently in block ``b`` by the ordinary population dynamics as a ``k``-word code.
The full code is the Cartesian product of the blocks: the word of role ``(r_0, ..., r_{m-1})`` is the
concatenation of each block's word for its feature value.

Two product words of different roles differ in at least one block, so the product's minimum distance
is the smallest block distance, and all ``k ** m`` roles are kept exactly when every block keeps its
``k`` roles. This tests whether structure lets self-organization scale where the flat model collapses.
"""

import itertools
from typing import Any

import numpy as np

from self_organized_codes.analysis import Codebook, decoding_error, extract_code, top_word_indices
from self_organized_codes.codes import min_distance
from self_organized_codes.config import SimConfig
from self_organized_codes.simulation import Simulation


def _block_top_words(nodes: list, k: int, radius: int, min_share: float = 0.02) -> np.ndarray | None:
    """Extract one word per role from a block's population, ordered by role.

    :param nodes: the block's population.
    :param k: number of feature values (roles) expected in the block.
    :param radius: clustering radius for code extraction.
    :param min_share: minimum weight share for a cluster to count.
    :return: ``(k, block_len)`` array of the heaviest word per role, or ``None`` if some role is lost.
    """
    code = extract_code(nodes, k, radius, min_share)
    top = top_word_indices(code)
    if len(top) < k:
        return None
    words = code.words[top]
    roles = code.roles[top]
    return words[np.argsort(roles)]


def compositional_metrics(
    n: int, m: int, k: int, noise: float, base: dict[str, Any] | None = None, seed: int = 0, trials: int = 2000
) -> dict[str, Any]:
    """Run ``m`` independent blocks and measure the product code they form.

    :param n: full vector length; split into ``m`` blocks of ``n // m`` bits.
    :param m: number of features (blocks); the role set has ``k ** m`` roles.
    :param k: number of values per feature (roles per block).
    :param noise: per-bit channel flip probability.
    :param base: extra :class:`SimConfig` overrides shared by all blocks (``merge_radius`` is capped at the block length).
    :param seed: base seed; block ``b`` uses ``seed * m + b``.
    :param trials: codewords transmitted in the product-code decoding test.
    :return: flat metrics dictionary (``R``, ``block_len``, ``d_top``, ``roles_covered``, ``roles_full``, ``word_error``).
    :raises ValueError: if ``n < m``.
    """
    base = dict(base or {})
    base.pop("n", None)
    base.pop("n_roles", None)
    base.pop("noise", None)
    base.pop("seed", None)
    block_len = n // m
    if block_len < 1:
        raise ValueError("n must be at least m")
    radius = min(int(base.pop("merge_radius", 2)), block_len)

    blocks: list[np.ndarray | None] = []
    for b in range(m):
        cfg = SimConfig(n=block_len, n_roles=k, noise=noise, merge_radius=radius, seed=seed * m + b, **base)
        sim = Simulation(cfg)
        sim.run()
        blocks.append(_block_top_words(sim.nodes, k, radius))

    R = k**m
    result: dict[str, Any] = {"n": n, "m": m, "k": k, "R": R, "block_len": block_len, "noise": noise}
    if any(b is None for b in blocks):
        kept = sum(k for b in blocks if b is not None)
        result.update(d_top=None, roles_covered=kept, roles_full=False, word_error=None)
        return result

    words = np.asarray(
        [np.concatenate([blocks[b][combo[b]] for b in range(m)]) for combo in itertools.product(range(k), repeat=m)],
        dtype=np.uint8,
    )
    rng = np.random.default_rng(seed)
    code = Codebook(words=words, weights=np.ones(R), roles=np.arange(R), purity=np.ones(R))
    word_err, _ = decoding_error(code, noise, trials, rng)
    result.update(d_top=min_distance(words), roles_covered=R, roles_full=True, word_error=word_err)
    return result
