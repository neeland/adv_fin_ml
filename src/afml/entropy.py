"""Entropy of price moves (AFML ch. 18): how far is the tape from a fair coin?"""

from __future__ import annotations

import numpy as np


def encode_signs(price) -> np.ndarray:
    """Binary encoding (AFML 18.5.1): 1 for an up-move, 0 for a down-move, no-change dropped."""
    d = np.diff(np.asarray(price, dtype=float))
    return (d[d != 0] > 0).astype(np.int8)


def block_entropy(msg, w: int = 4) -> float:
    """Plug-in (maximum likelihood) entropy in bits per symbol, from non-overlapping words.

    H = -(1/w)·Σ p(word)·log2 p(word). A fair coin gives 1. With few words the estimate is
    biased *down*, so compare messages of equal length only.
    """
    msg = np.asarray(msg, dtype=np.int64)
    words = msg[: len(msg) // w * w].reshape(-1, w) @ (1 << np.arange(w))
    p = np.bincount(words, minlength=2**w) / len(words)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum() / w)


def predictability(msg, w: int = 4, n_shuffles: int = 20,
                   rng: np.random.Generator | None = None) -> float:
    """Bits per symbol that *order* explains: mean entropy of shuffled copies minus the entropy.

    Shuffling keeps the share of up-moves and the sample size, so both the drift and the
    small-sample bias cancel. 0 means the sequence looks like independent draws.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    base = np.mean([block_entropy(rng.permutation(msg), w) for _ in range(n_shuffles)])
    return float(base - block_entropy(msg, w))
