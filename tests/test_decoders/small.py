"""Small circuits and models that several of these tests share."""

import numpy as np
import stim

from scalerqec.decoder_language import WrittenDecoder, decoder

HAMMING = np.array([[k >> i & 1 for k in range(1, 8)] for i in range(3)], dtype=np.uint8)
"""The checks of Steane's code: an error flips up to three of them."""


def tried(text: str) -> WrittenDecoder:
    """A decoder that can be used, although Lean has not checked it."""
    return decoder(text).compile(unproved=True)


SOME = "{ any s } ↦ { c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) }"
LIGHTEST = f"{SOME[:-2]} ∧ ∀ T, ∂T = s → weight(C) ≤ weight(T) }}"
"""What `explains` and `lightest` are short for."""


def about(condition: str) -> str:
    """What `corrects T | …` is short for."""
    return f"∀ T, {condition}: {{ s = ∂T }} ↦ {{ c = L(T) }}"


def surface(distance: int, rounds: int, p: float, **more: float) -> stim.Circuit:
    """A memory in the rotated surface code, with noise on gates and measurements."""
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=p,
        before_measure_flip_probability=p,
        **more,
    )


def steane(p: float) -> stim.Circuit:
    """Bit flips on the qubits of Steane's code, and one perfect measurement of the checks."""
    out = stim.Circuit(f"R 0 1 2 3 4 5 6\nX_ERROR({p}) 0 1 2 3 4 5 6\nM 0 1 2 3 4 5 6")
    for row in HAMMING:
        out.append("DETECTOR", [stim.target_rec(int(q) - 7) for q in np.flatnonzero(row)])
    out.append("OBSERVABLE_INCLUDE", [stim.target_rec(q - 7) for q in range(7)], 0)
    return out


def every_row(n: int) -> np.ndarray:
    """All rows of `n` bits."""
    return ((np.arange(2**n)[:, None] >> np.arange(n)) & 1).astype(np.uint8)
