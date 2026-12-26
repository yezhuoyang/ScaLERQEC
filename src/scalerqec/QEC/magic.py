"""15-to-1 distillation of T states with perfect Clifford gates, computed exactly.

The inputs are 15 noisy copies of ``T_DAG|+>``. All 14 checks of the [[15, 1, 3]]
Reed-Muller code are measured on them, and the block is kept if all outcomes are 0. Its
logical qubit is then a better copy of ``T|+>``. (``T_DAG`` on every qubit is a logical T of
this code. Inputs ``T|+>`` would give ``T_DAG|+>``.)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StabilizerSpec:
    """A check with the same Pauli operator, X or Z, on the qubits of its support."""

    pauli: str
    support: tuple[int, ...]


class MGDDistillation:
    """The 15-to-1 protocol. ``stabilizers`` are its 14 checks.

    Example::

        accepted, state = MGDDistillation().output(p=0.01)
        error = 1 - MGDDistillation.fidelity_to_T(state)     # 3.6e-05, about 35 p^3
    """

    def __init__(self) -> None:
        def where(*bits):
            """The qubits q for which q + 1 has all these bits."""
            return tuple(q for q in range(15) if all(q + 1 >> b & 1 for b in bits))

        singles = [where(b) for b in (3, 2, 1, 0)]
        pairs = [where(a, b) for a in (3, 2, 1) for b in (2, 1, 0) if b < a]
        self.stabilizers = [StabilizerSpec("X", s) for s in singles]
        self.stabilizers += [StabilizerSpec("Z", s) for s in singles + pairs]

    def output(self, p: float = 0.0) -> tuple[float, np.ndarray]:
        """Probability of success and state of the logical qubit.

        Args:
            p: Probability of a Z error on each input. That is the general case: random
                Clifford gates turn every other error of a T state into Z errors.

        Returns:
            The probability that all checks are 0, and the density matrix after that. For
            perfect inputs the probability is 1/1024, because the 10 Z checks are random.
        """
        if not 0 <= p <= 1:
            raise ValueError(f"p must be a probability, not {p}.")
        errors = np.arange(1 << 15)  # bit q: Z error on input q
        ones = np.bitwise_count(errors).astype(int)
        chance = p**ones * (1.0 - p) ** (15 - ones)
        # The bit strings of logical 0. Logical 1 has their complements.
        zero_words = [0]
        for s in self.stabilizers:
            if s.pauli == "X":
                mask = sum(1 << q for q in s.support)
                zero_words += [word ^ mask for word in zero_words]
        # The amplitude of a bit string x in the input is exp(-i pi |x| / 4) / 2^7.5, with a
        # sign for every error on a 1. A logical state is the sum of 16 strings, over 4.
        amplitude = np.zeros((2, 1 << 15), complex)
        for word in zero_words:
            for logical, x in enumerate((word, word ^ (1 << 15) - 1)):
                sign = 1 - 2 * (ones[errors & x] % 2)
                amplitude[logical] += (
                    np.exp(-0.25j * np.pi * ones[x]) / (4 * 2**7.5) * sign
                )
        state = (amplitude * chance) @ amplitude.conj().T
        accepted = float(np.trace(state).real)
        return accepted, state / accepted

    @staticmethod
    def ideal_T_state() -> np.ndarray:
        """The state ``T|+>``."""
        return np.array([1, np.exp(0.25j * np.pi)]) / np.sqrt(2)

    @staticmethod
    def fidelity_to_T(rho: np.ndarray) -> float:
        """Fidelity of a density matrix with ``T|+>``."""
        t = MGDDistillation.ideal_T_state()
        return float((t.conj() @ rho @ t).real)
