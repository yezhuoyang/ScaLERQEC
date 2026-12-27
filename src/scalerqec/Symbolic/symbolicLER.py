"""The exact logical error rate of a small circuit: a number, and if possible a polynomial in the
error probability p.

**The number, for any noise.** The noise of a circuit is a list of N channels. They are independent,
and each of them does nothing or causes one of its errors. An error flips a fixed set of detectors
and observables. The probability P(x) of every pattern x of flipped outputs is found by taking the
channels one after the other::

    P(x)  <-  P(channel does nothing) * P(x)  +  sum over its errors e of P(e) * P(x ^ flips of e)

The decoder is then asked once for every syndrome that can occur, and the logical error rate is the
total probability of the patterns in which it predicts an observable wrongly. Nothing is sampled,
truncated or fitted.

**The polynomial, for one error probability.** If every channel causes an error with the *same*
probability p, and divides it among its errors in fixed proportions, then for every p ::

    LER(p) = sum over w = 0 ... N of A_w (p / L)^w (1 - p)^(N - w)

This is the case for uniform depolarizing noise, DEPOLARIZE1(p) everywhere (a ``pvalue``, or
``SIDNoiseModel(p)``): there L = 3, and A_w is the number of ways to choose w of the N places and an
X, Y or Z error for each of them such that the decoder fails. It is also the case for
``NoiseModel(p)`` and ``SD6NoiseModel(p)``, which mix DEPOLARIZE1(p), DEPOLARIZE2(p) and flips with
probability p (L = 15). It is not the case for models with several rates, such as
``SI1000NoiseModel(p)`` or ``NoiseModel(p, p_meas=...)``. For them only the number is available.

The A_w are whole numbers with up to hundreds of digits, and they are found without any rounding:
see :attr:`_Case.counts`.

The decoder is built once, for the noise of the calculation. LER(p) is the error rate of *this*
decoder at other p.
"""

from __future__ import annotations

import os
from collections import Counter
from fractions import Fraction
from functools import cached_property
from math import comb, lcm
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .. import qepg
from ..decoding import Decoder
from ..Monte.monteLER import with_noise
from ..QEC.noisemodel import said
from ..rare.estimate import doubts
from ..sampling import CircuitLike, circuit_text, clifford_circuit

if TYPE_CHECKING:
    import sympy

    from ..QEC.noisemodel import NoiseModel
    from ..QEC.qeccircuit import StabCode

# the largest number of outputs: all observables, and the detectors that the decoder uses
MAX_BITS = 22


class SymbolicLERcalc:
    """Exact logical error rates of small circuits.

    Every ``calculate_...`` method prints and returns the logical error rate. After it, if every
    noise channel acts with the same probability p (see the top of this module), the other methods
    answer questions about the same circuit and decoder at any p. Nothing is kept from earlier
    circuits.

    The number of outputs, that is, of observables and of detectors that the decoder uses, is
    limited to 22, because there is a table of all 2^22 patterns. (Matching does not use the
    detectors of the other basis in a memory experiment.) The number of noise channels is not
    limited.

    Args:
        error_rate: The ``pvalue`` for calls of :meth:`calculate_LER_from_file` without one. 0 means
            the noise that is written in the file.
        decoder: By default PyMatching if it suits the circuit, otherwise BP+OSD; the printed line
            names it. Or one of the names "pymatching", "correlated", "correlated_by_basis", "bposd"
            and "certified", a function that builds a decoder from a stim.DetectorErrorModel, a
            sinter.Decoder, or an object with ``decode_batch``; see
            :class:`scalerqec.decoding.Decoder`.
    """

    def __init__(self, error_rate: float = 0, decoder: Any = None) -> None:
        self._error_rate = error_rate
        self._decoder = decoder
        self._case: _Case | None = None

    def calculate_LER_from_file(
        self, filepath: str | os.PathLike[str], pvalue: float | None = None
    ) -> float:
        """The logical error rate of a circuit in a Stim file.

        Args:
            filepath: The file.
            pvalue: Strength of uniform depolarizing noise, DEPOLARIZE1(pvalue) in front of every
                gate and measurement on each of its qubits. It replaces noise that is written in the
                file. Without it, the noise in the file is used.
        """
        self._case = None  # if this circuit is refused, no answers about the last one
        pvalue = pvalue if pvalue is not None else self._error_rate or None
        return self._calculate(*with_noise(Path(filepath), pvalue))

    def calculate_LER_from_stim_circuit(self, circuit: CircuitLike) -> float:
        """The logical error rate of a circuit with the noise that is written in it.

        Args:
            circuit: The text of the circuit, or a stim.Circuit.
        """
        self._case = None
        return self._calculate(*with_noise(circuit, None))

    def calculate_LER_from_StabCode(
        self, qeccirc: StabCode, noise_model: NoiseModel | None = None
    ) -> float:
        """The logical error rate of the memory experiment of a stabilizer code.

        Args:
            qeccirc: The code. Its circuit is compiled and gets the noise of ``noise_model``, once:
                a noise model that is attached to the code is not added to it.
            noise_model: Any noise model with a method ``apply``; None takes the one attached to the
                code.
        """
        self._case = None
        noise_model = qeccirc.noisemodel if noise_model is None else noise_model
        if noise_model is None:
            raise ValueError("give a noise_model, or attach one to the code")
        qeccirc.construct_circuit()
        assert qeccirc.stimcirc is not None
        noisy = noise_model.apply(qeccirc.stimcirc.without_noise())
        return self._calculate(noisy, said(noise_model))

    def _calculate(self, circuit: CircuitLike, noise: str) -> float:
        case = _Case(circuit, self._decoder)
        ler = case.ler()
        self._case = case
        print(
            f"Exact LER = {ler:.10g} for {noise}: {len(case.channels)} noise channels, "
            f"{len(case.seen)} detectors in use, decoder {case.decoder.name}"
        )
        for warning in case.warnings:
            print(f"  warning: {warning}")
        return ler

    @property
    def _current(self) -> _Case:
        if self._case is None:
            raise ValueError("calculate the logical error rate of a circuit first")
        return self._case

    @property
    def _num_noise(self) -> int:
        return len(self._current.channels)

    def get_totalnoise(self) -> int:
        """The number N of noise channels: for uniform depolarizing noise, the number of places
        where an error can happen.
        """
        return self._num_noise

    def evaluate_LER(self, pval: float) -> float:
        """LER(pval), by the polynomial and without rounding errors.

        Raises:
            ValueError: If the noise has no single p, as explained at the top of this module.
        """
        return self._current.polynomial_at(pval, range(self._num_noise + 1))

    def evaluate_LER_subspace(self, pval: float, weight: int) -> float:
        """The part of LER(pval) in which exactly ``weight`` channels cause an error: P(weight and
        failure).
        """
        return self._current.polynomial_at(pval, [self._checked(weight)])

    def subspace_LER(self, weight: int) -> Fraction:
        """P(failure | exactly ``weight`` channels cause an error), which does not depend on p: A_w
        / (C(N, w) L^w).
        """
        share, count = self._current.counts
        return Fraction(count[self._checked(weight)], comb(self._num_noise, weight) * share**weight)

    def polynomial(self) -> sympy.Expr:
        """LER(p) as a SymPy polynomial in the symbol p, with exact rational coefficients."""
        import sympy

        share, count = self._current.counts
        n, p = self._num_noise, sympy.Symbol("p")
        # (p / L)^w (1 - p)^(N - w) has the coefficient (-1)^(k - w) C(N - w, k - w) / L^w at p^k
        terms = []
        for k in range(n + 1):
            c = sum(
                Fraction((-1) ** (k - w) * comb(n - w, k - w) * count[w], share**w)
                for w in range(k + 1)
            )
            terms.append(sympy.Rational(c.numerator, c.denominator) * p**k)
        return sympy.Add(*terms)

    def _checked(self, weight: int) -> int:
        if not 0 <= weight <= self._num_noise:
            raise ValueError(f"weight is {weight}, but there are {self._num_noise} noise channels")
        return weight


class _Case:
    """One noisy circuit with a decoder.

    A pattern of flipped outputs is a number: one bit for every detector in use, then one for every
    observable.
    """

    def __init__(self, circuit: CircuitLike, decoder: Any):
        text = circuit_text(circuit)
        if (written := clifford_circuit(text, "SymbolicLERcalc")) == written.without_noise():
            raise ValueError(
                "without noise nothing fails, and a decoder has nothing to go by: choose an error "
                "rate above 0"
            )
        self.decoder = Decoder(text, decoder)
        detectors, observables = self.decoder.num_detectors, self.decoder.num_observables
        if observables == 0:
            raise ValueError("the circuit has no observable, so it cannot fail")
        self.seen = np.flatnonzero(self.decoder.sees)
        self.bits = len(self.seen) + observables
        if self.bits > MAX_BITS:
            raise ValueError(
                f"{self.bits} detectors and observables are too many for the exact method (limit "
                f"{MAX_BITS})"
            )
        place = {
            output: i
            for i, output in enumerate(
                [*self.seen.tolist(), *range(detectors, detectors + observables)]
            )
        }
        faults = qepg.compile_QEPG(text).faults()
        channels: dict[int, dict[int, float]] = {}  # of every channel: pattern -> probability
        for i, (c, p) in enumerate(zip(faults["channel"].tolist(), faults["probability"].tolist())):
            flipped = faults["bits"][faults["start"][i] : faults["start"][i + 1]].tolist()
            channel, pattern = (
                channels.setdefault(c, {}),
                sum(1 << place[x] for x in flipped if x in place),
            )
            channel[pattern] = channel.get(pattern, 0.0) + p
        self.channels = list(channels.values())
        self.warnings: tuple[str, ...] = ()  # after `ler`

    def ler(self) -> float:
        """The logical error rate, by the recursion at the top of this module.

        All terms are positive: no digits are lost.
        """
        index = np.arange(1 << self.bits)
        table = (index == 0).astype(float)
        for channel in self.channels:
            quiet = max(0.0, 1 - sum(channel.values()))
            table = quiet * table + sum(
                p * table[index ^ pattern] for pattern, p in channel.items()
            )
        wrong = self._wrong(table > 0)
        each = table.reshape(-1, len(self._silent)).sum(axis=0)  # of every syndrome
        which = f"of the {np.count_nonzero(each):,} syndromes that can occur"
        self.warnings = doubts(
            self.decoder, self._marks, which, f"probability {each[self._silent].sum():.2g}"
        )
        return float(table[wrong].sum())

    @cached_property
    def counts(self) -> tuple[int, list[int]]:
        """L and [A_0 ... A_N] of the polynomial.

        One could use the recursion of `ler` with a list of N + 1 whole numbers for every pattern.
        But these lists soon take gigabytes, and MacWilliams' identity gives the same numbers: for m
        output bits,

            sum over w of A_w z^w = 2^-m * sum over s of F(s) * product over the channels of (1 +
            v(s) z).

        Here s runs over all 2^m sets of outputs, F(s) is the sum of (-1)^(s . x) over the patterns
        x for which the decoder fails, and v(s) is the sum of (-1)^(s . flips) over the errors of a
        channel, in units of p / L.
        """
        channels = self._whole_numbers()
        share, n = sum(channels[0].values()), len(channels)
        index = np.arange(1 << self.bits)
        possible = index == 0
        for channel in channels:
            possible = np.any([possible, *(possible[index ^ x] for x in channel)], axis=0)
        transform = self._wrong(possible).astype(float)  # whole numbers up to 2^44: exact
        for i in range(self.bits):
            pairs = transform.reshape(-1, 2, 1 << i)
            transform = np.stack([pairs[:, 0] + pairs[:, 1], pairs[:, 0] - pairs[:, 1]], axis=1)
        # A product depends only on how many channels have each value of v, and there are few
        # values.
        channels_with: dict[int, np.ndarray] = {}
        for errors, times in Counter(frozenset(channel.items()) for channel in channels).items():
            v = sum(
                k * (1 - 2 * (np.bitwise_count(index & x) & 1).astype(np.int64)) for x, k in errors
            )
            for value in (np.flatnonzero(np.bincount(v + share)) - share).tolist():
                channels_with[value] = channels_with.get(value, 0) + times * (v == value)
        powers, place = np.unique(
            np.stack(list(channels_with.values()), axis=1), axis=0, return_inverse=True
        )
        factor = np.bincount(place.ravel(), transform.ravel()).tolist()
        # Take z = 2^shift, larger than every A_w: then the A_w are the digits of the result.
        shift = ((share + 1) ** n).bit_length()
        products = {tuple(row): int(f) for row, f in zip(powers.tolist(), factor) if f}
        total = _sum_of_products(products, list(channels_with), shift) >> self.bits
        return share, [total >> shift * w & (1 << shift) - 1 for w in range(n + 1)]

    def _whole_numbers(self) -> list[dict[int, int]]:
        """The channels with probabilities in units of p / L, for the smallest L for which these are
        whole numbers.
        """
        totals = [sum(channel.values()) for channel in self.channels]
        if not totals or max(totals) > min(totals) * (1 + 1e-9):
            rates = f"from {min(totals):g} to {max(totals):g}" if totals else "0"
            raise ValueError(
                "there is no polynomial in one p: the channels cause errors with probabilities "
                f"{rates}. "
                "Calculate the logical error rate for every noise strength instead"
            )
        shares = []
        for channel, total in zip(self.channels, totals):
            shares.append(
                {x: Fraction(p / total).limit_denominator(1000) for x, p in channel.items()}
            )
            if any(abs(shares[-1][x] - p / total) > 1e-9 for x, p in channel.items()):
                raise ValueError(
                    "there is no exact polynomial: a channel divides its errors in other than "
                    "simple fractions"
                )
        share = lcm(*(k.denominator for channel in shares for k in channel.values()))
        return [{x: int(k * share) for x, k in channel.items()} for channel in shares]

    def polynomial_at(self, p: float, weights: Any) -> float:
        """The terms of the polynomial for the given weights, added up as one fraction of whole
        numbers.
        """
        rate = Fraction(p if isinstance(p, (int, Fraction)) else float(p))
        if not 0 <= rate <= 1:
            raise ValueError("p must lie between 0 and 1")
        (share, count), n = self.counts, len(self.channels)
        a, d = rate.numerator, rate.denominator
        total: int = sum(count[w] * a**w * (share * (d - a)) ** (n - w) for w in weights)
        unit: int = (share * d) ** n
        return total / unit

    def _wrong(self, possible: np.ndarray) -> np.ndarray:
        """For every possible pattern: does the decoder predict its observables wrongly?

        For others the answer means nothing.
        """
        size, observables = 1 << len(self.seen), self.decoder.num_observables
        predicted, self._silent = np.zeros(size, np.int64), np.zeros(size, bool)
        # PyMatching refuses some impossible ones
        syndromes = np.flatnonzero(possible.reshape(-1, size).any(axis=0))
        self._marks: Counter[str] = Counter()
        for block in np.array_split(syndromes, len(syndromes) // self.decoder.batch + 1):
            det = np.zeros((len(block), self.decoder.num_detectors), np.uint8)
            det[:, self.seen] = block[:, None] >> np.arange(len(self.seen)) & 1
            packed = np.packbits(det, axis=1, bitorder="little")
            answer = np.unpackbits(
                self.decoder(packed), axis=1, count=observables, bitorder="little"
            )
            predicted[block] = answer @ (1 << np.arange(observables))
            self._silent[block] = self.decoder.silent(packed)
            self._marks.update(self.decoder.marks(packed))
        predicted[self._silent] = -1  # no answer is wrong
        pattern = np.arange(len(possible))
        wrong: np.ndarray = predicted[pattern % size] != pattern // size
        return wrong


def _sum_of_products(products: dict[tuple[int, ...], int], values: list[int], shift: int) -> int:
    """The sum of factor * product over j of (1 + values[j] z)^powers[j] at z = 2^shift, for
    products {powers: factor}.
    """
    if not values:
        return sum(products.values())
    rest: dict[int, dict[tuple[int, ...], int]] = {}
    for (power, *others), factor in products.items():
        rest.setdefault(power, {})[tuple(others)] = factor
    total = 0
    for power in range(max(rest, default=0), -1, -1):  # Horner's rule in the first bracket
        total += values[0] * (total << shift)
        if power in rest:
            total += _sum_of_products(rest[power], values[1:], shift)
    return total
