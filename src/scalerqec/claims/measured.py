"""The probability in a theorem, measured::

    logical_error_rate(memory, p=0.1, x=1)

This is an independent check. Each shot prepares a state that the theorem begins with, runs the circuit with the noise, gives the measured
bits to the decoder, and looks whether the event in ``ℙ[ … ]`` happens. Nothing here uses the errors that the proof talks about.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from functools import reduce
from itertools import pairwise
from numbers import Real
from typing import TYPE_CHECKING, Any, NoReturn

import numpy as np
import stim

from ..auto import Answer
from ..language.expressions import Binary, Expression, Unary
from ..language.shown import listed
from ..logicalq._algebra import Word, bits
from ..rare.estimate import binomial_interval
from .assertion import comparisons
from .ends import at, polynomial

if TYPE_CHECKING:
    from .rates import Compared, Experiment
    from .theorems import Theorem

FIRST, MOST = 1 << 14, 1 << 20
"""So many shots at once, in the beginning and later."""
CHANCE = 1e-6
"""A theorem that holds is this seldom said to differ from the shots."""


@dataclass(eq=False)
class Measured(Answer):
    """How often the event of a theorem happens in shots: a cross-check, and no part of the proof.

    `print` shows what the theorem says, and then what was measured. `ler`, `low` and `high` are the measured probability with its 95 % interval, `shots` is their number.

    Attributes:
        event: The event with the values, as in ``ℙ[ Z̄(q) ≠ (−1)^(x ⊕ c) ] for p = 0.1 and x = 1``.
        says: What the theorem says: for each end its sign, its value, and how the theorem writes it.
        status: Whether the theorem is proved.
    """

    event: str = ""
    says: tuple[tuple[str, float, str], ...] = ()
    status: str = ""

    def __str__(self) -> str:
        width = (self.high - self.low) / self.high if self.high else 1.0
        digits = int(np.clip(np.ceil(-np.log10(width)) + 1, 2, 6)) if width else 6

        def text(x: float) -> str:
            return f"{x:.{digits}g}"

        proved = "proved" if self.status[:1] in "✓○" else "claimed"
        lines = [
            self.event,
            f"  {proved}: {self._ends}",
            *(f"  {self.status}" for _ in range(proved == "claimed")),
            f"  cross-check by measurement: {text(self.ler)}, 95 % interval {text(self.low)} to {text(self.high)}, {self.shots:,} shots",
            *(f"  warning: {w}" for w in self.warnings),
        ]
        return "\n".join(lines)

    __repr__ = __str__

    @property
    def _ends(self) -> str:
        ends = [(sign, f"{x:.6g}" + f" = {of}" * (of != f"{x:.6g}")) for sign, x, of in self.says]
        if len(ends) == 2:
            return f"from {ends[0][1]} to {ends[1][1]}"
        ((sign, text),) = ends
        return {"=": "", "≤": "at most ", "≥": "at least "}[sign] + text

    def at(self, scale: float) -> NoReturn:
        """There are no other scales: ask for another value of the parameter."""
        raise ValueError("a theorem has no scales: ask for another value of its parameter")

    def diagnose(self, seconds: float = 30.0, **options: Any) -> NoReturn:
        """There is no diagnosis: a theorem has a table with all cases."""
        raise ValueError(
            "there is no diagnosis of a theorem: .table shows its cases, and .proof its derivation"
        )


def shots_of(of: Theorem, p: Fraction, values: int) -> tuple[stim.Circuit, list[Compared]]:
    """What is run: a state of the theorem, the program with the noise, and last the operators in the event, one result for each.

    Args:
        of: The theorem.
        p: The parameter of the noise.
        values: The bits of the theorem, as one number.

    Returns:
        The circuit, and the comparisons in the event.
    """
    e = of.experiment
    if (state := e.state(values)) is None:
        raise ValueError(
            f"no state has these values at the beginning: {listed(map(str, of.tree.known))}"
        )
    program = of.noise(float(p)).apply(e.circuit, unproved=True)
    if program.num_measurements != e.size:
        raise ValueError(f"{of.noise.title} adds results to the program")
    compared = [e.compared(x, e.after) for x in comparisons(e.event)]
    operators = [x.word for x in compared if x.word.qubits]
    last = stim.Circuit("\n".join("MPP " + _product(w) for w in operators))
    return state.to_circuit("elimination") + program + last, compared


def _product(word: Word) -> str:
    return "*".join(f"{word.letter(q)}{q}" for q in bits(word.qubits))


def happens(e: Experiment, unequal: list[np.ndarray]) -> np.ndarray:
    """In which shots the event happens, if this says for each comparison in which shots its two sides differ."""
    left = iter(unequal)

    def of(x: Expression) -> np.ndarray:
        if isinstance(x, Unary):
            return ~of(x.of)
        assert isinstance(x, Binary)
        if x.sign in ("∧", "∨"):
            parts = [*map(of, x.parts)]
            return reduce(np.logical_and if x.sign == "∧" else np.logical_or, parts)
        differ = next(left)
        return differ if x.sign == "≠" else ~differ

    return of(e.event)


def counted(
    of: Theorem, sampler: Any, compared: list[Compared], values: int, shots: int
) -> tuple[int, int]:
    """In how many of so many shots the event happens, and in how many the decoder has no answer."""
    e = of.experiment
    found = sampler.sample(shots)
    own, last = found[:, : e.size], iter(found[:, e.size :].T)

    def odd(sum_: int) -> np.ndarray:
        """The XOR of these results and of these bits of the theorem."""
        one = (sum_ >> e.size & values).bit_count() % 2 == 1
        ones = [i for i in bits(sum_) if i < e.size]
        return (own[:, ones].sum(axis=1) % 2 == 1) ^ one

    asked = [e.sum_in(c, of.tree.decoder) for c in e.detectors]
    syndromes = np.stack([odd(s) ^ added for s, added in asked], axis=1)
    answers, none = of.built.attempt(np.packbits(syndromes, axis=1, bitorder="little"))
    answered = np.unpackbits(answers, axis=1, bitorder="little")
    first, unequal = e.size + len(e.bits), []
    for x in compared:
        differ = odd(x.sum & (1 << first) - 1) ^ x.sign
        for k in bits(x.sum >> first):
            differ = differ ^ answered[:, k].astype(bool)
        if x.word.qubits:
            differ = differ ^ next(last)
        unequal.append(differ | none.astype(bool))  # no answer is equal to nothing
    return int(happens(e, unequal).sum()), int(none.sum())


def measured(
    of: Theorem,
    p: Real | float | None = None,
    *,
    rel_err: float | None = 0.05,
    seconds: float | None = 60.0,
    seed: int = 0,
    **values: Any,
) -> Measured:
    """Measures the probability in a theorem. This is what `logical_error_rate` does with a theorem.

    Args:
        of: The theorem.
        p: The parameter of the noise. It can also be given by its name.
        rel_err, seconds, seed: As in `logical_error_rate`.
        values: The bits of the theorem, such as ``x=1``. One that is missing is 0.

    Raises:
        ValueError: If the theorem says nothing about such a value, or a name is unknown.
        NoRule: If the program or the event has something that cannot be measured yet.
    """
    e = of.experiment
    number, bit = _values(of, p, values)
    ones = sum(v << i for i, v in enumerate(bit.values()))
    circuit, compared = shots_of(of, number, ones)
    sampler = circuit.compile_sampler(seed=seed)
    start, shots, hits, silent, size = time.monotonic(), 0, 0, 0, FIRST
    while True:
        more = counted(of, sampler, compared, ones, size)
        shots, hits, silent = shots + size, hits + more[0], silent + more[1]
        spent = time.monotonic() - start
        if rel_err is not None and hits and (1 - hits / shots) / hits <= rel_err**2:
            break
        if seconds is not None and spent >= seconds:
            break
        size = min(2 * size, MOST)
        if seconds is not None:
            size = min(size, max(FIRST // 16, int(shots / max(spent, 1e-3) * (seconds - spent))))
    rate = hits / shots
    says = tuple(
        (sign, float(at(polynomial(end, e.parameter), number)), str(end))
        for sign, end in of.tree.ends
    )
    warnings = []
    low, high = binomial_interval(hits, shots, 1 - CHANCE)
    if any(
        low > x if s == "≤" else high < x if s == "≥" else not low <= x <= high for s, x, _ in says
    ):
        warnings.append(
            f"these two differ. If the theorem holds, less than one run in {1 / CHANCE:,.0f} is so far away"
        )
    if e.depends and (rest := [name for name in of.tree.bits if name not in values]):
        warnings.append(
            f"the probability depends on {listed(of.tree.bits)}, and this is only for {listed(f'{name} = 0' for name in rest)}"
        )
    if silent:
        warnings.append(
            f"{of.decoder.name} has no answer in {silent:,} shots, and ⊥ is equal to nothing"
        )
    given = [
        f"{e.parameter} = {number if isinstance(p, Fraction) else float(number)}",
        *(f"{n} = {v}" for n, v in bit.items()),
    ]
    given = [", ".join(given[:-1]), given[-1]] if len(given) > 1 else given
    return Measured(
        ler=rate,
        low=(ends := binomial_interval(hits, shots))[0],
        high=ends[1],
        method="monte_carlo",
        std_err=float(np.sqrt(rate * (1 - rate) / shots)) if hits else np.inf,
        shots=shots,
        decodes=shots,
        seconds=time.monotonic() - start,
        warnings=tuple(warnings),
        reason="Each shot runs the program, the noise and the decoder of the theorem, and looks whether the event happens.",
        noise=" and ".join(dict.fromkeys(x.errors for x in of.tree.every if x.noise)),
        decoder=str(of.tree.decoder),
        event=f"ℙ[ {of.tree.whole} ] for {' and '.join(given)}",
        says=says,
        status=of.proof.status.text,
    )


def _values(of: Theorem, p: Any, values: Mapping[str, Any]) -> tuple[Fraction, dict[str, int]]:
    """The parameter, and each bit."""
    e, tree = of.experiment, of.tree
    names = {**values}
    p = names.pop(e.parameter, p)
    bit = dict[str, Any]()
    for name, own in tree.bits.items():
        given = names.pop(name, [0] * len(own))
        given = [given] if own == (name,) and not isinstance(given, list) else [*given]
        if len(given) != len(own):
            raise ValueError(f"{name} has {len(own)} bits, not {len(given)}")
        bit |= zip(own, given)
    if names:
        has = ", ".join((e.parameter, *tree.bits))
        raise ValueError(
            f"{tree.name} has no {next(iter(names))}: it has {has}, and its own noise and decoder"
        )
    if p is None:
        raise ValueError(f"{tree.name} needs a value: logical_error_rate(…, {e.parameter}=0.1)")
    if not isinstance(p, Real) or isinstance(p, bool) or not np.isfinite(float(p)):
        raise ValueError(f"{e.parameter} is a number, not {p!r}")
    number = p if isinstance(p, Fraction) else Fraction(repr(float(p)))
    for part in tree.range:
        assert isinstance(part, Binary)
        row = [at(polynomial(x, e.parameter), number) for x in part.parts]
        if not all(a <= b for a, b in pairwise(row)):
            raise ValueError(
                f"{tree.name} is about {part}, and {e.parameter} = {p} is not in this range"
            )
    for name, v in bit.items():
        if v not in (0, 1):
            raise ValueError(f"{name} is a bit, 0 or 1, and not {v!r}")
    return number, {name: int(v) for name, v in bit.items()}


__all__ = ["Measured", "measured"]
