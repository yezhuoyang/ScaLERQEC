"""Both ends of the error rate of a program that prepares a state, for the shots that are kept, with the form of theorem that is for it.

A shot is kept if every result is 0 that is 0 without errors, by the specification of the program. Then all checks of the code are measured once more without
errors, and these have to have their values, too. There is no decoder. Two forms of theorems are about this:

* `Rated` is one theorem for every p up to a limit. Both ends are formulas in p.
* `Kept` is for one p.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import replace
from fractions import Fraction

import stim

from ...certify import Unsupported
from ...logicalq import Code, Noise, Program, program
from ...logicalq._algebra import Is, Word
from ...logicalq._meaning import LETTERS, Bits, Qubits, Tick
from ...logicalq.rounds import _for_every_size
from . import outputs
from .found import FoundRate, Way, exact
from .kept import BARS, Kept
from .rated import KeptAt, Rated

COUNTS = (7, 9, 11, 13)
"""So many numbers of each formula are tried, until both ends are close at the largest p."""
CLOSE = Fraction(101, 100)
"""How far apart they may be there."""


class KeptRate(FoundRate[Kept]):
    """Both ends of the rate of an event in the shots that are kept, and both ends of how often a shot is kept."""

    def at(self, p: float | Fraction | str | None = None) -> tuple[Fraction, Fraction]:
        """Both ends of the rate at one p. A theorem for every p has them for those of `at`, and the others are calculated from its formulas."""
        return self._at(p).ends

    def often(self, p: float | Fraction | str | None = None) -> tuple[Fraction, Fraction]:
        """Both ends of the probability that a shot is kept, at one p."""
        return self._at(p).often

    def _at(self, p: float | Fraction | str | None) -> Kept | KeptAt:
        of = self.by
        if not isinstance(of, Rated):
            if p is not None and exact(p) != of.p:
                raise ValueError(f"the theorem is about p = {of.p}. `up_to` gives one for every p")
            return of
        if p is None:
            raise ValueError("the theorem is about every p, so this needs one")
        x = exact(p)
        if not 0 < x <= of.p:
            raise ValueError(f"the theorem is about 0 ≤ p ≤ {of.p}, and not about {x}")
        return KeptAt("here", of, x)


def final_checks(prepare: Program) -> Program:
    """A program that measures every check of the block `q` once: ``q, e ← FinalChecks(q)``."""
    code, typed = _code(prepare), prepare.cases[0].returned
    block = replace(next(x.type for x in typed if "q" in x.names), signs="?")
    taken = {name for x in typed for name in x.names}
    bits = next(x for x in "efghuvw" if x not in taken)
    last = len(code.sheet.checks) - 1
    return program(
        f"def FinalChecks (q : {block}) : (q : {block}, {bits} : 𝔹^{last + 1})\n"
        f"  ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), S[i](q) ↦ (−1)^{bits}[i] | i ∈ {{0..{last}}} ≔\n"
        f"  for i ∈ {{0..{last}}} {{ {bits}[i] ← M(S[i](q)) }} ;\n  return q, {bits}",
        **{code.title: _for_every_size(code)},
    )


def events(prepare: Program) -> Iterator[str]:
    """The operators of the logical qubit that have a fixed value at the end, by the specification: ``Z̄``, ``−XXX``."""
    block, code = outputs.block(prepare), _code(prepare).sheet
    (x,), (z,) = code.X, code.Z
    bars = {"X̄": x, "Ȳ": (x * z).times(1), "Z̄": z}
    for before, after in prepare.flows:
        if before != Word() or not isinstance(after, Is):
            continue
        word, all_ = after.word, sum(1 << q for q in block)
        if (word.x | word.z) & ~all_ or not word.x | word.z:
            continue
        own_x, own_z = (
            sum(1 << i for i, q in enumerate(block) if part >> q & 1) for part in (word.x, word.z)
        )
        own = Word(word.a, own_x, own_z)
        if all(own.commutes(bar) for bar in (x, z)):
            continue  # a check, or a product of some
        for name, bar in bars.items():
            if own in (bar, -bar):
                yield (
                    ("−" * (own != bar) + name) if after.sign == 0 else ("−" * (own == bar) + name)
                )
                break
        else:
            minus = (own.a - (own.x & own.z).bit_count()) % 4 == 2
            letters = "".join(
                "IXZY"[(own.x >> i & 1) + 2 * (own.z >> i & 1)] for i in range(code.n)
            )
            yield "−" * (minus != bool(after.sign)) + letters


def _quiet(of: Kept) -> None:
    """The event is about a logical operator. Without errors every bit of d is 0, and this operator has its value."""
    code = of._block.code
    if of.letters not in BARS:
        if len(of.letters) != code.n or {*of.letters} - {*LETTERS}:
            raise ValueError(
                f"the event {of.event} is neither X̄, Ȳ or Z̄ nor one of the letters I, X, Y and Z for each of the {code.n} qubits"
            )
        _ = of._logical  # if it is no logical operator, this says so
    circuit = stim.Circuit(str(of.noisy.without))
    circuit.append_from_stim_program_text(
        "MPP " + "*".join(f"{a}{of._block[i]}" for i, a in of._on)
    )
    results = circuit.compile_sampler(seed=1).sample(16)
    for bit, text in [((of._numbers[x] for x in some), of._written(some)) for some in of.bits]:
        if (results[:, [*bit]].sum(axis=1) % 2).any():
            raise ValueError(f"{of.heads[0]}: {text} is not always 0 without errors")
    if (results[:, -1] != of.minus).any():
        raise ValueError(
            f"{of.heads[0]}: without errors {of.operator} is not always {-1 if of.minus else 1}"
        )


def _code(prepare: Program) -> Code:
    """The code of the block `q`, if the program is one that these theorems are about."""
    title, case = prepare.definition.name, prepare.cases[0]
    if given := [name for name, x in case.inputs.items() if isinstance(x, (Qubits, Bits))]:
        raise ValueError(f"{title} prepares no state of its own: {', '.join(given)} goes in")
    if "q" not in case.outputs:
        raise ValueError(f"{title} has to give back a block with the name q")
    codes = [x for x in case.codes.values() if isinstance(x, Code)]
    if len(codes) != 1 or outputs.block(prepare).code.k != 1:
        raise ValueError(f"{title} has to give back one block, and this with one logical qubit")
    if not any(isinstance(c, Tick) for c in outputs.commands(prepare, timed=True)):
        raise ValueError(f"{title} has no time steps: write tick() between them")
    return codes[0]


def kept_rate(
    prepare: Program,
    noise: Callable[..., Noise],
    event: str = "",
    p: float | Fraction | str | None = None,
    *,
    up_to: float | Fraction | str | None = None,
    at: Iterable[float | Fraction | str] = (),
    name: str = "",
) -> KeptRate:
    """Both ends of ℙ[ E | d = 0 ] for a program that prepares a state, as a theorem for Lean. The bits d say which shots are kept.

    .. code-block:: python

        rate = kept_rate(Prepare, SD6, p="1/1000")
        rate.at()                                  # both ends of the error rate of the shots that are kept
        rate.often()                               # both ends of how often a shot is kept
        rate.proof.check()                         # Lean checks everything, in a minute or two
        kept_rate(Prepare, SD6, up_to="1/200", at=["1/1000", "1/500"])    # one theorem for every p

    Args:
        prepare: A program with `tick()` between its time steps. Nothing goes in, and a block `q` with one logical qubit comes out. Its specification says which
            results are 0 without errors, such as ``1 ↦ (−1)^s[i]``: a shot counts only if all of them are 0.
        noise: A noise model with one open number p.
        event: The event is that this operator has another value than without errors: ``Z̄``, or one letter for each qubit, such as ``YYYYYYY``. A minus in front
            says that its value is −1 without errors. If it is not given, the specification of the program says what it is, such as ``1 ↦ Z̄(q)``.
        p: The value of p, for a theorem about this one.
        up_to: A largest p, 1/b, for one theorem about every p up to it.
        at: Values of p for which that theorem gets a line of its own.
        name: The name of the theorem.

    Raises:
        ValueError: If no form of theorem is for this program. The text says why.
    """
    if (p is None) == (up_to is None):
        raise ValueError("either p, or up_to for one theorem about every p")
    title = prepare.definition.name
    code = _code(prepare)
    some = list(events(prepare))
    event = event.replace("-", "−") or (some[0] if some else "")
    if not event:
        raise ValueError(
            f"the specification of {title} says nothing about a logical operator, such as 1 ↦ Z̄(q), so `event` is needed"
        )
    top = exact(p if up_to is None else up_to)  # type: ignore[arg-type]
    if not 0 < top < 1:
        raise ValueError(f"p has to be between 0 and 1, and not {top}")
    points = [exact(x) for x in at]
    if off := [str(x) for x in points if not 0 < x <= top]:
        raise ValueError(f"{', '.join(off)}: this is not between 0 and {top}")
    name = name or "_".join(map(str, (title, *prepare.numbers.values())))
    checks, model = final_checks(prepare), noise(p=top)
    _quiet(Kept(name, prepare, checks, event, model, top))
    way = Way[Kept]("Kept", "for this p, from the sum over all errors")
    try:
        if up_to is None:
            of = Kept(name, prepare, checks, event, model, top)
            way = Way("Kept", way.says, of, ends=of.ends)
        else:
            names = {f"{name}_at_{x.numerator}_{x.denominator}": x for x in points}
            way = Way("Rated", f"for every p up to {top}, from two sums over all sets of bits")
            for count in COUNTS:
                of = Rated(name, prepare, checks, event, model, top, published=names, count=count)
                low, high = KeptAt("here", of, top).ends
                if low and high / low < CLOSE:
                    break
            way = Way("Rated", way.says, of)
    except Unsupported as error:
        raise ValueError(f"no form of theorem is for {title}: {way.form}: {error}") from None
    return KeptRate([way], code)
