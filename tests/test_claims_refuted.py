"""REFUTED needs values for which the statement is not true, and of which the statement speaks.

The probabilities here are calculated by hand: nothing of the package is used but the text of the theorem.
"""

import re
from collections.abc import Callable, Iterator
from fractions import Fraction
from itertools import combinations, product

import pytest

from scalerqec import theorem

from .theorems import FIVE, THREE

WHOLE = theorem(THREE)
PARTS = {"Wait": WHOLE.circuit, "Flip": WHOLE.noise, "Majority": WHOLE.decoder}
HALF, TENTH = Fraction(1, 2), Fraction(1, 10)
RANGES: dict[str, Callable[[Fraction], bool]] = {
    "0 ≤ p ≤ 1/2": lambda p: 0 <= p <= HALF,
    "1/10 ≤ p ≤ 1/2": lambda p: TENTH <= p <= HALF,
    "1/9 ≥ p ≥ 1/10": lambda p: TENTH <= p <= Fraction(1, 9),
    "0 ≤ p ≤ 1/2, p ≤ 1/10": lambda p: 0 <= p <= TENTH,
    "p ≥ 1/3, p ≤ 1/2": lambda p: Fraction(1, 3) <= p <= HALF,
    "0 ≤ 2·p ≤ 1/5": lambda p: 0 <= p <= TENTH,
    "0 ≤ 1 − p ≤ 3/4": lambda p: Fraction(1, 4) <= p <= 1,
    "0 ≤ p ≤ 1/10 ≤ 1": lambda p: 0 <= p <= TENTH,
    "0 ≤ p ≤ 2": lambda p: 0 <= p <= 1,  # a probability is not more
    "0 ≤ p ≤ −1": lambda p: False,
}
STARTS: dict[str, dict[int, int]] = {  # for each x with such a state, whether Z̄(q) is −1
    "Z̄(q) = (−1)^x": {0: 0, 1: 1},
    "Z̄(q) = 1": {0: 0, 1: 0},
    "Z̄(q) = −1": {0: 1, 1: 1},
    "Z̄(q) = (−1)^x, Z(q[1]) = 1": {0: 0},
    "Z̄(q) = (−1)^x, Z(q[1]) = −1": {1: 1},
    "Z̄(q) = (−1)^x, X̄(q) = 1": {},
}
USUAL, KNOWN = next(iter(RANGES)), next(iter(STARTS))
SIGNS = {"=": "__eq__", "≤": "__le__", "≥": "__ge__"}
Happens = Callable[[dict[str, int]], bool]


def runs(x: int, start: int) -> Iterator[tuple[int, dict[str, int]]]:
    """For each set of qubits that flip: how many there are, and the value of each bit and each operator."""
    for t in product((0, 1), repeat=3):
        d = t[0] ^ t[1], t[1] ^ t[2]
        fewer = min((t, tuple(1 - i for i in t)), key=sum)  # the majority vote
        operators = {"Z̄(q)": start ^ t[0], "Z(q[0])": start ^ t[0]}
        yield sum(t), {"x": x, "c": fewer[0], "d[0]": d[0], "d[1]": d[1]} | operators


def counts(happens: Happens, x: int, start: int) -> list[int]:
    """In how many cases with 0, 1, 2 and 3 errors the event happens."""
    return [sum(happens(v) for n, v in runs(x, start) if n == k) for k in range(4)]


def chance(cases: list[int], p: Fraction) -> Fraction:
    return sum((m * p**k * (1 - p) ** (3 - k) for k, m in enumerate(cases)), Fraction(0))


def polynomial(cases: list[int]) -> str:
    return " + ".join(f"{m}·p^{k}·(1 − p)^{3 - k}" for k, m in enumerate(cases) if m) or "0"


def events() -> Iterator[tuple[str, Happens]]:
    """An operator or a bit against an XOR of bits. The answer is in it once."""
    for left, sign, size in product(("Z̄(q)", "Z(q[0])", "c"), "≠=", (1, 2)):
        for some in combinations([b for b in ("x", "c", "d[0]", "d[1]") if b != left], size):
            if left != "c" and "c" not in some:
                continue
            right = some[0] if size == 1 else f"({' ⊕ '.join(some)})"

            def happens(v: dict[str, int], left=left, sign=sign, some=some) -> bool:
                return (v[left] != sum(v[b] for b in some) % 2) == (sign == "≠")

            yield f"{left} {sign} {right if left == 'c' else f'(−1)^{right}'}", happens


def stated(event: str, end: str, range_: str = USUAL, start: str = KNOWN) -> str:
    head = f"theorem Other (p : ℝ) (x : 𝔹) ⊨ {range_}, {{ q : Rep3, {start} }}"
    return f"{head} ↦ {{ ℙ[ {event} ] {end} }} ≔ q, d ← Wait(q) ∥ Flip(p) ∥ c ← Majority(d)"


@pytest.mark.parametrize(
    ("range_", "start"),
    [*((r, KNOWN) for r in RANGES), *product((USUAL, "1/10 ≤ p ≤ 1/2"), [*STARTS][1:])],
)
def test_the_theorem_speaks_of_the_values_and_is_not_true_for_them(range_, start):
    inside, there, seen = RANGES[range_], STARTS[start], {True: 0, False: 0}
    grid = [p for i in range(61) if inside(p := Fraction(i, 60))]
    for event, happens in events():
        cases = {x: counts(happens, x, there.get(x, x)) for x in (0, 1)}
        for sign, at in product(SIGNS, (None, Fraction(1, 100), TENTH, Fraction(2, 5))):
            end = polynomial(cases[0]) if at is None else chance(cases[0], at)

            def holds(x: int, p: Fraction) -> bool:
                says = chance(cases[0], p if at is None else at)
                return getattr(chance(cases[x], p), SIGNS[sign])(says)

            found = theorem(stated(event, f"{sign} {end}", range_, start), **PARTS)
            seen[bool(found.against)] += 1
            if found.against:
                x, p = re.match(r"for (?:x = (\d) and )?p = (\S+), ", found.against).groups()
                assert inside(Fraction(p)), (event, sign, end, found.against)
                for y in there if x is None else [int(x)]:
                    assert y in there and not holds(y, Fraction(p)), (event, sign, end, y, p)
            elif not isinstance(found.cases, str):  # nothing is overlooked
                assert all(holds(x, p) for x in there for p in grid), (event, sign, end)
    assert seen[False] and (seen[True] or not grid or not there)


@pytest.mark.parametrize(
    ("event", "start", "says"),
    [
        (
            "Z̄(q) ≠ (−1)^c",
            KNOWN,
            "the event has Z̄(q) ≠ (−1)^c, but at the beginning Z̄(q) = (−1)^x: without errors and with c = 0, the two sides are not always equal",
        ),
        ("Z̄(q) ≠ (−1)^c", "Z̄(q) = −1", "the two sides are never equal"),
        (
            "Z̄(q) ≠ (−1)^(x ⊕ c)",
            "Z̄(q) = (−1)^x, X̄(q) = 1",
            "no state has these values at the beginning: Z̄(q) = (−1)^x and X̄(q) = 1",
        ),
    ],
)
def test_a_value_at_the_beginning_that_the_event_forgets(event, start, says):
    """There was a derivation for it, which Lean refuses."""
    found = theorem(stated(event, "≥ 0", start=start), **PARTS)
    assert says in found.proof.gap and not found.proof.lean


def test_a_probability_that_depends_on_a_bit():
    found = theorem(stated("Z̄(q) ≠ (−1)^c", "≤ 3·p²"), **PARTS)
    says = "for x = 1 and p = 1/100, ℙ[ Z̄(q) ≠ (−1)^c ] is 499851/500000 = 0.999702, and not ≤ 3/10000 = 0.0003"
    assert found.proof.status == f"✗ REFUTED: {says}"
    assert found.table.startswith("All 8 cases for x = 0, by running Majority on each.")
    only = "the probability depends on x, and this is only for x = 0"
    assert only in found.measured(0.1, seed=1).warnings
    for x in (0, 1):
        run = found.measured(0.1, x=x, seed=1)
        assert only not in run.warnings and run.ler == pytest.approx(abs(x - 0.028), rel=0.1)
    # and one that does not depend on it is written as before
    for text in (THREE, FIVE):
        assert not theorem(text).experiment.depends
        assert re.match(r"All \d+ cases, by running ", theorem(text).table)


def test_a_measurement_needs_a_state():
    found = theorem(stated("Z̄(q) ≠ (−1)^(x ⊕ c)", "≥ 0", start=[*STARTS][3]), **PARTS)
    assert found.measured(0.1, x=0, seed=1).ler == pytest.approx(0.028, rel=0.1)
    with pytest.raises(ValueError, match="no state has these values at the beginning"):
        found.measured(0.1, x=1)
