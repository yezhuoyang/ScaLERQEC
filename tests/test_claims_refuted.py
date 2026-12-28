"""REFUTED needs a value at which the statement is not true, and of which the statement speaks.

The probabilities here are calculated by hand: nothing of the package is used but the text of the theorem.
"""

import re
from collections.abc import Callable, Iterator
from fractions import Fraction
from itertools import combinations, product

import pytest

from scalerqec import theorem

from .theorems import THREE

WHOLE = theorem(THREE)
PARTS = {"Wait": WHOLE.circuit, "Flip": WHOLE.noise, "Majority": WHOLE.decoder}
RANGES: dict[str, Callable[[Fraction], bool]] = {
    "0 ≤ p ≤ 1/2": lambda p: 0 <= p <= Fraction(1, 2),
    "1/10 ≤ p ≤ 1/2": lambda p: Fraction(1, 10) <= p <= Fraction(1, 2),
    "1/9 ≥ p ≥ 1/10": lambda p: Fraction(1, 10) <= p <= Fraction(1, 9),
    "0 ≤ p ≤ 1/2, p ≤ 1/10": lambda p: 0 <= p <= Fraction(1, 10),
    "p ≥ 1/3, p ≤ 1/2": lambda p: Fraction(1, 3) <= p <= Fraction(1, 2),
    "0 ≤ 2·p ≤ 1/5": lambda p: 0 <= p <= Fraction(1, 10),
    "0 ≤ 1 − p ≤ 3/4": lambda p: Fraction(1, 4) <= p <= 1,
    "0 ≤ p ≤ 1/10 ≤ 1": lambda p: 0 <= p <= Fraction(1, 10),
    "0 ≤ p ≤ 2": lambda p: 0 <= p <= 1,  # a probability is not more
    "0 ≤ p ≤ −1": lambda p: False,
}
SIGNS = {"=": "__eq__", "≤": "__le__", "≥": "__ge__"}


def runs(x: int) -> Iterator[tuple[int, dict[str, int]]]:
    """For each set of qubits that flip: how many there are, and the value of each bit and each operator."""
    for t in product((0, 1), repeat=3):
        d = t[0] ^ t[1], t[1] ^ t[2]
        fewer = min((s for s in (t, tuple(1 - i for i in t))), key=sum)  # the majority vote
        bits = {"x": x, "c": fewer[0], "d[0]": d[0], "d[1]": d[1]}
        yield sum(t), bits | {"Z̄(q)": x ^ t[0], "Z(q[0])": x ^ t[0]}


def chance(happens: Callable[[dict[str, int]], bool], x: int, p: Fraction) -> Fraction:
    return sum((p**n * (1 - p) ** (3 - n) for n, v in runs(x) if happens(v)), Fraction(0))


def polynomial(happens: Callable[[dict[str, int]], bool]) -> str:
    """The probability for x = 0, as a text with p."""
    many = [sum(happens(v) for n, v in runs(0) if n == k) for k in range(4)]
    return " + ".join(f"{m}·p^{k}·(1 − p)^{3 - k}" for k, m in enumerate(many) if m) or "0"


def events() -> Iterator[tuple[str, Callable[[dict[str, int]], bool]]]:
    """An operator or a bit against an XOR of bits. The answer has to be in it."""
    for left, sign in product(("Z̄(q)", "Z(q[0])", "c"), "≠="):
        for size in range(4):
            for some in combinations([b for b in ("x", "c", "d[0]", "d[1]") if b != left], size):
                if (left == "c") == ("c" in some) or not some:
                    continue
                right = " ⊕ ".join(some)
                right = f"({right})" if size > 1 else right

                def happens(v: dict[str, int], left=left, sign=sign, some=some) -> bool:
                    return (v[left] != sum(v[b] for b in some) % 2) == (sign == "≠")

                yield f"{left} {sign} {right if left == 'c' else f'(−1)^{right}'}", happens


def stated(event: str, range_: str, end: str) -> str:
    """The theorem with another event, another range and another end. The rest of the text is known."""
    head = f"theorem Other (p : ℝ) (x : 𝔹) ⊨ {range_}, {{ q : Rep3, Z̄(q) = (−1)^x }}"
    return f"{head} ↦ {{ ℙ[ {event} ] {end} }} ≔ q, d ← Wait(q) ∥ Flip(p) ∥ c ← Majority(d)"


def value(text: str) -> Fraction:
    return Fraction(re.search(r"^for p = (\S+), ", text)[1])


@pytest.mark.parametrize("range_", RANGES)
def test_a_value_is_in_the_range_and_the_statement_is_not_true_there(range_):
    inside, seen = RANGES[range_], {True: 0, False: 0}
    grid = [p for i in range(61) if inside(p := Fraction(i, 60))]
    for event, happens in events():
        for sign, at in product(SIGNS, (None, Fraction(1, 100), Fraction(1, 10), Fraction(2, 5))):
            end = polynomial(happens) if at is None else chance(happens, 0, at)

            def holds(p: Fraction, x: int) -> bool:
                says = chance(happens, 0, p if at is None else at)
                return getattr(chance(happens, x, p), SIGNS[sign])(says)

            found = theorem(stated(event, range_, f"{sign} {end}"), **PARTS).against
            seen[bool(found)] += 1
            if found:
                p = value(found)
                assert inside(p) and not (holds(p, 0) and holds(p, 1)), (event, sign, end, found)
            else:  # for x = 0, nothing is overlooked
                assert all(holds(p, 0) for p in grid), (event, sign, end)
    assert seen[False] and (seen[True] or not grid)
