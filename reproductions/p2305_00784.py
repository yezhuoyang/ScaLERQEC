"""Error correction with a flag qubit that decides after every check, for the codes with 5 and with 7 qubits (arXiv:2305.00784).

The checks are measured one after the other with an ancilla, and a flag qubit sees the errors of the ancilla that spread. At the first result that is not the usual one, some checks are
measured again without the flag, and their results say which error is corrected. In the unmodified protocol these are all checks. In the shorter one of the code with 5 qubits ("f = 1 reduction") they are three after a flag,
and the second result says which one is the third. The same follows once more without noise, as in the paper.

So the program needs no decoder: the tables that turn results into a correction are part of it. It does not apply the correction. It returns whether it flips the two logical operators, and the
second round gets the checks that it flips. `s2305_00784.py` makes the tables, and here they are written as formulas.

There is one theorem for each protocol about its logical error rate for every p ≤ 0.01 (`adaptive.py`). The pseudothreshold is the p at which this rate is p. It follows as a line for two neighbouring values of p.

    python reproductions/p2305_00784.py FOLDER          # writes the files for Lean
"""

import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property

from about import About, main
from adaptive import Adaptive
from noises import noise_of
from s2305_00784 import OTHER, PROTOCOLS
from s2305_00784 import Code as Pair

from scalerqec.logicalq import *


@code
def Five():
    ensures(parameters(5, 1, 3), X̄ == "XXXXX", Z̄ == "ZZZZZ")
    return "XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"


@code
def Steane():
    ensures(parameters(7, 1, 3), X̄ == "XXXXXXX", Z̄ == "ZZZZZZZ")
    return "IIIXXXX", "IXXIIXX", "XIXIXIX", "IIIZZZZ", "IZZIIZZ", "ZIZIZIZ"


CODES = {"[[5,1,3]]": Five, "Steane": Steane}
"""The codes by their names in the paper"""


def flips(error: str, operator: str) -> int:
    """Whether an error flips the result of an operator."""
    return sum("I" != a != b != "I" for a, b in zip(error, operator, strict=True)) % 2


def formula(of: Callable[[tuple[int, ...]], int], bits: Sequence[str]) -> str:
    """A function of bits as a sum of products: s[0] ⊕ (s[1] ∧ s[2])."""
    n = len(bits)
    terms = [of(tuple(v >> i & 1 for i in range(n))) for v in range(1 << n)]
    for i in range(n):
        for v in range(1 << n):
            if v >> i & 1:
                terms[v] ^= terms[v ^ 1 << i]
    found = [
        [bits[i] for i in range(n) if v >> i & 1]
        for v in sorted(range(1 << n), key=lambda v: (v.bit_count(), v))
        if terms[v]
    ]
    texts = [" ∧ ".join(some) if some else "1" for some in found]
    return " ⊕ ".join(f"({x})" if "∧" in x else x for x in texts) or "0"


def shortest(known: Mapping[tuple[int, ...], int], bits: Sequence[str]) -> str:
    """The shortest formula with these values. For all other bits it can be anything."""
    free = [t for t in itertools.product((0, 1), repeat=len(bits)) if t not in known]
    found = [" ∨ ".join(bits)] if all(any(t) == v for t, v in known.items()) else []
    for values in itertools.product((0, 1), repeat=len(free)):
        whole = {**known, **dict(zip(free, values, strict=True))}
        found.append(formula(whole.__getitem__, bits))
    return min(found, key=len)


def gates(check: str, flagged: bool = False) -> str:
    """The gates of a check from the ancilla k[0]. Two gates with the flag k[1] are between them."""
    on = [f"C{x}(k[0], q[{q}])" for q, x in enumerate(check) if x != "I"]
    if flagged:
        on = [on[0], "CZ(k[1], k[0])", *on[1:-1], "CZ(k[1], k[0])", on[-1]]
    return " ; ".join(on)


def measured(check: str, i: int) -> str:
    """The check number i after an unusual result. No ancilla is reset, so the last result is added."""
    return (
        f"{gates(check)} ; w[{i}] ← M(X(k[0])) ; t[{i}] ← w[{i}] ⊕ {f'w[{i - 1}]' if i else 'm'} ;"
    )


@dataclass(frozen=True)
class Twice:
    """The program for a code and a protocol, by their names in the paper."""

    code: str
    protocol: str

    @cached_property
    def checks(self) -> list[str]:
        """The checks of the code in the order of the protocol."""
        return PROTOCOLS[self.code, self.protocol][0]

    @property
    def n(self) -> int:
        """How many data qubits it has."""
        return len(self.checks[0])

    def corrections(self, check: str, fired: bool) -> dict[tuple[int, ...], str]:
        """The table of the script: which error it corrects for the results after this check. For all others, it corrects none."""
        follow, errors = PROTOCOLS[self.code, self.protocol][1](check, fired)
        return {
            results: "".join("IXZY"[x + 2 * z] for x, z in zip(row[: self.n], row[self.n :]))
            for results, row in Pair(self.checks).table(follow, errors).items()
        }

    def table(self, name: str, check: str, fired: bool) -> str:
        """The same table as a program. It gives what the correction flips: the logical operators, and the checks as `d`."""
        of = self.corrections(check, fired)
        if self.code == "Steane":
            return self.halves(name, of)
        many = len(next(iter(of)))
        bits = [f"t[{i}]" for i in range(many)]

        def on(operator: str) -> str:
            return formula(lambda t: flips(of.get(t, "I" * self.n), operator), bits)

        x, z = (on(letter * self.n) for letter in "XZ")
        rows = " ; ".join(f"d[{i}] ← {on(check)}" for i, check in enumerate(self.checks))
        return f"""
def {name} (t : 𝔹^{many}) : (x : 𝔹, z : 𝔹, d : 𝔹^{len(self.checks)}) ≔
  x ← {x} ; z ← {z} ; {rows} ; return x, z, d
"""

    def halves(self, name: str, of: Mapping[tuple[int, ...], str]) -> str:
        """The same for a table that looks at the X checks and at the Z checks apart. An error with the results is known if both halves know it: then f is 1, and the correction flips the checks with the result 1."""
        many, n, both, known = len(self.checks), self.n, [], []
        for some, letter in ((slice(many // 2), "X"), (slice(many // 2, many), "Z")):
            bits = [f"t[{i}]" for i in range(many)[some]]
            half = {t[some]: flips(e, letter * n) for t, e in of.items()}
            both.append(shortest(half, bits))
            if len(half) < 1 << len(bits):
                known.append(formula(lambda t, half=half: t in half, bits))
        f = f"f ← {' ∧ '.join(f'({x})' if known[1:] else x for x in known)} ; " if known else ""
        x, z, row = (
            f"f ∧ ({x})" if f and " " in x else f"f ∧ {x}" if f else x for x in (*both, "t[i]")
        )
        return f"""
def {name} (t : 𝔹^{many}) : (x : 𝔹, z : 𝔹, d : 𝔹^{many}) ≔
  {f}x ← {x} ; z ← {z} ; for i ∈ {{0..{many - 1}}} {{ d[i] ← {row} }} ; return x, z, d
"""

    def after(self, name: str, checks: Sequence[str], other: Sequence[str] = ()) -> str:
        """These checks without a flag, where m is the last result of the ancilla. If there are two others, the last result says which one follows: the first one for 0, and the second one for 1."""
        many, lines = len(checks), [measured(c, i) for i, c in enumerate(checks)]
        if other:
            no, yes = (measured(c, many) for c in other)
            lines.append(f"if t[{many - 1}] {{ {yes[:-2]} }} else {{ {no[:-2]} }} ;")
            many += 1
        body = "\n  ".join(lines)
        return f"""
def {name} (q : 𝒬^{self.n}) (k : 𝒬^2) (m : 𝔹) : (q : 𝒬^{self.n}, k : 𝒬^2, t : 𝔹^{many}, a : 𝔹) ≔
  {body}
  a ← w[{many - 1}] ; return q, k, t, a
"""

    def seen(self, check: str) -> str:
        """The result of a check without noise. It is a product of some of the checks of the code, which have the results s."""
        n, many = self.n, len(self.checks)
        single = ["I" * q + x + "I" * (n - 1 - q) for q in range(n) for x in "XZ"]

        def same(some: tuple[int, ...]) -> bool:
            return all(
                flips(e, check) == sum(flips(e, self.checks[i]) for i in some) % 2 for e in single
            )

        every = (some for k in range(many + 1) for some in itertools.combinations(range(many), k))
        (which,) = filter(same, every)
        return " ⊕ ".join(f"s[{i}]" for i in which)

    def again(self) -> str:
        """The same once more without noise. The checks have the results s, and both ancillas can be in a flipped state: u and v."""
        n, many, first = self.n, len(self.checks), self.checks[0]
        if self.protocol == "unmodified":
            late = "x2, z2, e ← Late0(s) ;"
        else:
            second, no, yes = map(self.seen, OTHER[first])
            late = f"t[0] ← {self.seen(first)} ; t[1] ← {second} ; t[2] ← (t[1] ∧ ({yes})) ⊕ (¬t[1] ∧ ({no})) ; x2, z2, e ← Late0(t) ;"
        checks = " ; ".join(f"o[{i}] ← M({x}(q))" for i, x in enumerate(self.checks[1:], 1))
        alone = " ∧ ".join(f"¬s[{i}]" for i in range(1, many))
        return f"""
def Again (q : 𝒬^{n}) (k : 𝒬^2) (a b : 𝔹) (d : 𝔹^{many}) : (q : 𝒬^{n}, x : 𝔹, z : 𝔹) ≔
  g ← M({first}(q)) ; h ← M({first}(q)·X(k[0])) ; l ← M({first}(q)·X(k[1])) ;
  o[0] ← g ; {checks} ;
  for i ∈ {{0..{many - 1}}} {{ s[i] ← o[i] ⊕ d[i] }} ; u ← a ⊕ g ⊕ h ; v ← b ⊕ g ⊕ l ;
  x1, z1, d1 ← One(s) ; {late}
  n ← u ∧ s[0] ∧ {alone} ;
  x ← (v ∧ x2) ⊕ (¬v ∧ ¬n ∧ x1) ; z ← (v ∧ z2) ⊕ (¬v ∧ ¬n ∧ z1) ; return q, x, z
"""

    def from_check(self, j: int) -> str:
        """The checks from number j on, where a and b are the last results of the ancilla and the flag."""
        n, end = self.n, len(self.checks) - 1
        rest = (
            f"for i ∈ {{0..{end}}} {{ d[i] ← 0 }} ; q, x, z ← Again(q, k, m, n, d)"
            if j == end
            else f"q, x, z ← From{j + 1}(q, k, m, n)"
        )

        def then(checks: str, table: str) -> str:
            return f"q, k, t, c ← {checks}(q, k, m) ; x1, z1, d ← {table}(t) ;\n    q, x, z ← Again(q, k, c, n, d) ; x ← x ⊕ x1 ; z ← z ⊕ z1"

        return f"""
def From{j} (q : 𝒬^{n}) (k : 𝒬^2) (a b : 𝔹) : (q : 𝒬^{n}, x : 𝔹, z : 𝔹) ≔
  {gates(self.checks[j], flagged=True)} ; m ← M(X(k[0])) ; n ← M(X(k[1])) ; u ← m ⊕ a ; v ← n ⊕ b ;
  if v {{
    {then(f"AfterFlag{j}", f"Late{j}")}
  }} else if u {{
    {then("AfterResult", "One")}
  }} else {{ {rest} }} ;
  return q, x, z
"""

    @cached_property
    def program(self) -> Program:
        """One error correction with noise, and then one without."""
        of, checks, n = CODES[self.code], self.checks, self.n
        text = self.table("One", checks[0], False) + self.after("AfterResult", checks)
        for j, check in enumerate(checks):
            text += self.table(f"Late{j}", check, True)
            if self.protocol == "unmodified":
                text += self.after(f"AfterFlag{j}", checks)
            else:
                second, *last = OTHER[check]
                text += self.after(f"AfterFlag{j}", [check, second], last)
        text += self.again() + "".join(self.from_check(j) for j in reversed(range(len(checks))))
        return program(
            f"""{text}
def CorrectTwice (q : {of.name}) : (q : 𝒬^{n}, x : 𝔹, z : 𝔹)
  ⊨ X̄(q) ↦ {"X" * n}(q), Z̄(q) ↦ {"Z" * n}(q) ≔
  k[0] ← |+⟩ ; k[1] ← |+⟩ ; q, x, z ← From0(q, k, 0, 0) ; return q, x, z""",
            **{of.name: of},
        )


NAMES = {
    ("[[5,1,3]]", "unmodified"): "FlagRate",
    ("[[5,1,3]]", "f = 1 reduction"): "ShorterFlagRate",
    ("Steane", "unmodified"): "SteaneFlagRate",
}
"""The theorems by the names of the code and the protocol in the paper"""
BESIDE = {
    "FlagRate": ("0.0035801", "0.0035802"),
    "ShorterFlagRate": ("0.0036934", "0.0036935"),
    "SteaneFlagRate": ("0.0021613", "0.0021614"),
}
"""The pseudothreshold is between these."""
RATES = {
    key: Adaptive(
        name,
        Twice(*key).program,
        noise_of("2305.00784", "program").noise,
        beside=(Fraction(BESIDE[name][0]), Fraction(BESIDE[name][1])),
    )
    for key, name in NAMES.items()
}
TRIALS = 10**7
"""The paper has so many trials for each point above p = 10⁻³."""


def error(key: tuple[str, str]) -> float:
    """The relative standard deviation of a published pseudothreshold. This is our calculation: the paper gives no error, and does not say how it finds the crossing.

    It is for one point at the crossing. The rate there is p, so n trials have about n·p failures, and the logarithm of the measured rate has the error √((1 − p)/(n·p)). The crossing is where
    ln(rate/p) = 0. If the rate grows like p^s there, this logarithm has the slope s − 1 over ln p, so the crossing has the error of the rate divided by s − 1. The slope s is that of the proved rate: 1.93 to 1.94.
    On a line between two such points the error would be 0.71 to 1 times as large, and with more points it could be smaller.

    The published values for the code with 5 qubits are 0.2 and 0.3 % from the proved ones. This is within 3 standard deviations even if the error is 6 times smaller. That for the Steane code is 1.4 % away. This is
    2.0 standard deviations with this error, and more than 3 if it is 1.6 times smaller. So this number is proved, and it does not count as reproduced.
    """
    of = RATES[key]
    p = sum(of.beside) / 2

    def rate(q: Fraction) -> float:
        return math.log((of.lower(q) + of.upper(q)) / 2)

    slope = (rate(p * Fraction(1001, 1000)) - rate(p * Fraction(999, 1000))) / math.log(1001 / 999)
    return math.sqrt((1 - p) / (TRIALS * p)) / (slope - 1)


ABOUT = About(
    "2305.00784",
    lambda labels: CODES[labels[0]],
    {},
    {key: of.crossing for key, of in RATES.items()},
    labels=("code", "protocol"),
    what="{n} pseudothresholds",
    decoders="none: the tables that turn results into a correction are part of the program",
    says="The logical error rate has two proved ends for every p up to 0.01. They show that the pseudothreshold is between two neighbouring values of p. For the Steane code the paper has 0.0021927, and the proved ends are 0.0021613 and 0.0021614: 1.4 % apart. The paper gives no error for its value, so this number is not counted.",
)

if __name__ == "__main__":
    main(ABOUT)
