"""Measuring all checks of a color code until a rule stops it, for d = 5, 7 and 9 (arXiv:2208.05601).

A round measures all checks one after the other, the Z checks first, each with a cat state on as many qubits as the check has: 4 or 6. The three rules of the paper repeat it
until they trust a syndrome. The numbers are the average numbers of rounds, so there is no decoder. No number comes from samples.

* For d = 5 and every p ≤ 0.01 there are both ends of the mean, with a theorem for each published p.
* For large p the calls go on up to the limit of the rule. For each distance one file has the theorems for all three rules, for every p from `LEAST` to 1.

    python reproductions/p2208_05601_rounds.py FOLDER          # writes the files for Lean
"""

from fractions import Fraction
from functools import cache
from itertools import product as every

from about import About, main
from noises import noise_of
from repeated import Calls, Limit, Repeated, Rule
from s2208_05601 import RULES as WHEN

from scalerqec.logicalq import *
from scalerqec.logicalq.library import Color


@program
def Cat(n: ℕ):
    # The noise of a cat state is that of the last n gates.
    k = qubits()
    k[0] = zero()
    for i in range(1, n):
        k[i] = plus()
    for i in range(1, n):
        CX(k[i], k[0])
    for i in range(n):
        H(k[i])
    ensures(
        k in 𝒬**n,
        1 >> prod(X(k[i]) for i in range(n)),
        all(1 >> Z(k[0]) * Z(k[i]) for i in range(1, n)),
    )
    return k


ORDER = {
    5: (1, 0, 4, 3, 7, 6, 2, 5, 8),
    7: (2, 1, 0, 8, 7, 6, 14, 13, 12, 4, 3, 10, 9, 16, 15, 5, 11, 17),
    9: (
        3,
        2,
        1,
        0,
        13,
        12,
        11,
        10,
        23,
        22,
        21,
        20,
        6,
        5,
        4,
        16,
        15,
        14,
        26,
        25,
        24,
        8,
        7,
        18,
        17,
        28,
        27,
        9,
        19,
        29,
    ),
}
"""In this order the faces are measured, by their numbers in `Color`"""


@cache
def shor_round(d):
    """One round for this distance. A program measures a face with a cat state, for each basis and each size of a face."""
    code = Color(d)
    n, checks = code.sheet.n, code.sheet.checks
    faces = [[q for q in range(n) if c.x >> q & 1] for c in checks[: len(checks) // 2]]
    text, library = "", {"Cat": Cat, "Color": Color}
    for basis in "ZX":
        for w in (4, 6):
            on = "abcefg"[:w]
            text += f"""
def Cat{basis}{w} (q : 𝒬^{n}, {" ".join(on)} : ℕ) : (q : 𝒬^{n}, s : 𝔹)
  ⊨ {"·".join(f"{basis}(q[{a}])" for a in on)} ↦ (−1)^s ≔
  k ← Cat({w}) ;
  {" ; ".join(f"C{basis}(k[{i}], q[{a}])" for i, a in enumerate(on))} ;
  for i ∈ {{0..{w - 1}}} {{ m[i] ← M(X(k[i])) }} ;
  s ← {" ⊕ ".join(f"m[{i}]" for i in range(w))} ;
  return q, s
"""
    steps = [
        f"q, s[{i + len(faces) * (basis == 'Z')}] ← Cat{basis}{len(faces[i])}(q, {', '.join(map(str, faces[i]))}) ;"
        for basis in "ZX"
        for i in ORDER[d]
    ]
    return program(
        f"""{text}
def ShorRound (q : Color({d})) : (q : Color({d}), s : 𝔹^{len(checks)})
  ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), S[i](q) ↦ (−1)^s[i] | i ∈ {{0..{len(checks) - 1}}} ≔
  {" ".join(steps)}
  return q, s""",
        **library,
    )


@cache
def calls(d, p):
    """The round with its noise. Up to p = 3/4 the noise model is that of the theorems for d = 3."""
    n = Color(d).sheet.n
    noise = noise_of("2208.05601", "d = 3" if p < 1 else "d = 3, p = 1")(p=p, data=range(n))
    return Calls(shor_round(d), noise, p, (f"data ≔ {{q[i] | i ∈ {{0..{n - 1}}}}}",))


STRONG = Rule(
    "AdaptiveStrong",
    most=5,
    words=("00", "011", "100", "110"),
    low=({"0000": 5, "0001": -1, "0100": -1, "0101": 1, "0110": -1},),
    high=({"0000": 5, "0001": -1, "0010": 1, "0011": -1, "0100": -1, "0101": 2, "0110": -2},),
)
WEAK = Rule(
    "AdaptiveWeak",
    most=4,
    words=("00", "011", "100", "110"),
    zero=True,
    low=({"000": 4, "001": -1, "011": -1, "100": -1, "101": 2, "110": -1},),
    high=({"000": 4, "001": -1, "010": 1, "011": -1, "100": -1, "101": 2, "110": -2},),
)
SHOR = Rule(
    "Shor",
    most=9,
    equal=2,
    low=(
        {
            "00000000": 9,
            "00000010": -2,
            "00001000": -3,
            "00001010": 2,
            "00010000": -1,
            "00100000": -5,
            "00100010": 2,
            "00101000": 3,
            "00101010": -2,
            "00110000": 1,
            "01100000": -1,
        },
        {
            "00000000": 9,
            "00000011": -1,
            "00000110": -2,
            "00001100": -3,
            "00011000": -4,
            "00110000": -5,
            "01100000": -6,
        },
    ),
    high=(
        {
            "00000000": 9,
            "00000011": -1,
            "00000110": -1,
            "00001010": 2,
            "00001011": 1,
            "00001100": -3,
            "00010100": 3,
            "00010110": -3,
            "00011000": -4,
            "00011010": 2,
            "00100011": 1,
            "00100110": -1,
            "00101011": -1,
            "00110000": -1,
            "00110010": -4,
            "00110110": 5,
            "01001010": -1,
            "01010000": 1,
            "01010010": 4,
            "01010100": -3,
            "01010110": -2,
            "01011000": 4,
            "01011010": -3,
            "01100000": -6,
            "01100110": 2,
            "01101100": 3,
        },
    ),
)
"""The rules of the paper for d = 5, as conditions on the comparisons of two results after each other. A search has found the sums, and `Rule.check` and Lean
compare them with the counter for each word."""


def words(rule, t):
    """The words of comparisons at which this rule stops, from the function of the study."""
    zero = rule == "adaptive weak"
    many, found = 2 * t - 1, []
    for n in range(1, many + 1):
        for word in every((False, True), repeat=n):
            before = any(word[:k] in found for k in range(1, n))
            if not before and WHEN[rule](word if zero else (False, *word), t) is not None:
                found.append(word)
    return tuple("".join("01"[x] for x in word) for word in found)


def rule_of(name, t):
    """A rule of the paper for a code that corrects t errors"""
    if name == "Shor":
        return Rule("Shor", most=(t + 1) ** 2, equal=t)
    weak = name == "adaptive weak"
    called = "AdaptiveWeak" if weak else "AdaptiveStrong"
    return Rule(called, most=2 * t + 1 - weak, words=words(name, t), zero=weak)


RULES = {"Shor": SHOR, "adaptive strong": STRONG, "adaptive weak": WEAK}
"""By their names in the published numbers"""
SHORT = {"Shor": "Shor", "adaptive strong": "Strong", "adaptive weak": "Weak"}
"""Short names for the theorems"""
POINTS = {Fraction(1, 10**k): f"0_{'0' * (k - 1)}1" for k in (4, 3, 2)}
LEAST = {5: Fraction(1, 10), 7: Fraction(1, 100), 9: Fraction(1, 100)}
"""For every p from this one to 1 almost all experiments go on up to the limit."""

CURVES = {
    rule: Repeated(
        f"{SHORT[rule]}Rounds5",
        calls(5, max(POINTS)),
        of,
        {f"{SHORT[rule]}Rounds5_{name}": p for p, name in POINTS.items()},
        several={run: 9 if run[1] == 1 else 7 for run in of.runs},
    )
    for rule, of in RULES.items()
}
"""The mean number of rounds for d = 5 and every p ≤ 1/100"""
LIMITS = {
    d: Limit(
        {f"{SHORT[rule]}Limit{d}": rule_of(rule, (d - 1) // 2) for rule in RULES},
        calls(d, Fraction(1)),
        least,
    )
    for d, least in LEAST.items()
}
"""The mean number of rounds for each distance and every p from `LEAST` to 1"""
ON_CURVES = {
    ("rounds", 5, rule, float(p)): of.points[p] for rule, of in CURVES.items() for p in POINTS
} | {
    ("rounds", d, rule, p): of.says(f"{SHORT[rule]}Limit{d}", Fraction(str(p)))
    for d, of in LIMITS.items()
    for rule in RULES
    for p in (0.01, 0.1, 1.0)
    if Fraction(str(p)) >= LEAST[d]
}
"""What these theorems say about the published averages, by the labels of the published numbers"""
OPEN = {("rounds", 5, "adaptive strong", 0.01)}
"""These published values are not between the proved ends. Somebody looks at them before a page says so."""


def code(labels):
    return Color(labels[1])


ABOUT = About(
    "2208.05601",
    code,
    {},
    {labels: of for labels, of in ON_CURVES.items() if labels not in OPEN},
    labels=lambda item, known: ("rounds", *(known[x] for x in ("d", "rule", "p"))),
    items=("Average number of rounds, d = 5 to 9",),
    what="{n} average numbers of rounds at distance 5 to 9",
    says="For the averages at distance 5 to 9 the mean has two proved ends, for every p up to 0.01 at distance 5 and for large p at each distance.",
)

if __name__ == "__main__":
    main(ABOUT)
