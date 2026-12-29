"""Codes, their distance, and programs from code to code. Nothing here needs Lean."""

import itertools
import random
import re
from pathlib import Path

import numpy as np
import pytest

from scalerqec import codes
from scalerqec.language import LanguageError
from scalerqec.language.lean import Answer
from scalerqec.logicalq import (
    XZZX,
    Code,
    Iceberg,
    Planar,
    PlanarRectangle,
    Surface,
    SurfaceRectangle,
    Toric,
    ToricRectangle,
    Unproved,
    _algebra,
    _code,
    _distance,
    _statement,
    code,
    program,
)
from scalerqec.logicalq._algebra import Group, Word
from scalerqec.logicalq._review import _both
from scalerqec.logicalq._syntax import parse
from scalerqec.logicalq.library import LIBRARY

from .reference import holds

ROOT = Path(__file__).parents[2]

FIVE = "code Five ⊨ ⟦5, 1, 3⟧, X̄ = XXXXX, Z̄ = ZZZZZ ≔ ⟨XZZXI, IXZZX, XIXZZ, ZXIXZ⟩\n"
STEANE = "code Steane ⊨ ⟦7, 1, 3⟧, X̄ = XXXXXXX, Z̄ = ZZZZZZZ ≔ ⟨XIXIXIX, IXXIIXX, IIIXXXX, ZIZIZIZ, IZZIIZZ, IIIZZZZ⟩\n"
CORRECT = (
    STEANE
    + """def Correct (a : 𝒬^7) : (a : Steane, s : 𝔹^6)
  ⊨ XIXIXIX(a) ↦ (−1)^s[0], IXXIIXX(a) ↦ (−1)^s[1], IIIXXXX(a) ↦ (−1)^s[2],
    ZIZIZIZ(a) ↦ (−1)^s[3], IZZIIZZ(a) ↦ (−1)^s[4], IIIZZZZ(a) ↦ (−1)^s[5] ≔
  s[0] ← M(XIXIXIX(a)) ; s[1] ← M(IXXIIXX(a)) ; s[2] ← M(IIIXXXX(a)) ;
  s[3] ← M(ZIZIZIZ(a)) ; s[4] ← M(IZZIIZZ(a)) ; s[5] ← M(IIIZZZZ(a)) ;
  for v ∈ {1..7} {
    if s[3] = (v % 2 = 1) ∧ s[4] = (2 ≤ v % 4) ∧ s[5] = (4 ≤ v) { X(a[v − 1]) } ;
    if s[0] = (v % 2 = 1) ∧ s[1] = (2 ≤ v % 4) ∧ s[2] = (4 ≤ v) { Z(a[v − 1]) }
  } ;
  return a, s
"""
)
ONE = """def One (q p : ℕ) (a : Steane) : (b : Steane) ⊨ X̄(a) ↦ X̄(b), Z̄(a) ↦ Z̄(b), Ȳ(a) ↦ Ȳ(b) ≔
  if p = 1 { X(a[q]) } ; if p = 2 { Y(a[q]) } ; if p = 3 { Z(a[q]) } ; if p = 4 { a[q] ← |0⟩ } ;
  b, s ← Correct(a) ; return b"""
JOIN = """def Join (d : ℕ) (a b : Surface(d)) : (a b : Surface(d), s : 𝔹^(d + 1), x : 𝔹^d)
  ⊨ Z̄(a)·Z̄(b) ↦ ∏ r ∈ {0..d}, (−1)^s[r], Z̄(a) ↦ Z̄(a), Z̄(b) ↦ Z̄(b), X̄(a)·X̄(b) ↦ (−1)^x[0]·X̄(a)·X̄(b) ≔
  for i ∈ {0..d − 1} { c[i] ← |+⟩ } ;
  for r ∈ {0..d} {
    if (r + d) % 2 = 0 { s[r] ← M(∏ i ∈ {r − 1..r} with 0 ≤ i ≤ d − 1, Z(a[d·i + d − 1])·Z(c[i])) }
    else { s[r] ← M(∏ i ∈ {r − 1..r} with 0 ≤ i ≤ d − 1, Z(c[i])·Z(b[d·i])) }
  } ;
  for i ∈ {0..d − 1} { x[i] ← M(X(c[i])) } ;
  for r ∈ {1..d − 1} { if x[r − 1] ⊕ x[r] {
    for i ∈ {r..d − 1} { if r % 2 = 0 { Z(a[d·i + d − 1]) } else { Z(b[d·i]) } }
  } }"""
FOUR = "code Four ⊨ ⟦4, 2, 2⟧, X̄ = ⟨XXII, XIXI⟩, Z̄ = ⟨ZIZI, ZZII⟩ ≔ ⟨XXXX, ZZZZ⟩\n"

RIGHT = {
    "a gate of order three": FIVE
    + "def T (a : Five) : Five ⊨ X̄(a) ↦ Ȳ(a), Z̄(a) ↦ X̄(a), Ȳ(a) ↦ Z̄(a) ≔ C_XYZ(a) ; return a",
    "S on every qubit is S̄†": STEANE
    + "def T (a : Steane) : Steane ⊨ X̄(a) ↦ −Ȳ(a), Z̄(a) ↦ Z̄(a) ≔ S(a) ; return a",
    "S† on every qubit is S̄": STEANE
    + "def T (a : Steane) : Steane ⊨ X̄(a) ↦ Ȳ(a), Z̄(a) ↦ Z̄(a) ≔ S_DAG(a) ; return a",
    "H and a swap": FOUR
    + "def T (a : Four) : Four ⊨ X̄₀(a) ↦ Z̄₁(a), Z̄₀(a) ↦ X̄₁(a), X̄₁(a) ↦ Z̄₀(a), Z̄₁(a) ↦ X̄₀(a) ≔\n"
    "H(a) ; return a",
    "two blocks": STEANE
    + "def T (a b : Steane) : (a b : Steane) ⊨ X̄(a) ↦ X̄(a)·X̄(b), Z̄(b) ↦ Z̄(a)·Z̄(b) ≔ CX(a, b)",
    "a measured check": FOUR
    + "def T (a : Four) : (a : Four, m : 𝔹) ⊨ X̄₀(a) ↦ X̄₀(a), 1 ↦ (−1)^m ≔ m ← M(S[0](a))",
    "a logical measurement": STEANE
    + "def T (a : Steane) : (a : Steane, m : 𝔹) ⊨ Z̄(a) ↦ (−1)^m, Z̄(a) ↦ Z̄(a) ≔ m ← M(Z̄(a))",
    "up to a check": FOUR
    + "def T (a : Four) : Four ⊨ X(a[0])·X(a[1]) ↦ X(a[2])·X(a[3]) ≔ return a",
    "a prepared block": FOUR
    + """def T : (b : Four) ⊨ 1 ↦ Z̄₀(b), 1 ↦ Z̄₁(b) ≔
      for i ∈ {0..3} { b[i] ← |0⟩ } ; m ← M(XXXX(b[0], b[1], b[2], b[3])) ; Z(b[0])^m ; return b""",
}
RIGHT |= {
    "every syndrome": CORRECT,
    "a joint measurement of two codes": STEANE
    + """def Mixed (a : Steane, b : Surface(3)) : (a : Steane, b : Surface(3), m : 𝔹^3, u v : 𝔹)
  ⊨ Z̄(a)·Z̄(b) ↦ (−1)^(m[0] ⊕ m[1] ⊕ m[2]), Z̄(a) ↦ Z̄(a), X̄(a)·X̄(b) ↦ X̄(a)·X̄(b) ≔
  for i ∈ {0..2} { m[i] ← M(Z(a[2·i + 1])·Z(b[3·i])) } ;
  u ← M(X(b[0])·X(b[3])) ; v ← M(X(b[3])·X(b[4])·X(b[6])·X(b[7])) ;
  if u { Z(a[1])·Z(b[0]) } ; if v { Z(a[5])·Z(b[6]) }""",
}
WRONG = {
    "the checks do not stay": (
        FIVE + "def T (a : Five) : Five ⊨ X̄(a) ↦ Z̄(a), Z̄(a) ↦ X̄(a) ≔ H(a) ; return a",
        "the check S[0](a) of the result is not certain: it needs ZXXZI(a) = 1",
    ),
    "a sign": (
        STEANE + "def T (a : Steane) : Steane ⊨ X̄(a) ↦ Ȳ(a) ≔ S(a) ; return a",
        "it needs −XXXXXXX(a) at the beginning",
    ),
    "an error": (
        FOUR + "def T (a : Four) : Four ≔ X(a[0]) ; return a",
        "the check S[1](a) of the result is not certain: the other sign is certain",
    ),
    "any qubits are no block": (
        FOUR + "def T (a : 𝒬^4) : (a : Four) ≔ skip",
        "the check S[0](a) of the result is not certain: it needs XXXX(a) = 1",
    ),
    "a random sign of a check": (
        FOUR
        + "def T : (b : Four) ≔ for i ∈ {0..3} { b[i] ← |0⟩ } ; m ← M(XXXX(b[0], b[1], b[2], b[3])) ; return b",
        "the check S[0](b) of the result is not certain",
    ),
    "the wrong logical qubit": (
        FOUR + "def T (a : Four) : Four ⊨ X̄₀(a) ↦ Z̄₀(a) ≔ H(a) ; return a",
        "at the beginning, and the specification has",
    ),
    "no product of checks": (
        FIVE + "def T (a : Five) : Five ⊨ Z̄(a) ↦ 1 ≔ return a",
        "it needs 1 at the beginning, and the specification has",
    ),
}

pytestmark = pytest.mark.usefixtures("without_lean")


@pytest.mark.parametrize("name", RIGHT)
def test_a_right_program_between_codes(name):
    q = program(RIGHT[name])
    assert not q.proof.wrong
    made = q.cases[0]
    assert len(q.proof.checks) == len(made.wanted) > 0
    assert parse(str(q.definition)) == (q.definition,)
    # a code without a checked proof is no code, so the program does not count
    assert "the code " in q.proof.gap and "is not proved" in q.proof.gap


@pytest.mark.parametrize("name", RIGHT)
def test_the_specification_holds(name):
    holds(program(RIGHT[name]), 20)


def test_every_error_on_one_qubit_is_corrected():
    """With any letter, and also if the qubit is lost and replaced."""
    one = program(CORRECT + ONE)
    for q, p in itertools.product(range(7), range(5)):
        assert not one(q=q, p=p).proof.wrong
        assert bool(one(q=q, p=p).proof.certain)
        holds(one(q=q, p=p), 3)
    # two errors are too many, and a wrong table is no correction
    two = ONE.replace("b, s ←", "X(a[6]) ; b, s ←")
    assert "Z̄(a) becomes −Z̄(b)" in program(CORRECT + two)(q=2, p=1).proof.gap
    wrong = program(CORRECT.replace("X(a[v − 1])", "X(a[v % 7])") + ONE)
    assert "all others 0: S[3](b) is −1" in wrong(q=2, p=1).proof.gap


def test_two_surface_codes_are_joined():
    join = program(JOIN)
    holds(join(3), 10)
    for d in (3, 5, 7):
        assert not join(d).proof.wrong
    # the sign of the result, and the seam of an even distance
    assert "destroys" in program(JOIN.replace("(−1)^x[0]·", ""))(3).proof.gap
    assert join(4).proof.wrong


@pytest.mark.parametrize("name", WRONG)
def test_a_wrong_program_between_codes(name):
    text, why = WRONG[name]
    q = program(text)
    assert why in q.proof.gap
    with pytest.raises(Unproved):
        q.compile()


def test_the_left_side_of_a_line_keeps_the_checks():
    """Then it takes the states of the type to states of the type."""
    text = FIVE + "def T (a : Five%s) : Five[?] ⊨ Z(a[0])·Z(a[1]) ↦ Z(a[0])·Z(a[1]) ≔ return a"
    says = "Z(a[0])·Z(a[1]) changes the value of S[0](a), and the type of a says what this value is"
    with pytest.raises(LanguageError, match=re.escape(says)):
        assert program(text % "").flows
    assert program(text % "[?]").proof._open == ""


def matrix(p, n):
    """The operator as a matrix. Qubit 0 is the last factor."""
    x, z = np.array([[0, 1], [1, 0]]), np.diag([1, -1])
    found = np.eye(1)
    for q in range(n):
        one = np.linalg.matrix_power(x, p.x >> q & 1) @ np.linalg.matrix_power(z, p.z >> q & 1)
        found = np.kron(one, found)
    return 1j**p.a * found


@pytest.mark.parametrize("name", [n for n in RIGHT if "b" not in RIGHT[n].split("≔")[-2][-9:]][:4])
def test_a_gate_does_to_the_states_of_the_code_what_the_specification_says(name):
    """With matrices, and without anything of the proof."""
    q = program(RIGHT[name])
    made, n = q.cases[0], len(q.cases[0].qubits)
    space = np.eye(2**n)
    for _, p in made.given:
        space = space @ (np.eye(2**n) + matrix(p, n)) / 2
    assert np.trace(space).round() == 2 ** (n - len(made.given))
    import stim

    from scalerqec.language.clifford import Program

    circuit = stim.Circuit(str(Program(q.compile(unproved=True).program.lines)))
    circuit += stim.Circuit(f"I {n - 1}")
    k = circuit.to_tableau().to_unitary_matrix(endian="little")
    for before, after in [*q.flows, *((Word(), c.after) for c in made.wanted)]:
        left = matrix(after.word, n) @ k @ space
        assert np.allclose(left, k @ matrix(before, n) @ space, atol=1e-5)


def test_the_review_counts_logical_qubits():
    one = program(STEANE + "def I (a : Steane) : (b : Steane) ⊨ X̄(a) ↦ X̄(b) ≔ return a")
    assert "OPEN: 2 independent flows fix everything about 1 logical qubit before" in one.review
    assert "Not said, what becomes of: Z̄(a)." in one.review
    assert "Not said, what these are at the end: Z̄(b)." in one.review
    both = "X̄(a) ↦ {}, Z̄(a) ↦ Z̄(b)"
    text = STEANE + "def I (a : Steane) : (b : Steane) ⊨ {} ≔ return a"
    assert "Nothing is open" in program(text.format(both.format("X̄(b)"))).review
    assert "IMPOSSIBLE" in program(text.format(both.format("Z̄(b)"))).review
    signs = "X̄(a) ↦ X̄(b), Z̄(a) ↦ Z̄(b), Ȳ(a) ↦ {}Ȳ(b)"
    assert "IMPOSSIBLE" in program(text.format(signs.format("−"))).review
    assert "Nothing is open" in program(text.format(signs.format(""))).review
    outside = "X̄(a) ↦ X(b[0])"
    assert (
        "IMPOSSIBLE: X̄(a) ↦ X(b[0]) together with the check S"
        in program(text.format(outside)).review
    )


def test_products_of_flows():
    rng, n = random.Random(1), 3

    def some():
        return Word(rng.randrange(4), rng.randrange(8), rng.randrange(8))

    for _ in range(2000):
        a, b, c, d = some(), some(), some(), some()
        assert _both(a, b, n) * _both(c, d, n) == _both(a * c, b * d, n)
        assert _both(a.times(1), b.times(1), n) == _both(a, b, n) != _both(a, -b, n)


@pytest.mark.parametrize(
    ("text", "why"),
    [
        ("⟦2, 0⟧ ≔ ⟨XX, ZZ, YY⟩", "the product of XX, ZZ and YY is −1"),
        ("⟦2, 0⟧ ≔ ⟨XX, ZI⟩", "ZI: it does not commute with XX"),
        ("⟦3, 2⟧ ≔ ⟨ZZI, IZZ⟩", "n − k is 1, and there are 2 independent checks"),
        ("⟦3, 1, 2⟧ ≔ ⟨ZZI, IZZ⟩", "the error ZII is on 1 qubit"),
        ("⟦3, 1⟧, X̄ = XXI, Z̄ = ZII ≔ ⟨ZZI, IZZ⟩", "it does not commute with the check IZZ"),
        ("⟦3, 1⟧, X̄ = XXX, Z̄ = XXX ≔ ⟨ZZI, IZZ⟩", "Z̄ = XXX: it commutes with X̄[0]"),
        ("⟦3, 1⟧, X̄ = XXX, Z̄ = ZZI ≔ ⟨ZZI, IZZ⟩", "Z̄ = ZZI: it commutes with X̄[0]"),
        ("⟦4, 2⟧, X̄ = XXII, Z̄ = ZIZI ≔ ⟨XXXX, ZZZZ⟩", "k is 2, and there are 1 operators X̄"),
        ("⟦4, 2, 3⟧ ≔ ⟨XXXX, ZZZZ⟩", "is on 2 qubits, no check sees it"),
        ("⟦4, 2, ≥ 3⟧ ≔ ⟨XXXX, ZZZZ⟩", "changes a logical qubit, so distance ≥ 3 does not hold"),
        ("⟦4, 2⟧, distance ≥ 3 ≔ ⟨XXXX, ZZZZ⟩", "so distance ≥ 3 does not hold"),
        ("⟦4, 2, 1⟧ ≔ ⟨XXXX, ZZZZ⟩", "the distance is larger than 1"),
        ("⟦4, 2, ≤ 1⟧ ≔ ⟨XXXX, ZZZZ⟩", "the distance is larger than 1"),
        ("⟦5, 1, 4⟧ ≔ ⟨XZZXI, IXZZX, XIXZZ, ZXIXZ⟩", "is on 3 qubits, no check sees it"),
        ("⟦5, 1, 2⟧ ≔ ⟨XZZXI, IXZZX, XIXZZ, ZXIXZ⟩", "the distance is larger than 2"),
        ("⟦5, 1⟧, weight ≤ 3 ≔ ⟨XZZXI, IXZZX, XIXZZ, ZXIXZ⟩", "S[0] is on 4 qubits"),
        ("⟦5, 1⟧, degree ≤ 3 ≔ ⟨XZZXI, IXZZX, XIXZZ, ZXIXZ⟩", "the qubit 3 is in 4 checks"),
        ("⟦5, 1⟧, CSS ≔ ⟨XZZXI, IXZZX, XIXZZ, ZXIXZ⟩", "the check XZZXI has X and Z"),
        # a check that is the product of others counts, too
        ("⟦4, 2⟧, CSS ≔ ⟨XXXX, ZZZZ, YYYY⟩", "the check YYYY has X and Z"),
        ("⟦4, 2⟧, degree ≤ 2 ≔ ⟨XXXX, ZZZZ, YYYY⟩", "the qubit 0 is in 3 checks"),
        ("⟦4, 1⟧, weight ≤ 2 ≔ ⟨ZZII, IZZI, IIZZ, ZIZI, ZZZZ⟩", "S[4] is on 4 qubits"),
        # who assumes something wrong gets it back, if this is easy to see
        ("⟦4, 2⟧, assume distance ≥ 3 ≔ ⟨XXXX, ZZZZ⟩", "the assumption does not hold: the error"),
        (
            "⟦4, 2⟧, assume weight ≤ 3 ≔ ⟨XXXX, ZZZZ⟩",
            "the assumption does not hold: the check S[0]",
        ),
        ("⟦4, 2, 2⟧, assume distance ≥ 3 ≔ ⟨XXXX, ZZZZ⟩", "distance ≥ 3 and distance ≤ 2 contra"),
        ("⟦4, 2, 2⟧, assume distance ≤ 1 ≔ ⟨XXXX, ZZZZ⟩", "distance ≥ 2 and distance ≤ 1 contra"),
    ],
)
def test_a_wrong_code_is_refused(text, why):
    c = code("code C ⊨ " + text)
    assert why in c.proof.gap
    assert "\n✗ NOT PROVED" in c.review
    with pytest.raises(Unproved):
        _ = c.proof.lean


@pytest.mark.parametrize(
    ("text", "why"),
    [
        ("⟦2, 1⟧ ≔ ⟨XXX⟩", "XXX has 3 letters, and the code has 2 qubits"),
        ("⟦2, 1⟧ ≔ ⟨X[2]⟩", "the code has the qubits 0 to 1, and no 2"),
        ("⟦2, 1⟧ ≔ ⟨X[0]·Z[0]⟩", "is not an observable: its square is −1"),
        ("⟦2, 1, 0⟧ ≔ ⟨XX⟩", "the distance of C is at least 1"),
        ("⟦2, 3⟧ ≔ ⟨XX⟩", "C has the size ⟦2, 3⟧"),
        ("⟦2, 0, 1⟧ ≔ ⟨XX, ZZ⟩", "C has no logical qubit, so it has no distance: write ⟦n, 0⟧"),
        ("⟦2, 0⟧, assume distance ≥ 3 ≔ ⟨XX, ZZ⟩", "so it has no distance"),
        ("⟦2, 1⟧, weight ≤ XX ≔ ⟨XX⟩", "there is no XX here"),
        ("⟦2, 1⟧ ≔ ⟨a⟩", "a is not a Pauli operator"),
    ],
)
def test_a_code_that_cannot_be_read(text, why):
    with pytest.raises(LanguageError) as error:
        c = code("code C ⊨ " + text)
        _ = c.sheet, c.claims
    assert why in str(error.value)


def lightest(sheet):
    """The distance by its definition: all errors, without any table."""
    for size in range(1, sheet.n + 1):
        for qubits in itertools.combinations(range(sheet.n), size):
            for letters in itertools.product((1, 2, 3), repeat=size):
                e = Word(
                    0,
                    sum((i & 1) << q for q, i in zip(qubits, letters)),
                    sum((i >> 1) << q for q, i in zip(qubits, letters)),
                )
                if all(e.commutes(s) for s in sheet.S) and not all(
                    e.commutes(p) for p in (*sheet.X, *sheet.Z)
                ):
                    return size
    raise AssertionError("no logical operator")


def random_code(rng, n, k, css):
    """Commuting independent checks, by trial."""
    group = Group(n)
    while len(group.words) < n - k:
        x, z = (rng.randrange(1, 1 << n) for _ in range(2))
        if css:
            x, z = (x, 0) if rng.random() < 0.5 else (0, z)
        p = _algebra.plain(Word(0, x, z))
        if all(p.commutes(s) for s in group.words):
            group.add(p)
    return group.words


def test_the_distance_of_random_codes():
    """A certificate is found exactly if the claim is true, and a counterexample is one."""
    rng = random.Random(5)
    seen = set()
    for number in range(60):
        n = rng.randrange(3, 8)
        k = rng.randrange(1, n - 1)
        checks = random_code(rng, n, k, css=number % 2 == 0)
        xs, zs = _algebra.logicals(checks, n)
        sheet = code_of(n, k, checks)
        assert not sheet.wrong and (sheet.X, sheet.Z) == (tuple(xs), tuple(zs))
        d = lightest(sheet)
        seen.add(d)
        assert isinstance(_distance.tables(n, d, checks, [*xs, *zs]), _distance.Tables)
        found = _distance.copies(n, d, checks, xs, zs)
        if found:
            these_are_copies(found, sheet)
        assert not isinstance(_distance.copies(n, d + 1, checks, xs, zs), _distance.Copies)
        bad = _distance.tables(n, d + 1, checks, [*xs, *zs])
        assert isinstance(bad, Word) and _algebra.weight(bad) == d
        assert all(bad.commutes(s) for s in checks)
        assert not all(bad.commutes(p) for p in (*xs, *zs))
        for i, e in enumerate(_algebra.witnesses(checks, n)):
            assert [e.commutes(s) for s in checks] == [j != i for j in range(n - k)]
    assert seen >= {1, 2}


def these_are_copies(found, sheet):
    for p, row in zip((*sheet.X, *sheet.Z), found.of, strict=True):
        used = 0
        for a in row:
            r = p * Group(sheet.n, sheet.S).product(a)
            assert r.qubits and not r.qubits & used
            used |= r.qubits
        assert len(row) == found.d


def zigzag(d):
    """The surface code with a Hadamard gate on every second qubit."""
    given = codes.surface_code(d)
    odd = sum(1 << q for q in range(d * d) if (q // d + q % d) % 2)

    checks = [Word(0, 0, sum(1 << int(q) for q in np.flatnonzero(row))) for row in given.hz]
    checks += [Word(0, sum(1 << int(q) for q in np.flatnonzero(row)), 0) for row in given.hx]
    return [Word(0, *_exchanged(p, odd)) for p in checks]


@pytest.mark.parametrize("d", [2, 3, 5, 8])
def test_copies_of_logical_operators(d):
    """In a surface code there are d of them, also if its checks mix X and Z."""
    for checks in (code(f"⟦{d * d}, 1, {d}⟧")(lambda: codes.surface_code(d)).sheet.S, zigzag(d)):
        sheet = code_of(d * d, 1, checks)
        found = _distance.copies(d * d, d, sheet.S, sheet.X, sheet.Z)
        assert isinstance(found, _distance.Copies)
        these_are_copies(found, sheet)
        bad = _distance.copies(d * d, d + 1, sheet.S, sheet.X, sheet.Z)
        assert isinstance(bad, Word) and _algebra.weight(bad) == d
        assert all(bad.commutes(s) for s in checks)
        assert not all(bad.commutes(p) for p in (*sheet.X, *sheet.Z))


def code_of(n, k, checks):
    @code(f"⟦{n}, {k}⟧")
    def Some():
        return {"S": [_code._plain(n, p) for p in checks]}

    return Some.sheet


def test_codes_from_python():
    @code("⟦d², 1, d⟧")
    def Surface(d):
        return codes.surface_code(d)

    assert Surface.missing == ["d"] and Surface.spec == "Surface (d : ℕ) ⊨ ⟦d², 1, d⟧"
    three = Surface(3)
    first, note = three.spec.split("\n")
    assert first == "Surface(d = 3) ⊨ ⟦9, 1, 3⟧" and not three.proof.gap
    assert three.sheet.chosen and "not in the text. Chosen here:\n" in three.review
    assert note.startswith("  -- X̄ and Z̄ are not in the text. Chosen here: X̄ = ")
    assert "distance ≤ 3: there is an error on at most 3 qubits" in three.review
    q = program(
        "def T (a : Surface(3)) : Surface(3) ⊨ X̄(a) ↦ X̄(a) ≔ return a",
        Surface=Surface,
    )
    assert not q.proof.wrong and "Surface(3)" in q.spec
    with pytest.raises(LanguageError, match=r"Surface should be Surface\(d\)"):
        _ = program("def T (a : Surface) : Surface ≔ return a", Surface=Surface).cases

    @code("⟦2m + 2, 2m, 2⟧, CSS")
    def Iceberg(m):
        n = 2 * m + 2
        return {
            "S": ["X" * n, "Z" * n],
            "X": [f"X[0]·X[{j + 1}]" for j in range(2 * m)],
            "Z": [f"Z[{j + 1}]·Z[{n - 1}]" for j in range(2 * m)],
        }

    logical = "X̄ = ⟨X[0]·X[j + 1] | j ∈ {0..2·m − 1}⟩, Z̄ = ⟨Z[j + 1]·Z[2·m + 1] | j ∈ {0..2·m − 1}⟩"
    text = f"""code Iceberg (m : ℕ) ⊨ ⟦2m + 2, 2m, 2⟧, CSS, {logical} ≔
      ⟨∏ i ∈ {{0..2·m + 1}}, X[i], ∏ i ∈ {{0..2·m + 1}}, Z[i]⟩"""

    @code(f"⟦2m + 2, 2m, 2⟧, {logical}, CSS")
    def Half(m):
        """The logical operators can also stand in the specification."""
        return {"S": ["X" * (2 * m + 2), "Z" * (2 * m + 2)]}

    @code(f"⟦2m + 2, 2m, 2⟧, {logical}, CSS")
    def Twice(m):
        return {"S": ["XXXX", "ZZZZ"], "X": ["XXII", "XIXI"], "Z": ["ZIZI", "ZZII"]}

    for m in (1, 2, 4):
        assert Iceberg(m).sheet == code(text)(m).sheet == Half(m).sheet
        same = {" ".join(c(m).spec.split()[2:]) for c in (Iceberg, code(text), Half)}
        assert len(same) == 1
        assert not Iceberg(m).proof.gap
    with pytest.raises(TypeError, match="twice: in the text, and in the function"):
        _ = Twice(1).sheet


def test_the_library():
    """The texts say what the names say. Whether they are the families of the proofs is up to Lean."""
    for d in range(1, 8):
        one, two = Surface(d).sheet, XZZX(d).sheet
        for sheet in (one, two):
            assert not (sheet.wrong or sheet.others or sheet.chosen) and len(sheet.S) == d * d - 1
            these_are_copies(_distance.copies(d * d, d, sheet.S, sheet.X, sheet.Z), sheet)
            assert max(map(_algebra.weight, sheet.S), default=0) <= 4
        even = sum(1 << q for q in range(d * d) if (q // d + q % d) % 2 == 0)
        turned = [Word(0, *_exchanged(p, even)) for p in (*one.S, *one.X, *one.Z)]
        assert set(turned) == {*two.S, *two.X, *two.Z}
        assert turned[-2:] == [*two.Z, *two.X]
        inside = [[p.letter(q) for q in range(d * d) if p.qubits >> q & 1] for p in two.S]
        assert all(letters == list("XZZX") for letters in inside if len(letters) == 4)
    for m in range(1, 5):
        assert lightest(Iceberg(m).sheet) == 2


def _rows(letter, matrix):
    """The rows of a check matrix as operators."""
    rows = [sum(1 << q for q in np.flatnonzero(row).tolist()) for row in matrix]
    return tuple(Word(0, r, 0) if letter == "X" else Word(0, 0, r) for r in rows)


def test_surface_is_the_code_of_the_circuits():
    """Surface(d) has the checks of `codes.surface_code(d)`, in the same order, and the same logical operators."""
    for d in range(2, 9):
        written, old = Surface(d).sheet, codes.surface_code(d)
        assert written.checks == _rows("X", old.hx) + _rows("Z", old.hz)
        assert (*written.X, *written.Z) == (
            *_rows("X", old.logicals[0]),
            *_rows("Z", old.logicals[1]),
        )


@pytest.mark.parametrize(
    "family, own, old, k",
    [
        (SurfaceRectangle, Surface, codes.surface_code, 1),
        (ToricRectangle, Toric, codes.toric_code, 2),
        (PlanarRectangle, Planar, codes.planar_code, 1),
    ],
)
def test_codes_with_rows_and_columns(family, own, old, k):
    """They have the checks of the old functions, in the same order, and the distance that they promise."""
    for a, b in itertools.product(range(1, 6), range(1, 6)):
        c, sheet = family(a, b), family(a, b).sheet
        assert not (sheet.wrong or sheet.chosen or c.proof.gap) and sheet.k == k
        if min(a, b) > 1:  # the old functions have no smaller ones
            matrices = old(a, b)
            assert sheet.checks == _rows("X", matrices.hx) + _rows("Z", matrices.hz)
        if a * b <= 12:
            assert lightest(sheet) == min(a, b)
        assert max(map(_algebra.weight, sheet.checks), default=0) <= 4
        if a == b:
            assert own(a).sheet == sheet
    # the last X check and the last Z check of a torus are products of the others
    assert Toric(3).sheet.others == (8, 17) and not Planar(3).sheet.others


def test_theorems_about_several_numbers():
    lean = ToricRectangle.proof.lean
    assert (
        "theorem lower (a b : ℕ) (h : 0 < a) (h' : 0 < b) : (Toric.rectangle a b).AtLeast" in lean
    )
    assert "(Toric.rectangle_valid a b h h').lower" in lean
    assert "sheet.code = Planar.rectangle 4 3 := by" in PlanarRectangle(4, 3).proof.lean
    assert "sheet.code = Planar.rectangle 4 3 := by" in PlanarRectangle(b=3, a=4).proof.lean
    assert (
        "(Planar.rectangle_valid 4 3 (by decide) (by decide)).upper"
        in PlanarRectangle(4, 3).proof.lean
    )
    assert "a and b ≥ 1" in ToricRectangle.proof._numbers


def test_a_program_uses_the_code_that_is_proved():
    """Its operators are the same text in the proof of the code, where Lean compares them with what is written."""
    seen = set()
    for text in RIGHT.values():
        q = program(text)
        for c in q.cases[0].codes.values():
            c.proof._answer = Answer(True, "", True, "4", "", "")
        for name, c in q.cases[0].codes.items():
            seen.add(name)
            rows = _statement.rows(c.sheet)
            assert f'name := "{name}"' in rows
            assert f"\ndef rows : {rows}\ntheorem rows_right : listed.words" in c.proof.lean
            assert re.search(rf"\ndef code\d : {re.escape(rows)}\n", q.proof.lean)
    assert seen == {"Five", "Four", "Steane", "Surface(3)"}


def _exchanged(p, qubits):
    return p.x & ~qubits | p.z & qubits, p.z & ~qubits | p.x & qubits


def test_operators_are_letters_or_positions():
    """A long row of letters cannot be read. It is there if somebody asks for it."""
    assert "X̄ = XXXXIIIIIIIIIIII, " in Surface(4).spec
    assert "X̄ = X[0]·X[1]·X[2]·X[3]·X[4],\n" in Surface(5).spec
    assert "Z̄ = Z[0]·Z[5]·Z[10]·Z[15]·Z[20],\n" in Surface(5).spec
    rows = Toric(3).letters.splitlines()
    assert len(rows) == 18 + 4 and rows[0] == "S[0]  = XIIXIIIIIXIXIIIIII"
    assert rows[-4] == "X̄[0]  = XXXIIIIIIIIIIIIIII"
    five = code("code Five ⊨ ⟦5, 1, 3⟧ ≔ ⟨XZZXI, IXZZX, XIXZZ, ZXIXZ⟩")
    assert five.letters.splitlines()[0] == "S[0] = XZZXI"
    assert Surface.letters == Surface.program


def test_the_library_says_how_each_family_is_proved():
    families = [c for c in LIBRARY.values() if isinstance(c, Code)]  # there are programs, too
    # every size has a proof of its own, or the proof is from the proofs of two codes
    each = {c.title for c in families if not c.theorem and not c.inside}
    assert each == {"StabilityPatch", "Color"} and len(families) > 8
    for family in (c for c in families if c.theorem):
        why = family.theorem.why
        assert why.endswith(".") and why in family.review
        numbers = [3] * len(family.missing)
        assert f"One proof is for every size. {why}" in family(*numbers).review
        assert why.split(".")[0][:60] in family.proof.text
    for family in (c for c in families if c.inside):
        two = f"{family.inside.outer} and {family.inside.inner}"
        assert f"One proof is for every size. It uses the proofs of {two}," in family.review
    assert "the hypergraph product of two rings of d bits" in Toric.review
    assert "One proof" not in code("code Two ⊨ ⟦2, 1⟧ ≔ ⟨ZZ⟩").review


def test_the_table_says_how_each_promise_is_proved():
    """Each code of the library has a row, with its promises as they are printed."""
    page = (ROOT / "docs" / "language.md").read_text(encoding="utf-8")
    table = page.split("### How each promise of the library is proved")[1].split("\n## ")[0]
    rows = [
        [cell.strip() for cell in row.split("|")[1:-1]] for row in table.splitlines()[6:] if row
    ]
    codes_ = {c.title: c for c in LIBRARY.values() if isinstance(c, Code)}
    said = {row[0].strip("`").split("(")[0]: row for row in rows}
    assert codes_.keys() <= said.keys() and "SurfaceRound" in said
    for name, family in codes_.items():
        call, promise, proved, still = said[name]
        head, *parts = promise.strip("`").split("⟧")
        assert call == f"`{name}({', '.join(family.missing)})`"
        assert f"{head}⟧" in family.spec
        assert set(filter(None, parts[0].split(", "))) == {
            str(p.of) for p in family.claimed.promises if "̄" not in str(p.of)
        }
        assert proved.startswith("every size" if family._every else "each size")
        both = not family.claimed.size.d or not family.claimed.size.sign
        assert bool(still) == (not family._every or not both)


def test_a_family_is_proved_for_every_number():
    lean = Surface.proof.lean
    assert "theorem lower (d : ℕ) (h : 0 < d) : (Surface.code d).AtLeast (d) :=" in lean
    assert "theorem upper (d : ℕ) (h : 0 < d) : (Surface.code d).AtMost (d) :=" in lean
    assert "theorem weight (d : ℕ) (h : 0 < d) : (Surface.code d).Weight (4) :=" in lean
    assert "theorem css (m : ℕ) (h : 0 < m) : (Iceberg.code m).CSS :=" in Iceberg.proof.lean
    assert "sheet.code = Surface.xzzx 5 := by decide +kernel" in XZZX(5).proof.lean
    assert "same ▸ member ▸ (Surface.xzzx_valid 5 (by decide)).upper" in XZZX(5).proof.lean
    assert "Surface(3) is one code" in Surface.review and "3 qubits" in Surface(3).review
    assert "C-library: a theorem for every number" in Surface(3).proof.text
    with pytest.raises(LanguageError, match="has the size ⟦0, 1⟧"):
        _ = Surface(0).sheet
    # a family of the user has no such theorem
    own = code("code Own (n : ℕ) ⊨ ⟦n, 1, 1⟧ ≔ ⟨Z[i]·Z[i + 1] | i ∈ {0..n − 2}⟩")
    with pytest.raises(Unproved, match="it needs a value for n"):
        _ = own.proof.lean


def of_the_library(name, *changes):
    """A family of the library with another specification, and with the same theorems."""
    text = str(LIBRARY[name].definition)
    for old, new in changes:
        assert old in text
        text = text.replace(old, new)
    (definition,) = parse(text)
    return Code(definition, theorem=LIBRARY[name].theorem)


def test_a_family_has_only_the_promises_with_a_theorem():
    more = of_the_library("Surface", ("weight ≤ 4", "weight ≤ 4, degree ≤ 4"))
    assert "the library has no proof of degree ≤ 4 for every d" in more.proof.gap
    # for one number it can be counted
    assert not more(3).proof.gap and "sheet.C_degree" in more(3).proof.lean
    assumed = of_the_library("Surface", ("weight ≤ 4", "weight ≤ 4, assume degree ≤ 4"))
    assert not assumed.proof.gap and assumed.proof.assumed == ("degree ≤ 4",)
    assert "Degree" not in assumed.proof.lean and "degree ≤ 4" in assumed.proof.lean
    less = of_the_library("Surface", ("weight ≤ 4", "weight ≤ 3"))
    assert "no proof of weight ≤ 3" in less.proof.gap and "is on 4 qubits" in less(3).proof.gap


def test_programs_know_the_library():
    wait = "def Wait (a : Surface(3)) : Surface(3) ⊨ X̄(a) ↦ X̄(a) ≔ return a"
    q = program(wait)
    assert not q.proof.wrong and q.cases[0].codes["Surface(3)"].theorem
    # a text can have its own code with this name
    text = "code Surface (d : ℕ) ⊨ ⟦d, 1⟧ ≔ ⟨Z[i]·Z[i + 1] | i ∈ {0..d − 2}⟩\n"
    q = program(text + wait)
    assert not q.cases[0].codes["Surface(3)"].theorem


def test_checks_that_are_products_of_others():
    """They count, and every check keeps the number that it has in the text."""

    @code("⟦2·d², 2, d⟧, weight ≤ 4, degree ≤ 4, CSS")
    def Toric(d):
        return codes.toric_code(d)

    c = Toric(3)
    assert len(c.sheet.checks) == 18 and len(c.sheet.S) == 16 and c.sheet.others == (8, 17)
    assert not c.proof.gap and "2 more are products of these" in c.review
    assert "S[8] = S[0]·S[1]·S[2]" in c.proof.text and c.proof.lean.count("  T := [") == 1
    for i, used in zip(c.sheet.others, c.sheet.products, strict=True):
        assert Group(18, c.sheet.S).product(used) == c.sheet.checks[i]
    q = program(
        """def T (a : Toric(3)) : (a : Toric(3), m : 𝔹) ⊨ S[9](a) ↦ (−1)^m, 1 ↦ S[17](a) ≔
          m ← M(S[9](a))""",
        Toric=Toric,
    )
    assert not q.proof.wrong and len(q.cases[0].given) == 16
    assert q.flows[0][0] == c.sheet.checks[9] != c.sheet.S[9]
    names = [name for name, _ in q.cases[0].given]
    assert "S[9](a)" in names and "S[8](a)" not in names


def test_what_is_assumed_is_said_everywhere():
    text = "code Four ⊨ ⟦4, 2⟧, CSS, assume distance ≥ 2 ≔ ⟨XXXX, ZZZZ⟩\n"
    c = code(text)
    assert not c.proof.gap and c.proof.assumed == ("distance ≥ 2",)
    assert "assume distance ≥ 2" in c.spec and "AtLeast" not in c.proof.lean
    assert "ASSUMED, and not proved: distance ≥ 2." in c.review
    assert re.search(r"–  distance ≥ 2 +ASSUMED", c.proof.text)
    q = program(text + "def T (a : Four) : Four ⊨ X̄₀(a) ↦ X̄₀(a) ≔ return a")
    note = "ASSUMED, but this proof does not use it: distance ≥ 2 of Four"
    assert note in str(q.compile(unproved=True)) and not q.proof.wrong
    # with an answer of Lean, the note stays
    answer = Answer(True, "", True, "v4.29.1", "", "2026-12-26")
    for proof in (c.proof, q.cases[0].codes["Four"].proof, q.proof):
        proof._answer = answer
    assert c.proof.status == "✓ proved, checked by Lean 4.29.1. ⚠ ASSUMED: distance ≥ 2"
    assert q.proof.status == f"✓ proved, checked by Lean 4.29.1. ⚠ {note}"
    assert str(q.compile()).startswith(f"# T: {note}\n")


@pytest.mark.parametrize(("name", "d"), [("[[72,12,6]]", 6), ("[[144,12,12]]", 12)])
def test_a_light_operator_is_found(name, d):
    """Where the tables are too large. It is one: this is looked at without the search."""

    @code(f"⟦{name[2:].split(',')[0]}, 12, ≤ {d}⟧, weight ≤ 6, degree ≤ 6, CSS")
    def Bicycle():
        return codes.bicycle_code(name)

    c, e = Bicycle.sheet, Bicycle.proof.lightest
    assert not Bicycle.proof.gap and "C-operator" in Bicycle.proof.text
    assert _algebra.weight(e) == d and all(e.commutes(s) for s in c.checks)
    assert not all(e.commutes(p) for p in (*c.X, *c.Z))
    assert "OPEN: the distance can be smaller" in Bicycle.review


def test_claims_of_random_codes():
    """A claim has a proof exactly if it is true."""
    rng = random.Random(7)
    for number in range(40):
        n = rng.randrange(3, 7)
        k = rng.randrange(1, n)
        checks = random_code(rng, n, k, css=number % 2 == 0)
        checks += [checks[0] * checks[-1]] * (len(checks) > 1)
        rows = ", ".join(_code._plain(n, p) for p in checks)
        d = lightest(code_of(n, k, checks))
        true = {
            "distance ≥": d,
            "distance ≤": d,
            "weight ≤": max(p.qubits.bit_count() for p in checks),
            "degree ≤": max(sum(p.qubits >> q & 1 for p in checks) for q in range(n)),
        }
        for what, right in true.items():
            for value in range(1, n + 2):
                c = code(f"code C ⊨ ⟦{n}, {k}⟧, {what} {value} ≔ ⟨{rows}⟩")
                assert bool(c.proof.gap) == (value > right if "≥" in what else value < right)


def test_the_same_qubits_in_another_code():
    text = STEANE.replace("Steane", "Other").replace("X̄ = XXXXXXX", "X̄ = −XXXXXXX")
    with pytest.raises(LanguageError, match="b has to be a block of the code Other"):
        _ = program(
            STEANE
            + text
            + "def Id (b : Other) : Other ≔ return b\n"
            + "def T (a : Steane) : Steane ≔ Id(a) ; return a"
        ).cases
