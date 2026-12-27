"""Codes, their distance, and programs from code to code. Nothing here needs Lean."""

import itertools
import random

import numpy as np
import pytest

from scalerqec import codes
from scalerqec.language import LanguageError
from scalerqec.logicalq import (
    XZZX,
    Iceberg,
    Surface,
    Unproved,
    _algebra,
    _code,
    _distance,
    code,
    program,
)
from scalerqec.logicalq._algebra import Group, Word
from scalerqec.logicalq._review import _both
from scalerqec.logicalq._syntax import parse

from .reference import holds

FIVE = "code Five : ⟦5, 1, 3⟧ ≔ ⟨XZZXI, IXZZX, XIXZZ, ZXIXZ⟩, X̄ ≔ XXXXX, Z̄ ≔ ZZZZZ\n"
STEANE = (
    "code Steane : ⟦7, 1, 3⟧ ≔ ⟨XIXIXIX, IXXIIXX, IIIXXXX, ZIZIZIZ, IZZIIZZ, IIIZZZZ⟩, "
    "X̄ ≔ XXXXXXX, Z̄ ≔ ZZZZZZZ\n"
)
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
JOIN = """def Join (d : ℕ) (a b : Surface(d)) : (a b : Surface(d), s : 𝔹^(d + 1), z : 𝔹^d)
  ⊨ X̄(a)·X̄(b) ↦ ∏ r ∈ {0..d}, (−1)^s[r], X̄(a) ↦ X̄(a), X̄(b) ↦ X̄(b), Z̄(a)·Z̄(b) ↦ (−1)^z[0]·Z̄(a)·Z̄(b) ≔
  for i ∈ {0..d − 1} { c[i] ← |0⟩ } ;
  for r ∈ {0..d} {
    if (r + d) % 2 = 0 { s[r] ← M(∏ i ∈ {r − 1..r} with 0 ≤ i ≤ d − 1, X(a[d·i + d − 1])·X(c[i])) }
    else { s[r] ← M(∏ i ∈ {r − 1..r} with 0 ≤ i ≤ d − 1, X(c[i])·X(b[d·i])) }
  } ;
  for i ∈ {0..d − 1} { z[i] ← M(Z(c[i])) } ;
  for r ∈ {1..d − 1} { if z[r − 1] ⊕ z[r] {
    for i ∈ {r..d − 1} { if r % 2 = 0 { X(a[d·i + d − 1]) } else { X(b[d·i]) } }
  } }"""
FOUR = "code Four : ⟦4, 2, 2⟧ ≔ ⟨XXXX, ZZZZ⟩, X̄ ≔ ⟨XXII, XIXI⟩, Z̄ ≔ ⟨ZIZI, ZZII⟩\n"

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
  ⊨ X̄(a)·X̄(b) ↦ (−1)^(m[0] ⊕ m[1] ⊕ m[2]), X̄(a) ↦ X̄(a), Z̄(a)·Z̄(b) ↦ Z̄(a)·Z̄(b) ≔
  for i ∈ {0..2} { m[i] ← M(X(a[2·i + 1])·X(b[3·i])) } ;
  u ← M(Z(b[0])·Z(b[3])) ; v ← M(Z(b[3])·Z(b[4])·Z(b[6])·Z(b[7])) ;
  if u { X(a[1])·X(b[0]) } ; if v { X(a[5])·X(b[6]) }""",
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
    "a check that is not there": (
        FIVE + "def T (a : Five) : Five ⊨ ZZZXI(a) ↦ 1 ≔ return a",
        "it needs 1 at the beginning, and the specification has",
    ),
}
WRONG = {k: (v[0].replace("ZZZXI(a)", "Z(a[0])·Z(a[1])"), v[1]) for k, v in WRONG.items()}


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
    assert "the specification has" in program(CORRECT + two)(q=2, p=1).proof.gap
    wrong = program(CORRECT.replace("X(a[v − 1])", "X(a[v % 7])") + ONE)
    assert "the other sign is certain" in wrong(q=2, p=1).proof.gap


def test_two_surface_codes_are_joined():
    join = program(JOIN)
    holds(join(3), 10)
    for d in (3, 5, 7):
        assert not join(d).proof.wrong
    # the sign of the result, and the seam of an even distance
    assert "destroys" in program(JOIN.replace("(−1)^z[0]·", ""))(3).proof.gap
    assert join(4).proof.wrong


@pytest.mark.parametrize("name", WRONG)
def test_a_wrong_program_between_codes(name):
    text, why = WRONG[name]
    q = program(text)
    assert why in q.proof.gap
    with pytest.raises(Unproved):
        q.compile()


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
    for before, after in [*q.flows, *((Word(), _algebra.Is(p)) for _, p in made.wanted)]:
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
        ("⟦3, 1⟧ ≔ ⟨ZZI, IZZ⟩, X̄ ≔ XXI, Z̄ ≔ ZII", "it does not commute with the check IZZ"),
        ("⟦3, 1⟧ ≔ ⟨ZZI, IZZ⟩, X̄ ≔ XXX, Z̄ ≔ XXX", "Z̄ ≔ XXX: it commutes with X̄[0]"),
        ("⟦3, 1⟧ ≔ ⟨ZZI, IZZ⟩, X̄ ≔ XXX, Z̄ ≔ ZZI", "Z̄ ≔ ZZI: it commutes with X̄[0]"),
        ("⟦4, 2⟧ ≔ ⟨XXXX, ZZZZ⟩, X̄ ≔ XXII, Z̄ ≔ ZIZI", "k is 2, and there are 1 operators X̄"),
        ("⟦4, 2, 3⟧ ≔ ⟨XXXX, ZZZZ⟩", "is on 2 qubits, no check sees it"),
        ("⟦5, 1, 4⟧ ≔ ⟨XZZXI, IXZZX, XIXZZ, ZXIXZ⟩", "is on 3 qubits, no check sees it"),
    ],
)
def test_a_wrong_code_is_refused(text, why):
    c = code("code C : " + text)
    assert why in c.proof.gap
    assert c.review.split("\n")[1].startswith("✗ NOT PROVED")
    with pytest.raises(Unproved):
        _ = c.proof.lean


@pytest.mark.parametrize(
    ("text", "why"),
    [
        ("⟦2, 1⟧ ≔ ⟨XXX⟩", "XXX has 3 letters, and the code has 2 qubits"),
        ("⟦2, 1⟧ ≔ ⟨X[2]⟩", "the code has the qubits 0 to 1, and no 2"),
        ("⟦2, 1⟧ ≔ ⟨X[0]·Z[0]⟩", "is not an observable: its square is −1"),
        ("⟦2, 1⟧ ≔ ⟨XX⟩, X̄ ≔ XI", "expected ',' and Z̄, too"),
        ("⟦2⟧ ≔ ⟨XX⟩", "a code has two or three numbers"),
        ("⟦2, 1, 0⟧ ≔ ⟨XX⟩", "C has the size 2, 1, 0"),
        ("⟦2, 1⟧ ≔ ⟨a⟩", "a is not a Pauli operator"),
    ],
)
def test_a_code_that_cannot_be_read(text, why):
    with pytest.raises(LanguageError) as error:
        _ = code("code C : " + text).sheet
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

    assert Surface.missing == ["d"] and str(Surface) == "Surface (d : ℕ) : ⟦d^2, 1, d⟧"
    three = Surface(3)
    assert str(three.spec) == "Surface(d = 3) : ⟦9, 1, 3⟧" and not three.proof.gap
    assert three.sheet.chosen and "were chosen here" in three.review
    assert "The distance is not larger than 3" in three.review
    q = program(
        "def T (a : Surface(3)) : Surface(3) ⊨ X̄(a) ↦ X̄(a) ≔ return a",
        Surface=Surface,
    )
    assert not q.proof.wrong and "Surface(3)" in q.spec
    with pytest.raises(LanguageError, match=r"Surface should be Surface\(d\)"):
        _ = program("def T (a : Surface) : Surface ≔ return a", Surface=Surface).cases

    @code("⟦2m + 2, 2m, 2⟧")
    def Iceberg(m):
        n = 2 * m + 2
        return {
            "S": ["X" * n, "Z" * n],
            "X": [f"X[0]·X[{j + 1}]" for j in range(2 * m)],
            "Z": [f"Z[{j + 1}]·Z[{n - 1}]" for j in range(2 * m)],
        }

    text = """code Iceberg (m : ℕ) : ⟦2m + 2, 2m, 2⟧ ≔
      ⟨∏ i ∈ {0..2·m + 1}, X[i], ∏ i ∈ {0..2·m + 1}, Z[i]⟩,
      X̄ ≔ ⟨X[0]·X[j + 1] | j ∈ {0..2·m − 1}⟩, Z̄ ≔ ⟨Z[j + 1]·Z[2·m + 1] | j ∈ {0..2·m − 1}⟩"""
    for m in (1, 2, 4):
        assert Iceberg(m).sheet == code(text)(m).sheet
        assert not Iceberg(m).proof.gap


def test_the_library():
    """The texts say what the names say. Whether they are the families of the proofs is up to Lean."""
    for d in range(1, 8):
        one, two = Surface(d).sheet, XZZX(d).sheet
        for sheet in (one, two):
            assert not (sheet.wrong or sheet.twice or sheet.chosen) and len(sheet.S) == d * d - 1
            these_are_copies(_distance.copies(d * d, d, sheet.S, sheet.X, sheet.Z), sheet)
        odd = sum(1 << q for q in range(d * d) if (q // d + q % d) % 2)
        turned = [Word(0, *_exchanged(p, odd)) for p in (*one.S, *one.X, *one.Z)]
        assert set(turned) == {*two.S, *two.X, *two.Z}
        assert turned[-2:] == [*two.X, *two.Z]
    for m in range(1, 5):
        assert lightest(Iceberg(m).sheet) == 2


def _exchanged(p, qubits):
    return p.x & ~qubits | p.z & qubits, p.z & ~qubits | p.x & qubits


def test_a_family_is_proved_for_every_number():
    assert "theorem valid (d : ℕ) (h : 0 < d) : (Surface.code d).Is (d)" in Surface.proof.lean
    assert "theorem valid (m : ℕ) : (Iceberg.code m).Is (2)" in Iceberg.proof.lean
    assert "sheet.code = Surface.xzzx 5) ▸ Surface.xzzx_valid 5 (by decide)" in XZZX(5).proof.lean
    assert "Surface(3) is one code" in Surface.review and "3 qubits" in Surface(3).review
    assert "is the proof for every number" in str(XZZX(2).proof)
    with pytest.raises(LanguageError, match="has the size 0, 1, 0"):
        _ = Surface(0).sheet
    # a family of the user has no such theorem
    own = code("code Own (n : ℕ) : ⟦n, 1, 1⟧ ≔ ⟨Z[i]·Z[i + 1] | i ∈ {0..n − 2}⟩")
    with pytest.raises(Unproved, match="it needs a value for n"):
        _ = own.proof.lean


def test_programs_know_the_library():
    wait = "def Wait (a : Surface(3)) : Surface(3) ⊨ X̄(a) ↦ X̄(a) ≔ return a"
    q = program(wait)
    assert not q.proof.wrong and q.cases[0].codes["Surface(3)"].theorem
    # a text can have its own code with this name
    text = "code Surface (d : ℕ) : ⟦d, 1⟧ ≔ ⟨Z[i]·Z[i + 1] | i ∈ {0..d − 2}⟩\n"
    q = program(text + wait)
    assert not q.cases[0].codes["Surface(3)"].theorem


def test_checks_that_are_products_of_others():
    @code("⟦2·d², 2, d⟧")
    def Toric(d):
        return codes.toric_code(d)

    c = Toric(3)
    assert len(c.sheet.S) == 16 and len(c.sheet.twice) == 2 and not c.proof.gap
    assert "2 more are products of these checks, and left out" in c.review


def test_the_same_qubits_in_another_code():
    text = STEANE.replace("Steane", "Other").replace("X̄ ≔ XXXXXXX", "X̄ ≔ −XXXXXXX")
    with pytest.raises(LanguageError, match="b has to be a block of the code Other"):
        _ = program(
            STEANE
            + text
            + "def Id (b : Other) : Other ≔ return b\n"
            + "def T (a : Steane) : Steane ≔ Id(a) ; return a"
        ).cases
