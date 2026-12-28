"""Bits that go in, bits that are certain, tables of bits, programs into which nothing goes, and sums of the bits of a code."""

from itertools import product

import numpy as np
import pytest
import stim

from scalerqec.language.source import LanguageError
from scalerqec.logicalq import Program, Xbar, Z, code, program

from .reference import holds, run, value
from .test_signs import REP, SYNDROME

ZERO = "def Zero : (q : Rep) ⊨ 1 ↦ Z̄(q) ≔ for j ∈ {0..2} { q[j] ← |0⟩ } ; return q\n"
MEMORY = """
def Memory (n : ℕ) (x : 𝔹) : (L : 𝔹, a : 𝔹^2, b : 𝔹^(n × 2), c : 𝔹^2)
  ⊨ (−1)^x ↦ (−1)^L, 1 ↦ (−1)^a[i] | i ∈ {0..1}, 1 ↦ (−1)^b[r, i] | r ∈ {0..n − 1}, i ∈ {0..1},
    1 ↦ (−1)^c[i] | i ∈ {0..1} ≔
  q ← Zero ; q, s[0] ← Syndrome(q) ; if x { X̄(q) } ;
  for i ∈ {0..1} { a[i] ← s[0, i] } ;
  for r ∈ {0..n − 1} {
    q, s[r + 1] ← Syndrome(q) ; for i ∈ {0..1} { b[r, i] ← s[r, i] ⊕ s[r + 1, i] }
  } ;
  m ← ⟨M(Z(q[i])) | i ∈ {0..2}⟩ ;
  for i ∈ {0..1} { c[i] ← Rep.S[i](m) ⊕ s[n, i] } ; L ← Rep.Z̄(m) ; return L, a, b, c
"""
MEMORY = REP + SYNDROME + ZERO + MEMORY
SET = "def Set (x : 𝔹) : (q : 𝒬) ⊨ (−1)^x ↦ Z(q) ≔ q ← |0⟩ ; if x { X(q) } ; return q\n"
SUM = "def Sum (r : 𝔹^2) : (p : 𝔹) ⊨ (−1)^(r[0] ⊕ r[1]) ↦ (−1)^p ≔ p ← r[0] ⊕ r[1] ; return p\n"
DENSE = """
def Dense (x z : 𝔹) : (a b : 𝔹) ⊨ (−1)^x ↦ (−1)^a, (−1)^z ↦ (−1)^b ≔
  p ← |+⟩ ; q ← |0⟩ ; CX(p, q) ;
  X(q)^x ; Z(q)^z ;
  a ← M(Z(p)·Z(q)) ; b ← M(X(p)·X(q)) ; return a, b
"""
TURNED = """
def Turned (t : 𝔹^(2 × 3)) : (u : 𝔹^(3 × 2)) ⊨ (−1)^t[i, j] ↦ (−1)^u[j, i] | i ∈ {0..1}, j ∈ {0..2} ≔
  for i ∈ {0..1}, j ∈ {0..2} { u[j, i] ← t[i, j] } ; return u
"""
STEANE = (
    "code Steane ⊨ ⟦7, 1, 3⟧, X̄ = XXXXXXX, Z̄ = −ZZZZZZZ ≔ "
    "⟨XIXIXIX, IXXIIXX, IIIXXXX, ZIZIZIZ, IZZIIZZ, IIIZZZZ⟩\n"
)
FIVE = "code Five ⊨ ⟦5, 1, 3⟧ ≔ ⟨XZZXI, IXZZX, XIXZZ, ZXIXZ⟩\n"
FLAG = """
def Flag : (a : 𝒬^2, f : 𝔹) ⊨ 1 ↦ (−1)^f, 1 ↦ X(a[0])·X(a[1]), 1 ↦ Z(a[0])·Z(a[1]) ≔
  a[0] ← |+⟩ ; a[1] ← |0⟩ ; CX(a[0], a[1]) ; e ← |0⟩ ; CX(a[0], e) ; CX(a[1], e) ; f ← M(Z(e)) ; return a, f
"""
RIGHT = {
    "a flag": FLAG,
    "a flag that is always 1": FLAG.replace("1 ↦ (−1)^f", "1 ↦ −(−1)^f").replace(
        "f ←", "X(e) ; f ←"
    ),
    "a bit goes in": SET,
    "two bits go in": DENSE,
    "a sign of a state": "def P (x : 𝔹) (q : 𝒬) : (q : 𝒬) ⊨ (−1)^x·Z(q) ↦ Z(q), X(q) ↦ X(q) ≔ X(q)^x",
    "the and of two bits": "def P (x : 𝔹) (y : 𝔹) : (q : 𝒬) ⊨ (−1)^(x ∧ y) ↦ X(q) ≔ "
    "q ← |+⟩ ; if x { if y { Z(q) } } ; return q",
    "a gate for one value": "def P (x : 𝔹) (q : 𝒬) : (q : 𝒬, m : 𝔹) ⊨ (−1)^x ↦ (−1)^m ≔ "
    "m ← M(Z(q)) ; if m ≠ x { X(q) } ; m ← x ; return q, m",
    "a bit and the checks": REP
    + "def P (x : 𝔹) (q : Rep[s]) (s : 𝔹^2) : (q : Rep) ⊨ (−1)^x·Z̄(q)·(−1)^s[0] ↦ Z̄(q) ≔ "
    + "if x ⊕ s[0] { X̄(q) } ; if s[0] { X(q[0]) } ; if s[1] { X(q[2]) } ; if s[0] { X̄(q) }",
    "bits, numbers and results are given": SET
    + "def P (x : 𝔹) : (a b c : 𝔹) ⊨ (−1)^x ↦ (−1)^(a ⊕ b), 1 ↦ −(−1)^c ≔ p ← |+⟩ ; b ← M(Z(p)) ; "
    + "q ← Set(b ⊕ x) ; a ← M(Z(q)) ; r ← Set(1) ; c ← M(Z(r)) ; return a, b, c",
    "a table goes in": TURNED,
    "a table of one bit": "def P (t : 𝔹^(1 × 1)) : (u : 𝔹^(1 × 1), v : 𝔹) ⊨ (−1)^t[0, 0] ↦ (−1)^u[0, 0], "
    "(−1)^t ↦ (−1)^v ≔ u[0, 0] ← t[0, 0] ; v ← ¬¬t[0, 0] ; return u, v",
    "a table is given": TURNED
    + "def P (t : 𝔹^(2 × 3)) : (u : 𝔹^(3 × 2)) ⊨ (−1)^t[1, 2] ↦ (−1)^u[2, 1] ≔ u ← Turned(t) ; return u",
    "a row is given": SUM
    + "def P (t : 𝔹^(3 × 2)) : (p : 𝔹^3) ⊨ (−1)^(t[i, 0] ⊕ t[i, 1]) ↦ (−1)^p[i] | i ∈ {0..2} ≔ "
    + "for i ∈ {0..2} { p[i] ← Sum(t[i]) } ; return p",
    "nothing goes in": ZERO.join([REP, SUM])
    + "def P : (a b : Rep, s : 𝔹) ⊨ 1 ↦ Z̄(a)·Z̄(b), 1 ↦ (−1)^s ≔ "
    + "a ← Zero ; b ← Zero ; m ← ⟨M(Z̄(a)), 0⟩ ; s ← Sum(m) ; return a, b, s",
    "sums of bits": STEANE
    + "def P (q : Steane) : (L : 𝔹, d : 𝔹^3) ⊨ Z̄(q) ↦ (−1)^L, 1 ↦ (−1)^d[i] | i ∈ {0..2} ≔ "
    + "m ← ⟨M(Z(q[j])) | j ∈ {0..6}⟩ ; L ← ¬¬Steane.Z̄(m) ; "
    + "for i ∈ {0..2} { d[i] ← Steane.S[i + 3](m) } ; return L, d",
    "sums decide": STEANE
    + "def P (q : Steane) : (q : 𝒬^7) ⊨ 1 ↦ X(q[0])·X(q[2])·X(q[4])·X(q[6]) ≔ for j ∈ {0..6} { m[0, j] ← M(Z(q[j])) } ; "
    + "if Steane.S[3](m[0]) ∨ Steane.S[4](m[0]) { abort } ; "
    + "s ← M(X(q[0])·X(q[2])·X(q[4])·X(q[6])) ; Z(q[0])^s",
    "a memory": MEMORY
    + "def P (x : 𝔹) : (L : 𝔹, a : 𝔹^2, b : 𝔹^(2 × 2), c : 𝔹^2) ⊨ (−1)^x ↦ (−1)^L, 1 ↦ (−1)^a[i] | i ∈ {0..1}, "
    + "1 ↦ (−1)^b[r, i] | r ∈ {0..1}, i ∈ {0..1}, 1 ↦ (−1)^c[i] | i ∈ {0..1} ≔ L, a, b, c ← Memory(2, x) ; "
    + "return L, a, b, c",
}
"""Programs that keep their promises"""

WRONG = {
    "a flag with the other sign": (
        FLAG.replace("↦ (−1)^f", "↦ −(−1)^f"),
        "for f = 0: −(−1)^f is −1",
    ),
    "a flag that is not certain": (
        FLAG.replace("CX(a[1], e) ;", ""),
        "for f = 1: (−1)^f is −1",
    ),
    "the bit does not come out": (SET.replace("(−1)^x ↦", "1 ↦"), "for x = 1: Z(q) is −1"),
    "the other value": (
        SET.replace("(−1)^x ↦", "(−1)^(¬x) ↦"),
        "for x = 0: (−1)^(¬x) becomes −1, not 1",
    ),
    "the bits are exchanged": (
        DENSE.replace("return a, b", "return b, a"),
        "for x = 1, z = 0, a = 1, b = 0: (−1)^x becomes 1, not −1",
    ),
    "the same bit twice": (
        DENSE.replace("Z(q)^z", "Z(q)^x"),
        "for x = 1, z = 0, a = 1, b = 1: (−1)^z becomes 1, not −1",
    ),
    "a table that is not turned": (
        TURNED.replace("← t[i, j]", "← t[i, (j + 1) % 3]"),
        "for t[0, 0] = 1, all others 0: (−1)^t[0, 0] becomes 1, not −1",
    ),
    "or, and not and": (
        RIGHT["the and of two bits"].replace("x ∧ y", "x ∨ y"),
        "for x = 1, y = 0: (−1)^(x ∨ y) becomes 1, not −1",
    ),
    "a bit that is set as an error": (
        MEMORY.replace("X̄(q) }", "X(q[0]) }"),
        "for x = 1, s[1, 0] = 1, m[0] = 1, all others 0: (−1)^b[0, 0] is −1",
    ),
    "the minus of an operator": (
        RIGHT["sums of bits"].replace("¬¬", "¬"),
        "for all results 0: Z̄(q) becomes −1, not 1",
    ),
}
"""Programs that break a promise, and what is said about them"""
LOOK = "def P (m : 𝔹^3) : (L : 𝔹) ⊨ 1 ↦ 1 ≔ L ← %s ; return L"
TAKES = "def P %s : () ⊨ 1 ↦ 1 ≔ skip"
RETURNS = "def P %s ⊨ 1 ↦ 1 ≔ %s"
NEW = "is one thing already, and"
ERRORS = [
    # programs into which nothing goes
    (SET + "def P : (q : 𝒬) ⊨ 1 ↦ Z(q) ≔ q ← Set ; return q", "Set takes 1 thing, not 0"),
    (ZERO + "def P (q : 𝒬^3) : (q : Rep) ⊨ 1 ↦ Z̄(q) ≔ q ← Zero(q)", "Zero takes 0 things, not 1"),
    (ZERO + "def P : () ⊨ 1 ↦ 1 ≔ Zero", "returns something new, which needs a name: ... ← Zero"),
    (ZERO + "def P : () ⊨ 1 ↦ 1 ≔ q, m ← Zero", "Zero returns 1 thing"),
    (ZERO + "def P : () ⊨ 1 ↦ 1 ≔ q ← Zeros", "there is no Zeros here"),
    (ZERO + "def P : () ⊨ 1 ↦ 1 ≔ q ← Zero ; H(Zero)", "there is no Zero here"),
    (ZERO + "def P (Zero : 𝔹) : () ⊨ 1 ↦ 1 ≔ skip", "Zero has a meaning already"),
    # sums of the bits of a code
    (
        LOOK.replace("1 ↦ 1", "(−1)^Rep.Z̄(m) ↦ (−1)^L") % "Rep.Z̄(m)",
        "Rep.Z̄(m) can stand only in a step. Give it a name there, such as b ← Rep.Z̄(m)",
    ),
    (LOOK.replace("𝔹^3", "𝔹^2") % "Rep.Z̄(m)", "Z̄(m) needs 3 bits, one for each qubit of Rep"),
    (LOOK.replace("𝔹^3", "𝒬^3") % "Rep.Z̄(m)", "Z̄(m) needs 3 bits, one for each qubit of Rep"),
    (LOOK % "Rep.S[2](m)", "there is no S[2]: the last one is S[1]"),
    (LOOK % "Rep.S(m)", "the checks of a block are S[0](a), S[1](a), ..."),
    (LOOK % "Rep.Z̄(m, m)", "Z̄ is an operator of one block of a code"),
    (LOOK % "Rep(3).Z̄(m)", "Rep(3) should be Rep"),
    (LOOK % "Reps.Z̄(m)", "Reps is not a type"),
    (LOOK % "𝔹.Z̄(m)", "expected a name, a number, a gate or a Pauli operator"),
    (LOOK % "Rep.Z̄(k)", "there is no k here"),
    (LOOK % "M(Rep.Z̄(m))", "Rep.Z̄(m) is a sum of measured bits. For a block of Rep write Z̄(m)"),
    (
        FIVE + LOOK.replace("𝔹^3", "𝔹^5") % "Five.S[0](m)",
        "S[0] has different letters, and one kind of measurement does not show its value",
    ),
    # tables
    (TAKES % "(t : 𝔹^(2 × 0))", "𝔹^(2 × 0) has 0 columns"),
    (TAKES % "(t : 𝔹^(0 × 2))", "𝔹^(0 × 2) has 0 parts"),
    (TAKES % "(t : 𝒬^(2 × 2))", "𝒬^(2 × 2) is not a type"),
    ("def P (t : 𝔹^(2 × 2)) : () ⊨ (−1)^t[2, 0] ↦ 1 ≔ skip", "t has the parts [0, 0] to [1, 1]"),
    ("def P (t : 𝔹^(2 × 2)) : () ⊨ (−1)^t[0, 2] ↦ 1 ≔ skip", "t has the parts [0, 0] to [1, 1]"),
    ("def P (t : 𝔹^(2 × 2)) : () ⊨ (−1)^t[1] ↦ 1 ≔ skip", "t[1] is not a bit"),
    ("def P (t : 𝔹^(2 × 2)) : () ⊨ (−1)^t ↦ 1 ≔ skip", "t is not a bit"),
    ("def P (t : 𝔹^4) : () ⊨ (−1)^t[0, 1] ↦ 1 ≔ skip", "there is no t[0, 1] here"),
    (RETURNS % ("(t : 𝔹^4) : (b : 𝔹^(2 × 2))", "return t"), "t is not of the type 𝔹^(2 × 2)"),
    (RETURNS % ("(t : 𝔹^(2 × 2)) : (b : 𝔹^4)", "return t"), "t is not of the type 𝔹^4"),
    (RETURNS % ("(t : 𝔹^(2 × 2)) : (b : 𝔹^(1 × 4))", "return t"), "is not of the type 𝔹^(1 × 4)"),
    (
        RETURNS % (": (b : 𝔹^3)", "b[0, 0] ← 0 ; b[0, 1] ← 1 ; b[1, 0] ← 1 ; return b"),
        "the rows of b have different lengths",
    ),
    (RETURNS % (": ()", "b[0] ← 0 ; b[0, 1] ← 1"), f"b[0] {NEW} b[0, 1] is a new one"),
    (RETURNS % (": ()", "b[0, 0] ← 0 ; b[0] ← 1"), "b[0] has parts already, such as b[0, 0]"),
    (RETURNS % (": ()", "b[0, 0] ← 0 ; b ← 1"), "b has parts already, such as b[0]"),
    (RETURNS % ("(b : 𝔹^(2 × 2)) : ()", "b[0, 1] ← 0"), f"b {NEW} b[0, 1] is a new one"),
    (SUM + "def P (t : 𝔹^(1 × 2)) : () ⊨ 1 ↦ 1 ≔ p ← Sum(t)", "r has to be of the type 𝔹^2"),
    # bits that go in
    (
        "def P (x : 𝔹) : (b : 𝔹) ⊨ 1 ↦ (−1)^(b ⊕ x) ≔ b ← x ; return b",
        "x cannot be used here: it goes in, so it can stand only before ↦",
    ),
    (
        "def P (x : 𝔹) : (b : 𝔹) ⊨ (−1)^(b ⊕ x) ↦ 1 ≔ b ← x ; return b",
        "b cannot be used here: it comes out, so it can stand only after ↦",
    ),
    ("def P (x : 𝔹) : () ⊨ 1 ↦ 1 ≔ X(x)", "x is not a qubit"),
    ("def P (x : 𝔹) : () ⊨ 1 ↦ 1 ≔ x ← |0⟩", "x is not a qubit"),
    (
        "def P (n : ℕ) (x : 𝔹) : (x : 𝔹) ⊨ (−1)^x ↦ (−1)^x ≔ match n { 0 ⇒ skip | n + 1 ⇒ x ← P(n, x) }",
        "bits go in, and then n needs a value",
    ),
]


def made(name):
    return program(RIGHT[name])


@pytest.mark.parametrize("name", RIGHT)
def test_programs_that_keep_their_promises(name):
    one = made(name)
    assert one.proof._open == ""
    assert one.proof.again == ""
    assert program(one.text, **one.library).definition == one.definition


@pytest.mark.parametrize("name", RIGHT)
def test_random_states_agree(name):
    holds(made(name), 20)


@pytest.mark.parametrize("name", WRONG)
def test_programs_that_break_a_promise(name):
    source, message = WRONG[name]
    one = program(source if source.startswith("code") else REP + source)
    one = one(1) if one.missing else one
    assert message in one.proof._open and "true in every course" not in one.proof._open
    assert one.proof.gap


@pytest.mark.parametrize("source, message", ERRORS)
def test_errors_say_what_is_wrong(source, message):
    with pytest.raises(LanguageError) as error:
        assert program(REP + source).flows
    assert message in str(error.value)


def test_the_same_programs_in_python():
    rep, zero, sum_ = code(REP), program(REP + ZERO), program(SUM)
    t = Program("P")
    x, u = t.input("x", "𝔹"), t.input("u", "𝔹^(2 × 2)")
    q = t.call(zero)
    with t.when(x):
        t.apply(Xbar(q))
    m = [t.measure(Z(q[i]), name=f"m[{i}]") for i in range(3)]
    assert len(m) == 3
    big = t.let("L", rep.Zbar(t["m"]) ^ x)
    d = [t.let(f"d[{i}]", rep.S[i](t["m"])) for i in range(2)]
    p, r = t.call(sum_, u[1]), t.let("r", u[0, 1] ^ u[0][0])
    assert str(u[0][1]) == str(u[0, 1]) == "u[0, 1]"
    t.returns(big, t["d"], p, r)
    t.ensures((-1) ** (u[1, 0] ^ u[1, 1]) >> (-1) ** p, *("1" >> (-1) ** b for b in (big, *d)))
    assert t.proof._open == t.proof.again == ""
    text = """def P (x : 𝔹, u : 𝔹^(2 × 2)) : (L : 𝔹, d : 𝔹^2, p r : 𝔹)
      ⊨ (−1)^(u[1, 0] ⊕ u[1, 1]) ↦ (−1)^p, 1 ↦ (−1)^L, 1 ↦ (−1)^d[0], 1 ↦ (−1)^d[1] ≔
      q ← Zero ; if x { X̄(q) } ; m[0] ← M(Z(q[0])) ; m[1] ← M(Z(q[1])) ; m[2] ← M(Z(q[2])) ;
      L ← Rep.Z̄(m) ⊕ x ; d[0] ← Rep.S[0](m) ; d[1] ← Rep.S[1](m) ; p ← Sum(u[1]) ;
      r ← u[0, 1] ⊕ u[0, 0] ; return L, d, p, r"""
    assert t == program(text, Rep=rep, Zero=zero, Sum=sum_)
    with pytest.raises(TypeError, match=r"Rep.S\[0\] is for the results of a program"):
        rep.S[0]("m")


def once(out, seed):
    """The bits that a circuit returns in one shot."""
    bits = {}
    run(out.program.lines, stim.TableauSimulator(seed=seed), bits)
    return {name: [value(b, bits) for b in row] for name, row in out.bits.items()}


def test_a_circuit_is_for_chosen_bits():
    q = made("two bits go in")
    for x, z in product((0, 1), repeat=2):
        out = q.compile(unproved=True, x=x, z=[z])
        begin = [line for line in str(out).splitlines() if line.startswith("LET")]
        assert begin == [
            f"LET x = {x}",
            f"LET z = {z}",
        ]  # whether there is a proof stands before it
        assert all(once(out, seed) == {"a": [x], "b": [z]} for seed in range(3))
    assert q.compile(unproved=True) == q.compile(unproved=True, x=0, z=0)
    q = made("a table goes in")
    table = np.array([[1, 0, 1], [0, 1, 1]])
    out = q.compile(unproved=True, t=table)
    assert once(out, 0) == {"u": table.T.ravel().tolist()}
    assert out == q.compile(unproved=True, t=[1, 0, 1, 0, 1, 1])
    for wrong, message in (
        ({"t": table.T}, "t has to be 2 rows of 3 bits"),
        ({"t": 2 * table}, "t has to be 2 rows of 3 bits"),
        ({"t": 1}, "t has to be 2 rows of 3 bits"),
        ({"u": table}, "no bit with the name u goes in"),
    ):
        with pytest.raises(ValueError, match=message):
            q.compile(unproved=True, **wrong)
    with pytest.raises(ValueError, match="x has to be 1 bit"):
        made("two bits go in").compile(unproved=True, x="1")
    with pytest.raises(ValueError, match="s is known from measurements before P"):
        made("a bit and the checks").compile(unproved=True, x=1)


def test_an_experiment_with_a_bit():
    """The lines that begin with 1 are the detectors, and the line about x is the observable."""
    q = made("a memory").trial(unproved=True)
    assert "The input x is 0, and it is set without noise" in q.text
    circuit = q.circuit()
    assert (circuit.num_detectors, circuit.num_observables) == (8, 1)
    assert not circuit.compile_detector_sampler().sample(20, append_observables=True).any()
    start, *rest = str(circuit).splitlines()
    assert start == "R 0 1 2"
    for flipped, seen in (("0", True), ("0 1", True), ("0 1 2", False)):
        noisy = stim.Circuit("\n".join([start, f"X_ERROR(1) {flipped}", *rest]))
        detectors, logical = noisy.compile_detector_sampler().sample(9, separate_observables=True)
        assert detectors.any() == seen and logical.all()
    with pytest.raises(ValueError):
        made("a bit goes in").trial(repeat=2, unproved=True).circuit()


def test_the_review_says_what_is_open():
    review = str(made("a memory").review)
    assert "• x is a bit that goes in: every line holds for both of its values." in review
    assert "• (−1)^x ↦ (−1)^L: at the end, L = x." in review
    assert "| i ∈ {0..1}: a[i] is always 0." in review
    assert "Nothing is open" in review and "Nothing shows" not in review
    assert "In an experiment, x is chosen, and set without noise." in review
    text = MEMORY.replace("(−1)^x ↦ (−1)^L", "1 ↦ 1").replace("1 ↦ (−1)^c[i]", "1 ↦ (−1)^c[0]")
    review = str(program(text)(2).review)
    assert "Nothing is open" not in review
    assert "    No line is about these bits that go in: x.\n" in review
    assert "    No line is about these bits that come out: L, c[1].\n" in review
    review = str(
        program("def P (x y : 𝔹) : (b : 𝔹) ⊨ −(−1)^(x ⊕ y) ↦ (−1)^b ≔ b ← ¬x ⊕ y ; return b").review
    )
    assert "x and y are bits that go in: every line holds for all of their values." in review
    assert "at the end, b = ¬(x ⊕ y)." in review
    review = str(made("a flag that is always 1").review)
    assert "• 1 ↦ −(−1)^f: f is always 1." in review and "In an experiment" not in review
    # what a decoder can learn about x is only known if x changes signs
    assert "Nothing shows how much the detectors tell about x and y" in str(
        made("the and of two bits").review
    )
    gate = "def P (x : 𝔹) : (q : 𝒬) ⊨ 1 ↦ X(q) ≔ q ← |+⟩ ; if x { H(q) ; H(q) } ; return q"
    assert "Nothing shows how much the detectors tell about x" in str(program(gate).review)


def test_the_proof_says_what_a_line_means():
    """Its steps are about results, and a bit that goes in is one of them."""
    q = program(DENSE)
    assert "\n  (−1)^x ↦ (−1)^a\n  that is 1 ↦ (−1)^(x ⊕ a)\n  1  { 1 } " in q.proof.text


def test_the_statement_is_about_all_bits():
    assert made("a bit goes in").means.startswith("\nFor all bits that go in, for every state ψ")
    assert program(REP + ZERO).means.startswith("\nFor every state ψ")
