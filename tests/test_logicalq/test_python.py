"""Codes, programs and noise models as Python functions: the same tree as from the text, and an error for everything else."""

import builtins
import copy
import pickle
import subprocess
import sys
import textwrap
import typing
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
import scipy.sparse as sp
import stim

import scalerqec.logicalq as logicalq
from scalerqec import codes
from scalerqec.language import LanguageError
from scalerqec.language.checked import Unproved
from scalerqec.language.expressions import Typed
from scalerqec.logicalq import *
from scalerqec.logicalq import library, rounds
from scalerqec.logicalq._program import _read
from scalerqec.logicalq._python.programs import ProgramReader
from scalerqec.logicalq._syntax import Def, Return, grouped, parse

from .examples import RIGHT, TWO, WRONG
from .noises import NOISES
from .reference import Random
from .test_codes import RIGHT as CODES
from .test_syntax import MATRICES

STAR = {name: getattr(logicalq, name) for name in logicalq.__all__}


@code
def Rep3():
    """The three-qubit repetition code."""
    ensures(parameters(3, 1, 1), X̄ == X[0] * X[1] * X[2], Z̄ == Z[0])
    return Z[0] * Z[1], Z[1] * Z[2]


@code
def Five():
    ensures(parameters(5, 1, 3), X̄ == "XXXXX", Z̄ == "ZZZZZ")
    return "XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"


@program
def Wait(q: Rep3):
    d = bits(2)
    for i in range(2):
        d[i] = measure(S[i](q))
    ensures(X̄(q) >> X̄(q), Z̄(q) >> Z̄(q), all(1 >> (-1) ** d[i] for i in range(2)))
    return q, d


@program
def Teleport(a: 𝒬):
    b = zero()
    x = measure(X(a) * X(b))
    z = measure(Z(a))
    Z(b, when=x)
    X(b, when=z)
    ensures(X(a) >> X(b), Z(a) >> Z(b))
    return b


@noise
def Flip(p: ℝ):
    requires(p <= 1 / 2)
    ensures(independent, local, Pauli, at.round == p)
    return {at.round: {X: p}}


@noise
def SI1000(p: ℝ):
    requires(p <= 1 / 5)
    ensures(independent, local, each <= 5 * p, Pauli, implies(p == 0, ideal))
    return {
        gate2: after(depolarize2(p)),
        gate1: after(depolarize(p / 10)),
        reset: after(flip(2 * p)),
        measure: before(flip(5 * p)),
        idle: depolarize(p / 10),
        wait: depolarize(2 * p),
    }


EXAMPLES = [
    (Rep3, "code Rep3 ⊨ ⟦3, 1, 1⟧, X̄ = X[0]·X[1]·X[2], Z̄ = Z[0] ≔ ⟨Z[0]·Z[1], Z[1]·Z[2]⟩"),
    (Five, "code Five ⊨ ⟦5, 1, 3⟧, X̄ = XXXXX, Z̄ = ZZZZZ ≔ ⟨XZZXI, IXZZX, XIXZZ, ZXIXZ⟩"),
    (
        Wait,
        """def Wait (q : Rep3) : (q : Rep3, d : 𝔹²)
          ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), 1 ↦ (−1)^d[i] | i ∈ {0..1} ≔
          for i ∈ {0..1} { d[i] ← M(S[i](q)) } ; return q, d""",
    ),
    (Teleport, RIGHT["teleport"]),
    (
        Flip,
        "noise Flip (p : ℝ) ⊨ p ≤ 1/2, independent, local, Pauli, at round = p ≔ at round ↦ {X : p}",
    ),
    (SI1000, NOISES["SI1000"]),
]


def run(folder, text, **names):
    """What a file with this text makes."""
    file = folder / "written.py"
    text = textwrap.dedent(text).strip("\n") + "\n"
    file.write_text(text, encoding="utf-8")
    before = {**STAR, "np": np, **names}
    after = dict(before)
    exec(compile(text, str(file), "exec"), after)
    new = [v for n, v in after.items() if v is not before.get(n)]
    return [v for v in new if isinstance(v, (Program, Code, Noise))][-1]


def flat(definition):
    """A program or a code, however its parameters are grouped, and with a return."""
    own = grouped(Typed((n,), t.type) for t in definition.parameters for n in t.names)
    if not isinstance(definition, Def):
        return replace(definition, parameters=own)
    results, body = definition.outputs, definition.body
    if results and not (body and isinstance(body[-1], Return)):
        body = (*body, Return(tuple(parse_name(t.names[0]) for t in results)))
    return replace(definition, parameters=own, results=grouped(results), body=body)


def parse_name(text):
    return parse(f"def A (a : 𝒬) : (a : 𝒬) ≔ return {text}")[0].body[0].names[0]


def there_and_back(folder, of):
    """The function of a text, read again, has the same tree. `program` compares the function of this tree with it."""
    others = {n: v for n, v in getattr(of, "library", {}).items() if n != of.title}
    again = run(folder, of.python, **others)
    assert flat(again.definition) == flat(of.definition)
    return again


# ---------------------------------------------------------------- the same as the text


@pytest.mark.parametrize(("made", "text"), EXAMPLES, ids=lambda x: getattr(x, "title", "text"))
def test_the_examples(tmp_path, made, text):
    """A function is the same as its text: tree, print, proof, review and circuit. It is an ordinary value."""
    same = _read(text, {"Rep3": Rep3})
    assert made == same and str(made) == str(same) and made.python == same.python
    assert made.review == same.review and made.spec == same.spec
    assert made.proof.text == same.proof.text and made.proof.status == same.proof.status
    assert pickle.loads(pickle.dumps(made)) == copy.deepcopy(made) == made
    assert run(tmp_path, made.python, Rep3=Rep3) == made


def test_the_circuit():
    """The circuit is that of the text."""
    text = program(RIGHT["teleport"])
    assert str(Teleport.compile(unproved=True)) == str(text.compile(unproved=True))
    circuit = codes.surface_code(3).memory(3)
    assert str(SI1000(p=0.001).apply(circuit, unproved=True)) == str(
        noise(NOISES["SI1000"])(p=0.001).apply(circuit, unproved=True)
    )


BOTH = {
    **RIGHT,
    "two": TWO,
    **{k: t for k, (t, _) in WRONG.items()},
    **{f"with codes: {k}": t for k, t in CODES.items()},
    **{f"noise: {k}": t for k, t in NOISES.items()},
    **{k: t for k, t in MATRICES.items() if k in ("product", "groups")},
}


@pytest.mark.parametrize("name", BOTH)
def test_there_and_back(tmp_path, name):
    """Every text of the tests."""
    there_and_back(tmp_path, _read(BOTH[name], {}))


@pytest.mark.parametrize("name", sorted({**library.LIBRARY, **vars(rounds)}))
def test_there_and_back_for_the_library(tmp_path, name):
    """Everything in the library: families of codes, and circuits that measure their checks."""
    of = library.LIBRARY.get(name, vars(rounds).get(name))
    if isinstance(of, (Program, Code)):
        there_and_back(tmp_path, of)


def test_there_and_back_for_random_programs(tmp_path):
    """With signs, conditions, and decisions inside of each other."""
    for seed in range(60):
        there_and_back(
            tmp_path, program(Random(np.random.default_rng(seed)).program(12)[0], Rep3=Rep3)
        )


# ---------------------------------------------------------------- what a person writes

HAMMING = [[1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]]


def pair(i):
    """A function that is only a return is a part of what calls it."""
    return Z[i] * Z[i + 1]


STYLES = [
    (
        # numbers and matrices from outside
        """
        @code
        def A():
            ensures(parameters(7, 1, distance_of_it), CSS)
            return {X: table, Z: sparse}
        """,
        "code A ⊨ ⟦7, 1, 3⟧, CSS ≔ ⟨X: table, Z: sparse⟩ "
        "where table = [1010101, 0110011, 0001111], sparse = [1010101, 0110011, 0001111]",
    ),
    (
        """
        @code
        def A(l, m: int):
            ensures(parameters(2 * l * m, 12), weight <= 6, assume(distance >= 12))
            x, y = cyclic(l, m)
            a = x**3 + y + y**2
            b = [[1]]
            return {X: block([[a, x @ y]]), Z: block([[a.T, kron(b, identity(l * m))]])}
        """,
        "code A (l m : ℕ) ⊨ ⟦2·l·m, 12⟧, weight ≤ 6, assume distance ≥ 12 ≔ "
        "⟨X: [a | x·y], Z: [aᵀ | b ⊗ 1[l·m]]⟩ where x, y ∈ ℤ[l] × ℤ[m], a = x³ + y + y², b = [1]",
    ),
    (
        """
        @code
        def A(d: ℕ):
            ensures(parameters(d, 1, at_most(1)), X̄ == prod(X[i] for i in range(0, d)), Zbar == Z[0])
            return [pair(i) for i in range(d - 1)]
        """,
        "code A (d : ℕ) ⊨ ⟦d, 1, ≤ 1⟧, X̄ = ∏ i ∈ {0..d − 1}, X[i], Z̄ = Z[0] ≔ "
        "⟨Z[i]·Z[i + 1] | i ∈ {0..d − 2}⟩",
    ),
    (
        """
        @code
        def A(d):
            ensures(parameters(4 * d**2, 2, at_least(2 * d)))
            return Iceberg(2) @ Surface(d)
        """,
        "code A (d : ℕ) ⊨ ⟦4·d², 2, ≥ 2·d⟧ ≔ Iceberg(2) ∘ Surface(d)",
    ),
    (
        # sizes of tables, a list of results, and another program
        """
        @program
        def A(q: Rep3) -> Rep3:
            '''Two rounds.'''
            q, s = Wait(q)
            m = [measure(S[i](q)) for i in range(2)]
            ensures(Z̄(q) >> Z̄(q))
            return q, s, m
        """,
        "def A (q : Rep3) : (q : Rep3, s m : 𝔹^2) ⊨ Z̄(q) ↦ Z̄(q) ≔ "
        "q, s ← Wait(q) ; m ← ⟨M(S[i](q)) | i ∈ {0..1}⟩ ; return q, s, m",
    ),
    (
        """
        @program
        def A(n: ℕ, q, x):
            requires(q in 𝒬 ** (2 * n), x in 𝔹**n)
            for i in range(n):
                if i % 2 == 1:
                    for j in range(1, 3):
                        X(q[i], when=x[i] ^ x[0])
            if x[0] and not x[1]:
                apply(-X(q[0]) * Letters("XZ")(q[1], q[2]))
            elif x[1]:
                abort()
            else:
                S(q[0])
            tick()
            return q
        """,
        "def A (n : ℕ, q : 𝒬^(2·n), x : 𝔹^n) : (q : 𝒬^(2·n)) ≔ "
        "for i ∈ {0..n − 1} with i % 2 = 1, j ∈ {1..2} { X(q[i])^(x[i] ⊕ x[0]) } ; "
        "if x[0] ∧ ¬x[1] { −X(q[0])·XZ(q[1], q[2]) } else { if x[1] { abort } else { S(q[0]) } } ; tick ; return q",
    ),
    (
        """
        @program
        def A(a: 𝒬, n: ℕ):
            match n:
                case 0:
                    skip()
                case _:
                    H(a)
                    H(a)
                    A(a, n - 1)
            ensures(X(a) >> X(a))
            return a
        """,
        "def A (a : 𝒬, n : ℕ) : (a : 𝒬) ⊨ X(a) ↦ X(a) ≔ "
        "match n { 0 ⇒ skip | n + 1 ⇒ H(a) ; H(a) ; A(a, n) } ; return a",
    ),
    (
        # what is known about the checks of a block
        """
        @program
        def A(q):
            requires(q in Rep3[...])
            q, d = Known(q)
            ensures(q in Rep3[d], d in 𝔹**2)
            return q, d
        """,
        "def A (q : Rep3[?]) : (q : Rep3[d], d : 𝔹^2) ≔ q, d ← Known(q) ; return q, d",
    ),
    (
        """
        @noise
        def A(p: float, near: set[tuple[𝒬, 𝒬]], g: Callable[[𝒬, 𝒬], ℝ], T1: ℝ):
            requires(p <= bound, p <= T1)
            ensures(independent, gate1 | reset == p / 3, assume(total <= 5 * p), idle & wait == p)
            a, b = qubits(2)
            z = 1 - exp(-1 / T1)
            return {
                CX(a, b, when=(a, b) in near and a != 3): after({Z(a) * Z(b): g(a, b), others: 0}),
                gate1 | reset: [after(depolarize(p / 3))],
                gate2: [before(erase(z, tag="loss")), after(depolarize2(z))],
                M: nothing,
                measure | joint: flip_result(p),
                idle(during=measure): {Z: sqrt(p)},
                at("round"): pauli({X: p, Z: 2 * p}, tag="data"),
            }
        """,
        """noise A (p : ℝ, near : Set (𝒬 × 𝒬), g : 𝒬 × 𝒬 → ℝ, T₁ : ℝ)
          ⊨ p ≤ 1/7, p ≤ T₁, independent, gate₁, reset = p/3, assume total ≤ 5·p, idle and wait = p ≔
          let z ≔ 1 − exp(−1/T₁) ;
          CX(a, b) if (a, b) ∈ near ∧ a ≠ 3 ↦ {Z(a)·Z(b) : g(a, b), others : 0} after ;
          gate₁, reset ↦ depolarize(p/3) after ;
          gate₂ ↦ erase[loss](z) before, depolarize₂(z) after ;
          M ↦ nothing ; measure, joint ↦ flip_result(p) ; idle during measure ↦ {Z : √p} ;
          at round ↦ {X : p, Z : 2·p}[data]""",
    ),
]


@pytest.mark.parametrize(("function", "text"), STYLES)
def test_what_a_person_writes(tmp_path, function, text):
    """The rows of the tables in `scalerqec.logicalq._python`, and Python as people write it."""
    known = program(
        "def Known (q : Rep3[?]) : (q : Rep3[d], d : 𝔹^2) ≔ "
        "for i ∈ {0..1} { d[i] ← M(S[i](q)) } ; return q, d",
        Rep3=Rep3,
    )
    names = {
        "Rep3": Rep3,
        "Wait": Wait,
        "Known": known,
        "pair": pair,
        "table": np.array(HAMMING),
        "sparse": sp.csr_matrix(HAMMING),
        "distance_of_it": np.int64(3),
        "bound": Fraction(1, 7),
    }
    made, same = run(tmp_path, function, **names), _read(text, names)
    assert str(made.definition) == str(same.definition)
    assert flat(made.definition) == flat(same.definition)
    there_and_back(tmp_path, made)


def test_types_of_python(tmp_path):
    """``bool``, ``int`` and ``float`` are 𝔹, ℕ and ℝ, and ``typing.Callable`` is that of ``collections.abc``."""
    made = run(tmp_path, "@program\ndef A(x: bool, n: int):\n    return x")
    assert made.definition == parse("def A (x : 𝔹, n : ℕ) : (x : 𝔹) ≔ return x")[0]
    text = "@noise\ndef A(p: float, g: Callable[[𝒬], float]):\n    return {idle: depolarize(p)}"
    made = run(tmp_path, text, Callable=typing.Callable)
    assert made == noise("noise A (p : ℝ, g : 𝒬 → ℝ) ≔ idle ↦ depolarize(p)")


def test_a_name_in_the_text_that_python_cannot_have():
    """Then there is no function, and the text stays."""
    for text, why in (
        ("def A (q' : 𝒬) : (q' : 𝒬) ≔ return q'", "q' cannot be a name in Python"),
        ("def A (if' : 𝒬) : () ≔ H(if')", "cannot be a name in Python"),
        (
            "def A (measure : 𝒬) : () ≔ m ← M(Z(measure))",
            "measure is a name in this text and a word",
        ),
        ("def A (a : 𝒬) : (b : 𝒬) ≔ return a", "have other names in its type than after return"),
    ):
        with pytest.raises(ValueError, match=why):
            _ = program(text).python


# ---------------------------------------------------------------- what is refused

P = "@program\ndef P(a: 𝒬, q: Rep3):\n    "
C = "@code\ndef C(n):\n    ensures(parameters(n, 1))\n    "
M = "@noise\ndef N(p: ℝ):\n    "

REFUSED = [
    # programs
    (P + "x = measure(Z(b))\n    return a", 3, "'b' has no value"),
    (
        P + "x = measure(Z(a)) ^ 1\n    return a",
        3,
        "measure(...) does something, so it stands alone",
    ),
    (P + "x = M(a)\n    return a", 3, "a measurement is m = measure(P)"),
    (P + "M(a)\n    return a", 3, "a measurement is m = measure(P)"),
    (P + "RX(a)\n    return a", 3, "a new qubit is b = zero(), one(), plus() or minus()"),
    (P + "x = CX(a, a)\n    return a", 3, "CX(...) does something, so it stands alone"),
    (P + "SPP(a)\n    return a", 3, "a program has the gates S, "),
    (P + "H(a, when=q)\n    return a", 3, "only a Pauli operator has when="),
    (P + "X(a) * Z(a)\n    return a", 3, "A Pauli operator is a gate with apply(P)"),
    (
        P + "while a:\n        H(a)\n    return a",
        3,
        "say how often this loop runs at most: @program(most=3)",
    ),
    (P + "for i in [0, 1]:\n        H(a)\n    return a", 3, "write for i in range(n)"),
    (P + "for i in range(0, 4, 2):\n        H(a)\n    return a", 3, "and then if i % 2 == 0"),
    (
        P + "for i in range(3):\n        H(a)\n    else:\n        X(a)\n    return a",
        3,
        "no else here",
    ),
    (P + "for i, j in range(3):\n        H(a)\n    return a", 3, "after for stands one name"),
    (
        P + "for i in range(3):\n        i = 2\n    return a",
        4,
        "i is a number, and keeps its value",
    ),
    (
        P + "match a:\n        case 0:\n            pass\n    return a",
        3,
        "with case 0: and case _:",
    ),
    (
        P + "b = zero()\n    ensures(X(a) >> X(b))\n    H(a)\n    return a",
        4,
        "directly above return",
    ),
    (P + "ensures(X(a) >> X(c))\n    return a", 3, "'c' has no value"),
    (P + "ensures(X(a) == X(a))\n    return a", 3, "a line of the specification is P >> Q"),
    (P + "ensures('X(a) ↦ X(a)')\n    return a", 3, "a line of the specification is P >> Q"),
    (P + "ensures(X(a) >> X(a), when=a)\n    return a", 3, "a program has no when= here"),
    (P + "x, y = measure(Z(a))\n    return a", 3, "one assignment for each name"),
    (P + "q = Wait(q)\n    return q", 3, "Wait returns q and d, and here is 1 name"),
    (P + "return a if a else q", 3, "after return stand names of this program"),
    (P + "return Rep3", 3, "after return stand names of this program"),
    (P + "x = measure('XX')\n    return a", 3, "there are no texts"),
    (P + "x[0] = measure(Z(a))\n    return a, x", 3, "say first what x is: x = bits(n)"),
    (
        P + "x = bits()\n    x[0] = measure(Z(a))\n    return a, x",
        5,
        "say what x is: x = bits(n), or",
    ),
    (P + "x = bits(2)\n    x[0] = measure(Z(a))\n    return a", 3, "x is not returned"),
    (P + "if a:\n        x = bits(2)\n    return a", 4, "stands at the top of the function"),
    (P + "print(a)\n    return a", 3, "'print(a)' is not in the language"),
    (P + "P = 3\n    return a", 2, "P is the name of the program"),
    (P + "X(q[0, 1, 2])\n    return a", 3, "write q[i] or x[r, c]"),
    (P + "apply(Letters('XQ')(a, a))\n    return a", 3, "write the letters I, X, Y and Z"),
    (P + "x = Rep3.H(q)\n    return a", 3, "a code has S[i], X̄ and Z̄, and no H"),
    ("@program\ndef P(a):\n    return a", 2, "say what a is, such as a: 𝒬"),
    ("@program\ndef P(a: str):\n    return a", 2, "'str' is no type"),
    ("@program\ndef P(a: Surface):\n    return a", 2, "Surface needs d, as in Surface(3)"),
    ("@program\ndef P(a: 𝒬 = 3):\n    return a", 2, "without * and ="),
    ("@program\ndef P(a: 𝒬):\n    requires(a in Rep3)\n    return a", 3, "a has a type already"),
    (
        "@program\ndef P(a: 𝒬):\n    requires(a >= 3)\n    return a",
        3,
        "requires(...) says what the parameters",
    ),
    # codes
    ("@code\ndef C(n):\n    return X[0]", 2, "say how many qubits the code has"),
    (C + "pass", 2, "a code returns its checks"),
    (C + "x = [[1]]\n    return X[0]", 4, "names only for matrices"),
    (C + "return {X: A}", 4, "'A' has no value"),
    (C + "return {X: [[1, 2]]}", 4, "rows of the same length with 0 and 1"),
    (C + "return {X: np.eye(3)}", 4, "a matrix is a name"),
    (C + "return {Y: [[1]]}", 4, "write {X: A, Z: B}"),
    (C + "h = [[1]]\n    return {X: h * h}", 5, "the product of two matrices is A @ B"),
    (C + "x, y = cyclic(3)\n    return {X: x}", 4, "1 size and 2 names"),
    (C + "return Rep3 @ 5", 4, "write Outer(m) @ Inner(d), with two codes"),
    (C + "return 'XQ'", 4, "write the letters I, X, Y and Z"),
    ("@code\ndef C():\n    ensures(parameters(1))\n    return X[0]", 3, "write parameters(n, k)"),
    (
        "@code\ndef C():\n    ensures(parameters(1, 1), X̄ == X[0])\n    return X[0]",
        2,
        "both, or none",
    ),
    (
        "@code\ndef C():\n    ensures(parameters(1, 1), total)\n    return X[0]",
        3,
        "a code can promise",
    ),
    # noise models
    (M + "return depolarize(p)", 2, "a noise model returns what happens at each place"),
    (M + "return {gate2: depolarize2(p)}", 3, "write after(depolarize2(p)), or before(...)"),
    (M + "return {gate2: p}", 3, "write what happens, such as after(depolarize(p))"),
    (M + "return {gate2: after(X(p))}", 3, "the channels are depolarize(p), "),
    (M + "return {idle: flip(p)}", 3, "flip needs an operation"),
    (M + "return {gate3: nothing}", 3, "'gate3' has no value"),
    (M + "return {(gate1, gate2): nothing}", 3, "write gate1 | reset for both"),
    (M + "return {CX(a, b): nothing}", 3, "a, b = qubits(2)"),
    (M + "a, b = qubits(3)\n    return {CX(a, b): nothing}", 3, "write qubits(2) for 2 names"),
    (M + "return {at: nothing}", 3, "write at.round"),
    (M + "return {gate1(during=gate2): nothing}", 3, "only idle has during="),
    (M + "return {**p}", 3, "write each place of its own"),
    (M + "requires(p < 1)\n    return {idle: nothing}", 3, "<"),
    (M + "requires(p >= 1)\n    return {idle: nothing}", 3, "the ranges of the numbers"),
    (M + "ensures(gate2 <= p)\n    return {idle: nothing}", 3, "write each <= ..."),
    (M + "ensures(CSS)\n    return {idle: nothing}", 3, "CSS cannot stand here"),
    (
        M + "ensures(ideal, when=p == 0)\n    return {idle: nothing}",
        3,
        "write implies(p == 0, ideal)",
    ),
    (M + "return {idle: {X: 2 // p}}", 3, "write a / b"),
    ("@noise\ndef N(p):\n    return {idle: nothing}", 2, "write p: ℝ, "),
]


@pytest.mark.parametrize(("function", "line", "said"), REFUSED, ids=lambda x: str(x)[-40:])
def test_what_is_refused(tmp_path, function, line, said):
    """An error names the line in the file of the person, and says what to write."""
    with pytest.raises(LanguageError) as error:
        run(tmp_path, function, Rep3=Rep3, Wait=Wait)
    assert said in str(error.value)
    assert (error.value.place.line, error.value.place.file) == (line, "written.py")


@pytest.mark.parametrize(
    ("body", "line", "said"),
    [
        ("CX(a, a)\n    return a", 3, "a is there twice"),
        ("H(a)\n    X(q[5])\n    return a", 4, "q has the parts 0 to 2, and no 5"),
        ("x = Z(a)\n    return a", 3, "Z(a) is not a bit"),
    ],
)
def test_mistakes_of_meaning(tmp_path, body, line, said):
    """What is found later, when the program is used, has the line of the function, too."""
    with pytest.raises(LanguageError) as error:
        run(tmp_path, P + body, Rep3=Rep3).compile(unproved=True)
    assert said in str(error.value) and error.value.place.line == line


def test_a_mistake_of_the_reader_is_found(tmp_path, monkeypatch):
    """The function that is written from the tree is compared with the one that was read."""

    def swapped(self, node):
        found = flow(self, node)
        return replace(found, before=found.after, after=found.before)

    flow = ProgramReader.flow
    monkeypatch.setattr(ProgramReader, "flow", swapped)
    with pytest.raises(LanguageError, match="this is a mistake in ScaLERQEC") as error:
        run(tmp_path, P + "ensures(\n        X(a) >> Y(a)\n    )\n    return a", Rep3=Rep3)
    assert error.value.place.line == 4


# ---------------------------------------------------------------- one import for all layers


def test_the_star():
    """``from scalerqec.logicalq import *`` hides nothing of Python, and has the words of the decoders."""
    import scalerqec.decoder_language as decoders

    names = logicalq.__all__
    assert len(names) == len(set(names)) and not set(names) & set(dir(builtins))
    assert all(name in dir(logicalq) or hasattr(logicalq, name) for name in names)
    made = {"HeraldedProgram", "WrittenDecoder", "WrittenProgram", "union_find"}
    assert set(decoders.__all__) - set(names) == made
    for name in set(decoders.__all__) - made:
        assert getattr(logicalq, name) is getattr(decoders, name), name
    with pytest.raises(AttributeError, match="has no attribute 'nothing_like_this'"):
        _ = logicalq.nothing_like_this


def test_decoders_are_loaded_when_they_are_needed():
    """The import alone does not need them."""
    lines = (
        "import sys, scalerqec.logicalq as l",
        "assert 'scalerqec.decoder_language' not in sys.modules",
        "assert l.decoder.__module__ == 'scalerqec.decoder_language'",
    )
    subprocess.run([sys.executable, "-c", "; ".join(lines)], check=True)


def test_words_are_only_read():
    """A word outside of such a function says where it belongs."""
    for call in (
        zero,
        tick,
        lambda: parameters(3, 1),
        lambda: bool(𝔹**3),
        lambda: after(flip(0.1)),
    ):
        with pytest.raises(ValueError, match="can only stand in a function with @code, @program"):
            call()


def test_an_operator_with_the_name_of_its_code():
    """People write it, because the code is an object in Python. For measured bits the name is needed."""

    @program
    def Named(q: Rep3):
        s = measure(Rep3.S[0](q))
        ensures(Rep3.Xbar(q) >> X̄(q), Rep3.Z̄(q) >> Z̄(q), 1 >> (-1) ** s)
        return q, s

    @program
    def Plain(q: Rep3):
        s = measure(S[0](q))
        ensures(X̄(q) >> X̄(q), Z̄(q) >> Z̄(q), 1 >> (-1) ** s)
        return q, s

    assert str(Named.text).replace("Named", "Plain") == str(Plain.text)

    @program
    def Sums(a: Rep3):
        m = [measure(Z(a[i])) for i in range(3)]
        s = Rep3.S[0](m)
        t = Rep3.Zbar(m) ^ s
        ensures(1 >> (-1) ** s, Z̄(a) >> (-1) ** t)
        return s, t

    assert "s ← Rep3.S[0](m)" in Sums.text and "Rep3.Z̄(m)" in Sums.text


def test_an_operator_of_another_code():
    """Nobody has to guess which code counts."""
    with pytest.raises(LanguageError, match=r"q is a block of Rep3: write S\[0\]\(q\)"):

        @program
        def Other(q: Rep3):
            s = measure(Surface(3).S[0](q))
            return q, s

    @program
    def Bare(a):
        requires(a in 𝒬**3)
        s = measure(Rep3.S[0](a))
        ensures(1 >> (-1) ** s)
        return a, s

    with pytest.raises(LanguageError, match="is a sum of measured bits. For a block of Rep3 write"):
        Bare.proof.lean


def test_a_place_without_a_rule_is_named_before_the_missing_record(monkeypatch):
    """With `joint: nothing`, the model takes other circuits, so it is another model. The first error says what is missing."""

    @noise
    def Short(p: ℝ):
        requires(p <= 1 / 2)
        ensures(independent, at.round == p)
        return {at.round: {X: p}}

    circuit = stim.Circuit("I_ERROR[round] 0 1\nMPP Z0*Z1")
    monkeypatch.setattr(type(Short.proof), "answer", None)
    with pytest.raises(ValueError, match="no rule for MPP.* say so with joint: nothing"):
        Short(p=0.1).apply(circuit)
    assert "It has no rule for gate₁, gate₂, reset, measure and joint" in Short.proof.status
    with pytest.raises(Unproved, match="no record"):
        Short(p=0.1).apply(stim.Circuit("I_ERROR[round] 0 1"))


def test_a_program_knows_what_its_programs_use():
    """`Twice` calls `Once`, which calls `Fresh`, and nobody has to name `Fresh` again."""

    @program
    def Fresh():
        a = zero()
        ensures(1 >> Z(a))
        return a

    @program
    def Once(q: 𝒬):
        a = Fresh()
        CX(q, a)
        m = measure(Z(a))
        ensures(Z(q) >> (-1) ** m)
        return q, m

    @program
    def Twice(q: 𝒬):
        q, m = Once(q)
        q, n = Once(q)
        ensures(Z(q) >> (-1) ** n, 1 >> (-1) ** (m ^ n))
        return q, m, n

    assert Twice.library["Fresh"] == Fresh
    assert (
        Twice.compile(unproved=True).program
        == program(f"{Fresh}\n{Once}\n{Twice}").compile(unproved=True).program
    )
    other = program("def Fresh : (a : 𝒬) ⊨ 1 ↦ X(a) ≔ a ← |+⟩")
    with pytest.raises(ValueError, match="Once uses another Fresh: give one of the two a new name"):
        program(str(Twice), Once=Once, Fresh=other)
    with pytest.raises(ValueError, match="Once uses another Fresh"):
        program("def Fresh (q : 𝒬) : (q : 𝒬, m : 𝔹) ⊨ Z(q) ↦ (−1)^m ≔ q, m ← Once(q)", Once=Once)
