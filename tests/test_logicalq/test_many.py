"""Many lines of a specification that go through a circuit together (``Many.lean``)."""

import random
import re

import pytest

from scalerqec.language.forms import Unread
from scalerqec.logicalq import _many, _proof, _proof_text, _view, program
from scalerqec.logicalq._algebra import Is, Word
from scalerqec.logicalq._check import Refused, check, whole
from scalerqec.logicalq._meaning import GATES, PAIRS, Tools, backwards, commands

from . import test_codes, test_inputs, test_signs
from .changes import changes, harmless
from .examples import RIGHT

SIZE = 6
"""The qubits of a random program"""
MIRRORED = {"Z": ((0, 0), (0, 1), (1, 0), (1, 1)), "X": ((0, 0), (1, 0), (0, 1), (1, 1))}


def rounds(d):
    """The text of one round of checks of ``Surface(d)`` with an ancilla for each check. The two kinds of checks meet the
    qubits in different orders, as usual."""
    checks = [("X", r, c) for r in range(1, d) for c in range(d + 1) if (r + c) % 2]
    checks += [("Z", r, c) for r in range(d + 1) for c in range(1, d) if (r + c) % 2 == 0]
    numbers = range(len(checks))
    flows = ["X̄(a) ↦ X̄(a)", "Z̄(a) ↦ Z̄(a)", *(f"S[{i}](a) ↦ (−1)^s[{i}]" for i in numbers)]
    steps = [f"e[{i}] ← {'|+⟩' if checks[i][0] == 'X' else '|0⟩'}" for i in numbers]
    for t in range(4):
        for i, (kind, r, c) in enumerate(checks):
            row, column = r - 1 + MIRRORED[kind][t][0], c - 1 + MIRRORED[kind][t][1]
            if 0 <= row < d and 0 <= column < d:
                pair = [f"e[{i}]", f"a[{d * row + column}]"]
                steps.append(f"CX({', '.join(pair if kind == 'X' else pair[::-1])})")
    steps += [f"s[{i}] ← M({checks[i][0]}(e[{i}]))" for i in numbers]
    return (
        f"def Round (a : Surface({d})) : (a : Surface({d}), s : 𝔹^{len(checks)})"
        f" ⊨ {', '.join(flows)} ≔ {' ; '.join(steps)} ; return a, s"
    )


def operator(rng):
    while True:
        letters = [rng.choice("IIXYZ") for _ in range(SIZE)]
        parts = [f"{p}(a[{q}])" for q, p in enumerate(letters) if p != "I"]
        if parts:
            return rng.choice(["", "−"]) + "·".join(parts)


def circuit(rng, number, most, discards=True):
    """Random commands of every kind that `Many` knows. Results are never used in another way than as a sum."""
    steps, bits = [], []
    while len(steps) < number:
        q, r = rng.sample(range(SIZE), 2)
        kind = rng.random()
        if kind < 0.4:
            steps.append(f"{rng.choice([g for g in GATES if g not in PAIRS])}(a[{q}])")
        elif kind < 0.75:
            steps.append(f"{rng.choice(PAIRS)}(a[{q}], a[{r}])")
        elif kind < 0.85 and len(bits) < most:
            bits.append(f"m{len(bits)}")
            steps.append(f"{bits[-1]} ← M({operator(rng)})")
        elif kind < 0.9 and bits:
            some = " ⊕ ".join(rng.sample(bits, rng.randint(1, len(bits))))
            sign = rng.choice(["", "¬"])
            steps.append(f"({operator(rng)})^({sign}({some}))")
        elif kind < 0.92:
            steps.append(operator(rng))
        elif kind < 0.94 and bits and discards:
            steps.append(f"if {rng.choice(bits)} {{ abort }}")
    return steps, bits


def with_flows(rng, number, most, wanted, discards=True):
    """A random program with this many right lines."""
    while True:
        steps, bits = circuit(rng, number, most, discards)
        kinds = "".join(f", {b} : 𝔹" for b in bits)
        head = f"def Random (a : 𝒬^{SIZE}) : (a : 𝒬^{SIZE}{kinds})"
        body = f" ≔ {' ; '.join(steps)} ; return {', '.join(['a', *bits])}"
        made = program(head + body).cases[0]
        names = {f"{p}(a[{q}])": at for q in range(SIZE) for p, at in letters(q)}
        flows = []
        for _ in range(60 * wanted):
            text, signs = operator(rng), [b for b in bits if rng.random() < 0.3]
            word = product(text, names)
            first = backwards(commands(made.rows), 0, Is(word, value(made, signs)), Tools(str))
            if isinstance(first, Is) and not first.sign:
                sign = f"(−1)^({' ⊕ '.join(signs)})·" if signs else ""
                minus = "−" if text.startswith("−") else ""
                flows.append(f"{written(first.word)} ↦ {minus}{sign}{text.lstrip('−')}")
            if len(flows) == wanted:
                return head + " ⊨ " + ", ".join(flows) + body


def letters(q):
    return ("X", Word(0, 1 << q, 0)), ("Y", Word(1, 1 << q, 1 << q)), ("Z", Word(0, 0, 1 << q))


def product(text, names):
    word = Word(2 * text.startswith("−"))
    for part in text.lstrip("−").split("·"):
        word *= names[part]
    return word


def value(made, bits):
    """The sum of the results with these names."""
    found = 0
    for b in bits:
        found ^= made.outputs[b][0].of
    return found


def written(word):
    parts, sign = [], word
    for q in range(SIZE):
        x, z = word.x >> q & 1, word.z >> q & 1
        if x or z:
            name, own = letters(q)[(0, 2, 1)[x + 2 * z - 1]]
            parts.append(f"{name}(a[{q}])")
            sign = sign * own
    minus = (
        product("·".join(parts), {f"{p}(a[{q}])": w for q in range(SIZE) for p, w in letters(q)})
        if parts
        else Word()
    )
    return ("" if minus == word else "−") + ("·".join(parts) or "1")


def proof_text(p):
    """The text for Lean, also if there is no Lean to check the codes."""
    trees = [d for (d,) in (*p.found.derivations, *p.found.checks)]
    assert not [d.wrong for d in trees if d.wrong]
    return _proof.lean(p.cases[0], p.instances, p.found._wanted, trees, p.name)


def test_only_large_programs_go_together():
    assert "Many" not in proof_text(program(rounds(3)))
    text = proof_text(program(rounds(5)))
    assert "Many.program" in text and "Derivation" not in text
    assert len(text) < 30_000  # every line with its own derivation has more than 400,000 signs


@pytest.mark.parametrize("rows", [1, 100, 101, 250])
def test_a_long_circuit_comes_in_pieces(rows):
    text = " ;;\n  ".join([*(f"H {q}" for q in range(rows)), ".skip"])
    defined = _many.pieces("circuit", "Circuit 250", text, ";;")
    assert re.findall(r"H \d+", "\n".join(defined)) == re.findall(r"H \d+", text)
    assert all(piece.count("\n") <= _many.MOST_ROWS + 1 for piece in defined)
    assert len(defined) == (1 if rows < 100 else 1 - (-rows // 100))
    assert defined[-1].startswith("def circuit : Circuit 250 :=")


def test_the_two_ways_of_a_decision_stay_in_one_piece():
    """A cut inside them would leave a bracket open, and Lean could not read the text."""
    inner = " ;;\n  ".join([*(f"H {q}" for q in range(150)), ".skip"])
    decision = f".ite (.back 0) ({inner}) (.ite (.back 1) ({inner}) ({inner}))"
    text = " ;;\n  ".join([*(f"X {q}" for q in range(120)), decision, ".skip"])
    defined = _many.pieces("circuit", "Circuit 250", text, ";;")
    assert len(defined) == 3 and all(x.count("(") == x.count(")") for x in defined)
    assert sum(decision in x for x in defined) == 1
    assert re.findall(r"[HX] \d+", "\n".join(defined)) == re.findall(r"[HX] \d+", text)


def test_together_or_one_by_one_is_the_same():
    rng = random.Random(1)
    for _ in range(20):
        p = program(with_flows(rng, 25, 4, 5, discards=False))
        found = [d for (d,) in p.proof.derivations]
        made = p.cases[0]
        ends = [(d.before, d.after) for d in found]
        assert _many.together(made, ends) == [(d.start(made), d.used, d.after) for d in found]


def test_what_cannot_go_together():
    """A decision, and a line that needs what is known about the shots that are left."""
    text = "def P (a b : 𝒬) : (a b : 𝒬) ⊨ {} ≔ m ← M(Z(a)) ; if m {{ {} }} ; return a, b"
    for flow, inner, right in [
        ("Z(b) ↦ Z(b)", "abort", True),
        ("1 ↦ Z(a)", "abort", False),
        ("X(b) ↦ X(b)", "H(b) ; H(b)", False),
    ]:
        p = program(text.format(flow, inner))
        (d,) = p.proof.derivations[0]
        assert not d.wrong
        assert bool(_many.together(p.cases[0], [(d.before, d.after)])) == right


def shared(text, monkeypatch):
    """The program, and the text for Lean in which its lines go together. None, if they cannot."""
    p = program(text)
    monkeypatch.setattr(_many, "MANY_STEPS", 0)
    if p.missing or not p.definition.flows or "Many.program" not in p.proof._written:
        return p, None
    return p, _proof_text.read(p.proof._written)


EVERY = {**RIGHT, **test_codes.RIGHT, **test_signs.RIGHT, **test_inputs.RIGHT, "a round": rounds(3)}


def test_some_examples_go_together(monkeypatch):
    found = [name for name, text in EVERY.items() if shared(text, monkeypatch)[1]]
    assert len(found) > 10, found


@pytest.mark.parametrize("name", EVERY)
def test_the_second_checker_reads_them_together(name, monkeypatch):
    p, right = shared(EVERY[name], monkeypatch)
    if not right:
        return
    assert p.proof.again == "" and right.plan == whole(right)
    every = len(p.instances) + len(p.cases[0].wanted)
    text = str(p.proof.text)
    assert text.count("∴") == every and f"{{ {p.name} }}" not in text
    form = _proof_text.form_of(p.proof._written)
    some = [(where, bad) for where, bad in changes(right) if not harmless(where)]
    for where, bad in random.Random(name).sample(some, min(len(some), 60)):
        try:
            spoilt = form.write(bad)
        except (KeyError, TypeError, ValueError, AttributeError):
            continue  # there is no such text
        if spoilt == p.proof._written:
            continue  # `known`, if no bits go in: it is not written
        with pytest.raises((Unread, Refused)):
            found = _proof_text.read(spoilt)
            _view.compare(found, check(found), p.cases, p.flows)
            print(where)


def test_the_steps_of_one_line():
    """They are not in the text for Lean, but they are checked, and they prove what the text says."""
    p = program(rounds(5))
    text = str(p.proof.line(2))
    assert text.splitlines()[0].strip() == "S[0](a) ↦ (−1)^s[0]"
    assert text.rstrip().endswith("∴  { S[0](a) } Round { (−1)^s[0] }   by H-seq, lines 1 to 128")
    assert len(re.findall(r"^  \d+ ", text, re.MULTILINE)) == 128
    assert "s[0] ← M(X(e[0]))" in text
    few = program(rounds(3))
    assert str(few.proof.line(2)) in str(few.proof.text)


@pytest.mark.parametrize("rows", [98, 99, 100, 101, 199, 200, 201])
def test_a_text_with_pieces_is_read(rows, monkeypatch):
    steps = " ; ".join(["H(a)"] * rows)
    flow = "X(a) ↦ Z(a)" if rows % 2 else "X(a) ↦ X(a)"
    p, found = shared(f"def Long (a : 𝒬) : (a : 𝒬) ⊨ {flow} ≔ {steps} ; return a", monkeypatch)
    assert found and len(found.circuit) == rows
    assert p.proof.again == ""
    assert ("circuit0" in p.proof._written) == (rows >= 100)
