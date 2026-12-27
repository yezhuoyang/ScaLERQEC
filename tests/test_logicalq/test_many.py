"""Many lines of a specification that go through a circuit together (``Many.lean``)."""

import random
import re

import pytest

from scalerqec.logicalq import _many, _proof, program
from scalerqec.logicalq._algebra import Is, Word
from scalerqec.logicalq._meaning import GATES, PAIRS, Tools, backwards, commands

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
    made, flows = p.cases[0], p.definition.flows
    found, checks = ([d for (d,) in each] for each in (p.proof.derivations, p.proof.checks))
    assert not [d.wrong for d in (*found, *checks) if d.wrong]
    return _proof.lean(made, flows, found, checks, p.name)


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


def test_together_or_one_by_one_is_the_same():
    rng = random.Random(1)
    for _ in range(20):
        p = program(with_flows(rng, 25, 4, 5, discards=False))
        found = [d for (d,) in p.proof.derivations]
        made = p.cases[0]
        ends = [d.before for d in found], [d.after for d in found]
        assert _many.together(made, *ends) == [(d.start(made), d.used, d.after) for d in found]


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
        assert bool(_many.together(p.cases[0], [d.before], [d.after])) == right
