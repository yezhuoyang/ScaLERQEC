"""All lines of a specification at once are right where a derivation of each line is right."""

import random

import pytest

from scalerqec.language.checked import Unproved
from scalerqec.logicalq import _proof, _quick, code, program
from scalerqec.logicalq._algebra import Is, Word
from scalerqec.logicalq._meaning import GATES, PAIRS, Tools, backwards, commands
from scalerqec.logicalq.rounds import SurfaceRound, SurfaceRoundCZ, ToricRound, memory_program

from .examples import RIGHT, WRONG

PAULIS = ("X", "Y", "Z")


def compared(made, lines, every=True):
    """What `used` says, after a comparison with one derivation for each line. With decisions, not `every` one is found."""
    found = _quick.used(made, lines)
    for (before, after), used in zip(lines, found, strict=True):
        d = _proof._derive(made, before, after, 1)
        assert used == (None if d.wrong else d.used) or used is None and not every
        if used is not None:
            later = _proof.Later(made, before, after, used)
            assert later == d.steps and later[0] == d.steps[0] and len(later) == len(d.steps)
    return found


def some_program(rng, n):
    """A program with gates, measurements and corrections, in a random order."""
    steps, bits = [], ["x"]
    for i in range(rng.randrange(5, 25)):
        kind = rng.randrange(6)
        q = rng.sample(range(n), 2)
        if kind < 3:
            name = rng.choice(list(GATES))
            steps.append(f"{name}({', '.join(f'q[{j}]' for j in q[: 1 + (name in PAIRS)])})")
        elif kind == 3:
            letters = [rng.choice(PAULIS) for _ in range(rng.randrange(1, 3))]
            steps.append(f"m{i} ← M({'·'.join(f'{a}(q[{j}])' for a, j in zip(letters, q))})")
            bits.append(f"m{i}")
        elif kind == 4:
            some = " ⊕ ".join(rng.sample(bits, rng.randrange(1, min(4, len(bits) + 1))))
            some = rng.choice([some, f"¬({some})"])
            steps.append(f"{rng.choice(PAULIS)}(q[{q[0]}])^({some})")
        else:
            steps.append(f"q[{q[0]}] ← {rng.choice(['|0⟩', '|1⟩', '|+⟩'])}")
    return program(f"def P (q : 𝒬^{n}, x : 𝔹) : (q : 𝒬^{n}) ⊨ 1 ↦ 1 ≔ {' ; '.join(steps)}")


@pytest.mark.parametrize("seed", range(60))
def test_random_programs(seed):
    rng = random.Random(seed)
    made = some_program(rng, 4).cases[0]
    results = made.free + sum(c.size for c in commands(made.rows))
    lines, right = [], 0
    for _ in range(40):
        after = Word(0, rng.randrange(16), rng.randrange(16))
        after = Is(after if after.observable else after.times(1), rng.randrange(1 << results))
        for sign in {after.sign, after.sign & 1, 0}:
            after = Is(after.word, sign)
            needs = backwards(
                commands(made.rows), made.free, after, Tools(made.words, lambda: False)
            )
            word = needs.word if isinstance(needs, Is) else Word()
            right += isinstance(needs, Is) and not needs.sign
            lines += [(word, after), (-word, after)]
    found = compared(made, lines)
    assert sum(used is not None for used in found) == right


@pytest.mark.parametrize("name", [*RIGHT, *WRONG])
def test_the_examples(name):
    q = program(RIGHT.get(name) or WRONG[name][0])
    q = q(*[2] * len(q.missing))
    compared(q.cases[0], q.found._wanted, every=False)


@pytest.mark.parametrize("round_", [SurfaceRound, SurfaceRoundCZ])
def test_rounds(round_):
    """The checks at the beginning are used, or not."""
    q = round_(3)
    found = compared(q.cases[0], q.found._wanted)
    assert None not in found and any(found)
    whole = memory_program(round_)(3, 2)
    assert compared(whole.cases[0], whole.found._wanted) == [0] * (1 + 4 + 8 + 4)


@pytest.mark.parametrize("round_, size", [(SurfaceRound, 15), (ToricRound, 14)])
def test_one_wrong_gate_in_a_large_program(round_, size):
    """Exactly the lines that this gate changes have no derivation. There is an example, and no circuit."""
    text = str(round_.definition)
    assert text.count("≔") == 1 == text.count("\n  return")
    right = round_(size)
    assert None not in _quick.used(right.cases[0], right.found._wanted)
    n = right.cases[0].inputs["q"].code.n
    assert n > 200
    rng = random.Random(size)
    for i in range(9):
        letter, qubit = "XYZ"[i % 3], rng.randrange(n)
        gate = f"{letter}(q[{qubit}])"
        if i < 6:
            q = program(text.replace("≔", f"≔\n  {gate} ;"))(size)
        else:
            q = program(text.replace("\n  return", f"\n  {gate} ;\n  return"))(size)
        error = Word((letter == "Y"), (letter != "Z") << qubit, (letter != "X") << qubit)
        lines = q.found._wanted
        # a check of the result, 1 ↦ S, has the value that it had before
        wrong = [not (a if i < 6 and a.qubits else b.word).commutes(error) for a, b in lines]
        assert any(wrong), "every qubit is in a check"
        assert [used is None for used in _quick.used(q.cases[0], lines)] == wrong
        if i % 3 == 0:
            with pytest.raises(Unproved, match="; for .*0: "):
                q.trial(2).circuit()


def test_a_right_line_whose_derivation_is_missing():
    """This cannot happen. If it does, it is an error of ours, and nobody gets a proof."""
    q = program("def P (a : 𝒬) : (a : 𝒬) ⊨ X(a) ↦ Z(a) ≔ H(a)")
    (line,) = q.flows
    assert _proof.Later(q.cases[0], *line, 0)[0].before == Is(line[0])
    for before, used in ((-line[0], 0), (line[0], 1)):
        with pytest.raises(RuntimeError, match="was right, and its derivation is not"):
            _proof.Later(q.cases[0], before, line[1], used)[0]


def test_ancillas_of_a_program_that_is_called_again():
    """They are the same qubits if these are free: after a tick, or in the same time step after a measurement."""
    text = """
        def Parity (a b : 𝒬) : (a b : 𝒬, m : 𝔹) ⊨ X(a)·X(b) ↦ X(a)·X(b), Z(a)·Z(b) ↦ (−1)^m ≔
          z ← |0⟩ ; tick ; CX(a, z) ; tick ; CX(b, z) ; %s

        def Twice (a b : 𝒬) : (a b : 𝒬, m n : 𝔹) ⊨ 1 ↦ (−1)^(m ⊕ n) ≔
          a, b, m ← Parity(a, b) ; %s a, b, n ← Parity(a, b)
    """
    measured, not_measured = "tick ; m ← M(Z(z))", "m ← M(Z(z)) ; tick ; H(z)"
    for end, between, qubits in (
        (measured, "", 3),
        (measured, "tick ;", 3),
        (not_measured, "", 4),  # there is a gate on it in this time step
        (not_measured, "tick ;", 3),
    ):
        q = program(text % (end, between))
        assert not q.found.wrong and len(q.cases[0].qubits) == qubits, (end, between)


def test_ancillas_that_come_back_are_not_used_again():
    q = program("""
        def New : (z : 𝒬) ⊨ 1 ↦ Z(z) ≔ z ← |0⟩ ; y ← |0⟩ ; tick
        def Three : (a b c : 𝒬) ⊨ 1 ↦ Z(a), 1 ↦ Z(b), 1 ↦ Z(c) ≔ a ← New ; b ← New ; c ← New
    """)
    made = q.cases[0]
    assert not q.found.wrong and made.qubits == ["a", "New.y", "b", "c"]


def test_ancillas_of_a_decision():
    """Whether a decision ends in time is not known, so its qubits are not used again."""
    q = program("""
        def Flip (a : 𝒬) : (a : 𝒬) ⊨ Z(a) ↦ −Z(a) ≔ y ← |0⟩ ; tick ; X(y) ; tick ; CX(y, a) ; tick ; n ← M(Z(y))
        def P (a : 𝒬) : (a : 𝒬, m : 𝔹) ⊨ Z(a) ↦ −(−1)^m·Z(a) ≔
          m ← M(X(a)) ; if m { a ← Flip(a) } ; tick ; a ← Flip(a)
    """)
    assert len(q.cases[0].qubits) == 3


def test_a_code_whose_checks_are_mixed_has_no_memory_program():
    five = code("code Five ⊨ ⟦5, 1, 3⟧, X̄ = XXXXX, Z̄ = ZZZZZ ≔ ⟨XZZXI, IXZZX, XIXZZ, ZXIXZ⟩")
    round_ = program(
        "def Look (q : Five) : (q : Five, s : 𝔹^4) ⊨ S[i](q) ↦ (−1)^s[i] | i ∈ {0..3} ≔ s ← ⟨M(S[i](q)) | i ∈ {0..3}⟩",
        Five=five,
    )
    with pytest.raises(ValueError, match="a check of Five has X and Z"):
        memory_program(round_)
