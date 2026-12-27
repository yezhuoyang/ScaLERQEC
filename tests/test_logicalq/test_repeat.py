"""Any number of rounds of a program: what is said about them, and which programs can be repeated."""

import re

import pytest

from scalerqec.language.checked import Checked
from scalerqec.language.lean import Answer
from scalerqec.logicalq import Unproved, program
from scalerqec.logicalq.rounds import PlanarRound, SurfaceRound, SurfaceRoundCZ, ToricRound

PAIR = "code Pair ⊨ ⟦2, 1⟧, X̄ = XX, Z̄ = ZI ≔ ⟨ZZ⟩\n"
LOOK = f"""{PAIR}
def Look (q : Pair) : (q : Pair, s : 𝔹) ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), S[0](q) ↦ (−1)^s ≔
  a ← |0⟩ ; CX(q[0], a) ; CX(q[1], a) ; s ← M(Z(a)) ; return q, s
"""
COIN = f"""{PAIR}
def Coin (q : Pair) : (q : Pair, m : 𝔹) ⊨ X̄(q) ↦ (−1)^m·X̄(q), Z̄(q) ↦ Z̄(q) ≔
  a ← |0⟩ ; m ← M(X(a)) ; Z(q[0])^m ; return q, m
"""


@pytest.fixture
def recorded(monkeypatch):
    """As if Lean had accepted everything."""
    monkeypatch.setattr(Checked, "answer", property(lambda self: Answer(True, lean="4.29.1")))


def lines(q):
    return [line.split(" | ")[0] for line in q.repeated.lines]


def test_what_is_said_about_all_rounds():
    assert program(LOOK).repeated.lines == [
        "X̄(q) ↦ X̄(q)",
        "Z̄(q) ↦ Z̄(q)",
        "S[0](q) ↦ (−1)^s[r] | r ∈ {0..rounds − 1}",
    ]
    assert program(COIN).repeated.lines[0] == "X̄(q) ↦ ∏ (−1)^m[r]·X̄(q) | r ∈ {0..rounds − 1}"
    of_all = "S[i](q) ↦ (−1)^s[r, i] | r ∈ {0..rounds − 1}, i ∈ {0..d² − 2}"
    assert SurfaceRound(3).repeated.lines[-1] == of_all
    assert "by H-repeat" in SurfaceRound(3).repeated.text


def test_blocks_of_which_nothing_is_known():
    q = program(f"{PAIR}def A (q : Pair[?]) : (q : Pair[?]) ⊨ X̄(q) ↦ X̄(q) ≔ H(q[0]) ; H(q[0])")
    assert q.repeated.lines == ["X̄(q) ↦ X̄(q)"] and q.repeated._found == ((0,), "")
    # a check that is measured in every round: its value is not known before
    look = f"{PAIR}def A (q : Pair[?]) : (q : Pair[?], s : 𝔹) ⊨ S[0](q) ↦ (−1)^s ≔ s ← M(S[0](q))"
    assert "nobody knows what S[0](q) is" in program(f"{look} ; return q, s").repeated._found[1]


def test_two_rounds_are_what_lean_prints():
    assert [*program(LOOK).repeated._two] == [
        *("X̄(q) ↦ X̄(q)", "Z̄(q) ↦ Z̄(q)", "S[0](q) ↦ (−1)^s[0]", "S[0](q) ↦ (−1)^s[1]")
    ]
    two = [*SurfaceRound(3).repeated._two]
    assert len(two) == 2 + 2 * 8 and two[-2:] == ["S[7](q) ↦ (−1)^s[7]", "S[7](q) ↦ (−1)^s[15]"]


@pytest.mark.parametrize("rounds", [1, 2, 5])
@pytest.mark.parametrize("text", [LOOK, COIN])
def test_the_rounds_written_as_one_program(text, rounds):
    """The search for a proof, which does not know H-repeat, finds one for every line."""
    one = program(text)
    head, _, body = text.partition(" ≔\n")
    (bit,) = re.findall(r", (\w) : 𝔹\)", head)
    steps = body.rsplit(" ; return", 1)[0]
    # every round has its own ancilla and its own result
    steps = " ;\n".join(
        re.sub(rf"\b(a|{bit})\b", lambda m, r=r: f"{m[0]}{r}", steps) for r in range(rounds)
    )
    results = ", ".join(f"{bit}{r}" for r in range(rounds))
    flows = list[str]()
    for line in lines(one):
        before, after = line.split(" ↦ ")
        if "∏" in after:
            sign = " ⊕ ".join(f"{bit}{r}" for r in range(rounds))
            flows.append(f"{before} ↦ (−1)^({sign})·X̄(q)")
        elif bit in after:
            flows += [f"{before} ↦ (−1)^{bit}{r}" for r in range(rounds)]
        else:
            flows.append(line)
    outputs = ", ".join(f"{bit}{r} : 𝔹" for r in range(rounds))

    def every(lines):
        return program(
            f"{PAIR}\ndef Every (q : Pair) : (q : Pair, {outputs}) ⊨ {', '.join(lines)} ≔\n{steps} ;\n"
            f"return q, {results}"
        )

    assert not every(flows).proof._open
    # and with one wrong sign there is none
    for i, line in enumerate(flows):
        if "(−1)" in line:
            wrong = line.replace("(−1)", "−(−1)", 1)
            assert every([*flows[:i], wrong, *flows[i + 1 :]]).proof._open


@pytest.mark.parametrize(
    "text, why",
    [
        (
            "def A (q : Pair) : (q : Pair, m : 𝔹) ⊨ X̄(q) ↦ (−1)^m, X̄(q) ↦ X̄(q) ≔ m ← M(X̄(q)) ; return q, m",
            "after one round, nobody knows what X̄(q) is",
        ),
        (
            "def A (q : Pair) : (q : Pair) ⊨ X̄(q) ↦ Z̄(q) ≔ skip ; return q",
            "the line X̄(q) ↦ Z̄(q) does not give back what it is about",
        ),
        (
            "def A (q : Pair) : (m : 𝔹) ⊨ X̄(q) ↦ (−1)^m ≔ m ← M(X̄(q)) ; return m",
            "A does not give back the blocks that it gets",
        ),
        (
            "def A (q : Pair[?]) : (q : Pair) ⊨ X̄(q) ↦ X̄(q) ≔ s ← M(S[0](q)) ; X(q[0])^s ; return q",
            "A does not give back the blocks that it gets",
        ),
        (
            "def A (q : Pair) : (q : Pair[s], s : 𝔹) ⊨ X̄(q) ↦ X̄(q) ≔ s ← M(S[0](q)) ; return q, s",
            "H-repeat is about checks without a sign, and no bit can go in",
        ),
        (
            "def A (x : 𝔹) (q : Pair) : (q : Pair) ⊨ X̄(q) ↦ X̄(q) ≔ X̄(q)^x ; return q",
            "H-repeat is about checks without a sign, and no bit can go in",
        ),
        (
            "def A (a : 𝒬) : (a : 𝒬) ⊨ 1 ↦ Z(a) ≔ a ← |0⟩ ; return a",
            "the line 1 ↦ Z(a) does not give back what it is about",
        ),
        (
            "def A (a : 𝒬) : (a : 𝒬) ⊨ −X(a) ↦ X(a) ≔ Z(a) ; return a",
            "the line −X(a) ↦ X(a) does not give back what it is about",
        ),
    ],
)
def test_what_cannot_be_repeated(text, why):
    q = program(PAIR + text)
    assert q.repeated._found == ((), why)
    with pytest.raises(Unproved):
        _ = q.repeated.lean


def test_open_numbers():
    assert SurfaceRound.repeated.gap == "one round needs a value for d"
    assert "NOT PROVED: one round needs a value for d" in str(SurfaceRound.repeated)


@pytest.mark.parametrize("family, d", [(SurfaceRoundCZ, 3), (ToricRound, 2), (PlanarRound, 2)])
def test_the_second_checker_multiplies_again(family, d, recorded, monkeypatch):
    q = family(d)
    about, _ = q.repeated._found
    assert [bool(x) for x in about] == ["S[" in str(f) for f in q.instances]
    assert q.repeated.again == ""
    monkeypatch.setitem(q.repeated.__dict__, "_found", ((*about[:-1], 1), ""))
    assert q.repeated.again.endswith("is not about these checks")
    assert "the second checker, in Python, refuses" in q.repeated.missing


def test_the_text_for_lean(recorded):
    q = SurfaceRoundCZ(3)
    text = str(q.repeated.lean)
    own = str(q.proof.lean)
    start = own.index("\n#print axioms meets")
    assert text.startswith(f"import LogicalQ.Repeat\n{own[:start]}")
    assert "(program.times k).Meets (spec.flatMap (repeated program.outputs k))" in text
    assert text.count("#print axioms") == q.repeated.theorems == 2


def test_several_rounds_need_this_proof(monkeypatch):
    """One proved round is not enough, and for one round nothing else is needed."""
    good = Answer(True, lean="4.29.1")
    monkeypatch.setattr(
        Checked, "answer", property(lambda self: None if "Repeated" in repr(type(self)) else good)
    )
    q = SurfaceRound(3)
    assert q.trial().circuit() and q.trial(1).proof is q.proof
    assert q.memory(2).proof is q.repeated
    with pytest.raises(
        Unproved, match=r"2 times SurfaceRound\(d = 3\): the proof is written down, but"
    ):
        q.memory(2).circuit()
    assert q.memory(2, unproved=True).circuit()
