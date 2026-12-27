"""What Lean says about noise models and about circuits with their noise. Without Lean these tests are skipped.

Every wrong text here is one that Python writes without a complaint, so only Lean can notice it.
"""

import random
from fractions import Fraction

import pytest
import stim

from scalerqec.language.expressions import Number
from scalerqec.logicalq import noise
from scalerqec.logicalq._noise_on import CircuitProof, NoisyCircuit, Part

from .noises import NOISES
from .test_lean import LEAN, check
from .test_noise_equations import EXACT, with_equations
from .test_noise_proof import HARD, SI1000, given

pytestmark = pytest.mark.skipif(LEAN is None, reason="needs Lean and the compiled rules")


@pytest.fixture(autouse=True)
def folder(monkeypatch, tmp_path):
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path / "proofs"))
    return tmp_path


def changed(text, old, new):
    assert text.count(old) >= 1, old
    return noise(text.replace(old, new, 1))


MORE = """
    noise Relax (t T : ℝ) ⊨ t ≤ T/10, each ≤ t/T ≔ idle ↦ depolarize(3/4·(1 − exp(−t/T)))

    noise Relax2 (t T1 T2 : ℝ) ⊨ t ≤ T1/10, t ≤ T2/10, T2 ≤ 2·T1 ≔
      let x ≔ (1 − exp(−t/T1))/4 ; idle ↦ {X : x, Y : x, Z : (1 − exp(−t/T2))/2}

    noise Root (p : ℝ) ⊨ p ≤ 1/4, each ≤ √(p), ideal if p = 0 ≔ measure ↦ flip(√(p)) before

    noise Two (p q : ℝ) ⊨ p ≤ 1/2, q ≤ 1/2, each ≤ p + q, ideal if p = 0 ∧ q = 0 ≔
      measure ↦ flip(p) before, wrong(q)

    noise Large (p q : ℝ) ⊨ max(p, q) ≤ 1/2, each ≤ max(p, q) ≔ measure ↦ flip(min(p, q)) before

    noise Square (p : ℝ) ⊨ p ≤ 1/2, each ≤ p^2 + p ≔ measure ↦ flip(p^2) before, wrong(p)
"""
"""Rates that are no sums: relaxation in the time t, roots, powers, and the larger of two numbers."""


def test_rates_that_are_no_sums(folder):
    models = [noise(f"noise {text}") for text in MORE.split("noise ")[1:]]
    texts = {m.name: m.proof.lean for m in models}
    wrong = changed(str(models[0].definition), "each ≤ t/T", "each ≤ 0.7·t/T")
    texts["wrong"] = wrong.proof.lean
    assert len(texts) == 7 and check(texts, folder) == {"wrong"}


def test_the_promises_of_all_models(folder):
    """They are right, also from both sides. If one is a bit too good, Lean refuses the proof and accepts the example against it."""
    right = {**NOISES, **{name: with_equations(name) for name in EXACT}}
    texts = {name: noise(text).proof.lean for name, text in right.items() if name not in HARD}
    wrong = {
        "each": changed(SI1000, "each ≤ 5·p", "each ≤ 4.99·p"),
        "each in one step": changed(NOISES["SD6"], "p ≤ 3/4", "p ≤ 4/5"),
        "the range": changed(NOISES["Phenomenological"], "q ≤ 1,", "q ≤ 1.01,"),
        "each with tables": changed(NOISES["Calibrated"], "each ≤ 1/20", "each ≤ 1/21"),
        "each with w": changed(NOISES["SID"], "each ≤ w·p", "each ≤ p"),
        "ideal": changed(NOISES["Phenomenological"], "ideal if p = 0 ∧ q = 0", "ideal if p = 0"),
        "each in two rules": changed(NOISES["Uniform"], "each ≤ 2·p", "each ≤ 1.9·p"),
        "unreported": changed(NOISES["Lossy"], "(1 − R)·p, Pauli", "(1 − R)·p·0.99, Pauli"),
    }
    for name, model in wrong.items():
        texts[name] = model.proof.lean
        texts[f"example: {name}"] = model.proof.counterexample.lean
        # with p = 0 there is no error, so this shows nothing
    spoilt = wrong["each"].proof.counterexample.lean
    texts["no example"] = spoilt.replace('("p", 1/', '("p", 0/')
    assert texts["no example"] != spoilt
    table = texts["SI1000"]
    row = '("reset, wait", "2·p")'
    assert table.count(row) == 1
    texts["another table"] = table.replace(row, '("reset, wait", "p")')
    assert check(texts, folder) == {*wrong, "no example", "another table"}


def test_wrong_equations(folder):
    """If one says a bit more or less, Lean refuses the proof and accepts the example against it."""
    si1000, texts = with_equations("SI1000"), {}
    wrong = {
        "more": changed(si1000, "measure = 5·p", "measure = 5.01·p"),
        "less": changed(si1000, "measure = 5·p", "measure = 4.99·p"),
        "no noise": changed(si1000, "gate₂ ↦ depolarize₂(p) after", "gate₂ ↦ nothing"),
        "a qubit that waits": changed(si1000, "idle and wait = 1 − (1 − p/10)·(1 − 2·p), ", ""),
        "more qubits": changed(with_equations("SID"), "1 − (1 − p)^w", "p"),
    }
    for name, model in wrong.items():
        texts[name] = str(model.proof.lean)
        texts[f"example: {name}"] = str(model.proof.counterexample.lean)
    spoilt = {
        "no example": ("example: less", '("p", 1/', '("p", 0/'),
        "other places": ("more", "model.upper equations = []", 'model.upper equations = ["idle"]'),
        "other numbers": ("example: more", "(.num 501 2)", "(.num 502 2)"),
    }
    for name, (of, old, new) in spoilt.items():
        assert texts[of].count(old) == 1, name
        texts[name] = texts[of].replace(old, new)
    turned = changed(with_equations("Calibrated"), "= g(a, b)", "= g(b, a)")
    assert not turned.proof.gap  # Python tries tables with one number only
    texts["the other order"] = str(turned.proof.lean)
    assert check(texts, folder) == {*wrong, *spoilt, "the other order"}


OTHER_WORDS = {
    "one letter": """(m : 𝒬 → ℝ) ⊨ m ≤ 1/20, measure(b) = m(b) ≔ measure(a) ↦ wrong(m(a))""",
    "letters in another order": """(g : 𝒬 × 𝒬 → ℝ) ⊨ g ≤ 1/50, gate₂(b, a) = g(b, a) ≔
        gate₂(a, b) ↦ depolarize₂(g(a, b)) after""",
    "two channels": """(h : 𝒬 → ℝ) ⊨ h ≤ 1/50, gate₂(c, d) = 1 − (1 − h(d))·(1 − h(c)) ≔
        gate₂(a, b) ↦ {Z(a) : h(a)} after, {Z(b) : h(b)} after""",
    "all other joint": """(h : 𝒬 → ℝ) ⊨ h ≤ 1/50, joint(x, y, z) = h(y), joint = 0 ≔
        joint(a, b, c) ↦ wrong(h(b)) ; joint ↦ nothing""",
    "six qubits": """(h : 𝒬 → ℝ) ⊨ h ≤ 1/50, joint(q, r, s, t, u, v) = h(v) ≔
        joint(a, b, c, d, e, f) ↦ wrong(h(f))""",
    "a condition": """(S : Set (𝒬 × 𝒬)) (g : 𝒬 × 𝒬 → ℝ) ⊨ g ≤ 1/50, gate₂(c, d) = g(c, d) ≔
        gate₂(a, b) if (a, b) ∈ S ↦ {Z(a) : g(a, b)} after ; gate₂(x, y) ↦ depolarize₂(g(x, y)) after""",
    "another sum": "(p q : ℝ) ⊨ p ≤ 1/2, q ≤ 1/2, measure = p + q − p·q ≔ measure ↦ flip(p) before, wrong(q)",
    "relaxation": """(t T1 T2 : ℝ) ⊨ t ≤ T1/10, t ≤ T2/10, T2 ≤ 2·T1, idle = 1 − exp(−t/T1)/2 − exp(−t/T2)/2 ≔
        let x ≔ (1 − exp(−t/T1))/4 ; idle ↦ {X : x, Y : x, Z : (1 − exp(−t/T2))/2}""",
}
"""Equations with other letters for the qubits than the rule, or in another form."""


def test_equations_in_other_words(folder):
    """The name of a qubit does not matter, but its place does."""
    models = {name: noise(f"noise Ours {text}") for name, text in OTHER_WORDS.items()}
    two, six = (str(models[k].definition) for k in ("letters in another order", "six qubits"))
    models["the other qubit first"] = changed(two, "= g(b, a)", "= g(a, b)")
    models["the qubit before"] = changed(six, "= h(v)", "= h(u)")
    assert not [name for name, model in models.items() if model.proof.gap]
    texts = {name: str(model.proof.lean) for name, model in models.items()}
    assert check(texts, folder) == {"the other qubit first", "the qubit before"}


def spoil(made, rng):
    """The same circuit with one mistake in its noise."""
    parts = [Part(p.times, [*p.lines]) for p in made.parts]
    places = [
        (k, i)
        for k, part in enumerate(parts)
        for i, line in enumerate(part.lines)
        if line.source or line.wrong
    ]
    k, i = rng.choice(places)
    line = parts[k].lines[i]
    if line.wrong:
        parts[k].lines[i] = line._replace(wrong=None)
        return parts, "a result is right"
    way = rng.choice(["lost", "rate", "place", "qubit", "twice"])
    if way == "lost":
        del parts[k].lines[i]
    elif way == "rate":
        rate = Number(Fraction(1, 128))
        rates = (rate, *line.source.rates[1:])
        parts[k].lines[i] = line._replace(source=line.source._replace(rates=rates))
    elif way == "place":  # before the next operation, or after the one that was there before
        step = 1 if i + 1 < len(parts[k].lines) else -1
        while 0 <= i + step < len(parts[k].lines) and (
            parts[k].lines[i + step].source or parts[k].lines[i + step].note
        ):
            step += 1 if step > 0 else -1
        if not 0 <= i + step < len(parts[k].lines):
            return None, way
        parts[k].lines.insert(i + step, parts[k].lines.pop(i))
    elif way == "qubit":
        free = max(max(g) for p in parts for x in p.lines for g in x.groups) + 1
        first = (free, *line.groups[0][1:])
        parts[k].lines[i] = line._replace(groups=(first, *line.groups[1:]))
    else:
        parts[k].lines.insert(i, line)
    return parts, way


@pytest.mark.filterwarnings("ignore:.*several operations")
def test_circuits_with_noise(folder):
    """Random circuits, also with loops. With one mistake in the noise, Lean refuses them."""
    texts, wrong, ways = {}, set(), set()
    rng = random.Random(5)
    tick = stim.Circuit("TICK")
    names = "SI1000", "SID", "Phenomenological", "Biased", "Calibrated", "Uniform", "Lossy"
    for name in names:
        model, circuits = given(name)
        a, b, c = (x.flattened()[:12] for x in circuits[:3])
        if model.definition.parameters[0].type.name == "ℝ":
            model = noise(NOISES[name])(**{k: v for k, v in model.numbers.items() if k == "data"})
        made = model.on(a + tick + (b + tick + c) * 50)
        assert max(part.times for part in made.parts) in (49, 50)
        texts[name] = made.proof.lean
        for k in range(3):
            bad = NoisyCircuit.__new__(NoisyCircuit)
            bad.__dict__.update(made.__dict__)
            bad.__dict__.pop("proof", None)
            bad.parts, way = spoil(made, rng)
            if bad.parts:
                texts[f"{name} {k}: {way}"] = CircuitProof(bad).lean
                wrong.add(f"{name} {k}: {way}")
                ways.add(way)
    assert len(ways) > 4
    assert check(texts, folder) == wrong


def test_an_error_together_with_a_wrong_result(folder):
    """``uniform(p)`` is one line for Lean."""
    model = noise(NOISES["EM3"])
    circuit = "R 0 1 2\nTICK\nMPP X0*X1 !Z2\nTICK\nMZZ !0 1 1 2\nTICK\nMYY 0 1\nM 2"
    made = model.on(stim.Circuit(circuit))
    texts = {"right": made.proof.lean}
    old = '.uniform (.name "p") .MPP [[0, 1], [2]]'
    assert texts["right"].count(old) == 1
    for name, new in {
        "rate": old.replace('.name "p"', ".num 1 2"),
        "a qubit less": old.replace("[[0, 1], [2]]", "[[0, 1]]"),
        "another qubit": old.replace("[2]", "[3]"),
    }.items():
        texts[name] = texts["right"].replace(old, new)
    bare = texts["right"].replace('.uniform (.name "p") .MZZ [[0, 1]]', ".line (.op .MZZ [[0, 1]])")
    assert bare != texts["right"]
    texts["no error"] = bare
    assert check(texts, folder) == {*texts} - {"right"}


def test_every_report_has_one_detector(folder):
    """One that is missing, one that is there twice, and one for a result that is not there: Lean refuses the circuit."""
    made = noise(NOISES["Lossy"]).on(stim.Circuit("CZ 0 1 2 3\nH 4"))
    right = made.proof.lean
    old, line = "[[0, 1], [2, 3]] [{}]", '  "DETECTOR[herald] rec[-{}]",\n'
    before, shown = old.format("0, 1"), line.format(2) + line.format(1)
    assert right.count(before) == 1 and right.count(shown) == 1
    texts = {"right": right}
    for name, heralds in {
        "right, in another order": [1, 0],
        "one is missing": [0],
        "one is there twice": [0, 0],
        "one more": [0, 1, 1],
        "a result that is not there": [0, 2],
    }.items():
        text = right.replace(before, old.format(", ".join(map(str, heralds))))
        # the lines that Lean prints are changed, too, so that only the proof can notice it
        texts[name] = text.replace(shown, "".join(line.format(2 - k) for k in heralds))
    assert check(texts, folder) == {n for n in texts if not n.startswith("right")}


def with_parts(made, parts):
    """The proof of the same circuit with other lines."""
    other = NoisyCircuit.__new__(NoisyCircuit)
    other.__dict__.update({k: v for k, v in made.__dict__.items() if k != "proof"}, parts=parts)
    return CircuitProof(other).lean


def test_one_wrong_line_at_a_loop(folder):
    """Lean looks at a loop once, and still sees one other line in its second round, and one that is not there in
    the time step before it."""
    start, turn = "R 0 1 2\nTICK\nH 0\nTICK", "CX 0 1\nTICK\nMR 1\nTICK"
    model = noise(NOISES["SI1000"])
    made = model.on(stim.Circuit(f"{start}\nREPEAT 6 {{\n{turn}\n}}\nM 0 1 2"))
    before, loop, after = made.parts
    assert (before.times, loop.times, after.times) == (1, 6, 1)

    def without(lines, rule, groups):
        """The lines without the one that this rule has put there."""
        left = [x for x in lines if not (x.source and x.source.rule == rule and x.groups == groups)]
        assert len(left) == len(lines) - 1
        return left

    rounds = [Part(1, loop.lines), Part(1, loop.lines), Part(4, loop.lines)]
    k = next(
        i for i, x in enumerate(loop.lines) if x.source and x.source.rule.startswith("measure")
    )
    half = loop.lines[k].source._replace(rates=(Number(Fraction(1, 100)),))
    other = [*loop.lines[:k], loop.lines[k]._replace(source=half), *loop.lines[k + 1 :]]
    idle = "idle ↦ depolarize(p/10)"
    texts = {
        "right": made.proof.lean,
        "right, some rounds written out": with_parts(made, [before, *rounds, after]),
        "another rate in round 2": with_parts(
            made, [before, rounds[0], Part(1, other), rounds[2], after]
        ),
        "no idle noise before the loop": with_parts(
            made, [Part(1, without(before.lines, idle, ((1,), (2,)))), loop, after]
        ),
        "no idle noise in round 2": with_parts(
            made,
            [before, rounds[0], Part(1, without(loop.lines, idle, ((2,),))), rounds[2], after],
        ),
    }
    # the time step before the loop ends in its first round, which has other noise than the later ones
    open_ = "R 0 1\nTICK\nH 0\nREPEAT 6 {\nTICK\nCX 0 1\nTICK\nM 1\n}\nTICK\nM 0"
    made = model.on(stim.Circuit(open_))
    first, loop, after = made.parts
    assert loop.times == 5
    texts["right, with an open time step"] = made.proof.lean
    lost = Part(1, without(first.lines, idle, ((1,),)))
    texts["no idle noise in the open time step"] = with_parts(made, [lost, loop, after])
    assert check(texts, folder) == {n for n in texts if not n.startswith("right")}


def test_short_forms(folder):
    """They are shown if they are right, and only then."""
    right = noise(NOISES["Biased"]).proof.lean
    old = '), (.name "p"))'
    assert right.count(old) == 2 and "short_right" in right
    texts = {"right": right, "wrong": right.replace(old, '), (.mul (.num 2 0) (.name "p")))')}
    texts["wrong"] = texts["wrong"].replace('"p   (=', '"2·p   (=')
    tables = """noise Tables (g : 𝒬 × 𝒬 → ℝ) (p : ℝ) ⊨ g ≤ 1/4, p ≤ 1/4 ≔
        gate₂(a, b) ↦ {X(a) : g(a, b)/2, Z(b) : g(a, b)/2, Y(a) : g(b, a)} after ;
        gate₁ ↦ {X : p/3, Y : p/3, Z : p/3 + p^2/p} after ; measure ↦ wrong(p + p − p/2)"""
    model = noise(tables)
    texts["tables"] = model.proof.lean
    for form in "g(a, b) + g(b, a)   (= ", "2·p   (= p/3 + p/3 + ", "3/2·p   (= p + p − p/2)":
        assert form in texts["tables"]
    assert check(texts, folder) == {"wrong"}
