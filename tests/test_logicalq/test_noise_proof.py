"""The promises of noise models: what Lean gets, what people read, and examples against wrong promises."""

import random
import re
from collections import Counter
from fractions import Fraction
from itertools import product

import pytest
import stim

from scalerqec.language.checked import Unproved
from scalerqec.language.lean import Answer
from scalerqec.logicalq import noise
from scalerqec.logicalq._noise_places import mistake, rows, samples, table
from scalerqec.logicalq._noise_rules import Rules, exact, number
from scalerqec.logicalq._noise_short import short_forms
from scalerqec.logicalq._walk import walk

from .noise_reference import random_circuit, read
from .noises import NOISES

HARD = ("Crosstalk",)
"""Models that Lean cannot read yet."""
SI1000 = NOISES["SI1000"]
UNCHECKED = "✗ NOT PROVED: Python finds an example against it, and Lean has not checked it: "


@pytest.fixture(autouse=True)
def without_lean(monkeypatch, tmp_path):
    monkeypatch.setenv("SCALERQEC_LEAN", "off")
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path))


def quiet(circuit):
    """The probability that nothing happens in a circuit with noise, as Stim defines its instructions."""
    left = Fraction(1)
    for op in circuit.flattened():
        gate, args = stim.gate_data(op.name), [exact(x) for x in op.gate_args_copy()]
        if args and (gate.is_noisy_gate and op.name not in ("I_ERROR", "II_ERROR")):
            times = len(op.target_groups()) if "CORRELATED" not in op.name and op.name != "E" else 1
            left *= (1 - sum(args)) ** times
    return left


def happens(model, values, example):
    """The probability that something happens at the place of an example, in the circuit that people get."""
    kinds = model.types
    values = {
        n: ([(a, b) for a in range(12) for b in range(12)] if "×" in kinds[n] else range(12))
        if "Set" in kinds[n] and 0 in v
        else v
        for n, v in values.items()
    }
    given, circuit = model(**values), stim.Circuit(example.circuit)
    resting = "TICK" in example.circuit
    if not resting:
        return 1 - quiet(walk(circuit, given.rules).circuit)
    both = [quiet(walk(circuit, given.rules, q).circuit) for q in (example.qubits, ())]
    return (
        1 - both[0] / both[1] if both[1] else None
    )  # the other operations of the step are never quiet


def places(model):
    """Every line of the table with values, an example, and the number that the line has there."""
    for values in samples(model.definition):
        if any(v == 0 for v in values.values() if isinstance(v, Fraction)):
            continue  # a rate can have no value there
        rules = Rules(model.definition, values)
        for row in rows(model.definition):
            found = [e for e in map(row.example, (0, 3, 4)) if row.fits(rules, e)]
            if found:
                scope = {**rules.scope, "w": Fraction(len(found[0].qubits))}
                scope |= dict(zip(row.rules[0][0].where.qubits, found[0].qubits))
                yield row, values, found[0], number(row.some, scope)


@pytest.mark.parametrize("name", [n for n in NOISES if n not in HARD])
def test_the_table_has_the_noise_of_the_circuit(name):
    model, seen = noise(NOISES[name]), set()
    for row, values, example, some in places(model):
        if row.halves or "uniform" in str(row.rules[0][0]):  # these have tests of their own
            continue
        found = happens(model, values, example)
        if found is not None:  # a number of a circuit is the double that is nearest
            seen.add(row.name)
            assert found == pytest.approx(some, abs=1e-15, rel=1e-13), (row.name, values)
    own = {r.name for r in rows(model.definition) if not r.halves}
    assert seen >= {n for n in own if "joint on" not in n} - {
        "idle(q) if q ≠ 3 ∧ (q ∈ quiet ∨ p ≥ 0.001)"
    }


def test_a_name_of_a_measure_reset_has_two_lines():
    model = noise("noise A (p : ℝ) ⊨ p ≤ 1/3, each ≤ p ≔ MRX ↦ {Z : p} before, {Z : p/2} after")
    assert table(model.definition) == [("MRX (measurement)", "p"), ("MRX (reset)", "p/2")]
    noisy = model(p=0.25).apply(stim.Circuit("MRX 0"), unproved=True)
    assert 1 - quiet(noisy) == 1 - Fraction(3, 4) * Fraction(7, 8)


@pytest.mark.parametrize(
    "promises, rules, wrong",
    [
        (
            "p ≤ 1/5, each ≤ 4·p",
            "measure ↦ flip(5·p) before",
            "each ≤ 4·p does not hold: for p = 1/5, something happens with probability 1 at M 0, and 4·p is 4/5",
        ),
        (
            "p ≤ 1/5, each ≤ 2·p",
            "measure ↦ nothing ; idle ↦ depolarize(p/10) ; wait ↦ depolarize(2·p)",
            "each ≤ 2·p does not hold: for p = 1/5, something happens with probability 103/250 at qubit 0 "
            "during M 1, and 2·p is 2/5",
        ),
        (
            "p ≤ 1/2, each ≤ p",
            "gate₁, gate₂ ↦ depolarize(p) after",
            "each ≤ p does not hold: for p = 1/2, something happens with probability 3/4 at CX 0 1, and p is 1/2",
        ),
        (
            "p ≤ 1, independent",
            "gate₂ ↦ depolarize₂(p) after",
            "for p = 1, p is 1 in 'gate₂ ↦ depolarize₂(p) after', and it has to be between 0 and 15/16",
        ),
        (
            "independent",
            "gate₁ ↦ {X : p} after",
            "for p = 10, p is 10 in 'gate₁ ↦ {X : p} after', and it has to be between 0 and 1. "
            "Say how large p can be, such as p ≤ 1/10",
        ),
        (
            "p ≤ 1/2, local",
            "gate₁ ↦ {X : p, Y : p, Z : p} after",
            "for p = 1/2, the probabilities in 'gate₁ ↦ {X : p, Y : p, Z : p} after' have the sum 3/2",
        ),
        (
            "p ≤ 1/2, ideal if p = 0",
            "gate₁ ↦ {X : p + 0.001} after ; idle ↦ {Z : p}",
            "ideal if p = 0 does not hold: for p = 0, something happens with probability 1/1000 at H 0, and it should be 0",
        ),
        (
            "p ≤ 1/2, each ≤ p",
            "gate₁(q) if q = 7 ↦ {X : 2·p} after ; gate₁ ↦ {X : p} after",
            "each ≤ p does not hold: for p = 1/2, something happens with probability 1 at H 7, and p is 1/2",
        ),
        (
            "p ≤ 0 − 1, each ≤ p",
            "gate₁ ↦ {X : p} after",
            "no value is in the range of the text",
        ),
    ],
)
def test_a_wrong_promise_has_an_example(promises, rules, wrong):
    model = noise(f"noise A (p : ℝ) ⊨ {promises} ≔ {rules}")
    found = mistake(model.definition)
    assert found.text == wrong
    assert model.proof.status == (UNCHECKED if found.circuit else "✗ NOT PROVED: ") + wrong
    if found.chance >= 0 and "during" not in wrong:  # the circuit has this noise
        noisy = model(**found.values).apply(stim.Circuit(found.circuit), unproved=True)
        assert 1 - quiet(noisy) == pytest.approx(found.chance)


NUMBERS = [Fraction(n) for n in ("1/100", "1/50", "1/20", "1/10", "1/5", "1/4", "1/2", "3/4", "1")]


def _condition(chance, two):
    """A condition of a range, and what it says about two numbers."""
    n, k = chance.choice(NUMBERS), chance.choice([2, 3, 10])
    every = [
        (f"p ≤ {n}", lambda p, q: p <= n),
        (f"{n} ≤ p", lambda p, q: n <= p),
        (f"{k}·p ≤ {n}", lambda p, q: k * p <= n),
        (f"p + q ≤ {n}", lambda p, q: p + q <= n),
        ("p ≤ q", lambda p, q: p <= q),
        (f"q ≤ {n}", lambda p, q: q <= n),
        (f"{n} ≤ q", lambda p, q: n <= q),
    ]
    return chance.choice(every if two else every[:3])


def test_an_example_is_in_the_range_and_only_an_empty_range_is_called_empty():
    """Many models with one or two rates. If there are values in such a range, then the smallest ones are 0 or `NUMBERS`."""
    corners = list(product([Fraction(0), *NUMBERS], repeat=2))
    chance, seen = random.Random(5), Counter()
    for _ in range(600):
        two = chance.random() < 0.6
        conditions = [_condition(chance, two) for _ in range(chance.randint(1, 3))]
        a, c = (chance.choice([0, 1, 2, 3]) for _ in range(2))
        b, d = (chance.choice([0, 1, 2]) * two for _ in range(2))
        small = Fraction(chance.choice([0, 1]), 50)
        parameters, q = ("p q", "q") if two else ("p", "p")
        model = noise(
            f"noise A ({parameters} : ℝ) ⊨ {', '.join(text for text, _ in conditions)}, each ≤ {c}·p + {d}·{q} ≔ "
            f"measure ↦ flip({a}·p + {b}·{q} + {small}) before"
        )
        found = mistake(model.definition)
        empty = found is not None and not found.circuit
        assert empty != any(all(f(*at) for _, f in conditions) for at in corners), model
        if found and not empty:
            x, y = found.values["p"], found.values.get("q", Fraction(0))
            assert all(f(x, y) for _, f in conditions), model
            assert a * x + b * y + small > min(1, c * x + d * y), model
        seen["empty" if empty else "an example" if found else "nothing"] += 1
    assert len(seen) == 3 and min(seen.values()) > 50, seen


@pytest.mark.parametrize(
    "of, rule, wrong",
    [
        # a time that is at least 20, and a range that no simple part of its largest value is in
        ("(t T : ℝ) ⊨ 20 ≤ T, t ≤ 1, each ≤ t/20", "gate₁ ↦ depolarize(t/T) after", ""),
        ("(p : ℝ) ⊨ 1/1000 ≤ p, 2·p ≤ 1/10, each ≤ p", "gate₁ ↦ {X : p} after", ""),
        ("(p : ℝ) ⊨ 1/10³ ≤ p, 2·p ≤ 1/10, each ≤ p", "gate₁ ↦ {X : p} after", ""),
        (
            "(t T : ℝ) ⊨ 20 ≤ T, t ≤ T, local",
            "gate₁ ↦ depolarize(t/T) after",
            "for t = 20 and T = 20, t/T is 1 in 'gate₁ ↦ depolarize(t/T) after', and it has to be between 0 and 3/4",
        ),
        # Python does not know whether there is a value: this is said by nobody, and Lean is asked
        ("(p : ℝ) ⊨ 1/7 ≤ p·p, p·p ≤ 1/7, each ≤ p", "gate₁ ↦ {X : p} after", ""),
        (
            "(p : ℝ) ⊨ 1/20 ≤ p, p ≤ 1/50, each ≤ p",
            "gate₁ ↦ {X : p} after",
            "no value is in the range of the text",
        ),
        (
            "(p : ℝ) ⊨ 1/10² ≤ p, p ≤ (1/10)^3, each ≤ p",
            "gate₁ ↦ {X : p} after",
            "no value is in the range of the text",
        ),
    ],
)
def test_a_range_can_have_a_lower_end(of, rule, wrong):
    proof = noise(f"noise A {of} ≔ {rule}").proof
    assert (proof.mistake.text if proof.mistake else "") == wrong
    assert proof.gap.endswith(wrong) and bool(proof.gap) == bool(
        wrong
    )  # without a gap, Lean is asked
    assert ("an example against it" in proof.gap) == ("for t = 20" in wrong)


@pytest.mark.parametrize("most", ["10⁻³", "5·10⁻³", "10^−3"])
def test_an_exponent_below_0_has_a_message(most):
    """The proof has no rule for it yet. The noise itself is as written."""
    model = noise(f"noise A (p : ℝ) ⊨ p ≤ {most}, each ≤ p ≔ gate₁ ↦ {{X : p}} after")
    assert model.proof.gap.endswith("such as in 10⁻³. Write 1/1000 or 0.001")
    noisy = model(p=0.001).apply(stim.Circuit("H 0"), unproved=True)
    assert noisy == stim.Circuit("H 0\nX_ERROR(0.001) 0")


def test_examples_have_tables_and_sets():
    model = noise(
        "noise A (h : 𝒬 → ℝ) (bad : Set 𝒬) ⊨ h ≤ 1/50, each ≤ 1/50 ≔ "
        "M(q) if q ∈ bad ↦ flip_result(2·h(q)) ; M(q) ↦ flip_result(h(q))"
    )
    assert model.proof.mistake.text == (
        "each ≤ 1/50 does not hold: for h = 1/50 everywhere and bad = all, something happens with "
        "probability 1/25 at M 0, and 1/50 is 1/50"
    )
    lean = model.proof.counterexample.lean
    assert 'def values : Exact := .of [] [("h", 1/50)] ["bad"] []' in lean
    assert '.contains ("each ≤ 1/50", 1/25, 1/50)' in lean


def test_the_table_knows_which_rules_count_together():
    model = noise(
        "noise A (p : ℝ) (q : 𝒬 → ℝ) (bad : Set 𝒬) ⊨ local ≔ "
        "measure, joint ↦ flip_result(q'), depolarize(p) after ; reset ↦ nothing ; gate₁(a) if a ∈ bad ↦ {X : p} after ; "
        "gate₁ ↦ {X : p/2, Y : p, I : p} after ; gate₂(a, b) ↦ {X(a) : p, others : q(a)} after ; "
        "idle during measure ↦ {Z : p} ; idle(a) if a ∈ bad ↦ {Z : q(a)} ; "
        "wait(b) if b ∉ bad ↦ {X : q(b)} ; at round(a) ↦ {Z : p}; at round(a, b) ↦ {Z(a)·Z(b) : p}".replace(
            "q'", "p²"
        )
    )
    assert table(model.definition) == [
        ("measure, joint on 1 qubit", "1 − (1 − p²)·(1 − p)"),
        ("measure, joint on 2 qubits", "1 − (1 − p²)·(1 − p)²"),
        ("measure, joint on w qubits", "1 − (1 − p²)·(1 − p)^w"),
        ("reset", "0"),
        ("gate₁(a) if a ∈ bad", "p"),
        ("gate₁", "p/2 + p"),
        ("gate₂(a, b)", "p + 14·q(a)"),
        ("idle during measure", "p"),
        ("idle(a) if a ∈ bad", "q(a)"),
        ("at round(a)", "p"),
        ("at round(a, b)", "p"),
        ("idle during measure and wait(b) if b ∉ bad", "1 − (1 − p)·(1 − q(b))"),
        ("idle(a) if a ∈ bad and wait(b) if b ∉ bad", "1 − (1 − q(a))·(1 − q(b))"),
        ("wait(b) if b ∉ bad", "q(b)"),
    ]


def test_rows_with_the_same_number_are_one():
    """If their titles are only names."""
    model = noise(
        "noise A (p : ℝ) ≔ RX ↦ flip(p) after ; reset, gate₁ ↦ nothing ; measure(q) ↦ nothing ; idle ↦ {X : p}"
    )
    assert table(model.definition) == [
        ("RX, idle", "p"),
        ("reset, gate₁", "0"),
        ("measure(q)", "0"),
    ]


SHORT = {
    "{X : p/3, Y : p/3, Z : p/3 + q}": "p + q",
    "flip_result(q + q − q/2)": "3/2·q",
    "flip(p^2/p) before": "p",
    "{X(a) : g(a, b)/2, Z(b) : g(a, b)/2, Y(a) : g(b, a)}": "g(a, b) + g(b, a)",
    "flip_result(1/10 + 1/10 + p − p)": "1/5",
    "flip_result(p + q + p − q − q/2)": "2·p − q/2",
    "{X : x, Y : x}": "2·x",  # x has an exp in it
    "{X : z, Y : o}": "p",
    "{X : z/2, Y : z/2 + o/2}": "z + o/2",
    # these are no sums, or they are short
    "flip_result(1 − (1 − p)·(1 − q))": None,
    "wrong(√(p) + √(p))": None,
    "flip_result(p·q/q + p·q)": None,
    "flip_result(7/8·p)": None,
    "depolarize(p) after": None,
}


@pytest.mark.parametrize("channel", SHORT)
def test_short_forms(channel):
    """They are an idea for Lean, so here they are only compared as numbers."""
    side = " before" if channel.startswith("{") else ""
    where = "gate₂(a, b)" if "g(a" in channel else "measure"
    model = noise(
        "noise A (p q η T : ℝ) (g : 𝒬 × 𝒬 → ℝ) ≔ let x ≔ (1 − exp(−1/T))/4 ; let z ≔ p·η/(1 + η) ;"
        f" let o ≔ p/(1 + η) ; {where} ↦ {channel}{side}"
    )
    found = {str(short) for _, short in short_forms(model.definition)}
    assert found == ({SHORT[channel]} if SHORT[channel] else set())


class Lean:
    """Accepts the texts without some word."""

    def __init__(self, refused, here=True):
        self.refused, self.here, self.asked = refused, here, []

    def look(self):
        return "there is no Lean here"

    def find(self):
        return None

    def ask(self, text, theorems, *, again=False, name=""):
        good = not any(word in text for word in self.refused)
        self.asked.append((theorems, good))
        if not self.here and not good:
            return None  # only a record of what was accepted
        return Answer(good, "" if good else "no", self.here, "4")


@pytest.mark.parametrize("here", [True, False])
def test_a_short_form_that_lean_refuses_is_not_shown(monkeypatch, here):
    """The promises do not depend on it: Lean, or a record, is asked once more without it."""
    long = "z/3 + z/3 + z/3 + 12·(o/12)"
    for refused, asked, rows_ in (
        ([], [(3, True)], [f"gate₂(a, b) p (= {long})", "RX, MX z + o/2"]),
        (["short_right"], [(3, False), (2, True)], [f"gate₂(a, b) {long} gate₁"]),
    ):
        lean = Lean(refused, here)
        proof = noise(NOISES["Biased"]).proof
        monkeypatch.setattr(type(proof), "library", lean)
        assert proof.answer.good and proof.missing == ""
        shown = " ".join(proof.text.split())
        assert all(row in shown for row in rows_), shown
        assert lean.asked == asked and ("short_right" in proof.lean) == (not refused)
    proof = noise(NOISES["Biased"]).proof
    monkeypatch.setattr(type(proof), "library", lean := Lean(["promised"], here))
    assert (proof.answer is None) == (not here) and "(= " not in proof.text


def test_a_rule_without_names_is_about_marks_with_one_qubit():
    model = noise(NOISES["CodeCapacity"])(p=0.1)
    circuit = stim.Circuit("II_ERROR[round] 0 1")
    with pytest.raises(
        ValueError, match=r"for 1 qubit only.*A rule for 2 qubits is 'at round\(a, b\) ↦ …'"
    ):
        model.apply(circuit, unproved=True)


@pytest.mark.parametrize("name", [n for n in NOISES if n not in HARD])
def test_nothing_is_wrong_with_these_models(name):
    assert noise(NOISES[name]).proof.gap == ""


def test_what_has_no_proof_yet_says_so():
    assert noise(NOISES["Crosstalk"]).proof.gap == (
        "Lean does not know yet what this means: rules for two operations of one time step, with the word 'with'"
    )
    review = str(noise(NOISES["Crosstalk"]).review)
    assert "✗ NOT PROVED: Lean does not know yet" in review and "100·p places" in review
    total = noise("noise A (p : ℝ) ⊨ p ≤ 1/2, total ≤ 9·p ≔ gate₁ ↦ {X : p} after")
    assert "depends on the circuit" in total.proof.gap
    assert "'assume total ≤ 9·p'" in total.proof.gap
    chain = noise("noise A (p : ℝ) ⊨ p ≤ 1/2, local ≔ gate₁(q) if 0 ≤ p ≤ 1 ↦ {X : p} after")
    assert "Write two conditions" in chain.proof.gap
    assert noise("noise A (p : ℝ) ≔ gate₁ ↦ {X : p} after").proof.gap == "there is no specification"


# What Lean gets


def test_the_model_for_lean_is_the_text_node_by_node():
    model = noise(
        """noise A (p : ℝ, h : 𝒬 → ℝ) (near : Set (𝒬 × 𝒬)) ⊨ p ≤ 1/10, h ≤ 0.010, assume total ≤ (p + p) + p ≔
             let z ≔ p·p/(1 + p) ;
             CX(a, b) if ¬((a, b) ∈ near) ∧ a ≠ 3 ↦ {Z(a)·X(b) : max(p, z, h(a)), others : 0·p}[far] after ;
             idle during measure ↦ depolarize(p²)"""
    )
    text = model.proof.lean
    for part in (
        'parameters := [(["p"], .number), (["h"], .table), (["near"], .set₂)]',
        '(.range (.name "h") (.num 1 2))',
        '(.assumed (.total (.add (.same (.add (.name "p") (.name "p"))) (.name "p"))))',
        '("z", (.div (.mul (.name "p") (.name "p")) (.add (.num 1 0) (.name "p"))))',
        '⟨.op [.only .CX], ["a", "b"], (some (.and (.not (.mem [(.name "a"), (.name "b")] "near")) '
        '(.isnt (.name "a") (.num 3)))), [⟨.choice [([(.Z, "a"), (.X, "b")], '
        '(.max (.max (.name "p") (.name "z")) (.entry "h" [(.name "a")])))] '
        '(some (.mul (.num 0 0) (.name "p"))), .after, "far"⟩]⟩',
        '⟨.idle [.all .measure], [], none, [⟨.depolarize (.pow (.name "p") (.num 2 0)), .there, ""⟩]⟩',
    ):
        assert part in text, part
    guard = text.split("#guard model.text = [\n")[1].split("]\n\n/--")[0]
    lines = re.findall(r'^  "(.*)",?$', guard, re.MULTILINE)
    of = model.definition
    assert lines == [of.signature, *map(str, (*of.promises, *of.lets, *of.rules))]


# What people read


def test_the_review_says_what_the_promises_mean():
    assert str(noise(SI1000).review).split("\n", 3)[3] == (
        """\
• For all values ≥ 0 with p ≤ 1/5, every number is a probability.
• independent: what happens at one place says nothing about the others, and does not depend on results.
• local: what happens at a place acts only on the qubits of its operation.
• each ≤ 5·p: at each operation, and at each qubit that rests in a time step, something happens with probability 5·p at most.
• Pauli: whatever happens is a Pauli operator or a flipped result.
• ideal if p = 0: then nothing happens anywhere.

These promises are upper bounds: they do not say that there is enough noise.

No rule: joint (MPP, MXX, MYY, MZZ). A circuit with one of them is refused.
A qubit without an operation has noise: idle ↦ depolarize(p/10); wait ↦ depolarize(2·p).
'wait' is for a qubit while others are measured or reset, and adds to 'idle'.
Time steps end with TICK. Without TICKs, there is no such noise.
A measurement that also resets counts as two operations.
That a machine has this noise is an assumption. No proof is about that."""
    )
    marked = str(noise(NOISES["Phenomenological"]).review)
    assert "I_ERROR[round]" in marked and "A qubit without an operation has no noise." in marked
    assert "where w is the number of its qubits" in str(noise(NOISES["SID"]).review)
    some = str(noise("noise A ≔ gate₁, MX, R ↦ nothing").review)
    assert "No rule: gate₂, RX, RY, MRX, MRY, M, MY, MR and joint (MPP, MXX, MYY, MZZ)." in some


def test_the_text_says_whether_it_is_proved_and_can_be_read_again():
    model = noise(SI1000)
    assert str(model).endswith(f"\n-- {model.proof.status}")
    assert noise(str(model)) == model


# Models that are used


def test_a_model_with_a_wrong_promise_is_refused():
    model = noise(SI1000.replace("each ≤ 5·p", "each ≤ 3·p"))(p=0.01)
    with pytest.raises(
        Unproved, match="Lean has not checked it: each ≤ 3·p does not hold: for p = 1/5"
    ):
        model.apply(stim.Circuit("M 0"))
    assert "X_ERROR(0.05) 0" in str(model.apply(stim.Circuit("M 0"), unproved=True))


def test_values_have_to_be_in_the_range_of_the_text(monkeypatch):
    monkeypatch.setattr("scalerqec.logicalq._noise_proof.NoiseProof.missing", "")  # it is proved
    circuit = stim.Circuit("R 0 1\nTICK\nCX 0 1\nTICK\nM 0 1")
    model = noise(NOISES["Biased"].replace("p ≤ 3/4,", "p ≤ η/10,").replace("R", "R"))
    with pytest.raises(Unproved, match="p = 1/10 and η = 1/2 is not in the range p ≤ η/10"):
        model(p=0.1, η=0.5).apply(circuit)
    assert model(p=0.05, η=0.5).apply(circuit)
    tables = noise(NOISES["Calibrated"])
    given = {"g": {(0, 1): 0.01}, "h": [0, 0], "t": [0, 0], "m": [0, 0.01]}
    assert tables(**given).apply(circuit)
    for change in {"m": [0, 0.06]}, {"m": {0: 0, 1: 0.06}}, {"m": lambda q: 0.06 * q}:
        with pytest.raises(Unproved, match=r"m\(1\) = 0.06 is not in the range m ≤ 1/20"):
            tables(**given | change).apply(circuit)
        assert tables(**given | change).apply(circuit, unproved=True)
    with pytest.raises(Unproved, match=r"g\(0, 1\) = 0.03 is not in the range g ≤ 1/50"):
        tables(**given | {"g": lambda a, b: 0.03}).apply(circuit)


def test_during_can_name_the_measurement_of_a_measure_reset():
    model = noise("noise A ≔ MX, reset, gate₁ ↦ nothing ; idle during MX ↦ {Z : 0.1}")
    circuit = stim.Circuit("MRX 0\nTICK\nH 1\nTICK\nH 0 1")
    assert str(model.apply(circuit)).split("\n")[1:3] == ["Z_ERROR(0.1) 1", "TICK"]


# One circuit

VALUES = {
    "R": 0.5,
    "p": 0.01,
    "q": 0.02,
    "η": 7,
    "data": range(3),
    "g": lambda a, b: 0.0001 * (a + b),
    "h": [0.001] * 6,
    "t": [0.0005] * 6,
    "m": [0.01, 0, 0.02, 0, 0, 0.03],
}
JOINT = ("SID", "CodeCapacity", "Phenomenological")


def given(name):
    """A model of the tests with values, and random circuits that it accepts."""
    model, rng = noise(NOISES[name]), random.Random(name)
    model = model(**{k: v for k, v in VALUES.items() if k in model.types})
    circuits = [random_circuit(rng, joint=name in JOINT) for _ in range(12)]
    for circuit in circuits:
        if "round" in str(model.definition.rules):
            mark = stim.CircuitInstruction("I_ERROR", [0, 1, 2], tag="round")
            circuit.insert(rng.randrange(3), mark)
    return model, circuits


@pytest.mark.filterwarnings("ignore:.*several operations")
@pytest.mark.parametrize("name", ["SD6", "SI1000", *JOINT, "Biased", "Calibrated", "Uniform"])
def test_the_written_lines_are_the_circuit_that_people_get(name):
    model, circuits = given(name)
    for circuit in circuits:
        made = model.on(circuit)
        assert not made.why
        assert read(made.circuit) == read(model.apply(circuit, unproved=True)), circuit


@pytest.mark.filterwarnings("ignore:.*several operations")
@pytest.mark.parametrize("name", ["SD6", "SI1000", "Biased", "Uniform"])
def test_loops_stay_loops(name):
    """With what is before a loop, in it and after it, also in the middle of a time step."""
    model, circuits = given(name)
    tick, other = stim.Circuit("TICK"), set()
    for i, (a, b, c) in enumerate(zip(circuits, circuits[1:], circuits[2:])):
        a, b, c = (x.flattened() for x in (a, b, c))
        circuit = a + tick * (i % 2) + (b + tick + c) * (4 + i) + a
        made = model.on(circuit)
        assert read(made.circuit) == read(model.apply(circuit, unproved=True)), circuit
        _, times, _ = (part.times for part in made.parts)
        assert times in (4 + i, 3 + i) and f"REPEAT {times} {{" in made.program
        other.add(times == 3 + i)
    # without a rule for qubits that rest, all rounds are alike
    assert other == ({False} if name == "Uniform" else {True, False})


def test_the_first_round_of_a_loop_can_have_other_noise():
    circuit = stim.Circuit("R 0 1\nREPEAT 9 {\nH 0\nTICK\nM 0\nDETECTOR(2) rec[-1]\n}\nM 1")
    made = noise(SI1000).on(circuit)
    assert [part.times for part in made.parts] == [1, 8, 1]
    assert (
        made.program
        == """R 0 1
X_ERROR(2·p) 0 1
H 0
DEPOLARIZE1(p/10) 0
TICK
X_ERROR(5·p) 0
M 0
DETECTOR(2) rec[-1]
REPEAT 8 {
    H 0
    DEPOLARIZE1(p/10) 0
    DEPOLARIZE1(p/10) 1
    DEPOLARIZE1(2·p) 1
    TICK
    X_ERROR(5·p) 0
    M 0
    DETECTOR(2) rec[-1]
}
X_ERROR(5·p) 1
M 1"""
    )
    text = made.proof.lean
    assert "  ⟨8, [\n    .line (.op .H [[0]])," in text and "DETECTOR" not in text
    assert '  "REPEAT 8 {",\n  "    H 0",' in text and "(unroll circuit)" in text
    inner = stim.Circuit("REPEAT 5 {\nREPEAT 2 {\nH 0\nTICK\n}\nX 0\n}\nREPEAT 9 {\nH 0\n}")
    assert [part.times for part in noise(SI1000).on(inner).parts] == [5, 1]


def test_the_lines_have_the_rates_as_they_are_written():
    circuit = stim.Circuit("R 0 1\nTICK\nH 0\nTICK\nMR 0\nM !1\nDETECTOR(1) rec[-1]\nCX rec[-1] 0")
    made = noise(SI1000).on(circuit)
    assert made.program == (
        "R 0 1\nX_ERROR(2·p) 0 1\nTICK\nH 0\nDEPOLARIZE1(p/10) 0\nDEPOLARIZE1(p/10) 1\nTICK\n"
        "X_ERROR(5·p) 0\nMR 0\nX_ERROR(2·p) 0\nX_ERROR(5·p) 1\nM !1\nDETECTOR(1) rec[-1]\nCX rec[-1] 0"
    )
    assert "  DEPOLARIZE1(p/10) 1   idle ↦ depolarize(p/10)\n" in made.proof.text
    assert "all values of p" in made.review
    with pytest.raises(ValueError, match="SI1000 needs values for p"):
        _ = made.circuit
    text = made.proof.lean
    assert '.noise (.X_ERROR (.mul (.num 2 0) (.name "p"))) [[0], [1]]' in text
    assert "rec[" not in text.split("def circuit")[1]
    tables = noise(NOISES["Calibrated"])(**{k: VALUES[k] for k in "ghtm"})
    lines = tables.on(stim.Circuit("CX 0 1 2 3\nTICK\nMX 1 3")).program.split("\n")
    assert lines == [
        *("CX 0 1", "DEPOLARIZE2(g(0, 1)) 0 1", "CX 2 3", "DEPOLARIZE2(g(2, 3)) 2 3"),
        *("TICK", "MX(m(1)) 1", "MX(m(3)) 3"),
    ]


def test_uniform_is_one_line_and_one_more_qubit():
    circuit = stim.Circuit(
        "R 0 1 2\nTICK\nMPP X0*X1 !Z2\nTICK\nMZZ 1 2 !0 1\nTICK\nREPEAT 5 {\nMYY 0 1\nTICK\n}\nM 0 1 2"
    )
    model = noise(NOISES["EM3"])
    made = model.on(circuit)
    lines = made.program.split("\n")
    assert {*lines} >= {"MPP[uniform(p)] X0*X1 !Z2", "MZZ[uniform(p)] 1 2", "MZZ[uniform(p)] !0 1"}
    assert "    MYY[uniform(p)] 0 1" in lines and "one more qubit" in made.review
    assert '.uniform (.name "p") .MPP [[0, 1], [2]]' in made.proof.lean
    assert "MPP[uniform(p)] X0*X1 !Z2   joint ↦ uniform(p)" in re.sub(
        " +", " ", made.proof.text
    ).replace(" joint", "   joint")
    for p in 0.01, 0:
        noisy = model(p=p).on(circuit).circuit
        assert read(noisy) == read(model(p=p).apply(circuit, unproved=True))
    with pytest.raises(ValueError, match="for one or two"):
        model.on(stim.Circuit("MPP X0*X1*X2"))


def test_noise_between_a_measurement_and_its_reset():
    model = noise(
        "noise A (p : ℝ) ⊨ p ≤ 1/9 ≔ measure ↦ flip_result(p), {Z : p} after ; reset ↦ flip(p) after"
    )
    made = model.on(stim.Circuit("MRX 0 1\nMRX[ideal] 0"))
    assert made.program == ("MX(p) 0 1\nZ_ERROR(p) 0 1\nRX 0 1\nZ_ERROR(p) 0 1\nMRX[ideal] 0")
    assert (
        '.reads (some (.name "p")) .MRX [[0], [1]] [((.Z_ERROR (.name "p")), [[0], [1]])]'
        in made.proof.lean
    )


@pytest.mark.parametrize(
    "rules, circuit, why",
    [
        ("gate₁(a) if p ≤ 0.1 ↦ {X : p} after", "H 0", "a condition about rates"),
        ("gate₁ ↦ {I : p, X : p} after", "H 0", "an operator that does nothing"),
        ("gate₁ ↦ {X : p} after", "H 0\nX_ERROR(0.1) 0", "noise that was already in the circuit"),
        ("measure ↦ nothing", "M(0.1) 0", "noise that was already in the circuit"),
        ("joint(a, b, c) ↦ {X(a) : p, X(b) : p} after", "MPP X0*X1*X2", "more than two qubits"),
    ],
)
def test_circuits_without_a_proof_say_so(rules, circuit, why):
    made = noise(f"noise A (p : ℝ) ⊨ p ≤ 1/9 ≔ {rules}").on(stim.Circuit(circuit))
    assert (
        made.proof.gap.startswith("Lean does not know yet what this means: ")
        and why in made.proof.gap
    )
    with pytest.raises(ValueError, match="no written noise yet"):
        _ = made.program


def test_words_of_a_sentence_have_no_color(monkeypatch):
    """ "with" is a word of the language, but not in "something happens with probability"."""
    monkeypatch.delenv("NO_COLOR", raising=False)
    wrong = noise(SI1000.replace("5·p, Pauli", "4·p, Pauli")).proof
    shown = wrong._colored(wrong.text)
    assert "\x1b[" in shown and "\x1b[1;38;5;98m" not in shown
    right = noise(SI1000).proof
    assert "\x1b[1;38;5;98m" not in right._colored(right.text)
