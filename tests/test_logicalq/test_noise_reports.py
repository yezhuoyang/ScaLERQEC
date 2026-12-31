"""Errors that are reported: erasures, their results in the circuit, and the numbers of the other results."""

import random
from collections import Counter
from fractions import Fraction
from itertools import product

import pytest
import stim

from scalerqec.language.source import LanguageError
from scalerqec.logicalq import Noise, Rate, code, erase, library, noise, pauli, program
from scalerqec.logicalq._noise_places import mistake
from scalerqec.logicalq._noise_records import ADDED, counted
from scalerqec.logicalq._noise_syntax import report_of
from scalerqec.logicalq.rounds import direct_round

from .noise_reference import random_circuit
from .noises import NOISES

HERALD = "DETECTOR[herald]"


@pytest.fixture(autouse=True)
def without_lean(monkeypatch, tmp_path):
    monkeypatch.setenv("SCALERQEC_LEAN", "off")
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path))


def apply(rules, circuit, **values):
    model = noise(f"noise A ({' '.join(values)} : ℝ) ≔ {rules}" if values else f"noise A ≔ {rules}")
    return model(**values).apply(stim.Circuit(circuit), unproved=True)


# The language


def test_an_erasure_that_is_built_is_the_one_that_is_written():
    p, r = Rate("p"), Rate("R")
    built = Noise("Lossy", p, r)
    built.promise("p <= 1/2", "R <= 1", "independent", "local", "each <= p")
    built.promise("unreported <= (1 - R)*p", "Pauli", "ideal if p = 0")
    lost = pauli({"Z(a)·Z(b)": (1 - r) * p / 2}, others=(1 - r) * p / 28, erased=r * p)
    built.after("gate2(a, b)", lost)
    built.after("gate1", pauli(others=(1 - r) * p / 3, erased=r * p))
    built.none("reset, measure, joint")
    built.idle(erase(p / 10))
    assert built == noise(NOISES["Lossy"])
    assert str(erase(p, tag="lost")) == "erase[lost](p)"


def test_both_ways_to_write_an_erasure():
    text = "noise A (p q : ℝ) ≔ gate₁ ↦ {erased : p, Z : q}[lost] after ; reset ↦ erase[gone](p) after ; measure ↦ nothing"
    model = noise(text)
    first, second = (rule.channels[0] for rule in model.definition.rules[:2])
    assert str(first) == "{erased : p, Z : q}[lost] after" and str(second) == "erase[gone](p) after"
    alone = report_of(second)
    assert (str(alone.erased), alone.parts, alone.others) == ("p", (), None)
    assert (
        report_of(noise("noise A ≔ gate₁ ↦ {Z : 0.1} after").definition.rules[0].channels[0])
        is None
    )


@pytest.mark.parametrize(
    "rules, message",
    [
        ("gate₁ ↦ {erased : 0.1} after", "without other errors, write erase(0.1)"),
        ("gate₁ ↦ {Z : 0.1, erased : 0.1} after", "'erased' stands before the operators"),
        ("gate₁ ↦ {erased : 0.1, erased : 0.1} after", "'erased' stands before the operators"),
        ("gate₁ ↦ {erased : q, Z : 0.1} after", "there is no q here"),
        ("gate₂ ↦ {erased : 0.1, Z : 0.1} after", "one report for all qubits of an operation"),
        ("gate₂ ↦ {erased : 0.1, others : 0.1} after", "one report for all qubits of an operation"),
        ("gate₁ ↦ herald(0.1) after", "an error that is reported is erase(p)"),
        ("CX(a, b) with CX(c, d) ↦ {erased : 0.1, Z(a) : 0.1}", "an erasure belongs to one operation"),
    ],
)  # fmt: skip
def test_mistakes_have_a_place(rules, message):
    with pytest.raises(LanguageError) as error:
        noise(f"noise A ≔ {rules}")
    assert message in str(error.value) and error.value.place.line


def test_mistakes_in_python():
    with pytest.raises(LanguageError, match=r"write erase\(0.1\)"):
        pauli(erased=0.1)
    with pytest.raises(LanguageError, match="there is no operator"):
        pauli()


# What happens


def law(lines, spare):
    """The probability of every operator and of the report, for ``E`` and what follows it. The spare qubit has the last letter."""
    found, left = Counter(), 1.0
    for op in lines:
        if op.name in ("E", "ELSE_CORRELATED_ERROR"):
            assert (op.name == "E") == (left == 1)
            (p,), word = op.gate_args_copy(), ["I"] * (spare + 1)
            for t in op.targets_copy():
                word[t.value] = t.pauli_type
            found["".join(word)] += left * p
            left *= 1 - p
    return found


def test_the_law_of_an_erasure_with_other_errors():
    """The operators of an erasure are all equally likely, the identity too, and only they flip the qubit of the report."""
    p, z, q = 0.2, 0.05, 0.01
    rules = "gate₂(a, b) ↦ {erased : p, Z(a) : z, others : q} after"
    made = apply(rules, "CX 0 1", p=p, z=z, q=q)
    want = {f"{x}{y}X": p / 16 for x, y in product("IXYZ", repeat=2)}
    want |= {f"{x}{y}I": q for x, y in product("IXYZ", repeat=2) if x + y != "II"}
    want["ZII"] = z
    assert law(made, 2) == pytest.approx(want)
    assert str(made[1]) == "R 2" and [str(op) for op in made[-2:]] == ["M 2", f"{HERALD} rec[-1]"]


def test_one_qubit_alone_has_the_instruction_of_stim():
    made = apply("gate₁ ↦ erase[lost](0.1) after", "H 0 1")
    lines = ["H 0 1", "HERALDED_ERASE[lost](0.1) 0 1", f"{HERALD} rec[-2]", f"{HERALD} rec[-1]"]
    assert made == stim.Circuit("\n".join(lines))


@pytest.mark.parametrize("rules", ["erase(0.4)", "{erased : 0.4, X : 0.0000001}"])
def test_samples_of_an_erasure(rules):
    """A Bell pair sees which operator there was. With a report, all four are equally likely, and there is none without."""
    pair = (
        "H 0\nCX 0 1\nS[noisy] 0\nS_DAG 0\nCX 0 1\nH 0\nM 0 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]"
    )
    made = apply(f"S ↦ {rules} after ; gate₁, gate₂, measure ↦ nothing", pair)
    shots = made.compile_detector_sampler(seed=5).sample(40_000)
    found = Counter(map(tuple, shots.tolist()))
    want = {(True, x, z): 4000 for x in (False, True) for z in (False, True)}
    assert found == pytest.approx({**want, (False, False, False): 24_000}, abs=350)


def test_no_report_for_the_probability_zero():
    rules = "gate₂(a, b) ↦ {erased : p, others : q} after"
    assert "herald" not in str(apply(rules, "CX 0 1", p=0, q=0.01))
    assert apply(rules, "CX 0 1", p=0, q=0) == stim.Circuit("CX 0 1")
    assert law(apply(rules, "CX 0 1", p=0.16, q=0), 2) == pytest.approx(
        {f"{x}{y}X": 0.01 for x, y in product("IXYZ", repeat=2)}
    )


def test_numbers_that_are_refused():
    with pytest.raises(ValueError, match="sum above 1"):
        apply("gate₁ ↦ {erased : 0.6, others : 0.2} after", "H 0")
    with pytest.raises(ValueError, match="1024 lines, and MPP has so many"):
        apply("joint ↦ erase(0.1) after", "MPP X0*X1*X2*X3*X4")


# The numbers of the results


def apart(circuit):
    """All lines, where a gate or a measurement has one line for each of its operations: Stim likes to put them together."""
    for op in circuit.flattened():
        alone = op.name[0] in "ED" or not op.target_groups() or "MPP" in op.name
        for group in [op.targets_copy()] if alone else op.target_groups():
            yield stim.CircuitInstruction(op.name, group, op.gate_args_copy(), tag=op.tag)


def absolute(circuit, new=lambda op: False):
    """Every line that is not new, with the numbers of its results from the beginning of the circuit, without the new results."""
    lines, count, old = [], 0, {}
    for op in apart(circuit):
        targets = op.targets_copy()
        back = [count + t.value for t in targets if t.is_measurement_record_target]
        if new(op):
            lines += [("report", tuple(b in old for b in back))] if back else []
        else:
            other = [str(t) for t in targets if not t.is_measurement_record_target]
            lines.append((op.name, op.tag, other, [old[b] for b in back]))
            old |= {count + i: len(old) + i for i in range(op.num_measurements)}
        count += op.num_measurements
    return lines


def is_report(op):
    return op.tag in ("herald", "new")


def spread(rng, depth=3, found=0):
    """A random circuit with loops in loops, in which the results of the qubit 9 are new."""
    circuit = stim.Circuit("H 0")
    for _ in range(rng.randrange(1, 6)):
        seen, way = found + circuit.num_measurements, rng.randrange(6)
        if way == 0:
            circuit.append(stim.CircuitInstruction("M", [9], tag=ADDED + "new"))
            circuit.append("DETECTOR", [stim.target_rec(-1)], tag=ADDED + "herald")
        elif way == 1 and depth:
            body = spread(rng, depth - 1, seen)
            circuit.append(stim.CircuitRepeatBlock(rng.choice([1, 2, 3, 7]), body, tag="turn"))
        elif way == 2:
            circuit.append("M", range(rng.randrange(1, 4)))
        elif seen:
            back = [stim.target_rec(-rng.randint(1, min(seen, 12))) for _ in range(2)]
            circuit.append("CX", [back[0], 5]) if way == 3 else circuit.append("DETECTOR", back)
    return circuit


@pytest.mark.parametrize("seed", range(150))
def test_every_line_keeps_its_results(seed):
    rng = random.Random(seed)
    circuit = stim.Circuit("M 0 1 2 3 4 5 6 7 8 0 1 2") + spread(rng)
    bare, made = without_new(circuit), counted(circuit)
    assert ADDED not in str(made)
    lines = absolute(made, is_report)
    assert [line for line in lines if line[0] != "report"] == absolute(bare)
    assert all(line[1] == (False,) for line in lines if line[0] == "report")


def without_new(circuit):
    out = stim.Circuit()
    for op in circuit:
        if isinstance(op, stim.CircuitRepeatBlock):
            body = without_new(op.body_copy())
            out.append(stim.CircuitRepeatBlock(op.repeat_count, body, tag=op.tag))
        elif not op.tag.startswith(ADDED):
            out.append(op)
    return out


def test_loops_stay_loops():
    """Only the rounds that look back at what is before the loop stand alone."""
    body = "H 1\nM 0\nDETECTOR rec[-1] rec[-4]"
    made = apply(
        "H ↦ erase(0.1) after ; measure ↦ nothing", f"M 0 1 2\nREPEAT 1000000 {{\n{body}\n}}"
    )
    turn = f"H 1\nHERALDED_ERASE(0.1) 1\n{HERALD} rec[-1]\nM 0\nDETECTOR rec[-1] rec[-{{}}]"
    first = "\n".join(turn.format(k) for k in (5, 6))
    rest = f"REPEAT 999998 {{\n{turn.format(7)}\n}}"
    assert made == stim.Circuit(f"M 0 1 2\n{first}\n{rest}")


def test_a_part_of_a_circuit_can_need_results_from_before_it():
    with pytest.raises(ValueError, match=r"rec\[-2\] is before the beginning"):
        apply("H ↦ erase(0.1) after ; measure ↦ nothing", "M 0\nH 0\nDETECTOR rec[-2]")


# With the rates as they are written


@pytest.mark.filterwarnings("ignore:.*several operations")
@pytest.mark.parametrize("p", [0, 0.01])
def test_the_written_lines_are_the_circuit_that_people_get(p):
    model, rng = noise(NOISES["Lossy"]), random.Random(4)
    loops = 0
    for _ in range(25):
        circuit = random_circuit(rng, joint=False)
        made = model(p=p, R=0.5).on(circuit)
        assert not made.why
        noisy = model(p=p, R=0.5).apply(circuit, unproved=True)
        same = [
            [
                (op.name, op.targets_copy(), op.gate_args_copy(), "herald" in op.tag)
                for op in apart(x)
            ]
            for x in (made.circuit, noisy)
        ]
        assert same[0] == same[1]
        if p:  # else there are no reports in the circuit
            assert noisy.num_detectors == circuit.num_detectors + made.reports
            shown = [line.strip() for line in str(made.program).splitlines()]
            loops += sum(line.startswith("REPEAT") for line in shown)
            lines = [line.strip() for line in str(noisy).splitlines()]
            mine, theirs = (
                {x for x in y if "rec[" in x and HERALD not in x} for y in (shown, lines)
            )
            assert mine == theirs
    assert loops or not p


def test_the_program_says_what_is_reported():
    circuit = "H 0 1\nCZ 0 1 2 3\nM 0\nDETECTOR rec[-1]"
    made = noise(NOISES["Lossy"]).on(stim.Circuit(circuit))
    assert made.reports == 4
    assert str(made.program).splitlines()[1:8] == [
        "HERALDED_ERASE1[others : (1 − R)·p/3](R·p) 0 1",
        f"{HERALD} rec[-2]",
        f"{HERALD} rec[-1]",
        "CZ 0 1 2 3",
        "HERALDED_ERASE2[ZZ : (1 − R)·p/2, others : (1 − R)·p/28](R·p) 0 1 2 3",
        f"{HERALD} rec[-2]",
        f"{HERALD} rec[-1]",
    ]
    assert '.erase (.mul (.name "R") (.name "p")) [([.Z, .Z], ' in made.proof.lean
    assert "[[0, 1], [2, 3]] [0, 1]" in made.proof.lean
    assert "Every report has a detector of its own. That is proved." in str(made.review)
    assert made.outcomes.proof.gap == "D0 is random without noise"


@pytest.mark.parametrize(
    "rules, circuit, why",
    [
        ("measure ↦ erase(p) after ; reset ↦ nothing", "MR 0", "an erasure between the measurement and the reset of MR"),
        ("measure ↦ erase(p) after ; idle ↦ erase(p) ; wait ↦ erase(p)", "M 0\nTICK\nM 1", "two reports at one place for the qubit 1"),
        ("gate₁ ↦ {I : p, erased : p} after".replace("I : p, erased : p", "erased : p, I : p"), "H 0", "an operator that does nothing"),
    ],
)  # fmt: skip
def test_circuits_without_a_proof_say_so(rules, circuit, why):
    made = noise(f"noise A (p : ℝ) ⊨ p ≤ 1/9 ≔ {rules}").on(stim.Circuit(circuit))
    assert why in made.proof.gap


# The promises


def test_a_wrong_bound_for_errors_without_a_report_has_an_example():
    model = noise(NOISES["Lossy"].replace("(1 − R)·p, Pauli", "(1 − R)·p/2, Pauli"))
    found = mistake(model.definition)
    assert found.text == (
        "unreported ≤ (1 − R)·p/2 does not hold: for p = 1/2 and R = 0, something happens without a report "
        "with probability 1/2 at CX 0 1, and (1 − R)·p/2 is 1/4"
    )
    assert found.found == ("unreported ≤ (1 − R)·p/2", Fraction(1, 2), Fraction(1, 4))
    assert ".unreported (.div (.mul " in model.proof.counterexample.lean
    # each qubit has a report of its own, and each can have another error
    two = "noise A (p : ℝ) ⊨ p ≤ 1/2, unreported ≤ {} ≔ measure ↦ erase(p) after, flip_result(p)"
    assert mistake(noise(two.format("p")).definition) is None
    assert mistake(noise(two.format("p·(1 − p)")).definition) is None
    assert "is 1/8" in mistake(noise(two.format("p·(1 − p)/2")).definition).text


def test_the_review_says_what_a_report_is():
    review = str(noise(NOISES["Lossy"]).review)
    for sentence in (
        "each ≤ p: at each operation, and at each qubit that rests in a time step, something happens with probability p at most. "
        "An erasure counts as one event.",
        "something happens without a report with probability (1 − R)·p at most.",
        "with a detector that has the tag 'herald'",
    ):
        assert sentence in review
    assert "Nothing is promised about errors without a report" not in review
    silent = NOISES["Lossy"].replace("unreported ≤ (1 − R)·p, ", "")
    assert "Nothing is promised about errors without a report." in str(noise(silent).review)
    assert "report" not in str(noise(NOISES["SI1000"]).review)


def test_reports_in_a_trial():
    """The checks look back at results before the noise, and there is a report for each qubit between them. Each report is alone, or with the checks and the
    logical operator that X at its qubit flips."""
    erasure = noise("noise E (e : ℝ) ⊨ e ≤ 1, independent ≔ at round ↦ erase(e) ; joint ↦ nothing")
    code = library.product([[1, 1, 0], [0, 1, 1]], [[1, 1, 0], [0, 1, 1]], "Small")
    trial = direct_round(code)().trial(observables="Z", detectors="Z", unproved=True)
    circuit = trial.circuit(erasure(e=0.1).compile(unproved=True))
    assert circuit.num_detectors == 2 * 6 + 13
    errors = circuit.detector_error_model(approximate_disjoint_errors=True)
    seen = {}
    for error in errors:
        if error.type == "error":
            targets = error.targets_copy()
            found = {t.val for t in targets if t.is_relative_detector_id()}
            seen[frozenset(found)] = sum(t.is_logical_observable_id() for t in targets)
    alone = {min(x) for x in seen if len(x) == 1}
    assert len(alone) == 13 and len(seen) == 26
    checks = [w.z for w in code.sheet.checks if w.z]
    want = sorted((sum(c >> q & 1 for c in checks), q % 3 == 0 and q < 9) for q in range(13))
    found = [(len(x - alone), bool(flips)) for x, flips in seen.items() if len(x) > 1]
    assert [x for x, _ in sorted(found)] == [x for x, _ in want]
    assert sum(flips for _, flips in found) == 3


ROUND = """
def TwoGates (q : Pair) : (q : Pair, s : 𝔹)
  ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), S[0](q) ↦ (−1)^s·S[0](q) ≔
  a ← |0⟩ ; tick ;
  CX(q[0], a) ; tick ;
  CX(q[1], a) ; tick ;
  s ← M(Z(a)) ;
  return q, s"""


@pytest.mark.parametrize("rounds", [1, 5])
def test_an_erased_gate_in_a_trial_with_both_logical_operators(rounds):
    """An error of two qubits with a report needs one more qubit. It is not one of the reference qubits, so all results of the trial are determined, and the noise adds
    only errors."""
    pair = code("code Pair ⊨ ⟦2, 1, 1⟧, X̄ = X[0]·X[1], Z̄ = Z[0] ≔ ⟨Z[0]·Z[1]⟩")
    trial = program(ROUND, Pair=pair)().memory(rounds, unproved=True)
    erased = noise(
        "noise E (p : ℝ) ≔ gate₂ ↦ erase(p) after ; gate₁, reset, measure, joint ↦ nothing"
    )
    quiet, noisy = trial.circuit(), trial.circuit(erased(p=0.1).compile(unproved=True))
    assert not quiet.detector_error_model().num_errors
    reports = noisy.num_detectors - quiet.num_detectors
    assert (reports, noisy.num_observables) == (2 * rounds, quiet.num_observables)
    model = noisy.detector_error_model(approximate_disjoint_errors=True)
    flipped = {
        t.val
        for error in model.flattened()
        if error.type == "error"
        for t in error.targets_copy()
        if t.is_logical_observable_id()
    }
    assert flipped == set(range(noisy.num_observables)) and len(flipped) == 2
