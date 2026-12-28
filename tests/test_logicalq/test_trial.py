"""Circuits whose detectors and observables are the lines of a specification."""

import math
from itertools import product

import numpy as np
import pytest
import stim

from scalerqec import NoiseModel, SI1000NoiseModel, codes
from scalerqec.language.source import LanguageError
from scalerqec.logicalq import Unproved, code, noise, program
from scalerqec.logicalq.library import LIBRARY, Surface
from scalerqec.logicalq.rounds import (
    CHECKS,
    EVEN,
    StabilityPatchRound,
    SurfaceRectangleRound,
    SurfaceRectangleRoundCZ,
    SurfaceRound,
    SurfaceRoundCZ,
    SurfaceRoundH,
    ToricRound,
    bicycle_round,
    checks_round,
    direct_round,
    memory_program,
)

from . import test_signs

pytestmark = pytest.mark.usefixtures("without_lean")

SI1000 = noise("""
    noise SI1000 (p : ℝ) ⊨ p ≤ 1/5 ≔
      gate₂ ↦ depolarize₂(p) after ; gate₁ ↦ depolarize(p/10) after ; reset ↦ flip(2·p) after ;
      measure ↦ flip(5·p) before ; idle ↦ depolarize(p/10) ; wait ↦ depolarize(2·p)
""")


def trial(q, noise=None, **options):
    return q.trial(unproved=True, **options).circuit(noise)


def errors(circuit, name=lambda d: d):
    """Which errors there are, and how likely."""
    found = {}
    for e in circuit.detector_error_model(flatten_loops=True):
        if e.type == "error":
            targets = e.targets_copy()
            seen = frozenset(name(t.val) for t in targets if t.is_relative_detector_id())
            flips = frozenset(t.val for t in targets if t.is_logical_observable_id())
            assert (seen, flips) not in found
            found[seen, flips] = e.args_copy()[0]
    return found


def yoked_surface_codes(d, rounds, p):
    """One patch in the study of arXiv:2312.04522: this was written before there was a language."""
    code = codes.surface_code(d)
    steps, checks = np.vstack(code.schedule), len(code.hx) + len(code.hz)
    of_x, data = np.arange(checks) < len(code.hx), steps.shape[1]
    ancillas, reference = data + np.arange(checks), data + checks

    def product(kind, qubits):
        return "MPP " + "*".join(f"{kind}{q}" for q in qubits)

    all_checks = stim.Circuit(
        "\n".join(product("X" if x else "Z", np.flatnonzero(row)) for x, row in zip(of_x, steps))
    )
    logical = stim.Circuit(
        "\n".join(
            product(kind, [*np.flatnonzero(row), reference])
            for kind, (row,) in zip("XZ", code.logicals)
        )
    )
    unchanged = stim.Circuit(
        "\n".join(f"DETECTOR rec[-{i}] rec[-{i + checks}]" for i in range(checks, 0, -1))
    )
    one = stim.Circuit()
    one.append("RX", ancillas[of_x])
    one.append("R", ancillas[~of_x])
    one.append("TICK")
    for step in "waiting", 1, "waiting", 2, 3, "waiting", 4, "waiting":
        for check, qubit in np.argwhere(steps == step) if step != "waiting" else ():
            one.append("CX", [ancillas[check], qubit] if of_x[check] else [qubit, ancillas[check]])
        one.append("TICK")
    one.append("MX", ancillas[of_x])
    one.append("M", ancillas[~of_x])
    one += unchanged
    one.append("TICK")
    size = 2 * (checks + 2) + rounds * checks
    end = stim.Circuit(
        f"OBSERVABLE_INCLUDE(0) rec[-2] rec[-{size}]\nOBSERVABLE_INCLUDE(1) rec[-1] rec[-{size - 1}]"
    )
    noisy = SI1000NoiseModel(p).apply(one * rounds)
    return logical + all_checks + noisy + all_checks + unchanged + logical + end


@pytest.mark.parametrize("d, rounds", [(3, 1), (3, 6), (4, 3), (5, 5)])
def test_a_patch_has_the_errors_of_the_paper(d, rounds):
    """The round with CZ and H, as in the paper, has the same errors as one with CX and pauses for this noise."""
    old = errors(yoked_surface_codes(d, rounds, 0.001))
    new = trial(SurfaceRoundCZ(d), SI1000(p=0.001).compile(unproved=True), repeat=rounds)
    assert errors(new) == pytest.approx(old, rel=1e-12)
    assert errors(trial(SurfaceRoundCZ(d), SI1000NoiseModel(0.001), repeat=rounds)) == errors(new)
    assert new.num_detectors == (rounds + 1) * (d**2 - 1) and new.num_observables == 2


@pytest.mark.parametrize("a, b", [(3, 3), (3, 5), (4, 3)])
def test_the_rounds_of_a_rectangle(a, b):
    """With as many rows as columns, it is the round for the square."""
    q = SurfaceRectangleRoundCZ(a, b)
    assert not q.proof._open
    if a == b:
        assert trial(q, repeat=2) == trial(SurfaceRoundCZ(a), repeat=2)
    # CZ and H do what CX does, so only the time steps are others
    one, two = (
        errors(
            trial(
                r(a, b),
                noise(
                    "noise N (p : ℝ) ≔ at round ↦ depolarize(p) ; gate₁, gate₂, reset, measure ↦ nothing"
                )(p=0.01).compile(unproved=True),
                repeat=2,
            )
        )
        for r in (SurfaceRectangleRound, SurfaceRectangleRoundCZ)
    )
    assert one == two


def test_the_round_with_cz_is_a_round():
    for d in (2, 3, 4, 5):
        q = SurfaceRoundCZ(d)
        assert not q.proof._open and not q.proof.again
        assert q.definition.flows == SurfaceRound.definition.flows
    text = str(SurfaceRoundCZ(3).compile(unproved=True).program)
    assert text.count("TICK") == 9 and "CX" not in text and "RX" not in text


def test_how_it_looks():
    q = program("""
        code Pair ⊨ ⟦2, 1⟧, X̄ = XX, Z̄ = ZI ≔ ⟨ZZ⟩
        def Look (q : Pair) : (q : Pair, s : 𝔹) ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ −Z̄(q), S[0](q) ↦ (−1)^s ≔
          a ← |0⟩ ; tick ; CX(q[0], a) ; tick ; CX(q[1], a) ; tick ; s ← M(Z(a)) ; X(q[0]) ; X(q[1]) ; return q, s
    """)
    assert not q.proof._open
    assert (
        str(trial(q))
        == """\
MPP X0*X1*X3 Z0*Z3 Z0*Z1
R 2
TICK
CX 0 2
TICK
CX 1 2
TICK
M 2
X 0 1
DETECTOR(0, 0) rec[-2] rec[-1]
SHIFT_COORDS(0, 1)
TICK
MPP Z0*Z1
DETECTOR(0, 0) rec[-2] rec[-1]
MPP X0*X1*X3
OBSERVABLE_INCLUDE(0) rec[-6] rec[-1]
MPP !Z0*Z3
OBSERVABLE_INCLUDE(1) rec[-6] rec[-1]"""
    )
    # −Z̄ is measured at the end. So without noise no detector and no observable is ever 1, for any number of rounds.
    for repeat in (1, 2, 3):
        circuit = trial(q, repeat=repeat)
        shots = circuit.compile_sampler().sample(50)
        found = circuit.compile_m2d_converter().convert(measurements=shots, append_observables=True)
        assert found.shape == (50, repeat + 1 + 2) and not found.any()


def test_repeated_rounds_are_a_loop():
    circuit = trial(SurfaceRound(3), repeat=100)
    assert str(circuit).count("REPEAT 100 {") == 1 and circuit.num_ticks == 600
    noisy = trial(SurfaceRound(3), SI1000NoiseModel(0.001), repeat=100)
    assert noisy.num_detectors == 808 and "REPEAT" in str(noisy)
    assert not str(noisy).split("\nR")[0].count("(0.0")  # the first measurements are perfect


def test_checks_that_are_products_of_others():
    circuit = trial(ToricRound(3), SI1000NoiseModel(0.001), repeat=2)
    assert circuit.num_detectors == 3 * 18 and circuit.num_observables == 4
    circuit.detector_error_model()


def test_ancillas_that_stay_in_zero():
    """The results are those of ZZ·Z(z), and every round is compared with the round before it, not with older ones."""
    q = program("""
        code Pair ⊨ ⟦2, 1⟧, X̄ = XX, Z̄ = ZI ≔ ⟨ZZ⟩
        code Zero ⊨ ⟦1, 0⟧ ≔ ⟨Z⟩
        def A (q : Pair, z : Zero) : (q : Pair, z : Zero, s : 𝔹) ⊨ S[0](q) ↦ (−1)^s ≔
          CX(q[0], z[0]) ; CX(q[1], z[0]) ; s ← M(Z(z[0])) ; z[0] ← |0⟩ ; return q, z, s
    """)
    assert not q.proof._open
    detectors, records = [], 0
    for op in trial(q, repeat=3).flattened():
        if op.name == "DETECTOR":
            detectors.append([records + t.value for t in op.targets_copy()])
        records += op.num_measurements
    # Record 0 is ZZ and 1 is Z(z). 2, 3 and 4 are the rounds, 5 and 6 are ZZ and Z(z) again.
    assert detectors == [[0, 1, 2], [1, 2, 3], [3, 4], [4, 5], [6]]


def test_noise_once_in_a_round():
    """The noise `at round` is for the qubits that go into the program. No marks are needed."""
    once = noise("""
        noise Once (p : ℝ) ⊨ p ≤ 1/2 ≔ at round ↦ depolarize(p) ; gate₂, reset, measure ↦ nothing
    """)
    circuit = trial(ToricRound(3), once(p=0.01).compile(unproved=True), repeat=4).flattened()
    places = [[t.value for t in op.targets_copy()] for op in circuit if op.name == "DEPOLARIZE1"]
    assert places == [list(range(18))] * 4
    perfect = trial(ToricRound(3), repeat=4).flattened()
    assert circuit.without_noise() == perfect and circuit.num_ticks == perfect.num_ticks
    # without ancillas a round begins with the program
    gates = program("def A (a b : 𝒬) : (a b : 𝒬) ⊨ X(a) ↦ X(a), Z(b) ↦ Z(b) ≔ CX(a, b) ; CX(a, b)")
    noisy = trial(gates, once(p=0.01).compile(unproved=True), repeat=2).flattened()
    names = [op.name for op in noisy if op.name in ("DEPOLARIZE1", "CX", "TICK")]
    assert names == ["DEPOLARIZE1", "CX", "TICK"] * 2


TWICE = program("""
    def Look (q : Surface(3)) : (q : Surface(3), s : 𝔹^8) ⊨ S[i](q) ↦ (−1)^s[i] | i ∈ {0..7} ≔
      for i ∈ {0..7} { s[i] ← M(S[i](q)) } ; return q, s
    def Twice (q : Surface(3)) : (q : Surface(3), s : 𝔹^(2 × 8))
      ⊨ S[i](q) ↦ (−1)^s[r, i] | r ∈ {0..1}, i ∈ {0..7} ≔
      for r ∈ {0..1} { q, s[r] ← Look(q) } ; return q, s
""")


def test_noise_once_in_a_round_of_a_whole_memory():
    """No qubits go in. The data qubits are those of the blocks that the rounds take."""
    once = noise(
        "noise Once (p : ℝ) ⊨ p ≤ 1/2 ≔ at round ↦ depolarize(p) ; gate₂, reset, measure, joint ↦ nothing"
    )
    once = once(p=0.01).compile(unproved=True)
    circuit = trial(memory_program(SurfaceRound)(3, 4), once).flattened()
    places = [[t.value for t in op.targets_copy()] for op in circuit if op.name == "DEPOLARIZE1"]
    assert places == [list(range(9))] * 4
    # without ancillas nothing says where the rounds begin, and noise before the first one is not what the model says
    direct = direct_round(Surface(3))
    assert trial(direct, once, repeat=2).flattened()
    for whole in (memory_program(direct)(4), TWICE):
        with pytest.raises(ValueError, match="nothing says where the rounds of this program begin"):
            trial(whole, once)
    bell = program("def A : (a b : 𝒬) ⊨ 1 ↦ XX(a, b), 1 ↦ ZZ(a, b) ≔ a ← |+⟩ ; b ← |0⟩ ; CX(a, b)")
    with pytest.raises(ValueError, match="no block of a code says which qubits are the data"):
        trial(bell, once)


def test_the_last_results_are_compared_with_the_end():
    """All rounds are one program. A line says that the results of two rounds are equal, so the later ones are compared."""
    text = program("""
        code Pair ⊨ ⟦2, 1⟧, X̄ = XX, Z̄ = ZI ≔ ⟨ZZ⟩
        def A (n : ℕ) (q : Pair) : (q : Pair, s : 𝔹^n)
          ⊨ S[0](q) ↦ (−1)^s[0], 1 ↦ (−1)^(s[r − 1] ⊕ s[r]) | r ∈ {1..n − 1} ≔
          for r ∈ {0..n − 1} { s[r] ← M(S[0](q)) } ; return q, s
    """)
    detectors, records = set(), 0
    for op in trial(text(4)).flattened():
        if op.name == "DETECTOR":
            detectors.add(frozenset(records + t.value for t in op.targets_copy()))
        records += op.num_measurements
    # record 0 is ZZ before the rounds, 1 to 4 are the rounds, and 5 is ZZ after them
    assert detectors == {frozenset({r, r + 1}) for r in range(5)}


def test_lines_about_a_result_as_observables():
    """The sum of the results is known before. It is still what the experiment asks for."""
    q = program("""
        def A : (L : 𝔹, s : 𝔹^2) ⊨ 1 ↦ (−1)^L, 1 ↦ (−1)^(s[0] ⊕ s[1]) ≔
          a ← |0⟩ ; b ← |+⟩ ; m ← M(Z(a)) ; s[0] ← M(Z(b)) ; s[1] ← M(Z(b)) ; return m, s
    """)
    assert (trial(q).num_detectors, trial(q).num_observables) == (2, 0)
    named = q.trial(observables=["L"], unproved=True)
    circuit = named.circuit()
    assert (circuit.num_detectors, circuit.num_observables) == (1, 1)
    assert "The lines about L are tested" in named.text
    with pytest.raises(ValueError, match="A has no result with the name K"):
        q.trial(observables=["K"])


@pytest.mark.filterwarnings("ignore:Qubits have gates")
def test_only_some_checks_have_detectors():
    """The other checks are measured, too. An error that only they notice is not in the error model."""
    noise = SI1000NoiseModel(0.001)
    for q, count in (
        (SurfaceRound(3), 4),
        (ToricRound(3), 9),
        (bicycle_round("[[72,12,6]]", steps=8), 36),
    ):
        both = trial(q, noise, repeat=2, observables="X")
        some = trial(q, noise, repeat=2, observables="X", detectors="X")
        assert (some.num_detectors, some.num_measurements) == (3 * count, both.num_measurements)
        kept = [at[0] < count for _, at in sorted(both.get_detector_coordinates().items())]
        seen = dict[object, float]()
        for (detectors, flips), p in errors(both).items():
            key = frozenset(sum(kept[:d]) for d in detectors if kept[d]), flips
            if any(key):
                seen[key] = p + seen.get(key, 0) - 2 * p * seen.get(key, 0)
        assert errors(some) == pytest.approx(seen)
    assert "Only checks of X are detectors" in SurfaceRound(3).memory(2, "X", detectors="X").text
    with pytest.raises(ValueError, match="detectors='Y': there are 'X', 'Z' and 'XZ'"):
        SurfaceRound(3).trial(detectors="Y")


def test_a_round_that_measures_only_some_checks():
    """The code has three more checks. The perfect measurements know them, but the decoder sees only what the round measures."""
    some = program("""
        def Some (q : Color(3)) : (q : Color(3), s : 𝔹^3)
          ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), S[i](q) ↦ (−1)^s[i] | i ∈ {0..2} ≔
          for i ∈ {0..2} { s[i] ← M(S[i](q)) } ; return q, s
    """)
    noise = NoiseModel(0.001, p_idle=0.001)
    all_, seen = (some.memory(2, unproved=True, detectors=of) for of in ("XZ", range(3)))
    assert [t.circuit().num_detectors for t in (all_, seen)] == [12, 9]
    assert "Only the checks 0 to 2 are detectors" in seen.text
    # these three are the X checks
    alike = some.memory(2, unproved=True, detectors="X")
    assert errors(seen.circuit(noise)) == errors(alike.circuit(noise))
    pair = some.memory(2, unproved=True, detectors=[0, 2])
    assert pair.circuit().num_detectors == 6
    assert "Only the checks 0 and 2 are detectors" in pair.text


def test_some_observables():
    both = trial(SurfaceRound(3), SI1000NoiseModel(0.001), repeat=3)
    x, z = (
        trial(SurfaceRound(3), SI1000NoiseModel(0.001), repeat=3, observables=[i]) for i in (0, 1)
    )
    assert x.num_observables == z.num_observables == 1
    for one, number in ((x, 0), (z, 1)):
        some = dict[object, float]()
        for (seen, flips), p in errors(both).items():
            key = seen, frozenset({0}) if number in flips else frozenset()
            some[key] = p + some.get(key, 0) - 2 * p * some.get(key, 0)
        assert errors(one) == pytest.approx(some)


LINES = {
    # measuring a logical operator, and nothing comes back
    "def A (q : Surface(3)) : (m : 𝔹) ⊨ Z̄(q) ↦ (−1)^m ≔ m ← M(Z̄(q))": (0, 1),
    # nothing goes in
    "def A : (a b : 𝒬) ⊨ 1 ↦ XX(a, b), 1 ↦ ZZ(a, b) ≔ a ← |+⟩ ; b ← |0⟩ ; CX(a, b)": (2, 0),
    # qubits without a code
    "def A (a b : 𝒬) : (a b : 𝒬) ⊨ X(a) ↦ XX(a, b), Z(b) ↦ ZZ(a, b) ≔ CX(a, b)": (0, 2),
    # something certain about results
    "def A : (s t : 𝔹) ⊨ 1 ↦ (−1)^(s ⊕ t) ≔ a ← |+⟩ ; s ← M(Z(a)) ; t ← M(Z(a))": (1, 0),
    # a line that uses a check that goes in
    "def A (q : Surface(2)) : (q : Surface(2)) ⊨ X(q[0])·X(q[1]) ↦ X(q[2])·X(q[3]) ≔ skip": (
        3 + 0,
        1,
    ),
}


@pytest.mark.parametrize("text", LINES)
def test_detectors_and_observables(text):
    q = program(text)
    circuit = trial(q)
    assert not q.proof._open
    assert (circuit.num_detectors, circuit.num_observables) == LINES[text]
    model = circuit.detector_error_model()  # it refuses a detector or an observable that is random
    assert model.num_errors == 0


@pytest.mark.parametrize("name", ["a syndrome", "a ring", "a bit that is calculated"])
def test_checks_with_the_values_of_results(name):
    """The checks at the end are compared with the results that the type names."""
    q = program(test_signs.RIGHT[name])
    for rounds in (1, 3):
        circuit = trial(q, repeat=rounds)
        assert circuit.detector_error_model().num_errors == 0
        assert circuit.num_detectors == rounds * len(q.instances) + len(
            q.cases[0].inputs["q"].code.checks
        ) - (rounds * circuit.num_observables)
    last = trial(program(test_signs.RIGHT["a syndrome"]), repeat=9)
    # an error on a qubit before the perfect measurements at the end: the last results are compared
    assert last[-1].name == "OBSERVABLE_INCLUDE"
    seen = errors(stim.Circuit(f"{last[:-7]}\nX_ERROR(0.1) 1\n{last[-7:]}"))
    assert len(seen) == 1 and all(len(d) == 2 and not flips for d, flips in seen)


def test_a_round_gives_the_same_circuit_with_the_types_of_its_results():
    text = SurfaceRound.text
    old = "q : Surface(d)) : (q : Surface(d), "
    assert old in text
    other = text.replace(old, "q : Surface(d)[?]) : (q : Surface(d)[s], ")
    for rounds in (1, 4):
        circuit = trial(SurfaceRound(3), SI1000NoiseModel(0.001), repeat=rounds)
        assert trial(program(other)(3), SI1000NoiseModel(0.001), repeat=rounds) == circuit


def test_what_a_proof_is_about():
    """The same words on every page."""
    memory = memory_program(SurfaceRound)(3, 2)
    bell = program("def Bell : (a b : 𝒬) ⊨ 1 ↦ Z(a)·Z(b) ≔ a ← |+⟩ ; b ← |0⟩ ; CX(a, b)")
    coin = program(
        "def Same : (m n : 𝔹) ⊨ 1 ↦ (−1)^(m ⊕ n) ≔ a ← |+⟩ ; m ← M(Z(a)) ; n ← M(Z(a)) ; return m, n"
    )
    for q, repeat, words in (
        (SurfaceRound(3), 4, "every number of rounds, ends perfect"),
        (SurfaceRound(3), 1, "one run, ends perfect"),
        (bell, 1, "one run, ends perfect"),
        (memory, 1, "this distance and this number of rounds, ends included"),
        (coin, 1, "the whole program, ends included"),
    ):
        t = q.trial(repeat, unproved=True)
        assert t.covers == words and f"\nabout {words}\n" in t.text
        assert (", between perfect measurements" in t.text) == ("perfect" in words)


@pytest.mark.parametrize("basis", "XZ")
@pytest.mark.parametrize("d, rounds", [(3, 1), (3, 4), (5, 3)])
def test_a_memory_as_one_program(d, rounds, basis):
    """It has the errors of the circuit that is written in Python, also in its first and its last step."""
    noise = SI1000NoiseModel(0.003)
    new = memory_program(SurfaceRound, basis)(d, rounds).trial(unproved=True)
    old = codes.surface_code(d).memory(rounds, basis, common_readout="two steps")
    assert new.circuit().num_ticks == old.num_ticks + 1  # the last step ends, too
    assert new.circuit().num_qubits == old.num_qubits
    # The new order: the checks of the basis in the first round, all checks in every other one, and those at the end.
    half, every = (d * d - 1) // 2, d * d - 1
    here, place = errors(new.circuit(noise)), {}
    for i, (check, round_, kind) in old.get_detector_coordinates().items():
        own = int(check) + (half if kind else 0)
        if round_ == 0:
            place[i] = own % half
        elif round_ == rounds:
            place[i] = half + every * (rounds - 1) + own % half
        else:
            place[i] = int(half + every * (round_ - 1) + own)
    assert sorted(place.values()) == list(range(new.circuit().num_detectors))
    there = errors(noise.apply(old), place.get)
    assert here.keys() == there.keys()
    assert all(here[k] == pytest.approx(there[k], rel=1e-9) for k in here)


def stim_places(circuit, basis, detectors="XZ"):
    """For every detector of a memory of Stim for the rotated surface code: its number in `memory_program`, or None.

    Stim has the check at the row y and the column x where the library has it at the row x and the column y.
    """
    at = circuit.get_detector_coordinates()
    rounds = max(t for _, _, t in at.values())
    of_basis = {(x, y) for x, y, t in at.values() if t == 0}
    every = sorted(
        {(x, y) for x, y, _ in at.values()}, key=lambda c: ((c in of_basis) != (basis == "X"), c)
    )
    some = [c for c in every if c in of_basis]
    shown = some if detectors != "XZ" else every
    order = [
        *((*c, 0) for c in some),
        *((*c, t) for t in range(1, int(rounds)) for c in shown),
        *((*c, rounds) for c in some),
    ]
    number = {place: i for i, place in enumerate(order)}
    return {i: number.get(tuple(place)) for i, place in at.items()}


@pytest.mark.parametrize("basis", "XZ")
@pytest.mark.parametrize("d, rounds", [(3, 4), (4, 3), (5, 2)])
def test_the_memories_of_stim(d, rounds, basis):
    """Each kind of noise has a rate of its own."""
    four = noise("""
        noise Four (a b c e : ℝ) ⊨ a ≤ 1/2, b ≤ 1/2, c ≤ 1/2, e ≤ 1/2 ≔
          gate₂ ↦ depolarize₂(a) after ; gate₁ ↦ depolarize(a) after ; reset ↦ flip(b) after ;
          measure ↦ flip(c) before ; at round ↦ depolarize(e)
    """)
    memory = memory_program(SurfaceRoundH, basis, tick=False, even=d % 2 == 0)
    new = memory(d, rounds).trial(unproved=True)
    old = stim.Circuit.generated(
        f"surface_code:rotated_memory_{basis.lower()}",
        distance=d,
        rounds=rounds,
        after_clifford_depolarization=0.001,
        after_reset_flip_probability=0.002,
        before_measure_flip_probability=0.003,
        before_round_data_depolarization=0.004,
    )
    place = stim_places(old, basis)
    assert sorted(place.values()) == list(range(new.circuit().num_detectors))
    times = new.circuit().get_detector_coordinates()
    assert all(times[place[i]][1] == t for i, (_, _, t) in old.get_detector_coordinates().items())
    here = errors(new.circuit(four(a=0.001, b=0.002, c=0.003, e=0.004).compile(unproved=True)))
    there = errors(old, place.get)
    assert here.keys() == there.keys()
    assert all(here[k] == pytest.approx(there[k], rel=1e-9) for k in here)


def test_a_memory_in_which_the_other_checks_have_no_lines():
    """They are measured, too, but the decoder does not see them."""
    every, some = (
        memory_program(SurfaceRound, "X", detectors=of)(3, 4).trial(unproved=True).circuit()
        for of in ("XZ", "X")
    )
    assert (every.num_detectors, some.num_detectors) == (4 + 3 * 8 + 4, 5 * 4)
    assert every.num_measurements == some.num_measurements
    text = str(memory_program(SurfaceRound, detectors="Z"))
    assert "⊕ s[r, i]) | r ∈ {1..n − 1}, i ∈ {(d² − 1)/2..d² − 2}" in text
    ring = memory_program(bicycle_round("[[72,12,6]]"), "Z", detectors="Z")(2)
    assert ring.trial(unproved=True).circuit().num_detectors == 3 * 36


@pytest.mark.parametrize("detectors, basis", [("XZ", "X"), ("XZ", "Z"), ("Z", "Z")])
@pytest.mark.parametrize("rounds", [1, 2, 4])
def test_the_time_of_a_detector(detectors, basis, rounds):
    """The rounds of a memory that is one program have the numbers of the rounds between perfect measurements. The windows of a
    decoder need them.
    """

    def times(circuit):
        places = circuit.get_detector_coordinates()
        found = [places[i][1] for i in range(len(places))]
        assert found == sorted(found)
        return found

    for round_ in (
        SurfaceRound,
        bicycle_round("[[72,12,6]]"),
        bicycle_round("[[72,12,6]]", gates="CZ"),
    ):
        sizes = (3,) if round_ is SurfaceRound else ()
        whole = memory_program(
            round_, basis, detectors=detectors, apart="start end" * (rounds == 2)
        )
        half = 4 if sizes else 36
        found = times(whole(*sizes, rounds).trial(unproved=True).circuit())
        every = half * len(detectors)
        assert found == [
            *half * [0],
            *(t for t in range(1, rounds) for _ in range(every)),
            *half * [rounds],
        ]
        alone = round_(*sizes).memory(rounds, basis, unproved=True, detectors=detectors).circuit()
        assert {*times(alone)} == {*found}


def test_qubits_that_are_prepared_and_measured_apart():
    """There are two more time steps, and the qubits of the code wait while the ancillas are prepared first and measured last."""
    waits = noise(
        "noise Wait ⊨ independent ≔ idle ↦ {X : 0.01} ; gate₁, gate₂, reset, measure ↦ nothing"
    )
    one, two = (
        memory_program(SurfaceRound, apart=apart)(3, 2).trial(unproved=True)
        for apart in ("", "start end")
    )
    ticks = [t.circuit().num_ticks for t in (one, two)]
    assert ticks[1] == ticks[0] + 2
    every = f"X_ERROR(0.01) {' '.join(map(str, range(9)))}\n"
    layers = [str(t.circuit(waits.compile(unproved=True))).count(every) for t in (one, two)]
    assert layers == [2, 4]


@pytest.mark.parametrize("name", CHECKS)
def test_the_number_of_checks_of_each_kind(name):
    python = str.maketrans({"·": "*", "−": "-", "²": "**2"})
    some = (3, 5, 7) if name == "Color" else range(2, 7)
    for size in product(some, repeat=len(LIBRARY[name].missing)):
        code = LIBRARY[name](*size)
        of_x = [bool(w.x) for w in code.sheet.checks]
        assert of_x == sorted(of_x, reverse=True)
        found = [eval(e.translate(python), dict(code.numbers)) for e in CHECKS[name]]
        if name.startswith("Surface") and not any(s % 2 for s in size):
            found = [math.ceil(found[0]), math.floor(found[1])]  # and the program needs even=True
            if name in EVEN:
                assert found == [eval(e.translate(python), dict(code.numbers)) for e in EVEN[name]]
        assert found == [sum(of_x), len(of_x) - sum(of_x)]


def test_a_memory_of_a_code_without_a_free_size():
    """The numbers of the code are in the type of the block, as in `One(3, 2)`."""
    one = code("""
        code One (a b : ℕ) ⊨ ⟦a·b, 1⟧, CSS ≔
          ⟨(∏ j ∈ {0..b − 1}, X[b·i + j]·X[b·i + b + j]) | i ∈ {0..a − 2},
           Z[b·i + j]·Z[b·i + j + 1] | i ∈ {0..a − 1}, j ∈ {0..b − 2}⟩""")
    given = checks_round(one(3, 2), None)
    for basis, checks in ("X", 2), ("Z", 3):
        memory = memory_program(given, basis)(4)
        found = memory.trial(unproved=True).circuit().num_detectors
        assert found == checks + 3 * 5 + checks and not memory.proof._open
    assert "q : One(3, 2)" in given.text


def test_what_has_no_memory_program():
    for q, why in (
        (SurfaceRound(3), "give SurfaceRound without a size"),
        (bicycle_round("[[72,12,6]]", steps=8), "it has to take one block"),
        (
            StabilityPatchRound,
            "it is not known for every size which checks of StabilityPatch have X",
        ),
    ):
        with pytest.raises(ValueError, match=why):
            memory_program(q)
    with pytest.raises(LanguageError, match=r"\(d² − 1\)/2 is not a whole number"):
        assert memory_program(SurfaceRound)(4, 3).cases
    with pytest.raises(LanguageError, match=r"d²/2 is not a whole number"):
        assert memory_program(SurfaceRound, even=True)(3, 3).cases
    with pytest.raises(ValueError, match="basis='Y': it is 'X' or 'Z'"):
        memory_program(SurfaceRound, "Y")
    with pytest.raises(
        ValueError, match="detectors='Z': it is 'XZ', or 'X' for the checks of the basis"
    ):
        memory_program(SurfaceRound, "X", detectors="Z")
    with pytest.raises(ValueError, match="even=True is for the rounds of the rotated surface code"):
        memory_program(ToricRound, even=True)


def test_what_has_no_trial():
    with pytest.raises(Unproved, match="there is no record"):
        SurfaceRound(3).trial().circuit()
    with pytest.raises(ValueError, match="needs a value for d"):
        SurfaceRound.trial().circuit()
    with pytest.raises(Unproved, match="it needs Z"):
        trial(program("def A (a : 𝒬) : (a : 𝒬) ⊨ X(a) ↦ Z(a) ≔ skip"))
    moves = "def A (a b : 𝒬) : (a b : 𝒬) ⊨ X(a) ↦ X(b) ≔ SWAP(a, b)"
    assert trial(program(moves)).num_observables == 1
    with pytest.raises(ValueError, match="gives back what it gets"):
        trial(program(moves), repeat=2)
    for name in ("an error", "nothing is promised"):  # the second round needs checks that are 1
        q = program(test_signs.RIGHT[name])
        assert trial(q).num_observables
        with pytest.raises(ValueError, match="also checks with the values it needs"):
            trial(q, repeat=2)
    decides = "def A (a : 𝒬) : (a : 𝒬) ⊨ 1 ↦ Z(a) ≔ m ← M(Z(a)) ; if m { X(a) }"
    with pytest.raises(ValueError, match="only for some results"):
        trial(program(decides))
