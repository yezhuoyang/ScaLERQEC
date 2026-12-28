"""Every result says which event its logical error rate is the probability of."""

import json

import pytest
import stim

from scalerqec import (
    Answer,
    Comparison,
    Curves,
    Diagnosis,
    compare,
    decoders,
    diagnose,
    dynamic,
    logical_error_rate,
    sweep,
)
from scalerqec.event import event, together
from scalerqec.inputs import experiment
from scalerqec.logicalq import Iceberg, code, noise, program

ONE = "L ≠ c: the observable L0 is not what the decoder answers, c"
REP3 = code("code Rep3 ⊨ ⟦3, 1, 1⟧, X̄ = XXX, Z̄ = ZII ≔ ⟨ZZI, IZZ⟩")
WAIT = program(
    """
    def Wait (q : Rep3) : (q : Rep3, d : 𝔹^2)
      ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), 1 ↦ (−1)^d[i] | i ∈ {0..1} ≔
      for i ∈ {0..1} { d[i] ← M(S[i](q)) } ;
      return q, d
    """,
    Rep3=REP3,
)
FLIP = noise(
    "noise Flip (p : ℝ) ⊨ p ≤ 1/2, independent, local, Pauli, at round = p ≔ at round ↦ {X : p} ; joint ↦ nothing"
)


def flips(*observables: int) -> stim.Circuit:
    """Each of these observables flips by itself."""
    lines = [
        f"X_ERROR(0.01) {i}\nM {i}\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE({i}) rec[-1]"
        for i in observables
    ]
    return stim.Circuit("\n".join(lines))


def surface(d: int, p: float = 0.005) -> stim.Circuit:
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=d, rounds=2, after_clifford_depolarization=p
    )


@pytest.mark.parametrize(
    "said, words",
    [
        (event(1), ONE),
        (
            event(2),
            "L ≠ c: at least one of the 2 observables L0, L1 is not what the decoder answers, c",
        ),
        (
            event(12),
            "L ≠ c: at least one of the 12 observables L0 to L11 is not what the decoder answers, c",
        ),
        (
            event([0, 1, 3, 4, 5]),
            "L ≠ c: at least one of the 5 observables out of L0 to L5 is not what the decoder answers, c",
        ),
        (event(), "L ≠ c: an observable L at the end is not what the decoder answers, c"),
        (event(1, silent=True), f"{ONE}. No answer counts, too"),
        (event([], decides=True), "the program itself says so"),
        (event(1, decides=True), f"the program itself says so, or {ONE}"),
        (
            event(1, decoder=False),
            "L ≠ ℓ: the observable L0 is not what it is without noise, ℓ",
        ),
    ],
)
def test_the_words(said, words):
    assert said == words


def test_the_observables_that_count():
    """Those that discard a shot are not among them."""
    circuit = flips(*range(3))
    assert "3 observables L0, L1, L2 " in experiment(circuit).event
    assert "2 observables out of L0, L2 " in experiment(circuit, postselect="L1").event
    assert "the observable L2 " in experiment(circuit, postselect=["L0", "L1"]).event


def test_a_program_with_a_specification():
    """The lines are in the order of the observables of the circuit."""
    both = "X̄(q) ↦ X̄(q)", "Z̄(q) ↦ Z̄(q)"
    assert WAIT.trial().lines == both
    assert WAIT.trial(observables=[1, 0]).lines == both[::-1]
    alone = WAIT.trial(observables="Z", detectors=())
    assert alone.lines == both[1:]
    answer = logical_error_rate(alone, noise=FLIP(p=0.1))
    assert answer.event == (
        "L ≠ c: the sign of the line Z̄(q) ↦ Z̄(q) is not what the decoder answers, c"
    )
    # X errors flip Z̄, and not X̄
    model = WAIT.trial().circuit(FLIP(p=0.1)).detector_error_model()
    flipped = {
        x.val
        for e in model.flattened()
        if e.type == "error"
        for x in e.targets_copy()
        if x.is_logical_observable_id()
    }
    assert [both[i] for i in flipped] == ["Z̄(q) ↦ Z̄(q)"]


def test_many_logical_qubits():
    four = Iceberg(4)
    wait = program(
        """
        def Wait (q : Four) : (q : Four, d : 𝔹^2)
          ⊨ X̄[i](q) ↦ X̄[i](q) | i ∈ {0..3}, Z̄[i](q) ↦ Z̄[i](q) | i ∈ {0..3}, 1 ↦ (−1)^d[j] | j ∈ {0..1} ≔
          for j ∈ {0..1} { d[j] ← M(S[j](q)) } ;
          return q, d
        """,
        Four=four,
    )
    found = wait.trial(observables="Z")
    assert found.lines == tuple(f"Z̄[{i}](q) ↦ Z̄[{i}](q)" for i in range(4))
    made = experiment(wait, noise=FLIP(p=0.001), unproved=True)
    assert made.event == (
        "L ≠ c: the sign of at least one of the 8 lines X̄[0](q) ↦ X̄[0](q) to Z̄[3](q) ↦ Z̄[3](q) is not "
        "what the decoder answers, c"
    )


def test_a_decoder_that_can_be_without_an_answer():
    circuit = surface(3)
    assert experiment(circuit, decoder="bposd").event == ONE
    assert experiment(circuit, decoder=decoders.union_find()).event == event(1, silent=True)
    assert experiment(circuit, decoder=decoders.bp_osd(osd=None)).event == event(1, silent=True)


def test_programs_with_decisions():
    @dynamic
    def both(c):
        c("R 0 1\nX_ERROR(0.1) 0 1")
        c.fail(c("M 0"))
        c.observable(0, c("M 1"))

    @dynamic
    def alone(c):
        c.fail(c("R 0\nX_ERROR(0.1) 0\nM 0"))

    assert logical_error_rate(both).event == event(1, decides=True, decoder=False)
    assert logical_error_rate(alone).event == "the program itself says so"


def test_every_result_shows_it_and_keeps_it_in_its_file(tmp_path):
    line = f"event: {ONE}"
    answer = logical_error_rate(surface(3), seconds=2)
    found = diagnose(surface(3), seconds=3, seed=1)
    curves = sweep(surface, [3, 5], [0.01], seconds=1)
    designs = compare({"a": surface(3), "b": surface(3, 0.01)}, seconds=3, seed=1)
    for some, kind in (
        (answer, Answer),
        (found, Diagnosis),
        (curves, Curves),
        (designs, Comparison),
    ):
        assert str(some).count(line) == 1
        again = kind.load(some.save(tmp_path / f"{kind.__name__}.json"))
        assert str(again).count(line) == 1
    page = found.save(tmp_path / "page.html").read_text(encoding="utf-8")
    assert json.dumps(ONE, ensure_ascii=False) in page or json.dumps(ONE) in page


def test_a_file_without_it(tmp_path):
    """The files of older versions do not have it."""
    for some, old in (
        (logical_error_rate(surface(3), seconds=2), lambda x: x.pop("event")),
        (
            sweep(surface, [3, 5], [0.01], seconds=1),
            lambda x: [x.pop("event"), *(p.pop("event") for p in x["points"])],
        ),
    ):
        path = some.save(tmp_path / "old.json")
        data = json.loads(path.read_text(encoding="utf-8"))
        old(data)
        path.write_text(json.dumps(data), encoding="utf-8")
        assert "event" not in str(type(some).load(path))


def test_results_with_different_observables():
    assert together([event(2), event(8)]) == event()
    assert together([event(2), event(2), ""]) == event(2)
    assert together([event(1, silent=True), event(2)]) == event(silent=True)
    assert together([event(1, decides=True), event(1)]) == event(decides=True)
    assert together([]) == ""
