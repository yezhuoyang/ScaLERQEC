"""What an experiment sees: the table of a circuit with noise, against Stim, and its proof in Lean."""

from __future__ import annotations

import random

import pytest
import stim

from scalerqec.language import check_all
from scalerqec.language.expressions import Number
from scalerqec.logicalq import noise
from scalerqec.logicalq._lean import RULES
from scalerqec.logicalq._noise_outcomes import Fault, Outcomes, Share
from scalerqec.logicalq._noise_rules import number

from .noises import NOISES

EVERY_LINE = """
R 0 1 2 3 4
TICK
H 0
SQRT_X_DAG 3
CXSWAP 1 2
TICK
SPP X0*Y1 Z3
SPP_DAG Z0
TICK
SPP Z0
TICK
SPP_DAG X0*Y1 Z3
CXSWAP 2 1
TICK
SQRT_X 3
H 0
TICK
MR 0 1
MPP !Z1*Z2 Z3*Z4
TICK
CX rec[-1] 3
CZ 4 rec[-2]
DETECTOR(1, 2) rec[-1]
DETECTOR rec[-2] rec[-3]
SHIFT_COORDS(0, 1)
TICK
M 3 4 2
DETECTOR rec[-3] rec[-2]
OBSERVABLE_INCLUDE(1) rec[-1]
OBSERVABLE_INCLUDE(0) rec[-1] rec[-2]
"""
"""Every kind of line. The gates before the first measurement cancel, so all results are certain without noise."""


EVERY_CHANNEL = """
    noise Every (p q : ℝ) ⊨ p ≤ 1/10, q ≤ 1/10, independent, local, each ≤ 4·p + 2·q, Pauli ≔
      gate₂(a, b) ↦ {Z(a) : q, Y(a)·X(b) : p, others : p/20} after ; SPP ↦ depolarize(q) before ;
      gate₁ ↦ {Y : p, Z : q} after ; reset ↦ flip(2·p) after ; joint ↦ wrong(q) ;
      measure ↦ flip(p) before, wrong(q) ; idle ↦ {Z : q} ; wait ↦ depolarize(p)"""
"""Many kinds of channels: with one Pauli operator and with several, and wrong results."""
PAIRS = """
R 0 1 2 3
TICK
MXX 0 1 2 3
TICK
MPP X0*X1 Z2*Z3
TICK
MZZ 0 1
TICK
MXX 0 1
TICK
MPP X0*X1 X2*X3
TICK
M 0
DETECTOR rec[-2] rec[-8]
DETECTOR rec[-3] rec[-4]
DETECTOR rec[-7] rec[-9]
DETECTOR rec[-6]
OBSERVABLE_INCLUDE(0) rec[-5]
"""
"""Only parity measurements, and only outputs that are certain without noise."""
MODELS = {**NOISES, "Every": EVERY_CHANNEL}


def surface(d: int, rounds: int) -> stim.Circuit:
    return stim.Circuit.generated("surface_code:rotated_memory_z", distance=d, rounds=rounds)


def same_law(
    outcomes: Outcomes, dem: stim.DetectorErrorModel, scope: dict[str, float], near: float
) -> None:
    """Both laws have the same mean of ``(-1)^(some outputs)``, for many sets of outputs. All of these fix a law."""
    detectors, values = outcomes.of.without.num_detectors, random.Random(3)
    size = detectors + outcomes.of.without.num_observables
    errors = []
    for error in dem.flattened():
        if error.type == "error":
            ids = [t.val + detectors * t.is_logical_observable_id() for t in error.targets_copy()]
            errors.append((sum(1 << i for i in ids), error.args_copy()[0]))
    rows = [[(v, float(number(s.of, scope)) / s.parts) for v, s in r.sets] for r in outcomes.rows]
    for some in [1 << i for i in range(size)] + [values.getrandbits(size) for _ in range(300)]:
        ours = theirs = 1.0
        for row in rows:
            ours *= 1 - 2 * sum(p for v, p in row if (v & some).bit_count() % 2)
        for v, p in errors:
            theirs *= 1 - 2 * p * ((v & some).bit_count() % 2)
        assert ours == pytest.approx(theirs, abs=near), bin(some)


@pytest.mark.parametrize(
    ("name", "circuit"),
    [
        ("SI1000", surface(3, 3)),
        ("SD6", surface(3, 3)),
        ("EM3", stim.Circuit(PAIRS)),
        ("Every", stim.Circuit(EVERY_LINE)),
    ],
)
def test_the_table_is_that_of_stim(name, circuit):
    """Stim's error model says the same as the rows. It is another program, and it calculates in another way."""
    values, near = {"p": 0.01}, 1e-12
    if (
        name == "Every"
    ):  # Stim takes disjoint errors as independent, which is wrong by about p²; the smallest rate is p/20
        values, near = {"p": 1e-5, "q": 2e-5}, 1e-7
    made = noise(MODELS[name])(**values).on(circuit)
    outcomes = made.outcomes
    assert not outcomes.why and not outcomes.random
    dem = made.circuit.detector_error_model(approximate_disjoint_errors=True)
    same_law(outcomes, dem, values, near)


def test_a_table_is_printed():
    made = noise(NOISES["SI1000"]).on(
        stim.Circuit("R 0\nTICK\nH 0\nH 0\nTICK\nM 0\nDETECTOR rec[-1]")
    )
    outcomes = made.outcomes
    assert (
        str(outcomes.spec) == "1 detector of a circuit on 1 qubit ⊨ law = 4 rows of SI1000 (p : ℝ)"
    )
    assert str(outcomes.table).splitlines() == [
        "X_ERROR 0       2·p: D0",
        "DEPOLARIZE1 0   (p/10)/3 each: nothing, D0 (×2)",
        "DEPOLARIZE1 0   (p/10)/3 each: D0 (×2), nothing",
        "X_ERROR 0       5·p: D0",
    ]
    assert str(Share(Number(2), 15)) == "2/15"


@pytest.mark.parametrize(
    ("circuit", "why"),
    [
        ("R 0\nTICK\nMX 0\nDETECTOR rec[-1]", "random without noise"),
        ("R 0\nTICK\nM !0\nDETECTOR rec[-1]", "the other way round"),
        ("R 0\nTICK\nM 0\nOBSERVABLE_INCLUDE(0) Z0", "an observable with Pauli operators"),
        ("R 0\nTICK\nCX sweep[0] 0\nTICK\nM 0\nDETECTOR rec[-1]", "sweep bits"),
        ("R 0 1\nTICK\nSPP !X0*X1\nTICK\nM 0", "a rotation by a product with a sign"),
    ],
)
def test_what_has_no_table_yet(circuit, why):
    """It says so, and the noise itself is still proved."""
    made = noise(NOISES["SD6"]).on(stim.Circuit(circuit))
    assert why in made.outcomes.proof.gap
    assert why in str(made.outcomes)
    assert "✓" not in str(made.outcomes)
    assert not made.proof.gap


def wrong_rows() -> dict[str, list[Fault]]:
    """Changes of the table of EVERY_LINE that make it wrong."""
    rows = noise(EVERY_CHANNEL).on(stim.Circuit(EVERY_LINE)).outcomes.rows
    k = next(k for k, r in enumerate(rows) if len(r.sets) > 2)
    (v, p), *others = rows[k].sets
    changed = {
        "another set": ((v ^ 1, p), *others),
        "another rate": ((v, Share(p.of, p.parts + 1)), *others),
        "one error is missing": tuple(others),
    }
    return {
        **{
            why: [*rows[:k], rows[k]._replace(sets=s), *rows[k + 1 :]] for why, s in changed.items()
        },
        "one row is missing": [*rows[:k], *rows[k + 1 :]],
        "one row too many": [*rows, rows[k]],
    }


@pytest.mark.skipif(RULES.find() is None, reason="Lean is not here")
def test_lean_proves_the_law_and_refuses_wrong_tables(monkeypatch, tmp_path):
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path))
    every = noise(EVERY_CHANNEL).on(stim.Circuit(EVERY_LINE)).outcomes
    good = [
        every,
        noise(NOISES["EM3"]).on(stim.Circuit(PAIRS)).outcomes,
        noise(NOISES["SI1000"]).on(surface(3, 3)).outcomes,
    ]
    wrong = {}
    for why, rows in wrong_rows().items():
        outcomes = noise(EVERY_CHANNEL).on(stim.Circuit(EVERY_LINE)).outcomes
        outcomes.rows[:] = rows
        wrong[why] = str(outcomes.proof.lean)
    wrong["no place for all outputs"] = str(every.proof.lean).replace("(w := 5)", "(w := 4)")
    # Python would not even ask about these: a result is random, and a qubit is random at the start
    for basis in "X", "Y":
        circuit = stim.Circuit(f"M{basis} 0\nDETECTOR rec[-1]")
        wrong[f"random result in {basis}"] = str(
            noise(NOISES["SD6"]).on(circuit).outcomes.proof.lean
        )
    check_all([o.proof for o in good])
    assert all(str(o.proof.status).startswith("✓ proved for every p") for o in good)
    answers = RULES.ask_all([(text, 3) for text in wrong.values()])
    found = {
        why: (a.good, a.ran, "isTable" in a.text and "is false" in a.text)
        for why, a in zip(wrong, answers)
        if a
    }
    assert found == dict.fromkeys(wrong, (False, True, True))
