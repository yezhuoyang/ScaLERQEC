"""T gates, other rotations and feed-forward: exact small circuits, and the 15-to-1 factory of T
states.
"""

import sys

import numpy as np
import pytest

from examples.leakage_factory import closed_form, factory
from scalerqec.auto import logical_error_rate
from scalerqec.decoding import Decoder
from scalerqec.leakage import (
    LeakageExperiment,
    LeakageModel,
    NearCliffordModel,
    NothingToDecode,
    experiment,
    model,
    repump,
)
from scalerqec.QEC.magic import MGDDistillation
from scalerqec.rare import importance, ladder, monte_carlo, splitting, stratified
from scalerqec.rare.strata import Run
from scalerqec.sampling import unpack

from ..test_rare.small import Lookup
from .small import near_clifford_law, rates, scaled


def agrees(result, truth, sigmas=4.0):
    assert abs(result.ler - truth) < sigmas * result.std_err, (result.ler, result.std_err, truth)


# The factory. With T noise alone the answer is known in closed form, and once more from the state
# vector in QEC/magic.py.


@pytest.mark.parametrize("p", [1e-3, 0.01, 0.1])
def test_two_exact_answers_for_the_factory(p):
    accepted, state = MGDDistillation().output(p)
    assert closed_form(p) == pytest.approx(
        (1024 * accepted, 1 - MGDDistillation.fidelity_to_T(state)), rel=1e-6, abs=1e-12
    )


def test_factory_by_plain_sampling():
    p = 0.05
    e = experiment(factory(after_t=f"Z_ERROR({p})" + " {q}"), postselect=range(14))
    assert e.decoder.name == "NothingToDecode" and e.model.sampler.active_qubits == 4
    accepted, error = closed_form(p)
    result = monte_carlo(e, shots=1_000_000, seed=1)
    agrees(result, error)
    assert abs(result.details["kept"] / 1_000_000 - accepted) < 4 * np.sqrt(accepted / 1_000_000)


@pytest.mark.parametrize(
    "method, shots, close",
    [(importance, 1_000_000, 0.03), (stratified, 1_000_000, 0.15), (ladder, 200_000, 0.5)],
)
def test_factory_by_rare_event_methods(method, shots, close):
    """35 p^3 = 3.5e-8 at p = 1e-3: Monte Carlo would need more than 10^10 shots for a precision of
    5 %.

    Samples cannot tell that one or two Z errors never do harm. So the error bars may be much larger
    than the deviation from the exact value.
    """
    e = experiment(factory(after_t="Z_ERROR(0.001) {q}"), postselect=range(14))
    result = method(e, shots=shots, seed=2)
    truth = closed_form(1e-3)[1]
    agrees(result, truth)
    assert result.low <= truth <= result.high and abs(result.ler / truth - 1) < close
    if method is stratified:
        agrees(
            stratified(e, shots=1_000_000, scales=(1.0, 0.1), seed=3).at(0.1),
            closed_form((1 - (1 - 2e-3) ** 0.1) / 2)[1],
        )


def test_what_a_discarded_shot_would_have_given():
    """The sampler gives a shot up at the first alarm.

    `ladder` and `splitting` must know what would have come out, and how many alarms there are.
    """
    text = factory(after_t="Z_ERROR(0.02) {q}", after_cx="LEAKAGE(0.002) {a} {b}")
    e, shots, rng = experiment(text, postselect=range(14)), 20_000, np.random.default_rng(8)
    shot = e.draw(rng, 3 * shots), np.full(shots, 3), rng.integers(0, 2**64, shots, np.uint64)
    wrong, alarms = e.judge(*shot)
    np.testing.assert_array_equal(wrong & (alarms == 0), e.fails(*shot))
    np.testing.assert_array_equal(alarms == 0, e.accepts(*shot))
    np.testing.assert_array_equal(
        alarms, sum(~experiment(text, e.decoder, postselect=(d,)).accepts(*shot) for d in range(14))
    )
    np.testing.assert_array_equal(wrong, experiment(text, e.decoder).fails(*shot))
    assert 0.01 < np.mean(alarms == 0) < 0.05 and 0.4 < wrong[alarms > 0].mean() < 0.55


def test_a_shot_ends_at_the_first_alarm():
    """This makes factories fast. What would come after it is not known."""
    text = "R 0\nT 0\nX_ERROR(1) 0\nM 0\nDETECTOR rec[-1]\nM 0\nDETECTOR rec[-1]"
    assert (NearCliffordModel(text).sample(100)[0] == 3).all()
    assert (NearCliffordModel(text, postselect=[0]).sample(100)[0] == 1).all()


def test_factory_with_leaking_gates_against_clifft():
    """Clifft (online execution): 97 wrong outputs among 194,918 accepted, 97.46 % accepted, with
    LEAKAGE(1.2e-4) on both qubits after every CX.
    """
    e = experiment(
        factory(after_t="Z_ERROR(0.001) {q}", after_cx="LEAKAGE(0.00012) {a} {b}"),
        postselect=range(14),
    )
    sampled, rare = monte_carlo(e, shots=2_000_000, seed=4), stratified(e, shots=400_000, seed=4)
    for result in (sampled, rare):
        assert abs(result.ler - 97 / 194_918) < 4 * np.hypot(result.std_err, np.sqrt(97) / 194_918)
    assert abs(sampled.ler - rare.ler) < 4 * np.hypot(sampled.std_err, rare.std_err)
    assert abs(sampled.details["kept"] / 2_000_000 - 0.9746) < 4 * np.sqrt(0.0254 / 200_000)


def test_factory_with_s_gates_in_both_samplers():
    """S in place of T makes the factory a Clifford circuit, which LeakageSampler can sample as
    well.
    """
    noise = {
        "after_t": "Z_ERROR(0.02) {q}",
        "after_cx": "DEPOLARIZE2(0.002) {a} {b}\nLEAKAGE(0.002) {a} {b}\nLEAKAGE_INTERACTION(0.2, "
        "0.2, 0.2, 0.1) {a} {b} {b} {a}",
    }
    text = factory(t="S {q}", **noise).replace("T 0", "S 0")
    first, second = LeakageModel(text), NearCliffordModel(text)
    assert first.total_rate == pytest.approx(second.total_rate)
    shots, found = 1_000_000, []
    for m in (first, second):
        det, obs = m.sample(shots, 5)
        quiet = ~det.any(axis=1)
        found.append([quiet.sum(), (quiet & obs.any(axis=1)).sum()])
    for a, b in zip(*np.array(found, float)):
        assert abs(a - b) < 4 * np.sqrt(a + b), found


# Small circuits against density matrices.

DECAY = np.zeros((5, 5))  # to 0, 1, leaked from 0, leaked from 1, lost
DECAY[[0, 3, 4], 1] = 0.03, 0.06, 0.01
LOSS, DRIFT = np.zeros((2, 5, 5))
LOSS[4, :2] = 0.04
DRIFT[0, 1], DRIFT[1, 0], DRIFT[3, 1] = 0.1, 0.03, 0.05
START = "R 0 1 2 3 4\n"
CHECKS = "CX 0 3 1 3 1 4 2 4\n"
END = (
    "M 0 1 2\nDETECTOR rec[-5]\nDETECTOR rec[-4]\nDETECTOR rec[-3] rec[-2] rec[-5]\nDETECTOR "
    "rec[-2] rec[-1] rec[-4]\nOBSERVABLE_INCLUDE(0) rec[-1]"
)

CIRCUITS = {
    # A repetition code with small rotations instead of random bit flips.
    "coherent errors": (
        f"{START}R_X(0.15) 0 1 2\nX_ERROR(0.03) 0 1 2\n{CHECKS}M(0.02) 3 4\nR_X(0.1) 0 1 2\n{END}",
        {},
    ),
    # Two qubits in |1> that decay, leak or get lost, and a check of their parity. The two leaked
    # levels read differently.
    "a leak from |1> only": (
        "R 0 1 2\nX 0 1\nDEPOLARIZE1(0.05) 0 1\nLEVEL_TRANSITION[decay] 0 1\nCX 0 2 1 "
        "2\nLEAKAGE(0.02) 0\nM 2\nLEVEL_TRANSITION[back] 0\n"
        "M 0 1\nDETECTOR rec[-3]\nDETECTOR rec[-3] rec[-2] rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]",
        {"transitions": {"decay": DECAY, "back": repump(0.5, 0.2)}, "leaked_one": (0.1, 0.9, 0.5)},
    ),
    # Jumps out of both levels of a qubit in |1> and of one in |+>, with the same probability (loss)
    # and with different ones (drift).
    "jumps out of 0 and 1": (
        "R 0\nRX 1\nX 0\nX_ERROR(0.05) 0\nZ_ERROR(0.05) 1\nLEVEL_TRANSITION[loss] 0 "
        "1\nLEVEL_TRANSITION[drift] 0 1\n"
        "M(0.02) 0\nMX 1\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-2] rec[-1]",
        {"transitions": {"loss": LOSS, "drift": DRIFT}},
    ),
    # The state S|+> from T gates only: the correction by the measured X value is X^m T_DAG X^m T =
    # S^m up to a phase.
    "feed-forward": (
        "R 0 1\nH 0 1\nT 1\nZ_ERROR(0.04) 1\nCX 0 1\nDEPOLARIZE2(0.05) 0 1\nM(0.03) 1\nCX rec[-1] "
        "0\nT_DAG 0\nCX rec[-1] 0\nT 0\nT_DAG 0\nX_ERROR(0.02) 0\nH 0\nM 0\nOBSERVABLE_INCLUDE(0) "
        "rec[-1]",
        {},
    ),
}


def exact_case(name, scale=1.0):
    """The experiment, and the exact answer for a noise scale.

    It changes only errors that a shot has or has not. A jump that is more likely from 1 than from 0
    is no such error: the state changes also if nothing jumps.
    """
    text, options = CIRCUITS[name]
    options = dict(options)
    e = experiment(text, **options)
    text = scaled(text, scale)
    if "loss" in options.get("transitions", ()):
        options["transitions"] = {"loss": 1 - (1 - LOSS) ** scale, "drift": DRIFT}
    if "leaked_one" in options:
        options["leaked_readout"] = options.pop("leaked_one")
    d, k = e.model.num_detectors, e.model.num_observables
    layout = e._events.layout
    bits = np.unpackbits(e.model.reference, bitorder="little")
    reference = sum(
        int(b) << i for i, b in enumerate(np.append(bits[:d], bits[8 * layout.det_bytes :][:k]))
    )
    if not options:
        options["levels"] = 2  # nothing leaks
    return e, rates(near_clifford_law(text, reference, **options), e.decoder)[1]


@pytest.mark.parametrize("name", CIRCUITS)
@pytest.mark.parametrize("method", [monte_carlo, stratified, ladder, splitting])
def test_small_circuits_against_density_matrices(name, method):
    scales = (1.0,) if method is monte_carlo else (1.0, 0.2)
    options = {} if method is monte_carlo else {"scales": scales}
    result = method(
        experiment(CIRCUITS[name][0], **CIRCUITS[name][1]), shots=200_000, seed=6, **options
    )
    for scale in scales:
        truth = exact_case(name, scale)[1]
        assert 1e-3 < truth < 0.3
        agrees(result.at(scale), truth)
        assert result.at(scale).rel_err < 0.1


@pytest.mark.parametrize(
    "name, stay",
    [("jumps out of 0 and 1", True), ("a leak from |1> only", True), ("coherent errors", False)],
)
def test_answers_at_other_scales_tell_of_jumps_that_stay(name, stay):
    """Jumps that are more likely out of 1 than out of 0 do not follow the noise scale.

    At scale 1 this makes no difference.
    """
    text, options = CIRCUITS[name]
    answer = logical_error_rate(text, rel_err=0.1, scales=(1, 0.2), **options)
    assert not any("LEVEL_TRANSITION" in warning for warning in answer.warnings)
    assert (
        any(
            "jumps of LEVEL_TRANSITION" in warning and "as likely as at scale 1" in warning
            for warning in answer.at(0.2).warnings
        )
        == stay
    )


def test_failures_without_any_fault():
    """Rotations fail by themselves with a small probability, which no method may take for 0."""
    text = CIRCUITS["coherent errors"][0]
    quiet = experiment(text.replace("X_ERROR(0.03)", "X_ERROR(0)").replace("M(0.02)", "M"))
    e = experiment(text)
    assert quiet.total_rate == 0
    truth = rates(
        near_clifford_law(
            text.replace("X_ERROR(0.03) 0 1 2", "").replace("M(0.02)", "M"), levels=2
        ),
        e.decoder,
    )[1]
    assert 0 < truth < 0.02
    assert Run(e, 0).known(1).tolist() == []
    seeds = np.arange(2_000_000, dtype=np.uint64)
    seen = e.fails(np.zeros(0, np.uint32), np.zeros(len(seeds), np.uint32), seeds).mean()
    assert abs(seen - truth) < 4 * np.sqrt(truth / len(seeds))
    # At a thousandth of the noise, nothing else is left. The upper limits must know that.
    for method in (stratified, ladder):
        result = method(e, shots=100_000, scales=(1.0, 1e-3), seed=7).at(1e-3)
        assert result.low <= truth <= result.high * 1.01


def test_rare_failures_without_any_fault(monkeypatch):
    """With small rotations, hardly any list shows such a failure, but at low noise nothing else is
    left. The intervals must allow for it.
    """
    text = (
        f"{START}R_X(0.04) 0 1 2\nX_ERROR(0.03) 0 1 2\n{CHECKS}M(0.03) 3 4\nR_X(0.04) 0 1 2\n{END}"
    )
    e = experiment(text)
    truth = rates(
        near_clifford_law(
            text.replace("X_ERROR(0.03) 0 1 2", "").replace("M(0.03)", "M"), levels=2
        ),
        e.decoder,
    )[1]
    assert 1e-4 < truth < 2e-4
    for method in (ladder, splitting):
        results = [
            method(e, shots=20_000, scales=(1.0, 1e-3), seed=seed).at(1e-3) for seed in range(8)
        ]
        assert sum(result.low <= truth <= result.high for result in results) >= 7
    # It is rare that importance sampling then learns rates with which no shot fails. Here it does.
    module, none = (
        sys.modules["scalerqec.rare.importance"],
        (np.zeros(0, np.uint32), np.zeros(0, int), np.zeros(0)),
    )
    draw = module._draw
    monkeypatch.setattr(
        module, "_draw", lambda *given: draw(*given) if len(given[3]) == 1 else none
    )
    with pytest.raises(ValueError, match="no failure among [0-9]+ shots with the learned rates"):
        importance(e, shots=20_000, scales=(1.0, 1e-3))


def test_what_is_known_without_noise():
    assert Run(experiment(factory(after_t="Z_ERROR(0.01) {q}"), postselect=range(14)), 0).known(
        1
    ).tolist() == [0.0]
    # Too many courses to go through: f(0) must then be measured.
    many = (
        "R 0\n"
        + "R_X(0.001) 0\nM 0\n" * 60
        + "X_ERROR(0.01) 0\nM 0\nDETECTOR rec[-1] rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]"
    )
    assert model(many).quiet is None


def test_an_observable_must_have_a_value_without_noise():
    with pytest.raises(
        ValueError,
        match="observable L1 is random even without noise: it is 1 in 1[0-9]% of the shots",
    ):
        experiment(
            "R 0 1\nH 1\nT 1\nH 1\nM 0 1\nOBSERVABLE_INCLUDE(0) rec[-2]\nOBSERVABLE_INCLUDE(1) "
            "rec[-1]"
        )


def test_flips_are_relative_to_the_noiseless_circuit():
    """As in Stim: a raw value of 1 without noise is no flip, an error of probability 1 is one, and
    random detectors are reported as they are.
    """
    text = (
        "R 0 1 2\nX 0\nH 1\nT 2\nM 0 1 2\nDETECTOR rec[-3]\nDETECTOR "
        "rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-3]\nOBSERVABLE_INCLUDE(1) rec[-1]"
    )
    det, obs = NearCliffordModel(text).sample(1000, 1)
    assert not (det & 1).any() and 0.4 < (det >> 1 & 1).mean() < 0.6 and not obs.any()
    det, obs = NearCliffordModel(text.replace("H 1", "H 1\nX_ERROR(1) 0 2")).sample(1000, 1)
    assert (det & 1).all() and (obs == 3).all()
    # A random detector that discards the shot does so when it is 1.
    e = LeakageExperiment(
        text,
        Decoder(
            "M 0 1 0 0\nDETECTOR rec[-4]\nDETECTOR rec[-3]\nOBSERVABLE_INCLUDE(1) rec[-1]",
            Lookup(2, 2, 0),
        ),
        postselect=[1],
    )
    assert (
        e.accepts(
            np.zeros(0, np.uint32), np.zeros(1000, np.uint32), np.arange(1000, dtype=np.uint64)
        )
    ).mean() == pytest.approx(0.5, abs=0.07)


def test_shots_without_a_seed_are_fresh():
    text = "R 0\nX_ERROR(0.5) 0\nM 0\nDETECTOR rec[-1]"
    for m in (LeakageModel(text), NearCliffordModel(text)):
        assert (m.sample(1000)[0] != m.sample(1000)[0]).any() and (
            m.sample(1000, 0)[0] == m.sample(1000, 0)[0]
        ).all()


def test_lost_qubits():
    """A lost qubit is like a leaked one, but its partner gets no errors, a herald does not see it,
    and no reset brings it back.
    """
    lose = np.zeros((5, 5))
    lose[4, :2] = 1
    rest = (
        "LEAKAGE_INTERACTION(1, 0, 0, 0) 0 1\nHERALD_LEAKAGE_EVENT 0\nM 1 0\nR 0\nM 0\n"
        + "\n".join(f"DETECTOR rec[-{k}]" for k in (4, 3, 2, 1))
    )
    for start, seen in (("LEAKAGE(1) 0", [1, 1, 1, 0]), ("LEVEL_TRANSITION[lose] 0", [0, 0, 1, 1])):
        det, _ = model(f"R 0 1\n{start}\n{rest}", {"lose": lose}, leaked_one=1).sample(1000, 1)
        assert (unpack(det, 4) == seen).all(), start


def test_noise_behind_a_brace():
    """An error on the line of a REPEAT is noise, too.

    In the noiseless circuit it would pass for the usual value.
    """
    text = (
        "R 0 1\nREPEAT 1 { X_ERROR(1) 0\nTICK\n} LEVEL_TRANSITION[flip] 0\nT 1\nM 0\nDETECTOR "
        "rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]"
    )
    flip = np.zeros((5, 5))
    det, obs = NearCliffordModel(text, {"flip": flip}).sample(100, 1)
    assert det.all() and obs.all()
    flip[0, 1] = 1  # from 1 to 0
    det, obs = NearCliffordModel(text, {"flip": flip}).sample(100, 1)
    assert not det.any() and not obs.any()


def test_gates_that_are_short_for_several():
    """As in Clifft: a leaked qubit takes only its parts out of a CCZ (what is left is a T on the
    first qubit, or the square root of a CZ) or CH.
    """
    ones = lambda gate, leaked: NearCliffordModel(
        f"RX 0 1 2\nLEAKAGE(1) {leaked}\n{gate}\nMX 0 1 2\nDETECTOR rec[-3]\nDETECTOR "
        "rec[-2]\nDETECTOR rec[-1]"
    ).sample(200_000, 1)[0]
    share = lambda det, qubit: (det >> qubit & 1).mean()
    assert share(ones("CCZ 0 1 2", 0), 1) == share(ones("CCZ 0 1 2", 0), 2) == 0
    assert share(ones("CCZ 0 1 2", 1), 0) == pytest.approx(np.sin(np.pi / 8) ** 2, abs=0.004)
    assert share(ones("CCZ 0 1 2", 2), 0) == pytest.approx(0.25, abs=0.004)


def test_outputs_that_are_1_without_noise():
    """They count as 0, also where a shot is given up early and in the search for f(0)."""
    text = (
        "R 0 1 2 3\nX 0 1\nT 2\nM 0\nDETECTOR rec[-1]\nX_ERROR(0.25) 1 3\nM 1 3\nDETECTOR "
        "rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]"
    )
    e = experiment(text, NothingToDecode(1), postselect=[0])
    assert (
        type(e.model) is NearCliffordModel
        and not (e.model.quiet & e._seen).any()
        and Run(e, 0).known(1).tolist() == [0.0]
    )
    result = monte_carlo(e, shots=100_000, seed=8)
    assert result.details["kept"] == 100_000
    agrees(result, 0.25)


def test_the_decoder_knows_of_transitions_that_make_qubits_leak():
    text = (
        "R 0\nX 0\nLEVEL_TRANSITION[decay] 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]"
    )
    assert experiment(text, transitions={"decay": DECAY}).sees.tolist() == [True]


def test_which_sampler_is_used():
    leaky = (
        "R 0 1\nLEAKAGE(0.1) 0\nLEVEL_TRANSITION[back] 0\nCX 0 1\nM 0 1\nOBSERVABLE_INCLUDE(0) "
        "rec[-1]"
    )
    uneven = repump(0.5, 0.1)
    uneven[0, 2] = 0.4
    assert type(model(leaky, {"back": repump(0.5, 0.1)})) is LeakageModel
    assert type(model(leaky, {"back": uneven})) is NearCliffordModel
    assert (
        type(model(leaky, {"back": repump(0.5, 0.1)}, leaked_one=(0.5, 0.6, 0.5)))
        is NearCliffordModel
    )
    assert type(model(leaky + "\nT 0", {"back": repump(0.5, 0.1)})) is NearCliffordModel


@pytest.mark.parametrize(
    "text, message",
    [
        (
            "R 0 1\nLEAKAGE(0.1) 0\nMPP Z0*Z1\nOBSERVABLE_INCLUDE(0) rec[-1]",
            "line 3: MPP on qubit 0, which may be leaked",
        ),
        (
            "R 0\nLEAKAGE(0.1) 0\nLEVEL_TRANSITION[lost] 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]",
            "line 3: there is no transition with the name lost",
        ),
        ("R 0\nLEAKAGE(1.5) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]", "line 2"),
        (
            "R 0 1\nLEAKAGE(0.1) 0\nX_ERROR(0.1) 1\nT 1\nMPP Z0*Z1\nOBSERVABLE_INCLUDE(0) rec[-1]",
            "line 5: MPP on qubit 0, which may be leaked",
        ),
        (
            "R 0\nLEAKAGE(0.1) 0\nM 0\nOBSERVABLE_INCLUDE(0) Z0",
            "line 4: a Pauli operator in OBSERVABLE_INCLUDE has no value in a single shot",
        ),
        (
            "R 0 1 2\nCCZ 0 1 2\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]",
            "line 2: no Clifford gate resembles CCZ",
        ),
    ],
)
def test_refusals(text, message):
    with pytest.raises(ValueError, match=message.replace("[", r"\[")):
        experiment(text)


@pytest.mark.parametrize(
    "options, message",
    [
        (
            {"transitions": {"return": repump(0.5, 0.1)}},
            "line 3: there is no transition with the name back",
        ),
        ({"transitions": {"back": np.eye(3)}}, r"transitions\['back'\] must be a 5 x 5 matrix"),
        (
            {"transitions": {"back": np.full((5, 5), np.nan)}},
            r"transitions\['back'\] must be a 5 x 5 matrix of probabilities",
        ),
        (
            {"transitions": {"back": np.diag([-0.1, 0, 0, 0, 0])}},
            r"transitions\['back'\] must be a 5 x 5 matrix of probabilities",
        ),
        ({"transitions": {"back": repump(0.7, 0.4)}}, "add up to more than 1"),
        (
            {"transitions": {"back": repump(0.5, 0.1)}, "leaked_one": 1.5},
            "leaked_one must be one probability, or three",
        ),
        (
            {"transitions": {"back": repump(0.5, 0.1)}, "leaked_one": (0.5, 0.5)},
            "leaked_one must be one probability, or three",
        ),
    ],
)
def test_wrong_options(options, message):
    with pytest.raises(ValueError, match=message):
        experiment(
            "R 0\nLEAKAGE(0.1) 0\nLEVEL_TRANSITION[back] 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]",
            **options,
        )


def test_too_many_active_qubits():
    qubits, ring = " ".join(map(str, range(12))), " ".join(f"{i} {(i + 1) % 12}" for i in range(12))
    text = (
        f"R {qubits}\n"
        + f"H {qubits}\nT {qubits}\nCZ {ring}\n" * 2
        + f"H {qubits}\nM {qubits}\nDETECTOR rec[-1]"
    )
    assert model(text).sampler.active_qubits > 3
    with pytest.raises(ValueError, match="more than max_active = 3 active qubits"):
        model(text, max_active=3)


def test_splitting_starts_where_failures_are_most_frequent():
    """At most 1/32 of the random shots are kept and wrong.

    The search for the first noise scale must not go on until it sees more by chance.
    """
    e = experiment(factory(after_t="Z_ERROR(0.02) {q}"), postselect=range(14))
    truth = closed_form(0.02)[1]
    results = [splitting(e, shots=300_000, seed=seed) for seed in range(10)]
    assert (
        sum(r.low <= truth <= r.high for r in results) >= 9
        and max(r.rel_err for r in results) < 0.2
    )
    assert np.mean([r.ler for r in results]) == pytest.approx(truth, rel=0.05)
    assert max(r.details["path"][0] for r in results) < 100
