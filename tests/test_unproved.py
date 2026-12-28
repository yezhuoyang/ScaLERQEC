"""What has a specification without a proof runs only with a flag, in every function that takes it, and the result says so."""

import warnings

import pytest

from scalerqec import (
    SD6NoiseModel,
    Test,
    codes,
    compare,
    diagnose,
    dynamic,
    logical_error_rate,
    same_experiment,
    tasks,
    test,
)
from scalerqec.curves import Curves, sweep
from scalerqec.decoder_language import decoder
from scalerqec.inputs import experiment
from scalerqec.language.checked import Checked
from scalerqec.language.lean import Answer
from scalerqec.logicalq import Unproved, code, noise, program
from scalerqec.logicalq._code_proof import CodeProof
from scalerqec.logicalq._noise_proof import NoiseProof
from scalerqec.logicalq._program import Proof
from scalerqec.logicalq._repeat import Repeated
from scalerqec.rare.experiment import Experiment
from scalerqec.specified import DecoderProof
from scalerqec.thresholds import threshold

PAIR = "code Pair ⊨ ⟦2, 1⟧, X̄ = XX, Z̄ = ZI ≔ ⟨ZZ⟩\n"
LOOK = program(
    PAIR
    + """def Look (q : Pair) : (q : Pair, s : 𝔹) ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), S[0](q) ↦ (−1)^s ≔
      a ← |0⟩ ; tick ; CX(q[0], a) ; tick ; CX(q[1], a) ; tick ; s ← M(Z(a)) ; return q, s"""
)
FLIPS = noise(
    "noise Flips (p : ℝ) ⊨ p ≤ 1/2, Pauli ≔ "
    "gate₁ ↦ nothing ; gate₂ ↦ depolarize₂(p) after ; reset ↦ flip(p) after ; measure ↦ flip(p) before"
)
MEMORY = codes.surface_code(3).memory(2)
DECIDES = """
R 0
s = M 0
IF s {
  X 0
}
M 0
OBSERVABLE_INCLUDE(0) rec[-1]
"""
GUESS = decoder(
    "decoder Guess (g : Graph₂, s : Syndrome) ⊨ total ≔ { return (s[0] & 0)·g.weight[0] }"
)
FUNCTIONS = {
    "experiment": experiment,
    "logical_error_rate": lambda source, **more: logical_error_rate(source, seconds=0.3, **more),
    "diagnose": lambda source, **more: diagnose(source, seconds=1, **more),
    "compare": lambda source, **more: compare({"A": source, "B": source}, seconds=1, **more),
    "sweep": lambda source, noise, **more: sweep(
        lambda d, p: source, [3], [0.01], noise=lambda p: noise, seconds=0.3, **more
    ),
    "threshold": lambda source, noise, **more: threshold(
        lambda d, p: source, [3, 5], [0.01, 0.02, 0.03], noise=lambda p: noise, shots=100, **more
    ),
    "same_experiment": lambda source, **more: same_experiment(source, source, **more),
    "Test": lambda source, noise, **more: Test("T", source, noise, **more).measure(seconds=0.3),
    "test": lambda source, noise, decoder=None, **more: test(
        f"test T ≔ Source | Errors{' | Decoder' * (decoder is not None)}",
        Source=source,
        Errors=noise,
        **({} if decoder is None else {"Decoder": decoder}),
        **more,
    ).measure(seconds=0.3),
}
"""Everything that takes programs and noise models. Such a function calls `experiment` or `Plan`"""
UNPROVED = {
    "a program": ((Proof, Repeated), "Look", LOOK.memory(2), dict(noise=SD6NoiseModel(0.01))),
    "a program alone": ((Proof,), "Look", LOOK, dict(noise=SD6NoiseModel(0.01))),
    "a code": ((CodeProof,), "Pair", LOOK.memory(2), dict(noise=SD6NoiseModel(0.01))),
    "a noise model": ((NoiseProof,), "Flips", MEMORY, dict(noise=FLIPS(p=0.01))),
    "the noise of a program": ((NoiseProof,), "Flips", LOOK.memory(2), dict(noise=FLIPS(p=0.01))),
    "a decoder": ((DecoderProof,), "Guess", MEMORY, dict(noise=SD6NoiseModel(0.01), decoder=GUESS)),
}


@pytest.fixture
def accepts(monkeypatch):
    """Lean has accepted everything, except the proofs of these kinds."""

    def patch(*missing):
        good = Answer(True, lean="4.29.1", day="2026-12-27")
        monkeypatch.setenv("SCALERQEC_LEAN", "off")
        monkeypatch.setattr(
            Checked, "answer", property(lambda self: None if isinstance(self, missing) else good)
        )

    return patch


def ran(function, *given, **more):
    """What a user can read after this call: the warnings, the result, and the answer inside it."""
    with warnings.catch_warnings(record=True) as heard:
        warnings.simplefilter("always")
        found = function(*given, **more)
    of = getattr(found, "answer", found)
    if isinstance(found, Experiment):  # what it says when it is used
        found = found.decoder.warnings
    return " ".join([*(str(w.message) for w in heard), str(found), str(getattr(of, "noise", ""))])


EVERY = [
    (name, kind)
    for name in FUNCTIONS
    for kind in UNPROVED
    if (name, kind) != ("same_experiment", "a decoder")  # it decodes nothing
]


@pytest.mark.parametrize("name, kind", EVERY)
def test_it_runs_only_with_the_flag(accepts, name, kind):
    missing, called, source, more = UNPROVED[kind]
    accepts(*missing)
    with pytest.raises(Unproved, match=f"{called}.*there is no record that it was checked"):
        FUNCTIONS[name](source, **more)
    said = ran(FUNCTIONS[name], source, **more, unproved=True)
    assert "NOT PROVED" in said and called in said


@pytest.mark.parametrize("name, kind", EVERY)
def test_what_is_proved_needs_no_flag(accepts, name, kind):
    _, _, source, more = UNPROVED[kind]
    accepts()
    assert "NOT PROVED" not in ran(FUNCTIONS[name], source, **more)


def test_a_program_with_decisions(accepts):
    """Its noise goes the same way."""
    program = dynamic(DECIDES)
    accepts(NoiseProof)
    for function in FUNCTIONS["logical_error_rate"], FUNCTIONS["diagnose"]:
        with pytest.raises(Unproved, match="Flips"):
            function(program, noise=FLIPS(p=0.1))
        assert "NOT PROVED" in ran(function, program, noise=FLIPS(p=0.1), unproved=True)


def test_a_decoder_without_a_proof_is_named_by_every_result(accepts, tmp_path):
    """Once in the text, and as a warning of the object, also if a file keeps the points."""
    accepts(DecoderProof)
    guess, noise = GUESS.compile(unproved=True), SD6NoiseModel(0.01)
    file = tmp_path / "points.json"

    def swept(decoder=guess, **more):
        return sweep(
            lambda d, p: MEMORY, [3], [0.01, 0.02], noise=SD6NoiseModel, decoder=decoder, **more
        )

    found = [
        logical_error_rate(MEMORY, noise=noise, decoder=guess, seconds=0.3),
        diagnose(MEMORY, noise=noise, decoder=guess, seconds=1),
        compare({"A": MEMORY, "B": MEMORY}, noise=noise, decoder=guess, seconds=1),
        swept(seconds=0.3, file=file),
        swept(seconds=0.3, file=file),
        Curves.load(file),
        threshold(
            lambda d, p: MEMORY, [3, 5], [0.01, 0.02], noise=SD6NoiseModel, decoder=guess, shots=99
        ),
    ]
    sentence = "Guess is NOT PROVED. Lean has not checked that the machine code is this program"
    for result in found:
        assert str(result).count("NOT PROVED") == str(result).count(sentence) == 1
    assert len({w for x in found[3:] for w in x.warnings}) == 1
    accepts()  # Lean has accepted it in the meantime. The points in the file are from before
    assert "NOT PROVED" in str(swept(GUESS, file=file))
    assert "NOT PROVED" not in str(swept(GUESS, seconds=0.3))


def test_the_matrices_of_a_code(accepts):
    """They have no place for a remark, so there is a warning."""
    pair = code(PAIR)
    accepts(CodeProof)
    with pytest.raises(Unproved, match="Pair"):
        pair.check_matrices()
    with pytest.warns(UserWarning, match="THE SPECIFICATION OF Pair IS NOT PROVED"):
        assert pair.check_matrices(unproved=True).hz.tolist() == [[1, 1]]
    accepts(Proof)
    assert pair.check_matrices().hx.shape == (0, 2)
    with pytest.raises(Unproved, match="Look"):
        pair.check_matrices(LOOK)
    with pytest.warns(UserWarning, match="THE SPECIFICATION OF Look IS NOT PROVED"):
        assert pair.check_matrices(LOOK, unproved=True).schedule is not None


def test_texts_for_agents_and_for_the_command_line():
    """`tasks` has all functions of both. There, a noise model is one of the package, and nobody can write another one."""
    for text in ("Flips", str(FLIPS.text), "noise(1)"):
        with pytest.raises(ValueError):
            tasks.ler("surface_code(3)", rounds=3, noise=text, p=0.01)
    for text in ("Look", str(LOOK.text), "SurfaceRound(3)"):
        with pytest.raises((ValueError, TypeError)):
            tasks.ler(text, noise="SD6", p=0.01)


def test_the_flag_changes_nothing_else():
    """It is allowed where nothing has a specification."""
    a, b = (
        logical_error_rate(MEMORY, noise=SD6NoiseModel(0.01), seconds=None, rel_err=0.1, **more)
        for more in ({}, {"unproved": True})
    )
    assert (a.ler, a.low, a.high, a.noise, a.warnings) == (
        b.ler,
        b.low,
        b.high,
        b.noise,
        b.warnings,
    )


def test_a_family_of_programs(accepts):
    """`sweep` and `threshold` make the circuit of each program."""
    accepts()
    noisy = SD6NoiseModel(0.01)
    made = LOOK.memory(3).circuit(noisy)
    a, b = (
        sweep(lambda d, p, s=s: s, [3], [0.01], noise=n, seconds=None, rel_err=0.1)
        for s, n in ((LOOK.memory(3), SD6NoiseModel), (made, None))
    )
    assert a.points == b.points
    with pytest.raises(ValueError, match="the family returns a circuit without noise"):
        sweep(lambda d, p: LOOK.memory(3), [3], [0.01])
    # a model with an open number is a function of it
    assert sweep(lambda d, p: LOOK, [3], [0.01], noise=FLIPS, seconds=0.3).points
    with pytest.raises(TypeError, match="not one of a fixed strength: Noise"):
        sweep(lambda d, p: LOOK, [3], [0.01], noise=FLIPS(p=0.01))
