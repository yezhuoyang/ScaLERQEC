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
from .test_noise_proof import HARD, SI1000, given

pytestmark = pytest.mark.skipif(LEAN is None, reason="needs Lean and the compiled rules")


@pytest.fixture(autouse=True)
def folder(monkeypatch, tmp_path):
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path / "proofs"))
    return tmp_path


def refused(texts, folder, most=6):
    """The names of the texts that Lean refuses."""
    return check(texts, folder, most, ("NoiseProof", "NoiseText", "NoiseLoops"), "Noise.Checked")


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
    assert len(texts) == 7 and refused(texts, folder) == {"wrong"}


def test_the_promises_of_all_models(folder):
    """They are right. If one is a bit too good, Lean refuses the proof and accepts the example against it."""
    texts = {name: noise(text).proof.lean for name, text in NOISES.items() if name not in HARD}
    wrong = {
        "each": changed(SI1000, "each ≤ 5·p", "each ≤ 4.99·p"),
        "each in one step": changed(NOISES["SD6"], "p ≤ 3/4", "p ≤ 4/5"),
        "the range": changed(NOISES["Phenomenological"], "q ≤ 1,", "q ≤ 1.01,"),
        "each with tables": changed(NOISES["Calibrated"], "each ≤ 1/20", "each ≤ 1/21"),
        "each with w": changed(NOISES["SID"], "each ≤ w·p", "each ≤ p"),
        "ideal": changed(NOISES["Phenomenological"], "ideal if p = 0 ∧ q = 0", "ideal if p = 0"),
        "each in two rules": changed(NOISES["Uniform"], "each ≤ 2·p", "each ≤ 1.9·p"),
    }
    for name, model in wrong.items():
        texts[name] = model.proof.lean
        texts[f"example: {name}"] = model.proof.counterexample.lean
        # with p = 0 there is no error, so this shows nothing
    spoilt = wrong["each"].proof.counterexample.lean
    texts["no example"] = spoilt.replace('("p", 1/', '("p", 0/')
    assert texts["no example"] != spoilt
    table = texts["SI1000"]
    assert table.count('("wait", "2·p")') == 1
    texts["another table"] = table.replace('("wait", "2·p")', '("wait", "p")')
    assert refused(texts, folder) == {*wrong, "no example", "another table"}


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
    for name in "SI1000", "SID", "Phenomenological", "Biased", "Calibrated", "Uniform":
        model, circuits = given(name)
        a, b, c = (x.flattened()[:12] for x in circuits[:3])
        if model.definition.parameters[0].type.name == "ℝ":
            model = noise(NOISES[name])(**{k: v for k, v in model.numbers.items() if k == "data"})
        made = model.on(a + tick + (b + tick + c) * 50)
        assert made.parts[-1].times == 50 or made.parts[-2].times in (49, 50)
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
    assert refused(texts, folder, most=12) == wrong
