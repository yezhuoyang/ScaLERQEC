"""Certificates against the methods of scalerqec.rare: agreement, and planted errors."""

import json
from fractions import Fraction

import numpy as np
import pytest
import stim

from scalerqec.certify import Certificate, Claim, Contradiction, certify, codes
from scalerqec.certify.__main__ import main
from scalerqec.certify.certificate import STRIP_TEXT, contract_text
from scalerqec.certify.exact import layout_text, table_text
from scalerqec.certify.measured import _ends

UPPER, LOWER = Fraction(869, 10**6), Fraction(371, 10**6)
"""Proved for ``surface()`` and decoders of minimum weight that read one side: see docs/certify.md."""


def surface(p: float = 1e-3, rounds: int = 3) -> stim.Circuit:
    """The memory experiment of the claims in this file."""
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=3,
        rounds=rounds,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )


def certificate(folder, circuit=None, upper=UPPER, lower=LOWER, theorem="floor_strip_bound"):
    """A certificate with the claims that Lean has proved for ``surface()``, or with others."""
    (folder / "circuit.stim").write_text(str(circuit or surface()), encoding="utf8")
    claims = [
        Claim("matching_bound", contract_text(0)[0], None, upper),
        Claim(theorem, STRIP_TEXT, lower),
    ]
    out = Certificate("chain", claims, folder, axioms=["propext"])
    text = json.dumps(out.summary())
    (folder / "summary.json").write_text(text, encoding="utf8")
    return out


class Forgetful:
    """PyMatching, except that it ignores the answer if exactly two detectors fire."""

    def __init__(self, model: stim.DetectorErrorModel):
        import pymatching

        self.inner = pymatching.Matching.from_detector_error_model(model)

    def decode_batch(self, shots: np.ndarray) -> np.ndarray:
        """No flip for all syndromes with two events."""
        out = self.inner.decode_batch(shots)
        out[np.asarray(shots).sum(1) == 2] = 0
        return out


class TestAgreement:
    def test_all_methods_lie_between_the_ends(self, tmp_path):
        out = certificate(tmp_path).cross_check(seconds=6)
        assert out.consistent and all(r.inside for r in out.rows)
        assert {"ladder", "min_weight", "stratified", "splitting"} <= {r.method for r in out.rows}
        text = str(out)
        parts = ["PROVED", "TESTED", "ASSUMED", "VERDICT: consistent"]
        places = [text.index(part) for part in parts]
        assert places == sorted(places)
        assert STRIP_TEXT in text and "floor_strip_bound" in text

    def test_plain_data(self, tmp_path):
        out = certificate(tmp_path).cross_check(seconds=2, methods=["min_weight"])
        data = json.loads(json.dumps(out.summary()))
        assert data["consistent"] is True
        assert Fraction(data["proved"]["upper"]["value"]) == UPPER
        assert data["tested"]["methods"][0]["method"] == "min_weight"

    def test_a_floor_for_one_side_needs_a_decoder_that_reads_one_side(self, tmp_path):
        base = certificate(tmp_path)
        options = {"seconds": 2, "methods": ["ladder"]}
        assert base.cross_check("pymatching", **options).lower.value == LOWER
        assert base.cross_check("bposd", **options).lower is None

    def test_the_weights_of_the_certificate(self, tmp_path):
        base = certificate(tmp_path)
        (tmp_path / "weights.stim").write_text(str(surface(1e-2)), encoding="utf8")
        assert base.cross_check(seconds=2, methods=["ladder"]).consistent

    def test_a_method_that_cannot_say_anything(self, tmp_path):
        with pytest.raises(ValueError, match="no method gave a result.*sectors"):
            certificate(tmp_path).cross_check(seconds=1, methods=["sectors"])

    def test_the_circuit_is_remembered(self, tmp_path):
        base = certificate(tmp_path)
        assert Certificate.load(tmp_path).circuit == "circuit.stim"
        base.circuit = "Weaker1.stim"
        (tmp_path / "summary.json").write_text(json.dumps(base.summary()), encoding="utf8")
        assert Certificate.load(tmp_path).circuit == "Weaker1.stim"


class TestPlantedErrors:
    """Each of them must be found, and it must not be possible to overlook it."""

    def test_a_circuit_with_other_noise(self, tmp_path):
        with pytest.raises(Contradiction, match="above the upper end") as caught:
            certificate(tmp_path, surface(1.5e-3)).cross_check(seconds=4)
        assert all(r.z > 0 and not r.inside for r in caught.value.result.rows)
        assert not caught.value.result.consistent

    def test_a_bound_that_is_too_small(self, tmp_path):
        with pytest.raises(Contradiction, match="above the upper end"):
            certificate(tmp_path, upper=UPPER / 2, lower=LOWER / 2).cross_check(seconds=4)

    def test_a_floor_that_is_too_large(self, tmp_path):
        with pytest.raises(Contradiction, match="below the lower end"):
            certificate(tmp_path, lower=UPPER * Fraction(99, 100)).cross_check(seconds=4)

    def test_a_decoder_that_breaks_the_contract(self, tmp_path):
        base = certificate(tmp_path)
        with pytest.raises(Contradiction, match="try guard=True"):
            base.cross_check(Forgetful, seconds=4)
        assert base.cross_check(Forgetful, guard=True, seconds=4).consistent

    def test_an_exact_rate_of_another_table(self, tmp_path):
        circuit = codes.capacity(*codes_of_three_bits(), 0.01)
        (tmp_path / "circuit.stim").write_text(str(circuit), encoding="utf8")
        (tmp_path / "layout.txt").write_text(layout_text([0, 1], [], [], []), encoding="utf8")
        answers = np.array([[0], [1], [0], [0]], dtype=np.uint8)  # bit 0 is the observable
        (tmp_path / "decoder.table").write_text(table_text(answers), encoding="utf8")
        rate = Fraction(3 * 99 + 1, 10**6)
        claim = Claim("decoder_rate", "The decoder in decoder.table", rate, rate)
        base = Certificate("exact", [claim], tmp_path, axioms=[])
        assert base.cross_check(methods=["exact"]).consistent
        (tmp_path / "decoder.table").write_text(table_text(1 - answers), encoding="utf8")
        with pytest.raises(Contradiction):
            base.cross_check(methods=["exact"])

    def test_the_exit_code(self, tmp_path, capsys):
        certificate(tmp_path)
        assert main(["check", str(tmp_path), "--seconds", "3"]) == 0
        assert "VERDICT: consistent" in capsys.readouterr().out
        certificate(tmp_path, surface(2e-3))
        assert main(["check", str(tmp_path), "--seconds", "3"]) == 1
        assert "CONTRADICTION" in capsys.readouterr().err


def codes_of_three_bits():
    """The repetition code with three bits: check matrices, and one bit as the logical operator."""
    checks = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.uint8)
    return np.zeros((0, 3), dtype=np.uint8), checks, np.array([[1, 0, 0]], dtype=np.uint8)


class TestWithLean:
    def test_a_surface_code(self, library, tmp_path):
        base = certify(surface(), route="chain", shots=100, seed=1, directory=tmp_path)
        base.floor()
        out = base.cross_check(seconds=6)
        assert out.consistent and out.lower.theorem == "floor_strip_bound"
        assert (out.lower.value, out.upper.value) == base.interval(strip=True)

    def test_the_exact_route(self, library, tmp_path):
        base = certify(surface(rounds=1), "bposd", route="exact", directory=tmp_path)
        out = base.cross_check(seconds=6)
        assert out.consistent and out.lower.theorem == out.upper.theorem == "decoder_rate"
        assert "exact" in {r.method for r in out.rows}


def test_answers_that_break_the_contract_have_their_own_ends(tmp_path):
    """BP+OSD can have a lower rate than every decoder of minimum weight."""
    own, others = Fraction(764922, 10**9), Fraction(769922, 10**9)
    claims = [
        Claim("decoder_rate", "The decoder in decoder.table", own - Fraction(1, 10**9), own),
        Claim("matching_rate", contract_text(0)[0], others, others),
    ]
    base = Certificate("exact", claims, tmp_path, axioms=["propext"])
    lower, upper = _ends(base, listed=True, seen=set())
    assert (lower.theorem, upper.theorem) == ("decoder_rate", "decoder_rate")
    lower, upper = _ends(base, listed=False, seen=set())
    assert lower.theorem == upper.theorem == "matching_rate" and lower.needs == "contract"
