"""Noise models that report some of their errors, such as erasures, in programs with decisions."""

import warnings

import pytest
import scipy.stats
import stim

from scalerqec import logical_error_rate
from scalerqec.feedback import dynamic, run
from scalerqec.feedback.exact import PathSum
from scalerqec.feedback.fast import Counting
from scalerqec.feedback.program import Used, read
from scalerqec.logicalq import noise
from tests.fair import covers

from .decoded import Likely
from .test_paths import sums


@pytest.fixture(autouse=True)
def without_proofs(monkeypatch, tmp_path):
    monkeypatch.setenv("SCALERQEC_LEAN", "off")
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*(NOT PROVED|not proved)")
        yield


def lossy(p, seen):
    """Depolarizing noise, of which this share is reported."""
    text = """noise A (p s : ℝ) ≔ gate₂(a, b) ↦ {erased : s·p, others : (1 − s)·p/15} after ;
              gate₁ ↦ {erased : s·p, others : (1 − s)·p/3} after ; reset ↦ flip(p/20) after ; measure ↦ nothing"""
    return noise(text)(p=p, s=seen)


def silent(p, seen):
    """The same errors without a report."""
    text = """noise B (p s : ℝ) ≔ gate₂(a, b) ↦ {others : s·p/16 + (1 − s)·p/15} after ;
              gate₁ ↦ {others : s·p/4 + (1 − s)·p/3} after ; reset ↦ flip(p/20) after ; measure ↦ nothing"""
    return noise(text)(p=p, s=seen)


def interval(shots):
    return scipy.stats.binomtest(shots.failed + shots.wrong, shots.shots).proportion_ci()


def test_the_numbers_of_the_results():
    """The report of the gate is between the two results, and a new qubit is there for it."""
    given = "M 0\nCX 0 1\nM 1\nCX rec[-1] 2 rec[-2] 3\nDETECTOR(1) rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]"
    text = read(given, lossy(0.1, 0.5), Used())
    assert (text.results, text.reports, text.controls) == (3, (1,), (0, 2))
    assert [d.results for d in text.detectors] == [(1,)] and text.observables == ((0, (0,)),)
    assert str(text.circuit).splitlines()[-3:] == ["CX rec[-1] 2 rec[-3] 3", "TICK", "R 4"]
    assert "DETECTOR" not in str(text.circuit)


def test_a_result_that_is_no_report():
    class Model:
        def apply(self, circuit, waiting=()):
            return circuit + stim.Circuit("M 7")

    with pytest.raises(ValueError, match="the noise model adds a result that is no report"):
        read("H 0", Model(), Used())


@pytest.mark.parametrize("pieces", [1, 3])
def test_a_program_without_decisions_is_a_circuit(pieces):
    """The decoder sees the same detectors as that of the circuit, the reports included."""
    whole = stim.Circuit.generated("repetition_code:memory", distance=3, rounds=3).flattened()
    lines = [line for line in str(whole).splitlines() if not line.startswith("SHIFT")]
    circuit, model = stim.Circuit("\n".join(lines)), lossy(0.02, 0.8)
    if pieces == 1:

        @dynamic
        def f(c):
            c(circuit)
    else:
        last = lines.index("M 0 2 4")
        turns = [i for i, line in enumerate(lines) if line.startswith("MR")]

        @dynamic
        def f(c):
            bits, begin = [], 0
            for end in (*turns, last):
                plain = [x for x in lines[begin : end + 1] if not x.startswith("DETECTOR")]
                bits += c("\n".join(plain))
                begin = end + 1
            for row in sums(circuit):
                c.detector(*(bits[r] for r in row))
            c.observable(0, bits[-1])

    noisy = model.apply(circuit)
    judge = Counting(f, model).judge(())
    assert sorted(sums(judge.circuit)) == sorted(sums(noisy))
    tags = [op.tag for op in judge.circuit if op.name == "DETECTOR"]
    assert tags.count("herald") == str(noisy).count("[herald]") == 12
    exact = logical_error_rate(circuit, noise=model, seed=1, rel_err=0.02)
    found = logical_error_rate(f, noise=model, seed=1, rel_err=0.02)
    assert abs(found.ler / exact.ler - 1) < 0.1


def test_a_program_that_corrects_itself_needs_no_report():
    """The reports are results that nobody uses then, so the exact rate is that of the same errors without them."""

    @dynamic(most=3)
    def f(c):
        """Two equal qubits with a check that is repeated until it is 0, and a gate that a result controls."""
        c("R 0 1\nH 0\nCX 0 1")
        while c("R 2\nCX 0 2\nCX 1 2\nM 2"):
            c("R 0 1\nH 0\nCX 0 1")
        x, z = c("R 3\nCX 0 2\nMX 0\nCX rec[-1] 3\nM 1")
        c.x(3, when=x)
        c.observable(0, z, c("M 2"))
        c.observable(1, c("M 3"))

    exact, found = PathSum(f, lossy(0.1, 0.6)), Counting(f, lossy(0.1, 0.6))
    assert exact.ler == pytest.approx(PathSum(f, silent(0.1, 0.6)).ler, rel=1e-9)
    assert not found.decodes
    assert covers(interval(found.run(200_000, 1)), exact.ler)


def test_the_best_decoder_with_reports():
    """Three machines give the same rate, and it is lower than without the reports."""

    @dynamic(most=2, then="discard")
    def f(c):
        c("R 0 1 2\nS 0 1 2")
        while c("R 3\nCX 0 3 1 3\nM 3"):
            c("R 0 1 2\nS 0 1 2")
        x = c("S 0 1 2\nM 0 1 2")
        c.syndrome(x[0] ^ x[1], x[1] ^ x[2])
        c.observable(0, x[0])

    rules = "gate₁ ↦ {} after ; gate₂, reset, measure ↦ nothing"
    model, same = (
        noise("noise E ≔ " + rules.format(x))() for x in ("erase(0.2)", "{others : 0.05}")
    )
    exact = PathSum(f, model, Likely)
    assert exact.ler < 0.7 * PathSum(f, same, Likely).ler
    assert covers(interval(Counting(f, model, Likely).run(200_000, 1)), exact.ler)
    assert covers(interval(run(f, 4_000, model, Likely, seed=1)), exact.ler)
