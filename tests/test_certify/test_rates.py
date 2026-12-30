"""Both ends of a rate from records, claims about them, and the table of faults."""

import importlib.util
import json
import pickle
import re
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pymatching
import pytest
import stim

import scalerqec
from scalerqec import certify, codes, decoders, decoding
from scalerqec.certified import CertifiedMatching
from scalerqec.certify import Contradiction, Unsupported, _decoders
from scalerqec.certify import _lean as lean
from scalerqec.certify import _rates as rates
from scalerqec.certify.__main__ import main
from scalerqec.certify._model import read_circuit

from .circuits import strip_of


def surface(d=3, p=1e-3):
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=d,
        rounds=d,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )


@pytest.fixture(autouse=True)
def no_lean(monkeypatch):
    """Nothing here may ask Lean."""
    monkeypatch.setattr(lean, "library", lambda *a: pytest.fail("Lean was asked"))


NAMES = {
    "circuit": "one block q",
    "input": "|0̄⟩",
    "noise": "N(1/1000)",
    "operator": "Z̄(q)",
    "basis": "Z checks",
}
MORE = dict(about=NAMES, imports=["LerProof.Spec"], day="2000-01-01")


def found(sign, value, results="", silent=None):
    """What nobody has proved, for this test only. With ``results``, the last line is about them. ``silent`` says whether c = ⊥ belongs
    to the event."""
    steps = [
        lean.Step("program", "T ← noise ; s := ∂T"),
        lean.Step("H-weaken", f"ℙ[c ≠ L(T)] {sign} {value}", "the table"),
    ]
    if results:
        silent = sign == "≥" if silent is None else silent
        event = ("c = ⊥ ∨ " if silent else "c ≠ ⊥ ∧ ") + results
        steps.append(lean.Step("H-born", f"ℙ[{event}] {sign} {value}", "Born's rule"))
    return lean.Proved(Fraction(value), tuple(steps), 1.0)


@pytest.fixture
def records(monkeypatch, tmp_path):
    """Records of ends that nobody has proved, for this test only."""
    file = tmp_path / "records.json"
    monkeypatch.setattr(rates, "RECORDS", file)
    for sign, value, class_ in (
        ("≥", "4/10000", "every"),
        ("≥", "6/10000", "one basis"),
        ("≤", "8/10000", "matching"),
        ("≤", "8/10000", "matching on one basis"),
    ):
        rates.record(surface(), "d3", sign, class_, found(sign, value), file=file, **MORE)
    yield file
    rates._records.cache_clear()


def test_a_record_is_for_one_circuit(records):
    r = rates.error_rate(surface())
    assert r.upper.value == Fraction(8, 10000) and r.upper.source == "record"
    assert r.upper.status == "proved" and r.upper.decoders == "matching"
    # `matching` may refuse to answer: the upper end is about shots with an answer
    assert f"ℙ[c ≠ ⊥ ∧ {r.differs}] ≤ 8.000e-4" in str(r)
    assert f"ℙ[c = ⊥ ∨ {r.differs}] ≥ 4.000e-4" in str(r)
    # the larger lower end is only for decoders that get one basis
    assert r.lower.value == Fraction(4, 10000) and r.lower.decoders == "every"
    assert {e.decoders for e in r.ends} == {*rates.CLASSES} - {*rates.BLOSSOM}
    other = rates.error_rate(surface(p=1.01e-3))
    assert other.upper is None and other.lower is None and other.ends == ()
    # the same circuit in other words
    text = str(surface().flattened())
    assert rates.error_rate(text).upper == r.upper


def with_change(circuit, change):
    """The flattened circuit after ``change(name, targets)`` for each instruction: the new targets, and
    what stands after it."""
    out = stim.Circuit()
    for ins in circuit.flattened():
        name, targets, more = change(ins.name, ins.targets_copy())
        out.append(name, targets, ins.gate_args_copy())
        out += stim.Circuit(more)
    return out


def one_prepared(name, targets):
    first = name == "R" and targets[0].value == 1 and len(targets) > 1
    return name, targets, "X 1 8 15" if first else ""


def one_result_inverted(name, targets):
    if name == "M":
        targets = [stim.target_inv(t.value) if t.value == 1 else t for t in targets]
    return name, targets, ""


@pytest.mark.parametrize(
    ("change", "value"), [(one_prepared, 1), (one_result_inverted, 1), ("S_DAG", 0)]
)
def test_the_names_are_for_one_circuit(records, change, value):
    """These errors move as in the recorded circuit, but it is another one."""
    circuit = surface()
    if change == "S_DAG":  # the record is for the circuit with S
        data = "1 3 5 8 10 12 15 17 19"
        circuit = with_change(circuit, lambda n, t: (n, t, f"S {data}" if n == "R" else ""))
        for sign, value_, class_ in (("≤", "8/10000", "matching"), ("≥", "4/10000", "every")):
            found_ = found(sign, value_)
            rates.record(circuit, "S", sign, class_, found_, file=records, **MORE)
        assert "|0̄⟩" in str(rates.error_rate(circuit).summary())
        other = stim.Circuit(str(circuit).replace("S 1 ", "S_DAG 1\nS "))
    else:
        other = with_change(circuit, change)
    assert other != circuit
    r, recorded = (rates.error_rate(x, at_most="8/10000") for x in (other, circuit))
    assert r.claim == recorded.claim == "proved" and r.upper.value == recorded.upper.value
    assert r.lower.value == recorded.lower.value
    assert r.differs.endswith(f" ⊕ c ≠ {value}") and recorded.differs.endswith("≠ 0")
    said = f"{r}{r.summary()}{r.derivation()}"
    assert all(name not in said for name in (NAMES["input"], NAMES["noise"], *NAMES.values()))
    assert "{|0…0⟩}" in r.upper.statement and "Its errors move as those of" in r.about["circuit"]


RESULTS = "m[1] ⊕ m[3] ⊕ m[5] ⊕ c ≠ 0"
"""What the observable of ``surface()`` is made of."""


def with_born(file, circuit, results, sign="≤", class_="matching"):
    end = found(sign, "7/10000", results)
    rates.record(circuit, "d3", sign, class_, end, file=file, **MORE)


def test_borns_rule_is_the_last_line(monkeypatch, tmp_path):
    """Then the event is the one in the theorem, and Pauli frames are no assumption."""
    file = tmp_path / "records.json"
    monkeypatch.setattr(rates, "RECORDS", file)
    circuit = surface()
    with_born(file, circuit, RESULTS)
    with_born(file, circuit, RESULTS, "≥", "every")
    r = rates.error_rate(circuit)
    assert r.differs == RESULTS and r.upper.event == f"c ≠ ⊥ ∧ {RESULTS}"
    assert f"ℙ[c ≠ ⊥ ∧ {RESULTS}] ≤ 7.000e-4" in str(r) and f"∨ {RESULTS}] ≥ 7.000e-4" in str(r)
    assert r.derivation().endswith(
        f"   2 H-born    ℙ[c ≠ ⊥ ∧ {RESULTS}] ≤ 7/10000\n                 because: line 1; Born's rule"
    )
    assert r.about["L(T)"] == "1 if the errors flip Z̄(q), and 0 if not"
    assert r.assumed == ("the noise model describes the device",)
    assert "line by line" in r.tested[0] and "x" not in r.about
    # one end without it is enough
    with_born(file, circuit, "", "≥", "one basis")
    r = rates.error_rate(circuit)
    assert r.assumed == (rates.FRAMES,) and r.about["L(T)"].endswith(f"means {RESULTS}")
    # another circuit with the same errors: the line is about the results of the recorded one
    other = with_change(circuit, one_prepared)
    r = rates.error_rate(other)
    assert [s.rule for s in r.upper.steps] == ["program", "H-weaken"]
    assert r.upper.value == Fraction(7, 10000) and r.upper.event.endswith("m[5] ⊕ c ≠ 1")
    assert r.assumed == (rates.FRAMES,) and "H-born" not in r.derivation()
    rates._records.cache_clear()


def test_the_reason_why_the_results_have_no_names(monkeypatch, tmp_path):
    file = tmp_path / "records.json"
    monkeypatch.setattr(rates, "RECORDS", file)
    circuit = with_change(surface(), one_prepared)
    with_born(file, circuit, "x ⊕ c ≠ 0")
    r = rates.error_rate(circuit)
    says = "is compared with a run without noise, because the circuit has X. So x ⊕ c ≠ 0 means "
    row = f"{says}{RESULTS.replace('≠ 0', '≠ 1')}"
    assert str(r).splitlines()[:2] == [
        "ℙ[c ≠ ⊥ ∧ x ⊕ c ≠ 0] ≤ 7.000e-4   proved, for matching",
        f"x {row}",
    ]
    assert r.about["x"] == f"the logical value. It {row}" and r.assumed == (rates.DEVICE,)
    rates._records.cache_clear()


def test_the_names_do_not_depend_on_the_writing():
    circuit = surface()
    text = str(circuit.flattened()).replace("TICK\n", "").replace("H 2 ", "H 2\nH ")
    assert rates.text_of(stim.Circuit(text)) == rates.text_of(circuit)
    for old, new in (("H 2\n", "H 2\nZ 2\n"), ("rec[-1]", "rec[-2]"), ("(0.001)", "(0.002)")):
        assert old in text
        assert rates.text_of(stim.Circuit(text.replace(old, new, 1))) != rates.text_of(circuit)


def test_a_theorem_about_another_graph_is_not_used(records):
    """The program and the detectors of one basis come from the graph."""
    data = json.loads(records.read_text(encoding="utf8"))
    (entry,) = data["circuits"].values()
    entry["graph"] = "another"
    records.write_text(json.dumps(data), encoding="utf8")
    rates._records.cache_clear()
    r = rates.error_rate(surface(), "matching on one basis")
    assert r.upper is None and [e.decoders for e in r.ends] == ["every"]


@pytest.mark.parametrize("what", ["DETECTOR", "OBSERVABLE_INCLUDE(0)"])
def test_a_random_value_has_no_rate(what):
    with pytest.raises(Unsupported, match="non-deterministic"):
        rates.error_rate(stim.Circuit(f"H 0\nM 0\n{what} rec[-1]"))


@pytest.mark.parametrize(
    ("circuit", "event"),
    [
        ("M 4 7\nOBSERVABLE_INCLUDE(0) rec[-1] rec[-2]", "m[4] ⊕ m[7] ⊕ c ≠ 0"),
        ("X 1\nM 1\nOBSERVABLE_INCLUDE(0) rec[-1]", "m[1] ⊕ c ≠ 1"),
        ("RX 1\nMR 0\nMX 1\nOBSERVABLE_INCLUDE(0) rec[-1]", "m[1] ⊕ c ≠ 0"),
        # not the last result of the qubit, and a product
        ("M 1\nM 1\nOBSERVABLE_INCLUDE(0) rec[-2]", "r[0] ⊕ c ≠ 0"),
        ("MPP Z1*Z2 Z3\nM 1\nOBSERVABLE_INCLUDE(0) rec[-2] rec[-1]", "r[1] ⊕ r[2] ⊕ c ≠ 0"),
        (
            "M 0 1\nOBSERVABLE_INCLUDE(1) rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]",
            "m[0] ⊕ c[0] ≠ 0 ∨ m[1] ⊕ c[1] ≠ 0",
        ),
    ],
)
def test_the_event_is_written_out(circuit, event):
    found, names = rates._differs(stim.Circuit(circuit))
    assert found == event
    assert ("measured in X" in names) == ("MX" in circuit)
    assert ("result number" in names) == ("r[" in event)


ONLY = "it can hold only if the decoder has no answer with probability"


@pytest.mark.parametrize(
    ("claim", "answer", "why"),
    [
        (dict(at_most="8/10000"), "proved", ""),
        (dict(at_most="7/10000"), "open", "the best proved upper end is 8.000e-4"),
        # the lower end counts no answer, too, so it does not refute this
        (dict(at_most="3/10000"), "open", f"{ONLY} 1.000e-4 or more, by the lower end"),
        (dict(at_least="4/10000"), "proved", ""),
        (dict(at_least="5/10000"), "open", "the best proved lower end is 4.000e-4"),
        (dict(at_least="9/10000"), "open", f"{ONLY} 1.000e-4 or more, by the upper end"),
        (dict(at_least="4/10000", at_most="9/10000"), "proved", ""),
        (
            dict(at_least="5/10000", at_most="9/10000"),
            "open",
            "the best proved lower end is 4.000e-4",
        ),
        ({}, "open", "there is no claim"),
    ],
)
def test_claims(records, claim, answer, why):
    r = rates.error_rate(surface(), decoders.matching(), **claim)
    assert (r.claim, r.why) == (answer, why)


MODEL = surface().detector_error_model(decompose_errors=True)


@pytest.mark.parametrize(
    "decoder",
    [
        decoders.union_find(),
        "bposd",
        "correlated",
        "pymatching",
        # a name proves nothing
        "certified",
        SimpleNamespace(name="Matching"),
        pymatching.Matching(MODEL),
        CertifiedMatching(surface(p=0.01).detector_error_model(decompose_errors=True)),
        SimpleNamespace(name="matching"),
        type("Matching", (), {})(),
        decoders.matching,
    ],
    ids=range(11),
)
def test_a_decoder_without_a_proof_has_no_upper_end(records, decoder):
    r = rates.error_rate(surface(), decoder, at_most="1/100")
    assert r.upper is None and r.claim == "open"
    assert "no derivation starts from a proof about the program of this decoder" in r.why
    # the lower end is about every decoder
    assert r.lower.decoders == "every"
    assert rates.error_rate(surface(), decoder, at_most="1/10000").claim == "refuted"


def test_the_names_are_those_of_logical_error_rate(records):
    # its detectors say of which basis they are, which separate_xz has to know
    noisy = scalerqec.SD6NoiseModel(1e-3).apply(codes.surface_code(3).memory(2))
    for name in decoding.NAMES:
        assert rates.error_rate(surface(), name).lower and decoding.Decoder(noisy, name).name
    for f in (rates.error_rate, scalerqec.logical_error_rate):
        for name in ("Matching", "matching_on_one_basis"):
            with pytest.raises(ValueError, match=f'unknown decoder "{name}": the names are'):
                f(surface(), name) if f is rates.error_rate else f(surface(), decoder=name)
    # the objects behind the two names with an upper end
    for name, one in (("matching", False), ("matching on one basis", True)):
        made = decoders.matching(one_basis=one)
        assert rates.error_rate(surface(), made).upper == rates.error_rate(surface(), name).upper
        assert decoding.Decoder(surface(), name).specified is decoders.matching()


def in_two_ways(name):
    """The decoder, and the same if it gets only the detectors of one basis. Whether its proof was checked is another question."""
    if name == "matching":
        return name, f"{name} on one basis"
    return tuple(decoders.blossom(x).compile(unproved=True) for x in (False, True))


@pytest.mark.parametrize("decoder", ["matching", "blossom"])
@pytest.mark.parametrize("name", ["SD6-d3", "surgery-ZZ-d3", "surgery-a-d3"])
def test_a_decoder_on_one_basis_gets_the_detectors_of_the_theorem(script, name, decoder):
    circuit = script.circuits()[name]
    keep = strip_of(circuit).detectors
    whole, one = (decoding.Decoder(circuit, x) for x in in_two_ways(decoder))
    assert one.name == f"{whole.name} on one basis"
    seen = np.unpackbits(one._decoder.seen, bitorder="little", count=circuit.num_detectors)
    assert np.flatnonzero(seen).tolist() == keep
    shots, _ = circuit.compile_detector_sampler(seed=1).sample(5000, separate_observables=True)
    masked = shots & (seen > 0)
    packed = [np.packbits(x, axis=1, bitorder="little") for x in (shots, masked)]
    assert not np.array_equal(*packed)
    np.testing.assert_array_equal(one(packed[0]), whole(packed[1]))
    assert one._decoder.replay(shots[:20]) == whole._decoder.replay(masked[:20])


@pytest.fixture
def one_event(records):
    """Ends for `blossom`, too, which nobody has proved."""
    for class_ in rates.BLOSSOM:
        end = found("≤", "9/10000", RESULTS, silent=True)
        rates.record(surface(), "d3", "≤", class_, end, file=records, **MORE)


@pytest.mark.parametrize(
    ("claim", "answer", "why"),
    [
        (dict(at_least="4/10000", at_most="9/10000"), "proved", ""),
        (dict(at_most="8/10000"), "open", "the best proved upper end is 9.000e-4"),
        # each end refutes a claim that it excludes
        (dict(at_most="3/10000"), "refuted", ""),
        (dict(at_least="10/10000"), "refuted", ""),
        (dict(at_least="5/10000"), "open", "the best proved lower end is 4.000e-4"),
    ],
)
def test_both_ends_of_blossom_are_about_one_event(one_event, claim, answer, why):
    r = rates.error_rate(surface(), "blossom", **claim)
    assert (r.claim, r.why) == (answer, why)
    assert r.lower.event == r.upper.event == f"c = ⊥ ∨ {RESULTS}"
    assert r.upper.statement.endswith("∥ c ← blossom(∂T)")


def test_which_program_is_blossom(one_event, monkeypatch):
    """The one with this text, whatever its name is."""
    text = decoders.blossom().program
    for one, name in enumerate(rates.BLOSSOM):
        ends = rates.error_rate(surface(), name)
        assert ends.upper.decoders == name and ends.lower.decoders == ("every", "one basis")[one]
        made = decoders.blossom(one_basis=bool(one))
        assert rates.error_rate(surface(), made).upper == ends.upper
        assert pickle.loads(pickle.dumps(made)).one_basis == made.one_basis
    assert rates.error_rate(surface(), decoders.decoder(text)).upper
    other = decoders.decoder(text.replace("return out", "return out ⊕ 1"))
    assert other.name == "Blossom" and not rates.error_rate(surface(), other).upper
    # a record for another program, or for another graph, says nothing about this one
    monkeypatch.setattr(rates, "_words_of", lambda model, most, scale: "another program")
    r = rates.error_rate(surface(), "blossom")
    assert r.upper is None and r.lower and rates.error_rate(surface()).upper


def test_blossom_with_many_detectors(records, monkeypatch, tmp_path):
    """The errors for which it may have no answer are bounded only if it gets the detectors of one basis."""
    monkeypatch.setattr(rates, "_measure", lambda circuit: (1e-4, 0.9e-4, 1.1e-4))
    monkeypatch.setattr(lean, "require", lambda: None)
    r = rates.error_rate(surface(5), "blossom", at_most="1/100", check=True, directory=tmp_path)
    assert (r.claim, r.upper) == ("open", None)
    assert "here are 120: `blossom on one basis` has an upper end, and blossom(most=120)" in r.why


def test_blossom_with_another_limit_is_another_decoder(one_event):
    """An end for 64 detectors says nothing about the program for 256, and its name has the number."""
    made = decoders.blossom(one_basis=True, most=256)
    assert rates._classes(made) == ("blossom(most=256) on one basis", "one basis", "every")
    fine = decoders.blossom(most=96, scale=128)
    assert rates._classes(fine) == ("blossom(most=96,scale=128)", "every")
    assert rates._classes(decoders.blossom(scale=9))[0] == "blossom(scale=9)"
    assert rates._classes(decoders.blossom(most=64, scale=64))[0] == "blossom"
    assert rates.error_rate(surface(), made).upper is None
    names = ("blossom", "blossom(most=256)", "blossom(scale=9)", "blossom(most=256,scale=9)")
    assert len({rates._program_of(surface(), x) for x in names}) == 4
    with pytest.raises(ValueError, match="has the options most and scale"):
        _decoders.options("blossom(least=3)")


def test_a_record_for_another_limit(records):
    name = "blossom(most=256) on one basis"
    end = found("≤", "9/10000", RESULTS, silent=True)
    rates.record(surface(), "d3", "≤", name, end, file=records, **MORE)
    r = rates.error_rate(surface(), decoders.blossom(one_basis=True, most=256))
    assert r.upper.decoders == name and f"proved, for {name}" in str(r)
    assert "∥ c ← blossom(most=256)(∂T on " in r.upper.statement
    assert rates.error_rate(surface(), "blossom on one basis").upper is None


def test_a_larger_limit_is_named_if_it_helps():
    """Where more errors happen than the program has room for."""
    model = surface(5, p=0.02).detector_error_model(decompose_errors=True)
    few = [_decoders.proved_decoder(x, model).few for x in ("blossom", "blossom(most=120)")]
    assert few == [32, 0]
    assert _decoders.rare(Fraction(40), 33) == 1 and _decoders.rare(Fraction(40), 129) < 1e-9
    enough = _decoders.helps(64, Fraction(40), Fraction(1, 1000))
    before, after = (_decoders.rare(Fraction(40), m // 2 + 1) for m in (enough - 2, enough))
    assert 64 < enough < 256 and after <= Fraction(1, 100_000) < before
    assert _decoders.helps(64, Fraction(500), Fraction(1, 1000)) is None


def test_one_basis_has_the_closest_ends(records):
    r = rates.error_rate(surface(), "matching on one basis", at_least="6/10000", at_most="8/10000")
    assert r.claim == "proved" and r.lower.decoders == "one basis"
    assert r.upper.decoders == "matching on one basis"


@pytest.mark.parametrize(("d", "p"), [(3, 0.1), (5, 0.03)])
def test_the_other_basis_does_not_change_an_answer(d, p):
    """This is not proved, so the two ends of `matching` with all detectors are about other classes."""
    circuit = surface(d, p)
    decoder = scalerqec.Decoder(
        circuit.detector_error_model(decompose_errors=True), decoders.matching()
    )
    shots = circuit.compile_detector_sampler(seed=5).sample(5000)
    keep = strip_of(circuit).detectors
    assert 0 < len(keep) < shots.shape[1]
    part = np.zeros_like(shots)
    part[:, keep] = shots[:, keep]
    whole, only = (decoder(np.packbits(x, axis=1, bitorder="little")) for x in (shots, part))
    assert (whole == only).all()


def measured(file, value, low, high):
    """Put a measured rate into the only record."""
    data = json.loads(file.read_text(encoding="utf8"))
    (entry,) = data["circuits"].values()
    entry["measured"] = dict(value=value, low=low, high=high)
    file.write_text(json.dumps(data), encoding="utf8")
    rates._records.cache_clear()


def test_ends_that_exclude_each_other_stop_the_program(records):
    rates.record(surface(), "d3", "≥", "one basis", found("≥", "9/10000"), file=records, **MORE)
    with pytest.raises(Contradiction, match="lower end 9.000e-4 is above the upper end 8.000e-4"):
        # the end is not for this decoder, but the theorem would be false all the same
        rates.error_rate(surface(), "pymatching")


def test_the_measured_rate_has_to_fit(records):
    measured(records, 7.7e-4, 7.5e-4, 7.9e-4)
    assert rates.error_rate(surface()).measured == (7.7e-4, 7.5e-4, 7.9e-4)
    measured(records, 9e-4, 8.5e-4, 9.5e-4)
    with pytest.raises(
        Contradiction, match="upper end 8.000e-4 is below the measured rate 9.000e-04"
    ):
        rates.error_rate(surface())
    measured(records, 5e-4, 4.5e-4, 5.5e-4)
    with pytest.raises(Contradiction, match="lower end 6.000e-4 is above the measured rate"):
        rates.error_rate(surface())


@pytest.mark.usefixtures("only_searches")
def test_a_search_is_compared_before_lean_starts(records, monkeypatch, tmp_path):
    """The records have the upper end 8e-4, and this lower end is above it."""
    monkeypatch.setattr(rates, "_measure", lambda circuit: (7.7e-4, 7.5e-4, 7.9e-4))
    monkeypatch.setattr(
        "scalerqec.certify._walks.best_walks",
        lambda circuit: SimpleNamespace(bound=Fraction(1, 1000)),
    )
    monkeypatch.setattr(
        "scalerqec.certify._walks.prove_walks", lambda *a: pytest.fail("Lean was asked")
    )
    options = dict(at_least="7/10000", check=True, directory=tmp_path, tell=lambda m: None)
    with pytest.raises(Contradiction, match="lower end 1.000e-3 is above the upper end 8.000e-4"):
        rates.error_rate(surface(), "matching on one basis", **options)


def test_one_question_at_a_time(records):
    both = surface()
    both.append("OBSERVABLE_INCLUDE", [stim.target_rec(-i) for i in (1, 2, 3)], 1)
    r = rates.error_rate(both, at_most="1/1000")
    assert (r.claim, r.upper) == ("open", None) and "observable=0 to 1" in r.why
    assert rates.error_rate(both, at_most="1/1000", observable=0).claim == "proved"
    # another question about the same circuit has no record
    assert rates.error_rate(both, observable=1).ends == ()
    assert rates.one_observable(both, 1).num_observables == 1
    with pytest.raises(ValueError, match="none has the number 2"):
        rates.error_rate(both, observable=2)


@pytest.mark.usefixtures("only_searches")
def test_no_end_was_found(monkeypatch, tmp_path):
    """The search does not know this graph. The answer says so, and there is no number."""
    monkeypatch.setattr(rates, "_measure", lambda circuit: (1e-5, 0.9e-5, 1.1e-5))
    circuit = stim.Circuit.generated(
        "repetition_code:memory", distance=3, rounds=3, before_round_data_depolarization=1e-3
    )
    options = dict(at_least="1/1000000000", check=True, directory=tmp_path, tell=lambda m: None)
    r = rates.error_rate(circuit, "matching on one basis", **options)
    assert (r.claim, r.lower, r.ends) == ("open", None, ())
    assert "no lower end was found" in r.why


def test_the_records_of_the_package():
    """If this fails, a Lean file has changed: run verified/rates/records.py again."""
    data = json.loads(rates.RECORDS.read_text(encoding="utf8"))
    ends = [e for c in data["circuits"].values() for e in c["ends"]]
    rules = {tuple(e["imports"]): "" for e in ends}
    for modules in rules:
        rules[modules] = lean.rules_of(modules)
    last = {
        "matching": ("H-promise", "ℙ[c ≠ ⊥ ∧ c ≠ L(T)] ≤ "),
        "blossom": ("H-promise", "ℙ[c = ⊥ ∨ c ≠ L(T)] ≤ "),
    }
    lower = ("H-noise", "ℙ[c = ⊥ ∨ c ≠ L(T)] ≥ ")
    for e in ends:
        assert e["rules"] == rules[tuple(e["imports"])]
        decoder = e["decoders"].split()[0]
        assert (e["sign"] == "≤") == (decoder in last)
        # an end is the last line of a derivation, and there is no end without one
        *_, (rule, formula, *_), (born, results, *_) = e["steps"]
        assert born == rates.BORN, "the pages say that each end is about the results"
        value = results.rpartition(" ")[2]
        by, says = last.get(decoder, lower)
        assert (rule, formula) == (by, says + value)
        above, _, below = value.partition("/")
        ten, _, zeros = (below or "1").partition("^")  # 26429/10^13
        assert Fraction(int(above), int(ten) ** int(zeros or 1)) == Fraction(e["value"])


def test_the_cross_check_lies_between_the_ends():
    """It is no premise of a theorem. For small codes every pattern of the detectors is decoded."""
    exact = 0
    for c in json.loads(rates.RECORDS.read_text(encoding="utf8"))["circuits"].values():
        lower = [Fraction(e["value"]) for e in c["ends"] if e["sign"] == "≥"]
        upper = [Fraction(e["value"]) for e in c["ends"] if e["sign"] == "≤"]
        m = c["measured"]
        assert m["low"] <= m["value"] <= m["high"] and m["none"] == 0 < m["of"]
        assert upper and max(lower, default=0) < m["value"]
        # the measured one has the weights of `matching`
        assert m["value"] < min(
            Fraction(e["value"]) for e in c["ends"] if e["decoders"] in (rates.PROGRAM, rates.GIVEN)
        )
        if lower and m["low"] == m["high"]:
            exact += 1
    assert exact >= 5


@pytest.fixture(scope="module")
def script():
    """The script that makes the records and the tables."""
    path = Path(__file__).parents[2] / "verified/rates/records.py"
    if not path.exists():
        pytest.skip("this copy does not have the script")
    pytest.importorskip("numba", reason='it makes new proofs, which needs the extra "proofs"')
    spec = importlib.util.spec_from_file_location("rate_records", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_each_record_belongs_to_the_circuit_with_its_name(script):
    circuits = script.circuits()
    kinds = {name.rsplit("-d", 1)[0] for name in circuits}
    assert kinds == set(script.CASES)
    for key, c in json.loads(rates.RECORDS.read_text(encoding="utf8"))["circuits"].items():
        circuit, name = circuits[c["name"]], c["name"]
        program = read_circuit(circuit)
        assert lean.fingerprints(program)["circuit"] == key, name
        assert rates._graph_of(circuit, program) == c["graph"], name
        # if only this fails, run verified/rates/records.py --measure
        assert rates.text_of(circuit) == c["text"] and script.about(name) == c["about"], name
        # the detectors that Python names are those in the theorem
        mask = sum(1 << d for d in strip_of(circuit).detectors)
        differs, _ = rates._differs(circuit)
        for e in c["ends"]:
            rule, formula, *_ = e["steps"][-1]
            silent = e["sign"] == "≥" or e["decoders"] in rates.BLOSSOM
            event = f"ℙ[{rates._event(differs, silent)}] {e['sign']} "
            assert rule != rates.BORN or formula.startswith(event), name
            if e["decoders"].endswith("one basis"):
                assert str(mask) in " ".join(formula for _, formula, *_ in e["steps"]), name
            if e["decoders"].startswith("blossom"):
                assert rates._program_of(circuit, e["decoders"]) == e["program"], name


def test_a_trial_leaves_the_package_as_it_is(script, monkeypatch, tmp_path):
    """The script with ``--output`` writes into this file alone."""
    package, trial = rates.RECORDS, tmp_path / "trial.json"
    before, end = package.read_bytes(), found("≤", "1/700")
    monkeypatch.setattr(rates, "RECORDS", package)  # so that it is put back
    monkeypatch.setattr(lean, "library", lambda: None)
    monkeypatch.setattr(lean, "imports_of", lambda folder: ["LerProof.Spec"])
    monkeypatch.setattr(script, "upper", lambda name, circuit, what: {"matching": end})
    monkeypatch.setattr(script, "tables", lambda pages: pytest.fail("a page was written"))
    monkeypatch.setattr(sys, "argv", ["records.py", "--output", str(trial), "SD6-d3/upper"])
    script.main()
    assert trial.read_bytes() == before  # these ends are there already
    trial.write_text("{}", encoding="utf8")
    monkeypatch.setattr(sys, "argv", ["records.py", "--output", str(trial), "SD6-d3/upper"])
    monkeypatch.setattr(script, "measure", lambda name, circuit: None)
    script.main()
    (entry,) = json.loads(trial.read_text(encoding="utf8"))["circuits"].values()
    assert entry["name"] == "SD6-d3" and [e["value"] for e in entry["ends"]] == ["1/700"]
    assert package.read_bytes() == before


def test_the_tables_come_from_the_records(script, tmp_path):
    """If this fails, run verified/rates/records.py --tables."""
    pages = [
        page for page in (*script.PAGES, Path(__file__).parents[2] / "README.md") if page.exists()
    ]
    for page in pages:
        copy = tmp_path / page.name
        copy.write_bytes(page.read_bytes())
        script.tables([copy])
        assert copy.read_text(encoding="utf8") == page.read_text(encoding="utf8")
    page = tmp_path / "all.md"
    page.write_text("<!-- rates: all SD6-d -->\nold\n<!-- end -->\nmore\n", encoding="utf8")
    script.tables([page])
    start, head, line, *rows, end, more = page.read_text(encoding="utf8").splitlines()
    assert (start, end, more) == ("<!-- rates: all SD6-d -->", "<!-- end -->", "more")
    assert rows and {row.count(" | ") for row in (head, line, *rows)} == {9}
    assert "`q : Surface(3)`, qubit 0 of 1 | Z̄(q) |" in rows[0]
    page.write_text("<!-- rates: SD6 short -->\n<!-- end -->\n", encoding="utf8")
    script.tables([page])
    _, head, _, *rows, _ = page.read_text(encoding="utf8").splitlines()
    assert head == "| d | L ≤ ℙ[E] | ℙ[E] ≤ U | U / L |"
    assert all(re.fullmatch(r"\| \d+ (\| \S+ ){3}\|", row) for row in rows) and rows


@pytest.mark.parametrize("name", ["certify.md", "certify_reference.md"])
def test_the_guide_shows_what_is_printed(name, capsys):
    page = Path(__file__).parents[2] / "docs" / name
    if not page.exists():
        pytest.skip("this copy has no documentation")
    shown = re.findall(
        r"```python\n(.*?)```\n\n```text\n(.*?)```", page.read_text(encoding="utf8"), re.DOTALL
    )
    assert shown
    for code, text in shown:
        exec(compile(code, name, "exec"), {})
        assert capsys.readouterr().out == text


def test_the_derivation(records):
    r = rates.error_rate(surface(), "matching on one basis")
    assert r.upper.steps == found("≤", "8/10000").steps
    said = f"ℙ[c ≠ ⊥ ∧ {r.differs}] ≤ 1/1250"
    assert r.upper.statement == (
        f"{{|0̄⟩}} ↦ {{{said}}} ≔ circuit ∥ N(1/1000) ∥ c ← matching(∂T on Z checks)"
    )
    assert r.lower.statement.startswith("∀ D: {|0̄⟩} ↦ {ℙ[c = ⊥ ∨ ")
    text = r.derivation()
    letters, lower, upper = text.split("\n\n")
    # what Python says stands apart from what Lean has checked
    assert "not part of what Lean has checked" in letters and "as Lean has checked it" in lower
    assert "one block q" in letters and "16 of the 24 detectors" in " ".join(letters.split())
    assert "1 H-weaken  ℙ[c ≠ L(T)] ≤ 8/10000" in upper and "because: the table" in upper
    assert ".lean" not in text + str(r.summary())
    assert "The upper end" not in rates.error_rate(surface(), "pymatching").derivation()


def flipped_by(circuit, pauli):
    """The detectors that this error on a qubit flips, for the qubits that are measured at the end
    and every moment of the circuit."""
    clean = circuit.without_noise().flattened()
    operations = [i for i in clean if i.name not in ("DETECTOR", "OBSERVABLE_INCLUDE", "TICK")]
    data: list[stim.GateTarget] = []
    while operations[-1].name in ("M", "MX"):
        data += operations.pop().targets_copy()
    noisy = stim.Circuit()
    for ins in clean:
        if ins.name == "TICK":
            noisy.append(f"{pauli}_ERROR", data, 0.01)
        noisy.append(ins)
    return {
        t.val
        for e in noisy.detector_error_model().flattened()
        if e.type == "error"
        for t in e.targets_copy()
        if t.is_relative_detector_id()
    }


@pytest.mark.parametrize("name", ["SD6-d3", "SD6-X-d3", "stim-d3", "surgery-ZZ-d3", "surgery-a-d3"])
def test_the_detectors_of_one_basis(script, name):
    """A record says that the decoder gets the detectors of the Z checks, or of the X checks. Errors
    of the other kind on data qubits do not flip them, and their own kind flips no others."""
    circuit = script.circuits()[name]
    basis = script.about(name)["basis"][0]
    own, other = ("X", "Z") if basis == "Z" else ("Z", "X")
    keep = set(strip_of(circuit).detectors)
    assert len(keep) < circuit.num_detectors and not flipped_by(circuit, other) & keep
    assert flipped_by(circuit, own) == keep


def test_the_rows_are_the_noise_that_stim_sees():
    circuit = surface()
    rows = rates.fault_rows(circuit)
    noisy = [i for i in circuit.flattened() if stim.gate_data(i.name).is_noisy_gate]
    places = sum(
        len(i.target_groups()) for i in noisy if i.gate_args_copy() or not i.name.startswith("M")
    )
    assert len(rows) == places
    own: dict = defaultdict(float)
    for row in rows:
        together: dict = defaultdict(Fraction)
        for detectors, observables, p in row:
            together[detectors, observables] += p
        for key, p in together.items():
            own[key] += float(p) - 2 * float(p) * own[key]
    model = circuit.detector_error_model(approximate_disjoint_errors=True)
    theirs = {}
    for e in model.flattened():
        if e.type == "error":
            ts = e.targets_copy()
            key = (
                tuple(sorted(t.val for t in ts if t.is_relative_detector_id())),
                tuple(sorted(t.val for t in ts if t.is_logical_observable_id())),
            )
            theirs[key] = e.args_copy()[0]
    assert set(own) == set(theirs)
    # Stim takes the faults of one operation as independent
    assert all(own[k] == pytest.approx(theirs[k], rel=2e-3) for k in own)


@pytest.mark.usefixtures("only_searches")
def test_a_new_proof_is_asked_for_only_with_check(records, monkeypatch, tmp_path):
    pytest.importorskip("numba")
    asked = []

    def prove_upper(folder, circuit, decoder, *, tell):
        assert decoder == "matching"
        asked.append(folder)
        end = found("≤", "7/10000")
        return {"matching": end, "matching on one basis": end}

    monkeypatch.setattr("scalerqec.certify._upper.prove_upper", prove_upper)
    monkeypatch.setattr(rates, "_measure", lambda circuit: (6.5e-4, 6.4e-4, 6.6e-4))
    claim = dict(at_most="7/10000", directory=tmp_path)
    assert rates.error_rate(surface(), **claim).claim == "open" and not asked
    r = rates.error_rate(surface(), check=True, **claim)
    assert r.claim == "proved" and r.upper.source == "checked now" and r.upper.seconds == 1
    assert asked == [tmp_path / "upper"] and r.upper.steps == found("≤", "7/10000").steps
    # what a record proves is not proved again
    assert rates.error_rate(surface(), at_most="8/10000", check=True).claim == "proved"
    assert len(asked) == 1


def test_the_command_line(records, tmp_path, capsys):
    file = tmp_path / "memory.stim"
    surface().to_file(file)
    assert main([str(file), "--at-most", "8/10000", "--derivation"]) == 0
    said = capsys.readouterr().out
    assert "The claim is proved" in said and "The upper end, as Lean has checked it:" in said
    assert main([str(file), "--at-most", "1/10000"]) == 1
    assert "The claim is open: it can hold only if" in capsys.readouterr().out
    assert main([str(file), "--at-most", "1/10000", "--decoder", "pymatching"]) == 1
    assert "The claim is refuted" in capsys.readouterr().out
    assert main([str(tmp_path / "missing.stim")]) == 1
    assert "missing.stim" in capsys.readouterr().err


def test_without_the_records_of_the_package(monkeypatch, tmp_path):
    monkeypatch.setattr(rates, "RECORDS", tmp_path / "records.json")
    rates._records.cache_clear()
    r = rates.error_rate(surface(), at_most="1/100")
    assert (r.claim, r.ends, r.measured) == ("open", (), None)
    rates._records.cache_clear()


def test_a_record_needs_a_class_and_a_sign(tmp_path):
    for sign, decoders_ in (("<", "every"), ("≥", "all")):
        with pytest.raises(ValueError, match="a class of decoders and one of the signs"):
            rates.record(surface(), "d3", sign, decoders_, found("≥", "1/9"), file=tmp_path, **MORE)


@pytest.mark.usefixtures("only_searches")
def test_a_new_upper_end_needs_the_extra(monkeypatch, tmp_path):
    """The message says what to install."""
    for name in ("_upper", "_fewest"):
        monkeypatch.delitem(sys.modules, f"scalerqec.certify.{name}", raising=False)
        monkeypatch.delattr(certify, name, raising=False)
    monkeypatch.setitem(sys.modules, "numba", None)
    monkeypatch.setattr(lean, "require", lambda: None)
    monkeypatch.setattr(rates, "_measure", lambda circuit: (2.9e-3, 2.8e-3, 3.0e-3))
    with pytest.raises(ImportError, match=r'pip install "scalerqec\[proofs\]"'):
        rates.error_rate(surface(p=2e-3), at_most="1/9", check=True, directory=tmp_path)
