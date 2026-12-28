"""Both ends of a rate from records, claims about them, and the table of faults."""

import importlib.util
import json
import re
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import stim

from scalerqec import decoders
from scalerqec.certify import Contradiction, certificate, lean, rates
from scalerqec.certify.chain import find_strip
from scalerqec.certify.decoders import compile_decoder
from scalerqec.certify.model import matching_graph, read_circuit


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


@pytest.fixture
def records(monkeypatch, tmp_path):
    """Records of ends that nobody has proved, for this test only."""
    file = tmp_path / "records.json"
    monkeypatch.setattr(rates, "RECORDS", file)
    more = dict(imports=["LerProof.Spec"], seconds=1.0, day="2000-01-01", file=file)
    for sign, value, decoders_ in (
        ("≤", "8/10000", "lightest"),
        ("≥", "4/10000", "every"),
        ("≥", "6/10000", "one basis"),
        ("≤", "8/10000", "matching"),
        ("≤", "8/10000", "matching on one basis"),
    ):
        rates.record(surface(), "d3", sign, Fraction(value), decoders_, theorem="t", **more)
    yield file
    rates._records.cache_clear()


def test_a_record_is_for_one_circuit(records):
    r = rates.error_rate(surface())
    assert r.upper.value == Fraction(8, 10000) and r.upper.source == "record"
    assert r.upper.status == "proved" and r.upper.decoders == "matching"
    # `matching` may refuse to answer: the upper end is about shots with an answer
    assert f"ℙ[c ≠ ⊥ ∧ {r.differs}] ≤ 8.000e-4" in str(r)
    assert f"ℙ[c = ⊥ ∨ {r.differs}] ≥ 4.000e-4" in str(r)
    assert {e.event for e in r.ends if e.decoders == "lightest"} == {r.differs}
    # the larger lower end needs that `matching` reads one basis, which is not proved
    assert r.lower.value == Fraction(4, 10000) and r.lower.decoders == "every"
    assert {e.decoders for e in r.ends} == {*rates.CLASSES}
    other = rates.error_rate(surface(p=1.01e-3))
    assert other.upper is None and other.lower is None and other.ends == ()
    # the same circuit in other words
    text = str(surface().flattened())
    assert rates.error_rate(text).upper == r.upper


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


@pytest.mark.parametrize(
    ("claim", "answer", "why"),
    [
        (dict(at_most="8/10000"), "proved", ""),
        (dict(at_most="7/10000"), "open", "the best proved upper end is 8.000e-4"),
        (dict(at_most="3/10000"), "refuted", ""),
        (dict(at_least="4/10000"), "proved", ""),
        (dict(at_least="5/10000"), "open", "the best proved lower end is 4.000e-4"),
        (dict(at_least="9/10000"), "refuted", ""),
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


def test_an_end_counts_only_for_its_decoders(records):
    for decoder in (decoders.union_find(), "bposd", "correlated"):
        r = rates.error_rate(surface(), decoder, at_most="1/100")
        assert r.upper is None and r.claim == "open"
        assert "does not promise a lightest correction" in r.why
        assert r.lower.decoders == "every"
        assert rates.error_rate(surface(), decoder, at_most="1/10000").claim == "refuted"
    r = rates.error_rate(surface(), "pymatching", at_most="1/100")
    assert r.claim == "open" and "tested, not proved" in r.why
    assert r.upper.decoders == "lightest" and any("lightest" in t for t in r.tested)


def test_one_basis_has_the_closest_ends(records):
    r = rates.error_rate(surface(), "matching on one basis", at_least="6/10000", at_most="8/10000")
    assert r.claim == "proved" and r.lower.decoders == "one basis"
    assert r.upper.decoders == "matching on one basis"
    assert "reads one basis" in next(s for s in r.steps if s.rule == "H-twins").says


@pytest.mark.parametrize(("d", "p"), [(3, 0.1), (5, 0.03)])
def test_one_basis_answers_as_matching_does(d, p):
    """A theorem says that both answer with lightest corrections, and not that ties are the same."""
    circuit = surface(d, p)
    model = circuit.detector_error_model(decompose_errors=True)
    shots = circuit.compile_detector_sampler(seed=5).sample(5000)
    whole, part = (compile_decoder(name, model) for name in ("matching", "matching on one basis"))
    assert (whole(shots) == part(shots)).all()
    keep = find_strip(matching_graph(model)).detectors
    assert 0 < len(keep) < shots.shape[1]
    other = np.delete(np.arange(shots.shape[1]), keep)
    changed = shots.copy()
    changed[:, other] ^= True
    assert (part(shots) == part(changed)).all()


def sampled(file, value, low, high):
    """Put a sampled rate into the only record."""
    data = json.loads(file.read_text(encoding="utf8"))
    (entry,) = data["circuits"].values()
    entry["sampled"] = dict(value=value, low=low, high=high)
    file.write_text(json.dumps(data), encoding="utf8")
    rates._records.cache_clear()


def test_ends_that_exclude_each_other_stop_the_program(records):
    more = dict(imports=["LerProof.Spec"], seconds=1.0, day="2000-01-01", file=records)
    rates.record(surface(), "d3", "≥", Fraction(9, 10000), "one basis", theorem="u", **more)
    with pytest.raises(Contradiction, match="lower end 9.000e-4 is above the upper end 8.000e-4"):
        # the end is not for this decoder, but the theorem would be false all the same
        rates.error_rate(surface(), "union_find")


def test_the_sampled_rate_has_to_fit(records):
    sampled(records, 7.7e-4, 7.5e-4, 7.9e-4)
    assert rates.error_rate(surface()).sampled == (7.7e-4, 7.5e-4, 7.9e-4)
    sampled(records, 9e-4, 8.5e-4, 9.5e-4)
    with pytest.raises(
        Contradiction, match="upper end 8.000e-4 is below the sampled rate 9.000e-04"
    ):
        rates.error_rate(surface())
    sampled(records, 5e-4, 4.5e-4, 5.5e-4)
    with pytest.raises(Contradiction, match="lower end 6.000e-4 is above the sampled rate"):
        rates.error_rate(surface())


def test_a_search_is_compared_before_lean_starts(records, monkeypatch, tmp_path):
    """The records have the upper end 8e-4, and this lower end is above it."""
    monkeypatch.setattr(rates, "_sample", lambda circuit: (7.7e-4, 7.5e-4, 7.9e-4))
    monkeypatch.setattr(
        "scalerqec.certify.walks.best_walks",
        lambda circuit: SimpleNamespace(bound=Fraction(1, 1000)),
    )
    monkeypatch.setattr(
        "scalerqec.certify.walks.prove_walks", lambda *a: pytest.fail("Lean was asked")
    )
    options = dict(at_least="7/10000", check=True, directory=tmp_path, tell=lambda m: None)
    with pytest.raises(Contradiction, match="lower end 1.000e-3 is above the upper end 8.000e-4"):
        rates.error_rate(surface(), "matching on one basis", **options)


def test_one_question_at_a_time(records):
    both = surface()
    both.append("OBSERVABLE_INCLUDE", [stim.target_rec(-1)], 1)
    r = rates.error_rate(both, at_most="1/1000")
    assert (r.claim, r.upper) == ("open", None) and "observable=0 to 1" in r.why
    assert rates.error_rate(both, at_most="1/1000", observable=0).claim == "proved"
    # another question about the same circuit has no record
    assert rates.error_rate(both, observable=1).ends == ()
    assert rates.one_observable(both, 1).num_observables == 1
    with pytest.raises(ValueError, match="none has the number 2"):
        rates.error_rate(both, observable=2)


def test_a_circuit_that_is_no_memory_gets_the_general_lower_end(monkeypatch, tmp_path):
    asked = []

    def prove(folder, circuit, found, *, keep):
        asked.append(keep)
        return found.bound

    monkeypatch.setattr("scalerqec.certify.floor.prove", prove)
    circuit = stim.Circuit.generated(
        "repetition_code:memory",
        distance=3,
        rounds=3,
        before_round_data_depolarization=1e-3,
        before_measure_flip_probability=1e-3,
    )
    options = dict(at_least="1/1000000000", check=True, directory=tmp_path, tell=lambda m: None)
    r = rates.error_rate(circuit, "matching on one basis", **options)
    assert (r.claim, r.lower.decoders, r.lower.source) == ("proved", "one basis", "checked now")
    assert rates.error_rate(circuit, "union_find", **options).lower.decoders == "every"
    assert len(asked[0]) == circuit.num_detectors and asked[1] is None


def test_the_records_of_the_package():
    """If this fails, a Lean file has changed: run verified/rates/records.py again."""
    data = json.loads(rates.RECORDS.read_text(encoding="utf8"))
    ends = [e for c in data["circuits"].values() for e in c["ends"]]
    rules = {tuple(e["imports"]): "" for e in ends}
    for modules in rules:
        rules[modules] = lean.rules_of(modules)
    for e in ends:
        assert e["rules"] == rules[tuple(e["imports"])], e["theorem"]
        assert rates.THEOREMS[e["theorem"]] == e["decoders"]
        assert (e["sign"] == "≤") == (
            e["decoders"] in ("matching", "matching on one basis", "lightest")
        )
    for c in data["circuits"].values():
        lower = [Fraction(e["value"]) for e in c["ends"] if e["sign"] == "≥"]
        upper = [Fraction(e["value"]) for e in c["ends"] if e["sign"] == "≤"]
        assert upper and max(lower, default=0) < min(upper)


@pytest.fixture(scope="module")
def script():
    """The script that makes the records and the tables."""
    path = Path(__file__).parents[2] / "verified/rates/records.py"
    if not path.exists():
        pytest.skip("this copy does not have the script")
    spec = importlib.util.spec_from_file_location("rate_records", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_each_record_belongs_to_the_circuit_with_its_name(script):
    circuits = script.circuits()
    kinds = {name.rsplit("-d", 1)[0] for name in circuits}
    assert kinds == set(script.CASES)
    for key, c in json.loads(rates.RECORDS.read_text(encoding="utf8"))["circuits"].items():
        assert lean.fingerprints(read_circuit(circuits[c["name"]]))["circuit"] == key, c["name"]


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
    assert len(rows) >= 3 and {row.count(" | ") for row in (head, line, *rows)} == {10}
    assert "`q : Surface(3)`, qubit 0 of 1 | Z̄(q) |" in rows[0]
    page.write_text("<!-- rates: SD6 short -->\n<!-- end -->\n", encoding="utf8")
    script.tables([page])
    _, head, _, *rows, _ = page.read_text(encoding="utf8").splitlines()
    assert head == "| d | L | *sampled* | U | U / L |"
    assert all(re.fullmatch(r"\| \d+ (\| \S+ ){4}\|", row) for row in rows) and len(rows) >= 3


def test_the_guide_shows_what_is_printed(capsys):
    page = Path(__file__).parents[2] / "docs" / "certify.md"
    if not page.exists():
        pytest.skip("this copy has no documentation")
    code, shown = re.search(
        r"```python\n(.*?)```\n\n```text\n(.*?)```", page.read_text(encoding="utf8"), re.DOTALL
    ).groups()
    exec(compile(code, "certify.md", "exec"), {})
    assert capsys.readouterr().out == shown


def test_the_steps(records):
    r = rates.error_rate(surface())
    assert 1 < len(r.steps) <= 5 and [s.number for s in r.steps] == [*range(1, len(r.steps) + 1)]
    assert all(b < s.number for s in r.steps for b in s.because)
    assert (
        r.steps[-1].formula == "ℙ[c ≠ ⊥ ∧ m[1] ⊕ m[3] ⊕ m[5] ⊕ c ≠ 0] ≤ 1/1250"
        and r.steps[-1].rule == "H-sum"
    )
    assert r.steps[0].status == "assumed" and "Pauli frames" in r.steps[0].says
    decoder = next(s for s in r.steps if s.rule == "H-promise")
    assert decoder.status == "proved"
    steps = rates.error_rate(surface(), "pymatching").steps
    assert next(s for s in steps if s.rule == "H-promise").status == "tested"
    assert rates.error_rate(surface(p=0.1)).steps == ()
    text = str(r) + str(r.summary()) + "".join(s.says + s.formula for s in r.steps)
    assert ".lean" not in text and "Lean" not in text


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


def test_a_new_proof_is_asked_for_only_with_check(records, monkeypatch, tmp_path):
    asked = []

    def certify(circuit, decoder, **options):
        asked.append((decoder, options["directory"]))
        claims = [
            certificate.Claim("matching_bound", "", None, Fraction(7, 10000)),
            certificate.Claim("program_bound", "", None, Fraction(7, 10000)),
        ]
        return certificate.Certificate("chain", claims, tmp_path, seconds={"proof": 3.0})

    monkeypatch.setattr("scalerqec.certify.certify", certify)
    monkeypatch.setattr(rates, "_sample", lambda circuit: (6.5e-4, 6.4e-4, 6.6e-4))
    claim = dict(at_most="7/10000", directory=tmp_path)
    assert rates.error_rate(surface(), **claim).claim == "open" and not asked
    r = rates.error_rate(surface(), check=True, **claim)
    assert r.claim == "proved" and r.upper.source == "checked now" and r.upper.seconds == 3
    assert asked == [("matching", tmp_path)]
    # what a record proves is not proved again
    assert rates.error_rate(surface(), at_most="8/10000", check=True).claim == "proved"
    assert len(asked) == 1
