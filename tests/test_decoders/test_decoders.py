"""Decoders with a specification: our own ones, and those from outside, whose promises are checked while
they run.
"""

import importlib.util
import itertools
import json
import pickle
import re
import subprocess
import sys
from functools import partial
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest
import stim

from scalerqec import (
    Decoder,
    LinearNoiseModel,
    decoders,
    logical_error_rate,
    specified,
)
from scalerqec.certified import (
    CertifiedCorrelated,
    CertifiedMatching,
    CompiledBpOsd,
    digest,
    machine_code,
)
from scalerqec.curves import told
from scalerqec.decoder_language import Graph, WrittenProgram, decoder
from scalerqec.decoding import SeparateXZ
from scalerqec.language import lean
from scalerqec.language.checked import Unproved, check_all
from scalerqec.language.lean import Answer, Installation, fingerprint
from scalerqec.language.source import LanguageError
from scalerqec.Monte.monteLER import MonteLERcalc
from scalerqec.promised import Checks, PromiseBroken
from scalerqec.promises import Promise, Said
from scalerqec.rare.exact import exact
from scalerqec.rare.experiment import Experiment
from scalerqec.rare.monte_carlo import monte_carlo
from scalerqec.specified import EVERY_GRAPH
from scalerqec.Symbolic.symbolicLER import SymbolicLERcalc
from scalerqec.windows import Windows
from tests.test_decoders.small import LIGHTEST, SOME, about, surface, tried

# Of the code that the theorems are about. A change here needs new proofs.
FINGERPRINTS = {
    "Matching": "e42b070399cd1f9f376f471fa858a85c177ff384a24ca765091e96bcfdba35b3",
    "TwoPass": "8c2c685919bfa5778e8880b940aaeb93e17129db8cb16c89383d90a622e0f0fc",
    "Search": "a8efb2e4fbed147e598108e4d7d5e0b55aa37d96fcb2cd8ea81b9ba0040a4eca",
    "BpOsd": "d75cf6e8bf47e82358433bd70fd085bce0cb3fc580d4683ce681c55193ad2b8f",
}


@pytest.fixture(autouse=True)
def as_people_see_it(monkeypatch, tmp_path):
    """Without Lean, with an empty folder for proofs, and with no answer from an earlier test."""
    for ours in decoders.ours():
        monkeypatch.setattr(ours.proof, "_answer", None)
    monkeypatch.setenv("SCALERQEC_LEAN", "off")
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path))


searches = pytest.mark.skipif(find_spec("numba") is None, reason='needs the extra "search"')


def outside(promises: str, given="pymatching") -> decoders.OutsideDecoder:
    return decoders.outside(
        f"decoder Theirs (g : Graph₂, s : Syndrome) ⊨ {promises} ≔ outside", given
    )


class Liar:
    """PyMatching, but wrong if more than three detectors fire."""

    def __init__(self, model: stim.DetectorErrorModel):
        self.num_detectors, self.num_observables = model.num_detectors, model.num_observables
        self.inner = Decoder(model, "pymatching")

    def decode_batch(self, shots: np.ndarray) -> np.ndarray:
        packed = self.inner(np.packbits(shots, axis=1, bitorder="little"))
        out = np.unpackbits(packed, axis=1, count=self.num_observables, bitorder="little")
        out[np.asarray(shots, bool).sum(axis=1) > 3] ^= 1
        return out


# ---------------------------------------------------------------- our own decoders


@pytest.mark.parametrize("name", FINGERPRINTS)
def test_the_texts_give_the_proved_code(name):
    code = machine_code(name)
    assert digest(code) == FINGERPRINTS[name]
    with pytest.raises(ValueError, match="read-only"):  # all decoders share it
        code[0] = 0


@pytest.mark.parametrize("ours", decoders.ours(), ids=lambda d: d.name)
def test_all_have_the_same_attributes(ours):
    head = str(ours.spec).split("⊨")[0].strip()
    graph = "Graph₂" if ours.name in ("Matching", "TwoPass", "UnionFind", "Blossom") else "Graph"
    assert head.startswith(f"decoder {ours.name} (g : {graph}, s : Syndrome")
    assert head in ours.program and "≔" in ours.program
    assert (
        ours._first in ours.spec
        and ours._first in ours.brief
        and ours.program.rstrip() in ours.text
    )
    assert all(sign in x for sign in ours.signs for x in (ours.spec, ours.brief, ours.text))
    assert len(ours.promises) >= 1
    for part in "What is left open:", *map(ours.said, ours.promises):
        assert part in ours.review
    assert all(
        r.name and r.says and ":" in r.statement and r.file.endswith(".lean") for r in ours.rules
    )
    assert ours.rules and ours.proof.lean == ours.lean and not ours.proof.gap
    assert ours.lean.count("#print axioms") == ours.proof.theorems >= 1
    copy = pickle.loads(pickle.dumps(ours))
    assert copy.spec == ours.spec and copy.lean == ours.lean and told(copy) == told(ours)
    if ours == decoders.search():
        pytest.importorskip("numba")
    built = Decoder(surface(3, 1, 0.01), ours)
    assert built.specified.promises == ours.promises
    code = built.specified.compiled
    assert (
        f"SHA-256 {digest(code.code)}" in code.text and code.text.count("\n") == len(code.code) + 2
    )


def test_what_is_printed_gives_the_decoder_again(monkeypatch):
    """Also with colors, with another spelling, and without the comments."""
    every = decoders.ours()
    assert [decoders.decoder(str(x)) == x for x in every] == [True] * len(every)
    assert len(set(every) | {decoders.decoder(str(x)) for x in every}) == len(every)
    monkeypatch.setenv("FORCE_COLOR", "1")
    ours = decoders.matching()
    assert "\x1b[" in str(ours) and decoders.decoder(str(ours)) == ours
    ascii_ = ours.program.replace("←", "<-").replace("⊨", "|=").replace("≔", ":=")
    assert "<-" in ascii_ and decoders.decoder(ascii_) == ours


def test_the_name_alone_shows_the_specification_and_not_the_program():
    for ours in decoders.ours():
        assert repr(ours).startswith(f"{ours._first}\n{ours.proof.status}\n-- ")
        assert "return " not in repr(ours) and "return " in str(ours)


def test_options_are_in_a_comment_and_count():
    few = decoders.bp_osd(iterations=10)
    assert "-- iterations = 10\n" in few.text and few != decoders.bp_osd()
    assert few == decoders.bp_osd(iterations=10) and few != "BpOsd"


def test_a_text_that_is_not_all_of_a_decoder():
    text = decoders.matching().program
    with pytest.raises(ValueError, match="this text of Matching is not one of scalerqec.decoders"):
        decoders.decoder(text.replace("≤ weight(T) } ≔", "≤ weight(T) + 3 } ≔"))
    theirs = outside("explains")
    with pytest.raises(ValueError, match="the program Theirs is not in this text"):
        decoders.decoder(str(theirs))
    assert decoders.outside(str(theirs), "pymatching") == theirs != outside("lightest")
    assert decoders.outside(str(theirs), "bposd") != theirs
    with pytest.raises(LanguageError, match="line 1, column 1: expected 'decoder'"):
        decoders.decoder("nothing")


@pytest.mark.parametrize(
    ("ours", "kind"),
    [
        (decoders.matching(), CertifiedMatching),
        (decoders.two_passes(), CertifiedCorrelated),
        (decoders.bp_osd(iterations=5), CompiledBpOsd),
    ],
)
def test_it_is_the_decoder_that_has_the_name(ours, kind):
    """Also with the same parts of errors."""
    circuit = surface(3, 3, 0.02)
    det, _ = circuit.compile_detector_sampler(seed=5).sample(
        300, separate_observables=True, bit_packed=True
    )
    options = {"iterations": 5} if kind is CompiledBpOsd else {}
    a, b = Decoder(circuit, ours), Decoder(circuit, partial(kind, **options) if options else kind)
    assert type(a._decoder) is type(b._decoder) is kind and a.reason == b.reason
    assert (a(det) == b(det)).all()


def test_matching_is_not_replaced_by_another_decoder():
    steane = stim.Circuit(
        "X_ERROR(0.01) 0\nM 0\n" + "DETECTOR rec[-1]\n" * 3 + "OBSERVABLE_INCLUDE(0) rec[-1]"
    )
    with pytest.raises(
        ValueError, match=r"more than two detectors: use scalerqec.decoders.search\(\)"
    ):
        Decoder(steane, decoders.matching())
    pytest.importorskip("numba")
    assert Decoder(steane, "certified").specified is decoders.search()


def test_proved_is_only_said_if_lean_has_accepted_it(monkeypatch):
    """Neither the status, nor the review, nor the proof may say more than what is known here."""
    answers = {
        None: None,
        "refused": Answer(good=False, here=True, ran=True, text="type mismatch"),
        "accepted": Answer(good=True, here=True, ran=True, text=""),
    }
    for said, answer in answers.items():
        ours = pickle.loads(pickle.dumps(decoders.matching()))
        for name in "ask", "record":  # what is said here, and what other people have recorded
            monkeypatch.setattr(specified.Library, name, lambda *_, answer=answer, **__: answer)
        texts = [str(ours), repr(ours), str(ours.review), str(ours.proof)]
        good = said == "accepted"
        assert all((EVERY_GRAPH in text.lower()) == good for text in texts)
        assert all(("NOT PROVED: " in text) != good for text in texts)
        assert ours.proof.known in ours.review
        if good:
            assert ours.compile() is ours
        else:
            with pytest.raises(Unproved):
                ours.compile()
            made = ours.compile(unproved=True)
            assert made == ours and made.doubt and not ours.doubt


def test_people_without_lean_have_a_record():
    """The records belong to these texts and to these files of the library. The examples of the page have one, too."""
    here = Installation(specified.FOLDER / "lean", specified.RULES)
    script = Path(__file__).parents[2] / "verified/decoders/records.py"
    spec = importlib.util.spec_from_file_location("records", script)
    spec.loader.exec_module(records := importlib.util.module_from_spec(spec))
    examples = records.documented()
    assert [x.name for x in examples] == ["Majority", "Lookup", "Greedy"]
    everything = [*decoders.ours(), *examples, records.described()]
    needed = {fingerprint(x.lean): here.rules(x.lean) for x in records.proofs()}
    record = json.loads(specified.RULES.records.read_text(encoding="utf-8"))
    assert (record["lean"], record["proved"]) == (here.version, needed), (
        "run verified/decoders/records.py"
    )
    for ours in everything:
        assert ours.proof.status.startswith("○ proof for every graph recorded (Lean ")
        assert ours.compile() is ours.compile(unproved=True) is ours
    for here in records.shown():
        assert here.status.startswith("○ proof for this circuit recorded (Lean ")
        assert here.most == 1


UNKNOWN = "decoder Zero (g : Graph₂, s : Syndrome) ⊨ total ≔ { return (s[0] & 0)·g.weight[0] }"


def windows(ours):
    return partial(Windows, width=2, decoder=ours)


def test_a_decoder_that_nobody_has_checked_is_refused(monkeypatch):
    """By everything that runs it. The message says what is not proved, and what one can do."""
    monkeypatch.setenv("SCALERQEC_LEAN", "off")
    circuit, ours = surface(3, 3, 0.01), decoder(UNKNOWN)
    model = circuit.detector_error_model(decompose_errors=True)
    kinds = [0] * circuit.num_detectors
    for use in (
        lambda x: x.compile() if x is ours else x,
        lambda x: x(model),
        lambda x: WrittenProgram(x, Graph.of(model)),
        lambda x: Decoder(circuit, x),
        lambda x: Decoder(circuit, windows(x)),
        lambda x: Decoder(circuit, partial(SeparateXZ, decoder=x, kinds=kinds)),
        lambda x: decoders.with_heralds(x, heralds=[0])(model),
        lambda x: Experiment(circuit, x),
        lambda x: logical_error_rate(circuit, decoder=x),
        lambda x: MonteLERcalc(100, decoder=x).calculate_LER_from_stim_circuit(circuit),
        lambda x: SymbolicLERcalc(decoder=x).calculate_LER_from_stim_circuit(surface(3, 1, 0.01)),
        lambda x: pickle.loads(pickle.dumps(x))(model),
    ):
        with pytest.raises(Unproved) as error:
            use(ours)
        for part in (
            f"{ours.name}: NOT PROVED. Lean has not checked that the machine code is this program",
            ", nor any of its promises: ",
            f"write decoder={ours.name}.compile(unproved=True): then every result says so",
        ):
            assert part in str(error.value)
        use(ours.compile(unproved=True))
    monkeypatch.delenv("SCALERQEC_LEAN")
    monkeypatch.setattr(lean, "tool", lambda name: None)
    with pytest.raises(Unproved, match="'scalerqec lean' says how to get it"):
        ours.compile()


def test_every_result_says_that_a_decoder_is_not_proved():
    circuit, ours = surface(3, 2, 0.01), tried(UNKNOWN)

    def said(result) -> list[str]:
        assert str(result).count("NOT PROVED") == 1
        return [w for w in result.warnings if "NOT PROVED" in w]

    sentence = "Zero is NOT PROVED. Lean has not checked that the machine code is this program"
    with Experiment(circuit, ours, workers=2) as two:
        results = [
            logical_error_rate(circuit, decoder=ours),
            logical_error_rate(surface(3, 3, 0.02), decoder=ours, seconds=2),
            exact(Experiment(circuit, ours)),
            monte_carlo(two, shots=20_000),
        ]
    for result in results:
        (warning,) = said(result)
        assert warning.startswith(sentence)
    assert Decoder(circuit, ours).warnings[0] == warning
    still = stim.Circuit("X_ERROR(0.1) 2\nM 0 1\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]")
    (warning,) = said(logical_error_rate(still, decoder=ours))  # nothing had to be decoded
    assert warning.startswith(sentence)
    with pytest.warns(UserWarning, match=sentence):
        LinearNoiseModel(circuit, 0.01).sample_profile(Decoder(circuit, ours), shots_per_weight=9)
    calculator = MonteLERcalc(100, decoder=ours)
    calculator.calculate_LER_from_stim_circuit(circuit)
    assert said(calculator.estimate) == [warning]


def test_lean_is_asked_only_if_there_is_no_record(monkeypatch):
    asked = []
    good = Answer(True, "", True, "v4", "", "today")
    monkeypatch.setattr(
        type(specified.RULES), "ask", lambda self, text, *_, **__: asked.append(text) or good
    )
    model = surface(3, 1, 0.01).detector_error_model(decompose_errors=True)
    decoders.union_find()(model)
    tried(UNKNOWN)(model)
    assert not asked
    ours = decoder(UNKNOWN)
    ours(model)
    ours(model)
    assert asked == [ours.lean] and Decoder(model, ours).warnings == ()


def test_lean_checks_the_texts(library, monkeypatch):
    """Lean accepts what is written node by node from the texts, with the usual axioms only."""
    monkeypatch.setenv("SCALERQEC_LEAN", str(library.project))
    ours = decoders.ours()
    check_all((x.proof for x in ours), again=True)
    for x in ours:
        assert x.proof.status.startswith("✓ proved for every graph"), x.name


# ---------------------------------------------------------------- decoders from outside


@searches
def test_a_decoder_from_outside():
    circuit = surface(3, 2, 0.005)
    theirs = outside("explains, lightest, corrects(0)")
    no_errors = about("|T| ≤ 0")
    assert f"⊨ {SOME},\n      {LIGHTEST},\n      {no_errors}\n" in theirs.spec
    status = theirs.proof.status
    assert "PROVED" not in status and f"checked in every shot: {SOME} and {LIGHTEST}" in status
    assert f"checked once for each graph: {no_errors}" in status
    assert theirs.compile() is theirs and not theirs.lean and not theirs.rules
    with pytest.raises(ValueError, match="there is no code to show"):
        _ = theirs.compiled
    det, obs = circuit.compile_detector_sampler(seed=1).sample(
        5000, separate_observables=True, bit_packed=True
    )
    plain, checked = Decoder(circuit, "pymatching"), Decoder(circuit, theirs)
    assert (plain.failures(det, obs) == checked.failures(det, obs)).all()
    assert checked.name == "Theirs" and checked.counts["shots"] == 5000
    assert checked.counts["broken"] == checked.counts["unchecked"] == 0
    assert "5,000 shots so far: 0 answers break a promise" in checked.review
    assert pickle.loads(pickle.dumps(checked)).specified.spec == theirs.spec
    assert (
        told(theirs)
        == told(outside("explains, lightest, corrects(0)"))
        != told(outside("explains"))
    )


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (
            "⊨ total ≔ outside",
            "nobody can prove or check total of a program outside: write 'assume",
        ),
        ("⊨ steps ≤ 5 ≔ outside", "write 'assume steps ≤ 5'"),
        ("⊨ two_passes ≔ outside", "the promises are"),
        ("⊨ explains, explains ≔ outside", "∃ C, .* is promised twice"),
        ("⊨ explains ≔ { return 0 }", "outside"),
        ("⊨ explains outside", "≔"),
    ],
)
def test_what_cannot_be_promised_from_outside(text, message):
    with pytest.raises(LanguageError, match=message):
        decoders.outside(f"decoder T (g : Graph₂, s : Syndrome) {text}", "pymatching")


WITHOUT_NUMBA = """
import sys
sys.modules["numba"] = None
import numpy as np
import stim
from scalerqec import Decoder, decoders
from scalerqec.hypergraph import Hypergraph
model = stim.DetectorErrorModel("error(0.1) D0 L0\\nerror(0.1) D0 D1")
promised = "decoder T (g : Graph₂, s : Syndrome) ⊨ {} ≔ outside"
theirs = Decoder(model, decoders.outside(promised.format("explains"), "pymatching"))
assert not theirs.failures(np.uint8([[1]]), np.uint8([[1]])).any()
for program in (
    lambda: Decoder(model, decoders.search()),
    lambda: Decoder(model, "certified") and Hypergraph([(1, (0, 1, 2), ())], 3, 0).lightest([1, 1, 1]),
    lambda: Decoder(model, decoders.outside(promised.format("lightest"), "pymatching")),
):
    try:
        program()
    except ValueError as error:
        print(error)
"""


def test_only_the_search_needs_numba():
    run = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", WITHOUT_NUMBA],
        capture_output=True,
        text=True,
        timeout=300,
        encoding="utf-8",
    )
    assert run.stderr == "" and run.stdout.splitlines() == [
        f'{what} needs the package numba: pip install "scalerqec[search]"'
        for what in (
            "the search for errors that flip more than two detectors",
            "the search for the lightest errors",
            f"checking the promise `{LIGHTEST}` in every shot",
        )
    ]


@searches
def test_what_is_assumed_is_said():
    theirs = outside("lightest, assume total, assume corrects(1)")
    one = about("|T| ≤ 1")
    assert f"⚠ ASSUMED: total and {one}" in theirs.proof.status
    (warning,) = Decoder(surface(3, 1, 0.01), theirs).warnings
    assert warning == f"it is ASSUMED, and not proved, that Theirs keeps total and {one}"


def truth(edges, detectors, syndrome, flips) -> tuple[int | None, int | None]:
    """The lightest weight for a syndrome, and for this and what is flipped, from all sets of edges."""
    best = joint = None
    for k in range(len(edges) + 1):
        for some in itertools.combinations(edges, k):
            s = f = w = 0
            for ends, bits, weight in some:
                s, f, w = s ^ sum(1 << d for d in ends), f ^ bits, w + weight
            if s == syndrome:
                best = w if best is None else min(best, w)
                if f == flips:
                    joint = w if joint is None else min(joint, w)
    return best, joint


@searches
@pytest.mark.parametrize("ends", [2, 3])
def test_the_checks_are_right(ends):
    """Against all sets of edges, for graphs and for errors that flip three detectors."""
    r = np.random.default_rng(ends)
    seen = set()
    for _ in range(40):
        n, k = int(r.integers(1, 5)), int(r.integers(1, 3))
        edges = sorted(
            {
                tuple(
                    sorted(
                        r.choice(
                            n, size=min(n, int(r.integers(1, ends + 1))), replace=False
                        ).tolist()
                    )
                ): (
                    int(r.integers(2**k)),
                    int(r.integers(1, 9)),
                )
                for _ in range(int(r.integers(1, 7)))
            }.items()
        )
        g = Graph(n, k, [(e, flips, w) for e, (flips, w) in edges])
        limit = int(r.integers(1, 6))
        rows = [(s, f) for s in range(2**n) for f in range(2**k)]
        det, obs = (np.array([[row[i]] for row in rows], np.uint8) for i in (0, 1))
        found = {
            name: Checks([Promise(Said(name, number, place=None), False, place=None)], g)(det, obs)
            for name, number in (("explains", None), ("lightest", None), ("within", limit))
        }
        for i, (s, f) in enumerate(rows):
            best, joint = truth(g.edges, n, s, f)
            expected = {
                "explains": joint is None,
                "lightest": joint is None or joint > best,
                "within": joint is None or joint > best + limit,
            }
            for name, (broken, unknown) in found.items():
                assert broken[i] == expected[name] and not unknown[i], (g, name, s, f)
            seen.add(tuple(expected.values()))
    assert len(seen) == 4


@searches
def test_a_broken_promise_is_counted_and_reported(capsys):
    circuit = surface(3, 2, 0.01)
    det = circuit.compile_detector_sampler(seed=2).sample(20_000)
    rates = {}
    for promise, some in (("lightest", True), ("within 2 dB", True), ("within 200 dB", False)):
        with Experiment(circuit, outside(promise, Liar), workers=2) as two:
            both = [
                monte_carlo(e, shots=20_000, seed=1)
                for e in (Experiment(circuit, outside(promise, Liar)), two)
            ]
        said = [[w for w in r.warnings if "PROMISE" in w] for r in both]
        assert said[0] == said[1] and bool(said[0]) == some
        rates[promise] = both[0].ler
        if some:
            assert said[0][0].startswith(
                f"Theirs BROKE A PROMISE ({outside(promise, Liar).promises[-1]}) for "
            )
            n = int(re.search(r"for ([\d,]+) of", said[0][0])[1].replace(",", ""))
            # it is wrong for them, except if both answers have the same weight
            most = (det.sum(axis=1) > 3).sum()
            assert 0.5 * most < n < 1.2 * most
    # the rate is that of the decoder, whatever it promises
    assert len({*rates.values()}) == 1
    # for each syndrome, in the methods that need no samples
    circuit = surface(3, 1, 0.01)
    theirs = outside("lightest", Liar)
    first = [w for w in exact(Experiment(circuit, theirs)).warnings if "PROMISE" in w]
    assert re.search(r"for [\d,]+ of the 256 syndromes that can occur\.", first[0])
    SymbolicLERcalc(decoder=theirs).calculate_LER_from_stim_circuit(circuit)
    assert first[0] in capsys.readouterr().out
    assert first[0] in logical_error_rate(circuit, decoder=theirs).warnings


@searches
def test_sinter_does_not_look(tmp_path):
    (path := tmp_path / "small.stim").write_text(str(surface(3, 1, 0.02)), encoding="utf-8")
    runs = MonteLERcalc(MIN_NUM_LE_EVENT=100, decoder=outside("lightest"), workers=1, seed=1)
    runs.calculate_LER_from_file_sinter(2000, path)
    assert any(
        f"nobody has looked whether Theirs keeps its promises ({LIGHTEST})" in w
        for w in runs.estimate.warnings
    )


def test_when_the_check_of_explains_says_nothing():
    memory = surface(3, 1, 0.01)
    built = Decoder(memory, outside("explains"))
    (warning,) = built.warnings
    assert warning.startswith(f"The check of `{SOME}` says NOTHING for this circuit")
    assert warning in built.review and "○" not in built.review
    # the first observable is the parity of two detectors, so a wrong answer for it is seen
    pair = """X_ERROR(0.1) 0 1\nM 0 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-1] rec[-2]"""

    class Never:
        def __init__(self, model):
            pass

        def decode_batch(self, shots):
            return np.zeros((len(shots), 1), bool)

    built = Decoder(stim.Circuit(pair), outside("explains", Never))
    assert not built.warnings
    assert "a c that differs only in L0 is seen" in built.review
    result = exact(Experiment(stim.Circuit(pair), outside("explains", Never)))
    assert result.ler == pytest.approx(0.18)
    assert any("for 2 of the 4 syndromes" in w for w in result.warnings)


def test_few_errors_are_tried_once():
    circuit = surface(3, 1, 0.01)
    built = Decoder(circuit, outside("corrects(0), corrects(1)"))
    assert f"{about('|T| ≤ 1')}: true for all " in built.review
    assert not built.warnings
    with pytest.raises(PromiseBroken, match=r"Theirs promises ∀ T, \|T\| ≤ 2: .*, but for "):
        Decoder(circuit, outside("corrects(2)"))
    many = Decoder(circuit, outside("corrects(9)"))
    (warning,) = many.warnings
    assert warning.startswith(
        f"Theirs promises {about('|T| ≤ 9')}. Nobody has tried it here: there are "
    )
    assert f"{about('|T| ≤ 9')}: true" not in many.review

    class Restless:  # it corrects although nothing has fired
        def __init__(self, model):
            pass

        def decode_batch(self, shots):
            return ~np.asarray(shots, bool).any(axis=1)

    with pytest.raises(PromiseBroken, match="but for T = ∅ it returns c = 1, and"):
        Decoder(circuit, outside("corrects(0)", Restless))
    # the same for a decoder from a text
    text = "decoder Zero (g : Graph₂, s : Syndrome) ⊨ corrects({}) ≔ {{ return s[0] & 0 }}"
    assert f"{about('|T| ≤ 0')}: true for 1 set T" in Decoder(circuit, tried(text.format(0))).review
    with pytest.raises(PromiseBroken, match="Zero promises"):
        Decoder(circuit, tried(text.format(1)))


@searches
def test_a_decoder_from_a_text_is_checked_too():
    circuit = surface(3, 2, 0.01)
    text = "decoder Zero (g : Graph₂, s : Syndrome) ⊨ total, lightest ≔ { return s[0] & 0 }"
    result = monte_carlo(Experiment(circuit, tried(text)), shots=5000, seed=1)
    assert any(f"Zero BROKE A PROMISE ({LIGHTEST})" in w for w in result.warnings)
    assert f"checked in every shot: {LIGHTEST}" in decoder(text).proof.status


@searches
def test_x_and_z_apart():
    """Each of both decoders is checked. One without an answer has none for the whole shot."""
    from scalerqec import SD6NoiseModel, codes

    circuit = SD6NoiseModel(0.004).apply(codes.surface_code(3).memory(2, "XZ"))
    shots = 4000
    theirs = monte_carlo(
        Experiment(circuit, partial(SeparateXZ, decoder=outside("lightest", Liar))), shots=shots
    )
    assert any(f"BROKE A PROMISE ({LIGHTEST})" in w for w in theirs.warnings)
    fine = monte_carlo(
        Experiment(circuit, partial(SeparateXZ, decoder=outside("lightest"))), shots=shots
    )
    assert not any("PROMISE" in w for w in fine.warnings)
    # all of it as one decoder
    whole = Decoder(circuit, outside("explains, corrects(0)", SeparateXZ))
    assert whole.promised == SOME
    few = tried("""decoder Few (g : Graph₂, s : Syndrome) ≔ {
        n ← 0 ; for d < g.detectors { n ← n + s[d] } ; require n < 3 ; return 0 }""")
    built = Decoder(circuit, partial(SeparateXZ, decoder=few))
    det, obs = circuit.compile_detector_sampler(seed=3).sample(
        shots, separate_observables=True, bit_packed=True
    )
    sides = [np.unpackbits(det & side, axis=1).sum(axis=1) for side in built._decoder._sides]
    silent = (sides[0] > 2) | (sides[1] > 2)
    assert (
        0.01 < silent.mean() < 0.99
        and (built.failures(det, obs) == (silent | obs.any(axis=1))).all()
    )
    assert built.counts["silent"] == silent.sum()
