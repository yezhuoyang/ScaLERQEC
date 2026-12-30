"""The scripts in reproductions/ still build the circuits that were counted."""

import json
import sys
from functools import partial
from pathlib import Path
from urllib.error import URLError

import numpy as np
import pytest
import stim
from pymatching import Matching

FOLDER = Path(__file__).parents[1] / "reproductions"
if not FOLDER.exists():
    pytest.skip("the folder reproductions is not part of the package", allow_module_level=True)
sys.path.insert(0, str(FOLDER))

import circuits  # noqa: E402
import run  # noqa: E402
from circuits import circuits_of, compared, fingerprint, numbers_in, store  # noqa: E402
from compare import Item, Ours, Study  # noqa: E402

FAST = 3000  # errors: such a circuit takes about a second, with the program that it comes from
EACH = 2  # circuits with the same size: the job for the published results builds all of them

# Their results have no fingerprint: there is no circuit, or not one for all shots
WITHOUT = {
    "1905.06903": "exact calculations with whole patches",
    "2208.05601": "programs that decide after every round",
    "2305.00784": "programs that decide after every check",
    "2407.18490": "parameters and symmetries of codes",
}


def build(d, p):
    return stim.Circuit.generated(
        "repetition_code:memory", distance=d, rounds=d, before_measure_flip_probability=p
    )


def study(build):
    return Study("0000.00000", "", "", "", [Item("Memory", build=build)])


@pytest.fixture
def counted(tmp_path, monkeypatch):
    """A study with results: two with a fingerprint and an old one without."""
    monkeypatch.setattr(run, "results_of", lambda study: tmp_path / "results.jsonl")
    one = study(build)
    for d in (3, 5, 7):
        run.save(one, one.items[0], {"d": d, "p": 0.01, "value": 0.1}, Ours(0.1, 0.09, 0.11))
    file = tmp_path / "results.jsonl"
    first, *rest = map(json.loads, file.read_text(encoding="utf-8").splitlines())
    del first["circuits"]
    file.write_text("".join(json.dumps(x) + "\n" for x in (first, *rest)), encoding="utf-8")
    return file


def test_a_circuit_that_was_not_counted_is_found(counted):
    def wrong(one):
        return {known["d"]: what for known, what in compared(one, one.items[0]) if what}

    assert wrong(study(build)) == {}
    # as if the script ignored the size, or a probability had changed, or a basis
    assert set(wrong(study(lambda d, p: build(5, p)))) == {7}
    assert "detectors 48 when it was counted, 24 today" in wrong(study(lambda p: build(5, p)))[7]
    small = wrong(study(lambda d, p: build(d, p * 1.0001)))
    assert set(small) == {5, 7} and all(x.startswith("hash") for x in small.values())


def test_older_results_get_a_fingerprint_with_its_date(counted):
    before, one = counted.read_text(encoding="utf-8").splitlines(), study(build)
    assert store(one, one.items[0]) == 1
    first, *rest = counted.read_text(encoding="utf-8").splitlines()
    assert rest == before[1:]
    line = json.loads(first)
    assert line["circuits"] == [fingerprint(build(3, 0.01))] and line.pop("later")
    assert {k: x for k, x in line.items() if k != "circuits"} == json.loads(before[0])
    assert store(one, one.items[0]) == 0


def test_what_a_fingerprint_does_not_depend_on():
    """Two errors that flip the same are one, a loop is what it repeats, and the last digits do not matter."""
    once = stim.DetectorErrorModel("error(0.18) D0 D1 L0\nerror(0.1) D1 D2\nerror(0.1) D2 D3")
    twice = stim.DetectorErrorModel("repeat 2 {\n error(0.1) D1 D2\n shift_detectors 1\n}")
    again = stim.DetectorErrorModel("error(0.1) L0 D1 D0\nerror(0.10000000000000002) D0 D1 L0")
    assert fingerprint(once) == fingerprint(again + twice)
    assert fingerprint(once) != fingerprint(stim.DetectorErrorModel("error(0.1) D0 L0") + twice)


def test_a_circuit_with_t_gates():
    """It is a text. Its remarks do not matter, but its gates and its rates do."""
    text = "# of somebody\nR 0 1\nT 0  # here\nDEPOLARIZE2(0.01) 0 1\nT_DAG 0\nM(0.02) 0 1\nDETECTOR rec[-1]"
    one = fingerprint(text)
    assert {k: v for k, v in one.items() if k != "hash"} == dict(
        qubits=2, detectors=1, observables=0, errors=3
    )
    assert one == fingerprint(text.replace("  # here", ""))
    for other in (text.replace("T 0", "S 0"), text.replace("0.01", "0.03")):
        assert one["hash"] != fingerprint(other)["hash"]


class Expects:
    """A decoder of a script that expects errors with the probability `prior`."""

    def __init__(self, dem, prior=0.1):
        self.priors = np.full(dem.num_errors, prior)

    def decode_batch(self, shots):
        return np.zeros((len(shots), 1), bool)


def test_a_decoder_that_expects_other_errors_is_found(tmp_path, monkeypatch):
    """Its circuit is the same."""
    monkeypatch.setattr(run, "results_of", lambda study: tmp_path / "results.jsonl")
    monkeypatch.setattr(circuits, "_papers", lambda: ("2204.13834",))
    monkeypatch.setattr(Expects, "__module__", "s2204_13834")

    def study(decoder):
        return Study("0000.00000", "", "", "", [Item("Memory", build=build, decoder=decoder)])

    def wrong(one):
        ((_, what),) = compared(one, one.items[0])
        return what

    one = study(Expects)
    run.save(one, one.items[0], {"d": 3, "p": 0.01, "value": 0.1}, Ours(0.1, 0.09, 0.11))
    assert wrong(one) == wrong(study(lambda p: partial(Expects, prior=0.1))) == ""
    assert wrong(study(lambda p: partial(Expects, prior=0.2))).startswith(
        "the decoder expected other"
    )
    assert wrong(study("pymatching")).startswith("the decoder expected other")


def test_where_a_decoder_has_its_numbers():
    matching = Matching(stim.DetectorErrorModel("error(0.1) D0 D1 L0\nerror(0.2) D1"))
    of_ldpc = pytest.importorskip("ldpc").BpDecoder(
        np.eye(3, dtype=np.uint8), error_channel=[0.1, 0.2, 0.3], input_vector_type="syndrome"
    )
    assert numbers_in(matching)["numbers"] == 2 and numbers_in(of_ldpc)["numbers"] == 3
    assert numbers_in([matching, {"b": of_ldpc}]) == numbers_in([of_ldpc, (matching,)])
    assert numbers_in([matching])["numbers"] == 2 and numbers_in([[0, 1], "a"]) is None


def test_the_errors_that_a_window_leaves_behind():
    """2308.08648 decodes three cycles at a time. The decoder expects data errors before them, and once it did not: its script put them
    in front of the preparation of these qubits.
    """
    pytest.importorskip("ldpc")
    script, code, p = run.load("2308.08648") and sys.modules["s2308_08648"], "[[625,25,6]]", 0.004
    dem = script.memory(code, 3).circuit(script.noise(p)).detector_error_model()

    def priors(left):
        guess = script.Windows(dem, code, p, share=5, scale=0.9, left=left).guess
        return np.array(guess.error_channel)

    without, with_ = priors(0), priors(5)
    more = with_ > without + 1e-9
    assert more.sum() == 625  # one for every data qubit
    # a depolarized qubit has an X error with two thirds of the probability
    q = 2 / 3 * 5 * p
    assert with_[more] == pytest.approx(without[more] + q - 2 * q * without[more])


def rows():
    for paper in run.studies():
        try:
            items = run.load(paper).items
        except ModuleNotFoundError as error:
            if error.name != "ldpc":
                raise
            continue
        for number, item in enumerate(items):
            yield pytest.param(paper, item, id=f"{paper}-{number}")


ROWS = list(rows())


def check(paper, item, *limits):
    try:
        found = {
            json.dumps(known): what for known, what in compared(run.load(paper), item, *limits)
        }
    except (URLError, TimeoutError) as error:  # it may use circuits that the authors have published
        pytest.skip(f"needs the network: {error}")
    assert not any(found.values()), {k: x for k, x in found.items() if x}


@pytest.mark.parametrize("paper, item", ROWS)
def test_the_small_circuits_are_those_that_were_counted(paper, item):
    check(paper, item, FAST, EACH)


@pytest.mark.examples
@pytest.mark.parametrize("paper, item", ROWS)
def test_all_circuits_are_those_that_were_counted(paper, item):
    check(paper, item)


@pytest.mark.parametrize("paper, item", ROWS)
def test_every_result_has_a_fingerprint(paper, item):
    """Or the reason is above."""
    lines = run.lines(run.load(paper), item)
    if paper in WITHOUT:
        assert not circuits_of(item, lines[0]["labels"])
    else:
        assert lines and all(x["circuits"] for x in lines)
