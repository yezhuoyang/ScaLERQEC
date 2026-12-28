"""The report of a program: its budget against derivatives of the exact sum, and all that it says about
decisions, paths and faults against what is known.
"""

import json
import os

import numpy as np
import pytest

from scalerqec import NoiseModel, compare, diagnose, diagnosis, logical_error_rate
from scalerqec.feedback import PathSum, dynamic
from scalerqec.feedback import diagnosis as module
from scalerqec.feedback.diagnosis import AT_THE_END, NOWHERE, ProgramDiagnosis
from tests.fair import covers
from tests.test_feedback.five import memory


def cat(first, second, readout, last, then="discard", most=2):
    """A cat state with a check, prepared again until this is 0: its noise has different strengths."""

    @dynamic(most=most, then=then)
    def f(c):
        bad = True
        while bad:
            c(
                f"R 0 1 2 3\nX_ERROR({first}) 0 1 2 3\nH 0\nCX 0 1 1 2\nDEPOLARIZE1({second}) 0 1 2",
            )
            bad = c(f"CX 0 3 2 3\nDEPOLARIZE1({second}) 0 2 3\nM({readout}) 3")
        a, b, d = c(f"M({readout}) 0 1 2")
        c.x(1, when=a ^ b)
        if a ^ d:
            b = c(f"X_ERROR({last}) 1\nM({readout}) 1")
            c.observable(0, a, b, a ^ b, True)
        else:
            c.observable(0, b, a)

    return f


STRENGTHS = {"first": 0.06, "second": 0.04, "readout": 0.05, "last": 0.08}


def rate(p):
    """The rate of an error with this probability."""
    return -np.log1p(-2 * p) / 2


def depolarizing(p):
    """The rate of each of the three errors of DEPOLARIZE1."""
    return -np.log1p(-4 / 3 * p) / 4


def slopes(program, strengths, what, h=0.01):
    """d ln(what) / d ln(rate) for every strength, from the exact sum."""
    found = {}
    for name, p in strengths.items():
        up, down = (what(PathSum(program(**{**strengths, name: p * x}))) for x in (1 + h, 1 - h))
        of = depolarizing if name == "second" else rate
        found[name] = float(np.log(up / down) / np.log(of(p * (1 + h)) / of(p * (1 - h))))
    return found


@pytest.fixture(scope="module")
def discarding():
    program = cat(**STRENGTHS)
    return program, diagnose(program, seconds=6, seed=2)


def close(part, right, more=0.0):
    """Whether a power agrees with this one."""
    return abs(part.power - right) < 4.5 * part.error + more


def test_the_budget_is_a_derivative(discarding):
    """For the kinds of noise and for the lines, also if some shots are discarded."""
    _, d = discarding
    right = slopes(cat, STRENGTHS, lambda s: s.ler)
    kept = slopes(cat, STRENGTHS, lambda s: 1 - s.discarded)
    budget = {part.name: part for part in d.budget}
    assert {*budget} == {"reset", "CX", "readout"}
    assert close(budget["reset"], right["first"])
    assert close(budget["CX"], right["second"])
    # an error just before a measurement is a wrong result, too
    assert close(budget["readout"], right["readout"] + right["last"])
    assert abs(d.power - sum(right.values())) < 4.5 * d.error
    assert sum(part.share for part in d.budget) == pytest.approx(1)
    assert sum(part.power for part in d.lines) == pytest.approx(d.power)
    assert sum(part.power for part in d.qubits) == pytest.approx(d.power)
    assert d.acceptance == pytest.approx(1 - PathSum(cat(**STRENGTHS)).discarded, abs=0.01)
    for name, kind in (("first", "reset"), ("second", "CX"), ("readout", "readout")):
        more = kept["last"] if kind == "readout" else 0
        assert d.selection[kind] == pytest.approx(kept[name] + more, abs=0.02)
    assert "The program discards" in str(d) and f"{100 * d.acceptance:.3g} % of the shots" in str(d)


def test_other_strengths(discarding):
    """`what_if` agrees with the exact sum for the other noise, also for what is kept."""
    _, d = discarding

    def changed(p, factor):  # the probability of an error with `factor` times the rate
        return float(-np.expm1(-2 * factor * rate(p)) / 2)

    for name, factor in (("readout", 0.5), ("reset", 0.0), ("readout", 1.5)):
        these = {"reset": ["first"], "readout": ["readout", "last"]}[name]
        other = STRENGTHS | {x: changed(STRENGTHS[x], factor) for x in these}
        right, found = PathSum(cat(**other)), d.what_if({name: factor})
        assert found.reliable and abs(found.ler / right.ler - 1) < 4.5 * found.rel_err
        assert found.kept == pytest.approx(1 - right.discarded, abs=0.015)
    assert float(d.what_if(1)) == d.answer.ler and d.what_if({}).error == 0
    assert "times" in str(d.what_if(0.9)) and d.what_if(0.0).ler == 0
    with pytest.raises(ValueError, match="no noise with the name 'CZ'"):
        d.what_if({"CZ": 2})
    with pytest.raises(TypeError, match="is a number, or factors"):
        d.what_if("CX")


def test_the_interval_for_other_strengths_is_fair():
    """Over many runs. The error of the factor alone would be too small: most of it is that of the logical error rate."""
    program = cat(**STRENGTHS)
    weaker = STRENGTHS | {
        name: float(-np.expm1(-rate(STRENGTHS[name])) / 2) for name in ("readout", "last")
    }
    truth, runs, hits, alone = PathSum(cat(**weaker)).ler, 40, 0, 0
    for seed in range(runs):
        answer = logical_error_rate(program, method="monte_carlo", rel_err=0.1, seed=seed)
        change = diagnose(program, answer=answer, seconds=0.2, seed=seed).what_if({"readout": 0.5})
        hits += change.low <= truth <= change.high
        alone += abs(np.log(change.ler / truth)) < 1.96 * change.error
    # an interval that contains the truth in 95 % of the runs has fewer hits in 1 of 40,000 cases
    assert hits >= 31 and alone < 0.7 * runs


def test_lines_and_decisions(discarding):
    """What is known from the source: the names of the lines, the answers, the ends."""
    program, d = discarding
    first = program.function.__code__.co_firstlineno
    (file, lines), *others = d.source
    assert file == "test_diagnosis.py" and not others
    named = {text.strip(): n for n, text in lines.items()}
    ask, last = named["while bad:"], named["if a ^ d:"]
    assert [x.name for x in d.decisions] == [str(ask), str(last)] and min(lines) in (
        first,
        first + 1,
    )
    assert [x.text for x in d.decisions] == ["while bad:", "if a ^ d:"]
    loop, final = d.decisions
    exact = PathSum(program)
    # a shot that counts has asked once or twice, and its last answer is 0
    assert loop.asked[0] == pytest.approx(1 + loop.yes[0]) and len(loop.turns) == 2
    assert loop.some == pytest.approx(loop.yes) and sum(x for x, _ in loop.turns) == pytest.approx(
        1
    )
    assert final.asked == pytest.approx((1, 1)) and 0 < final.some[0] < final.some[1] < 1
    # of all shots that count, those with a yes and those without one
    for x in (loop, final):
        rest = (1 - x.some[1]) * d.answer.ler / (1 - x.some[0])
        assert x.some[0] * x.ler + (1 - x.some[0]) * rest == pytest.approx(d.answer.ler, rel=1e-6)
    assert d.ends == pytest.approx({AT_THE_END: 1.0}) and d.mistakes == {}
    assert sum(w.share[1] for w in d.ways) == pytest.approx(1) and d.paths == (4, 4)
    ways = {w.answers: w for w in d.ways}
    way = ways[(str(ask), 0), (str(last), 1)]
    assert way.ler == pytest.approx(way.share[1] * d.answer.ler / way.share[0])
    assert exact.ler == pytest.approx(d.answer.ler, rel=0.05)
    # the first text has two lines in the source
    multi = [part.name for part in d.lines if "-" in part.name]
    assert len(multi) in (0, 1) and all(name.startswith(f"{ask + 1}-") for name in multi)
    assert {f.line for p in d.patterns for x in p.examples for f in x.faults} <= {*lines}


def test_the_ends_of_failing_shots():
    """`c.fail()` names its line, and a loop that has given up its own."""

    @dynamic(most=3)
    def f(c):
        c.fail(when=c("X_ERROR(0.05) 0\nM 0"))
        while c("R 1\nX_ERROR(0.3) 1\nM 1"):
            pass
        c.observable(0, c("X_ERROR(0.02) 2\nM 2"))

    d = diagnose(f, seconds=4)
    lines = {text.strip(): n for n, text in d.source[0][1].items()}
    fail = lines['c.fail(when=c("X_ERROR(0.05) 0\\nM 0"))']
    loop = lines['while c("R 1\\nX_ERROR(0.3) 1\\nM 1"):']
    p, stay = 0.05, 0.3**4
    whole = p + (1 - p) * (stay + (1 - stay) * 0.02)
    assert d.answer.ler == pytest.approx(whole, rel=0.1)
    assert d.ends[f"c.fail(), line {fail}"] == pytest.approx(p / whole, abs=0.03)
    assert d.ends[f"a loop has given up, line {loop}"] == pytest.approx(
        (1 - p) * stay / whole, abs=0.03
    )
    assert sum(d.ends.values()) == pytest.approx(1)
    assert f"have ended early: c.fail(), line {fail}." in str(d)
    assert f"have ended early: a loop has given up, line {loop}." in str(d)
    first, again = d.decisions
    assert (first.name, again.name) == (str(fail), str(loop))
    assert first.some[0] == pytest.approx(p, abs=0.02) and first.ler == pytest.approx(1, abs=0.3)
    assert again.turns[0][0] == pytest.approx(p + (1 - p) * 0.7, abs=0.03)
    four = [p for p in d.patterns if p.size == 4]
    faults = four[0].examples[0].faults
    assert [f.round for f in faults] == [0, 1, 2, 3] and faults[-1].text.startswith(
        f"reset (line {loop}, time 4)"
    )


def test_a_line_that_only_failing_shots_say_yes_to():
    """If c.fail is the only way to fail, its line says yes exactly as often as a shot fails, although
    ordinary shots hardly know it. The other lines agree with what is known.
    """

    @dynamic(most=20)
    def f(c):
        while c("R 0\nX_ERROR(0.02) 0\nM 0"):
            pass
        a, b = c("R 1 2\nX_ERROR(0.02) 1 2\nM 1 2")
        c.fail(when=a & b)

    d = logical_error_rate(f, seconds=100).diagnose(seconds=10, seed=4)
    loop, fail = d.decisions
    assert d.answer.ler == pytest.approx(0.02**2) and d.shots >= 1 << 13
    assert fail.some == pytest.approx((d.answer.ler, 1), rel=1e-9) and fail.ler == pytest.approx(1)
    assert fail.turns == (pytest.approx((1 - d.answer.ler, 0)), pytest.approx((d.answer.ler, 1)))
    assert abs(loop.some[0] - 0.02) < 4.5 * np.sqrt(0.02 / d.shots) + 0.02 * d.answer.ler
    assert loop.ler == pytest.approx(d.answer.ler * loop.some[1] / loop.some[0])
    (way, *_) = d.ways
    assert way.answers == ((loop.name, 0), (fail.name, 1)) and way.ler == pytest.approx(1)
    assert way.share == pytest.approx((d.answer.ler * way.share[1], 0.98), rel=0.05)


def test_what_ordinary_shots_never_see(monkeypatch):
    """The share of such a yes is only known to be small, but that of the line that fails is known."""
    monkeypatch.setattr(module, "ORDINARY", 1 << 13)

    @dynamic
    def f(c):
        a, b, coin = c("R 0 1\nX_ERROR(0.004) 0 1\nH 2\nM 0 1 2")
        if a & b:
            c.fail(when=coin)

    d = logical_error_rate(f, seconds=100).diagnose(seconds=15)
    rare, fail = d.decisions
    assert d.answer.ler == pytest.approx(0.004**2 / 2) and d.shots == 1 << 13
    assert np.isnan(rare.ler) and rare.some[1] == pytest.approx(1)
    assert fail.some == pytest.approx((d.answer.ler, 1), rel=1e-9) and fail.ler == pytest.approx(1)
    (line, other) = (x for x in str(d).splitlines() if x.endswith(("if a & b:", "when=coin)")))
    assert "< 0.06 %" in line and "<" not in other and other.split()[-2] == "1"


def test_shares_if_a_decoder_has_the_last_word():
    """Then only the shots that end early are known to fail, and the shares are right, too."""

    @dynamic
    def f(c):
        c.fail(when=c("R 5\nX_ERROR(0.002) 5\nM 5"))
        a, b = c("R 0 1 2 3 4\nX_ERROR(0.1) 0 1 2\nCX 0 3 1 3 1 4 2 4\nM 3 4")
        c.syndrome(a, b)
        if a ^ b:
            c("X 6")
        c.observable(0, c("M 0"))

    d = diagnose(f, seconds=6, seed=5)
    fail, ask = d.decisions
    wrong = 3 * 0.1**2 * 0.9 + 0.1**3
    assert d.answer.ler == pytest.approx(0.002 + 0.998 * wrong, rel=0.1)
    stopped = d.ends[f"c.fail(), line {fail.name}"]
    assert fail.some == pytest.approx((d.answer.ler * stopped, stopped), rel=1e-9)
    assert fail.ler == pytest.approx(1) and fail.some[0] == pytest.approx(0.002, rel=0.3)
    # a and b differ if one of the outer qubits is wrong, or if the other two are
    odd, both = 2 * 0.1 * 0.9, 2 * 0.1**2 * 0.9
    assert ask.some[0] == pytest.approx(0.998 * odd, abs=0.02)
    assert ask.ler == pytest.approx(both / odd, rel=0.15)
    assert sum(x for x, _ in ask.turns) == pytest.approx(1)


def test_ordinary_shots_have_random_results():
    """Also after very many of them: here a turn of the loop has 13, and goes on after half of them."""

    @dynamic(most=40)
    def f(c):
        again = True
        while again:
            again, *_ = c("RX 0 1 2 3 4 5 6 7 8 9 10 11 12\nM 12 0 1 2 3 4 5 6 7 8 9 10 11")
        c.fail(when=c("X_ERROR(0.1) 13\nM 13"))

    d = diagnose(f, seconds=4)
    loop, fail = d.decisions
    for n, (all_, failing) in enumerate(loop.turns[:8]):
        right = 0.5 ** (n + 1)
        assert abs(all_ - right) < 4.5 * right**0.5 * (d.shots**-0.5 + 0.1 * 5000**-0.5)
        assert abs(failing - right) < 0.06
    assert fail.some == pytest.approx((d.answer.ler, 1))


def test_all_shots_fail():
    """Nothing is left for the ordinary shots."""
    weights = module._together(np.ones(4, bool), np.array([0.5, 0.5]), 0.9)
    assert [w.tolist() for w in weights] == [[0] * 4, [0.5, 0.5]]


def test_wrong_decisions_of_a_decoder():
    """In how many failing shots the decoder in the program was wrong: the program itself can tell,
    because it has a second copy of the value that has no noise.
    """

    @dynamic
    def f(c):
        c("R 0 1 2 3 4 5\nH 0\nCX 0 5 0 1 0 2\nX_ERROR(0.1) 0 1 2")  # 5 has the value of the others
        c.detector(c("CX 0 3 1 3\nM(0.05) 3"))
        c.detector(c("CX 1 4 2 4\nM(0.05) 4"))
        value = c.decode(c("M(0.03) 0"))
        if value ^ c("M 5"):  # without noise: the decoder was wrong
            c.count("wrong")
        c.x(1, when=value)
        c.observable(0, c("X_ERROR(0.02) 1\nR 3\nCX 1 3\nM 3"))

    d = diagnose(f, seconds=5, seed=3)
    (told,) = d.decisions
    (line, share), (nowhere, rest) = d.mistakes.items()
    assert nowhere == NOWHERE and share + rest == pytest.approx(1)
    assert "c.decode" in d.source[0][1][int(line.removeprefix("line "))]
    assert share == pytest.approx(told.some[1], abs=1e-9) and 0.3 < share < 0.99
    assert "the decoder was wrong at line" in str(d)


def test_decoders_without_detectors():
    """A decoder that sees nothing is wrong if the value has flipped, and one that sees it never is."""

    @dynamic
    def blind(c):
        v = c.decode(c("R 0 1\nX_ERROR(0.2) 0\nM 0"))
        c.observable(0, v, c("X_ERROR(0.1) 1\nM 1"))

    d = diagnose(blind, seconds=3)
    wrong, _ = d.mistakes.values()
    assert wrong == pytest.approx(0.2 * 0.9 / (0.2 * 0.9 + 0.8 * 0.1), abs=0.03)

    @dynamic
    def seeing(c):
        a = c("R 0 1\nX_ERROR(0.2) 0\nM 0")
        c.detector(a)
        c.observable(0, c.decode(a), c("X_ERROR(0.1) 1\nM 1"))

    d = diagnose(seeing, seconds=3)
    assert [*d.mistakes.values()] == pytest.approx([0, 1]) and "the decoder was wrong" not in str(d)


TEXT = """R 0 1 2
REPEAT 2 {
  X_ERROR(0.1) 0
  TICK
  a = M(0.01) 0
  IF a {
    X 0
  }
}
FAIL IF a
OBSERVABLE_INCLUDE(0) a
"""


def test_text_and_files(tmp_path):
    """A program as text has its lines, too. A saved report says the same as before."""
    d = diagnose(TEXT, seconds=3)
    ((file, lines),) = d.source
    assert file.startswith("<program") and [*lines.values()] == TEXT.splitlines()
    assert {part.name for part in d.lines} == {"1-5", "3-5"} or {p.name for p in d.lines} == {"3-5"}
    assert [x.text for x in d.decisions] == ["IF a {", "FAIL IF a"]
    assert "c.fail(), line 10" in d.ends
    for ending in ("json", "html", "txt"):
        d.save(tmp_path / f"report.{ending}")
    loaded = ProgramDiagnosis.load(tmp_path / "report.json")
    assert str(loaded) == str(d) == repr(d) and loaded.sample is None
    assert loaded.to_json() == d.to_json() and loaded.answer.ler == d.answer.ler
    assert float(loaded.what_if(0.5)) == pytest.approx(float(d.what_if(0.5)), rel=0.05)
    assert "VIEWS.program" in (tmp_path / "report.html").read_text(encoding="utf-8")
    assert json.loads(d.to_json())["format"] == module.FORMAT
    with pytest.raises(ValueError, match="no saved diagnosis"):
        (tmp_path / "other.json").write_text("{}")
        ProgramDiagnosis.load(tmp_path / "other.json")


def test_discards_in_a_file(discarding, tmp_path):
    """The shots that count are in the file, too."""
    _, d = discarding
    d.save(tmp_path / "report.json")
    loaded = ProgramDiagnosis.load(tmp_path / "report.json")
    assert loaded.acceptance == d.acceptance
    a, b = (x.what_if({"readout": 0.5}) for x in (d, loaded))
    assert a.ler == pytest.approx(b.ler, rel=0.1) and a.kept == pytest.approx(b.kept, abs=0.01)


def test_rare_failures():
    """At noise at which ordinary shots do not fail, the faults of failing shots are those that two
    faults explain.
    """
    d = diagnose(memory(1), noise=NoiseModel(1e-5), seconds=12, seed=1)
    assert d.sample.method == "splitting" and covers(d.answer, 3.98909269723e-8)
    assert d.power == pytest.approx(2, abs=0.02) and d.sizes[2] > 0.97
    (asked,) = d.decisions
    # by the exact sum for this program, and for one that discards the shots with a yes
    assert asked.some[1] == pytest.approx(0.9845, abs=0.015) and "five.py" in d.source[0][0]
    # with 100 ordinary shots it is known how often a shot fails after a yes, and otherwise not
    assert np.isnan(asked.ler) or asked.ler < 1e-3


def test_answers_can_explain_themselves():
    """`Answer.diagnose` does the same, and what does not fit is refused."""

    @dynamic
    def f(c):
        if c("X_ERROR(0.2) 0\nM 0"):
            c.fail()

    answer = logical_error_rate(f, seconds=2)
    d = answer.diagnose(seconds=2)
    assert (
        isinstance(d, ProgramDiagnosis)
        and d.answer is answer
        and d.power == pytest.approx(rate(0.2) * 0.6 / 0.2, abs=1e-3)
    )
    # three equal errors are a core, too: none of them can be spared alone
    assert d.sizes[1] > 0.97 and "not fault-tolerant" in str(d)
    with pytest.raises(ValueError, match="blocks are for circuits"):
        diagnose(f, blocks={"a": [0]})
    with pytest.raises(ValueError, match="compare is for circuits"):
        compare({"a": f, "b": f}, seconds=2)


def test_too_rare_for_the_time(monkeypatch):
    from scalerqec.rare.strata import TooLittleTime

    def nothing(*_, **__):
        raise TooLittleTime("finding failing shots (there were 3 among 1000)", 1.0, "more")

    monkeypatch.setattr(diagnosis, "failing_shots", nothing)
    with pytest.raises(TooLittleTime, match="because there were 3 among 1000 shots so far"):
        diagnose(cat(**STRENGTHS), seconds=2)


def test_names_of_several_files():
    """Lines of two files have the names of these."""
    source = (("a/f.py", {3: "x"}), ("b/g.py", {4: "y", 5: "z"}))
    names = [
        module._called(source, module.Where(file, 1, 4, last))
        for file, last in (("a/f.py", 4), ("b/g.py", 5))
    ]
    assert names == ["f.py:4", "g.py:4-5"]
    cells = [f"/tmp/ipykernel_12/{n}.py" for n in (345, 678)]
    files = ["C:\\Users\\me\\f.py" if os.name == "nt" else "/home/me/f.py", *cells, "/else/f.py"]
    several = tuple((f, {1: "x"}) for f in files)
    names = [module._label(several, f) for f in files]
    assert names == ["f.py", "cell", "cell 2", "f.py 2"]
    short = tuple((n, {1: "x"}) for n in names)
    assert [module._label(short, n) for n in names] == names  # as in a report that was loaded
    texts = module._texts(source)
    assert texts("g.py:4-5") == "y ..." and texts("f.py:3") == "x" and texts("f.py:9") == ""
    assert module._cut("abc" * 9, 10) == "abcabca..."
