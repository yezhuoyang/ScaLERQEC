"""What programs may do, what is refused, and what the messages say."""

import linecache
import random
import threading
from dataclasses import dataclass

import numpy as np
import pytest
import stim

from scalerqec import EM3NoiseModel, NoiseModel, logical_error_rate
from scalerqec.feedback import PathSum, dynamic, run
from scalerqec.feedback.program import MOST_ASKED, Used, read
from scalerqec.feedback.reading import Reading
from scalerqec.feedback.source import LAST, last_line

COIN = "RX 0\nM 0"
OUTSIDE = []


def walked(f, noise=None):
    """The exact sum; without observables, there is nothing to be wrong."""
    return PathSum(f, noise)


def test_bits_are_values_in_single_shots_and_paths():
    @dynamic
    def f(c):
        a, b = c("RX 0 1\nM 0 1")
        checks = [
            (a & b) ^ (a & b),
            (a | b) ^ ~(~a & ~b),
            (a == b) ^ ~(a ^ b),
            (a != b) ^ (b ^ a),
            (a & a) ^ a,
            a & ~a,
            (1 & a) ^ a,
            0 & a,
            (a | 1) ^ True,
            (True ^ a) ^ ~a,
            (a & np.bool_(True)) ^ a,
            c.compute(lambda x: x[:, 0] & ~x[:, 1], a, b) ^ (a & ~b),
        ]
        for i, x in enumerate(checks):
            c.observable(i, x)
        assert (a == 7) is False and a != "a"
        assert bool(a) in (True, False) and int(b) == b.__index__() and hash(b) == int(b)
        c.observable(12, sum([a, b]) == a.flip + b.flip)
        assert "Bit(" in repr(a)

    assert walked(f).ler == run(f, 50).ler == 0
    with pytest.raises(TypeError):
        walked(dynamic(lambda c: c(COIN) ^ "a"))
    with pytest.raises(TypeError):
        walked(dynamic(lambda c: c(COIN) & 2))
    with pytest.raises(TypeError):
        walked(dynamic(lambda c: c(COIN) | None))


def test_a_known_bit_asks_for_nothing():
    """`if a ^ b` and then `if a == b` is one question."""

    @dynamic
    def f(c):
        a, b = c("RX 0 1\nM 0 1")
        if a ^ b:
            assert a != b
            assert "differs" in repr(a)
        else:
            assert a == b
        x = a
        if x:
            assert a
            assert repr(a) == "Bit(1)"

    reading = Reading(f)
    PathSum(reading)
    assert len(reading.start.next) == 2
    assert (
        sum(n.piece.kind == "return" for m in reading.start.next.values() for n in m.next.values())
        == 4
    )


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (lambda c: print(c(COIN)), "uses print. A @dynamic function runs once for each path"),
        (lambda c: random.random(), "changes the state of random"),
        (lambda c: np.random.rand(), "changes the state of numpy.random"),  # noqa: NPY002
        (lambda c: OUTSIDE.append(1), "changes OUTSIDE"),
        (lambda c: c(f"X_ERROR({np.random.default_rng().random():.9f}) 0"), "not done the same"),
        (lambda c: c.x(0, when=[True, False]), "1 qubits need as many conditions, not 2"),
        (lambda c: c.x(-1), "a qubit is a number from 0 on"),
        (lambda c: c.observable(64, True), "0 to 63"),
        (lambda c: c("M 0\nDETECTOR rec[-2]"), "is a result from before this text"),
        (lambda c: c("OBSERVABLE_INCLUDE(0) X0"), "can only consist of results"),
        (lambda c: c("CX sweep[0] 1"), "no sweep bits"),
        (lambda c: c("REPEAT 1000000000 {\nH 0\n}"), "1000000000 operations"),
        (lambda c: c("ELSE_CORRELATED_ERROR(0.1) X0"), "must come right after an E"),
        (lambda c: c("H 0\nT 0"), "Dynamic circuits have none yet"),
        (lambda c: c.compute(np.zeros((2, 2, 2, 2)), c(COIN)), "at most one more"),
        (lambda c: c.compute(lambda x: 1, c(COIN)), "must return|returns a bool"),
        (lambda c: c.compute(lambda x: 3 * x, c(COIN)), "must return bools"),
        (lambda c: c.compute(lambda x: x[:0], c(COIN)), "for 1 rows it gave the shape"),
        (lambda c: c.observable(0, c(COIN)), "not the same in all shots without faults"),
        (lambda c: c.observable(0, True) if c(COIN) else None, "measured on some paths and not"),
        (
            lambda c: c.fail(~c("R 1\nX_ERROR(0.1) 1\nM 1")),
            "no shot without faults comes to the end",
        ),
    ],
)
def test_refused(body, message):
    OUTSIDE.clear()
    f = dynamic(body)
    with pytest.raises((ValueError, KeyError), match=message):
        PathSum(f)
        PathSum(dynamic(lambda c: (c.fail(c("R 1\nX_ERROR(0.1) 1\nM 1")), f(c))))


def test_wrong_types():
    for call in (
        lambda c: c.x(0, when="a"),
        lambda c: c.detector(2),
        lambda c: c.count(3),
        lambda c: c.count("a", 0.5),
        lambda c: c(5),
    ):
        with pytest.raises(TypeError):
            PathSum(dynamic(call))
    f = dynamic(lambda c: None)
    with pytest.raises(TypeError, match="give it to logical_error_rate"):
        f(3)
    with pytest.raises(TypeError, match="expected a @dynamic program"):
        PathSum(lambda c: None)
    for wrong in (3, f, int):
        with pytest.raises(TypeError, match="dynamic is for functions"):
            dynamic(wrong)
    for option in ({"most": 0}, {"then": "stop"}, {"wait": -1}, {"most": 1.5}):
        with pytest.raises(ValueError, match=next(iter(option))):
            dynamic(**option)
    assert repr(f) == "<dynamic program <lambda>>"


def test_a_missing_entry_matters_only_if_it_happens():
    table = {(0, 0): 0, (1, 1): 1}

    @dynamic
    def f(c):
        a, b = c("H 0\nCX 0 1\nM 0 1\nR 2")
        c.x(2, when=c.compute(table, a, b))
        c.observable(0, c("M 2"), a)

    assert PathSum(f).ler == run(f, 20).ler == 0
    with pytest.raises(KeyError, match=r"no entry for the results \(0, 1\)"):
        PathSum(f, NoiseModel(0.1))
    never = dynamic(lambda c: c.observable(0, c.compute({(1,): 1}, c("X 0\nM 0"))))
    assert PathSum(never).right == {0: 1}


def test_results_of_another_program():
    kept = []

    @dynamic
    def inner(c, given=None):
        if kept:
            c.x(0, when=kept[0])
        return c(COIN)

    @dynamic
    def uses(c):
        kept[:] = [c(COIN)]
        inner(c)

    with pytest.raises(ValueError, match="Give results to such a function as arguments"):
        PathSum(uses)
    kept.clear()

    @dynamic
    def captures(c):
        bit = c(COIN)
        dynamic(lambda c: c.x(0, when=bit))(c)

    with pytest.raises(ValueError, match="Give results to such a function as arguments"):
        PathSum(captures)


def test_calls_with_the_same_arguments_are_read_once():
    @dynamic
    def step(c, k, bits, *, more=None):
        if c(COIN):
            c.x(1, when=bits[0])
        return [bits[1], {"k": k, "more": more}, np.arange(2), c(COIN)]

    @dynamic
    def f(c):
        a = c(COIN)
        for _ in range(20):
            got = step(c, 3, (a, True), more={"x": 2.5, "s": {1, 2}})
            assert got[1] == {"k": 3, "more": {"x": 2.5, "s": {1, 2}}}
            assert got[2].tolist() == [0, 1]
            assert got[0]
            a = got[-1]

    reading = Reading(f)
    PathSum(reading)
    assert len(reading.activations) == 2
    assert reading.runs < 40  # not 2^20 paths


def test_changed_and_strange_arguments():
    @dynamic
    def appends(c, have):
        have.append(1)

    with pytest.raises(ValueError, match="changes one of its arguments"):
        PathSum(dynamic(lambda c: appends(c, [])))

    class Local:
        """Python cannot find it by its name."""

    @dynamic
    def gives(c):
        return (k for k in range(3))

    with pytest.raises(TypeError, match="gives returns something that cannot be compared"):
        PathSum(gives)

    @dynamic
    def passes(c, thing):
        return thing

    one = Local()

    @dynamic
    def f(c):
        assert passes(c, one) is one
        assert passes(c, Data(3)) == Data(3)
        assert passes(c, stim.Circuit("H 0")) == stim.Circuit("H 0")
        assert passes(c, frozenset([1])) == {1}
        assert passes(c, None) is None
        assert passes(c, [np.True_]) == [True]
        assert passes(c, passes) is passes

    PathSum(f)


@dataclass
class Data:
    value: int


def test_functions_remember_the_values_of_their_time():
    """A function in a loop sees later values of the variables around it, if it runs later."""

    @dynamic
    def f(c):
        new = []
        for k in range(3):

            @dynamic
            def inner(c):
                return c(f"R {k}\n" + "X 0\n" * k + "M 0")

            new.append(inner(c))
            c.x(5, when=c.compute(lambda x: x[:, 0] & (k == 2), new[-1]))
        c.observable(0, *new)
        c.observable(1, c("M 5"))

    exact = PathSum(f)
    assert exact.right == PathSum(Reading(f, join=False)).right
    assert run(f, 5).ler == exact.ler == 0


def test_recursion():
    @dynamic
    def down(c, n):
        c.count("depth")
        if n and c(COIN):
            down(c, n - 1)

    assert PathSum(dynamic(lambda c: down(c, 3))).counts["depth"] == pytest.approx(1.875)

    @dynamic
    def f(c):
        def even(n):
            return n == 0 or odd(n - 1)

        def odd(n):
            return n > 0 and even(n - 1)

        c.compute(lambda x: x if even(2) else ~x, c(COIN))

    with pytest.raises(ValueError, match="call each other"):
        PathSum(f)


def test_nested_loops_count_for_each_entry():
    """30 loops with up to 3 repeats each are fine with most=5."""

    @dynamic(most=5)
    def f(c):
        for _ in range(30):
            left = 3
            while left > 0:
                c.count("body")
                left -= 1
            while any([c("R 1\nX_ERROR(0.5) 1\nM 1"), c("R 1\nM 1")]):
                pass

    exact = PathSum(f)
    assert exact.counts["body"] == pytest.approx(90, rel=0.5)
    assert exact.limit == pytest.approx(1 - (1 - 0.5**6) ** 30, rel=1e-9)


def test_loops_inherit_and_nest():
    @dynamic
    def inner(c):
        while c(COIN):
            c.count("inner")

    @dynamic(most=2, then="discard")
    def outer(c):
        inner(c)
        c.observable(0, False)

    exact = PathSum(outer)
    assert exact.discarded == exact.limit == pytest.approx(1 / 8)
    assert exact.counts["inner"] == pytest.approx(1 / 2 + 1 / 4)
    exact = PathSum(dynamic(inner.function, most=1))
    assert exact.failed == pytest.approx(1 / 4)


def test_a_loop_that_goes_on():
    """With "go on", a shot that reaches the limit leaves the loop with what it has. Inner loops do the same."""

    @dynamic(most=3, then="go on")
    def f(c):
        again = True
        while again:
            c.count("turns")
            again = c("R 0\nX_ERROR(0.5) 0\nM 0")
        c.observable(0, again)

    exact = PathSum(f)
    assert exact.failed == exact.discarded == exact.limit == 0
    assert exact.ler == pytest.approx(1 / 8)
    assert exact.counts["turns"] == pytest.approx(1 + 1 / 2 + 1 / 4)
    answer = logical_error_rate(f, method="monte_carlo", rel_err=0.05, seed=1)
    assert answer.ler == pytest.approx(1 / 8, rel=0.15)

    @dynamic(most=2, then="go on")
    def outer(c):
        f(c)
        while c(COIN):
            c.count("outer")
        c.observable(0, False)

    exact = PathSum(outer)
    assert exact.limit == 0 and exact.counts["outer"] == pytest.approx(3 / 4)
    with pytest.raises(ValueError, match='then must be "fail", "discard" or "go on"'):
        dynamic(then="stop")


def test_loops_without_a_known_source():
    space = {"dynamic": dynamic}
    exec("@dynamic\ndef f(c):\n    while c('RX 0\\nM 0') | True:\n        pass\n", space)
    with pytest.raises(ValueError, match=f"more than {MOST_ASKED} decisions"):
        run(space["f"], 1)


def test_catching_the_stop():
    @dynamic
    def f(c):
        try:
            if c(COIN):
                pass
        except BaseException:
            pass

    with pytest.raises(ValueError, match="catches BaseException"):
        PathSum(f)

    @dynamic
    def g(c):
        try:
            c.fail(c(COIN))
        except Exception:
            raise AssertionError from None

    assert PathSum(g).ler == 0.5


def test_text_with_noise_model():
    model = NoiseModel(0.01, p_idle=0.02)
    text = read("X_ERROR(0.5) 0\nH 0", model, Used(frozenset([4]), frozenset()))
    assert text.circuit == stim.Circuit("H 0\nDEPOLARIZE1(0.01) 0\nDEPOLARIZE1(0.02) 4\nTICK")
    assert text.used.busy == {0, 4}
    text = read("H[ideal] 7\nMZZ 0 1", EM3NoiseModel(0.01), Used())
    assert text.used == Used(frozenset([0, 1]), frozenset([7]))
    assert text.circuit[-1] == stim.CircuitInstruction("R", [8])
    with pytest.raises(ValueError, match="needs qubit 2 for itself"):
        read("MZZ 0 1", EM3NoiseModel(0.01), Used(frozenset(), frozenset([2])))


def test_too_large(monkeypatch):
    monkeypatch.setattr("scalerqec.feedback.exact.LARGEST", 1 << 10)

    @dynamic
    def f(c):
        c("R " + " ".join(map(str, range(70))) + "\nM " + " ".join(map(str, range(70))))

    assert PathSum(f).ler == 0  # nothing here is random

    @dynamic
    def g(c):
        bits = c("".join(f"RX {q}\nM {q}\n" for q in range(12)))
        c.observable(0, *bits, *bits)

    with pytest.raises(ValueError, match="too many different values"):
        PathSum(g)


def test_detectors_and_observables_in_the_text():
    text = "R 0 1\nX_ERROR(0.1) 0\nM 0 1\nDETECTOR[a](1, 2) rec[-1] rec[-2]\nOBSERVABLE_INCLUDE(3) rec[-2]"

    @dynamic
    def f(c):
        a, b = c(text)
        c.detector(a, b, coordinates=[1, 2], tag="a")

    reading = Reading(f)
    assert PathSum(reading).ler == pytest.approx(0)  # the detector says it
    first, second = (s for s in reading.start.piece.steps if s.kind == "detect")
    assert first.what[2].startswith("'DETECTOR[a](1, 2) rec[-1] rec[-2]' in the text at line ")
    assert second.what[2].startswith("line ") and second.what[2].endswith("of test_program.py")
    assert first.what[:2] == second.what[:2] == ((1.0, 2.0), "a")
    assert first[2:] == second[2:] == (3, False)
    assert run(f, 400, seed=1).ler == 0


# in lines of their own, so that ruff leaves them as they are
RANGES = """
def f(c):
    a = c(
        "R 0"
    )
    a, b = c("X_ERROR(0.1) 0"
             "\\nM 0 1")
    c("S 0"); c("S 1")
    if (a
            ^ b):
        c.x(0, when=a)
        c("X 0"
          "\\nX 0")
    c.observable(0, c("M 0"),
                 c("M 1"))
    c.fail(when=a
           & b)
"""


def test_expressions_with_several_lines():
    """The messages and the report name all their lines, with every version of Python."""
    code, given = compile(RANGES, "<ranges>", "exec"), {}
    linecache.cache["<ranges>"] = len(RANGES), None, RANGES.splitlines(keepends=True), "<ranges>"
    exec(code, given)
    reading = Reading(dynamic(given["f"]))
    PathSum(reading)
    found, todo = set(), [reading.start]
    while todo:
        node = todo.pop()
        found |= {(w.line, w.last) for w in node.lines if w.file == "<ranges>"}
        todo += node.next.values()
    found -= {(9, 9)}  # before the `if` paths can join, and this place has one line
    assert found == {(3, 5), (6, 7), (8, 8), (9, 10), (12, 13), (14, 14), (15, 15), (16, 17)}
    assert {line: last_line("<ranges>", line) for line, _ in found} == dict(found)
    linecache.cache.pop("<ranges>"), LAST.pop("<ranges>")
    assert last_line("<nowhere>", 3) == 3
    linecache.cache["<no Python>"] = 3, None, ["IF"], "<no Python>"
    assert last_line("<no Python>", 1) == 1
    linecache.cache.pop("<no Python>"), LAST.pop("<no Python>"), LAST.pop("<nowhere>")


def test_what_cannot_be_compared():
    """Such values make no difference, except that paths do not join, or that calls are refused."""

    class Counter:
        def __call__(self, values):
            return values.any(axis=1)

    @dynamic
    def takes(c, thing):
        return None

    @dynamic
    def f(c):
        import math  # a module in a variable is no problem

        numbers = (k for k in range(3))
        if c(COIN):
            c.count("one", math.floor(1.5))
        c.count("rest", sum(numbers))
        for _ in map(int, "12"):
            if c(COIN):
                c.count("one")
        c.x(1, when=c.compute(Counter(), c(COIN)))

    reading = Reading(f)
    assert PathSum(reading).counts == pytest.approx({"one": 1.5, "rest": 3})
    assert len(reading.start.activation.places) == 1  # after the loop, where `numbers` is used up
    with pytest.raises(TypeError, match="an argument of takes cannot be compared"):
        PathSum(dynamic(lambda c: takes(c, (k for k in range(3)))))
    called = PathSum(dynamic(Counter2()))
    assert called.counts == {"calls": 1}


class Counter2:
    __name__ = "Counter2"

    def __call__(self, c):
        c.count("calls")


def test_variables_without_a_value():
    @dynamic
    def f(c):
        @dynamic
        def inner(c):
            c.count("inner", later if c(COIN) else 1)

        # a function is kept with the values of now, and `later` has none
        c.x(0, when=c.compute(lambda x: x if x is not None else later, c(COIN)))
        later = 5
        inner(c)
        for number in range(2):
            if number:
                break

    assert PathSum(f).counts["inner"] == pytest.approx(3)


def test_functions_that_look_at_all_variables():
    """Then nobody knows which are needed, so paths do not join."""
    _places = 1

    @dynamic
    def f(c):
        if c(COIN):
            c.count("a", len(locals()) - _places)
        c.count("a")

    reading = Reading(f)
    assert PathSum(reading).counts["a"] == pytest.approx(1.5)
    assert not reading.start.activation.places


def test_going_on_after_the_stop():
    @dynamic
    def f(c):
        try:
            if c(COIN):
                pass
        except BaseException:
            c("X 0")

        c.observable(0, c("M 0"), c("M 0"))

    assert PathSum(f).ler == 0


def test_results_of_an_earlier_shot():
    kept = []

    @dynamic
    def f(c):
        if kept:
            c.x(0, when=kept[0])
        kept.append(c(COIN))

    with pytest.raises(ValueError, match="of an earlier run, is used here"):
        run(f, 2)


def test_functions_inside_of_a_program():
    """They can hold results where paths join, and their loops have a maximum."""

    @dynamic(most=3)
    def f(c):
        found = [c("H 0\nM 0")]

        def again():
            found.append(c("H 0\nM 0") ^ found[-1])

        def forever():
            while c("H 1\nM 1"):
                again()

        for _ in range(3):
            if found[-1]:
                again()
        forever()
        c.count("results", len(found))

    joined, apart = PathSum(Reading(f)), PathSum(Reading(f, join=False))
    assert joined.failed == pytest.approx(apart.failed, abs=1e-12)
    assert joined.counts == pytest.approx(apart.counts)
    assert joined.failed == pytest.approx(1 / 16)


def test_a_function_that_runs_a_circuit_as_an_argument():
    @dynamic
    def inner(c, more):
        return more()

    @dynamic
    def f(c):
        inner(c, lambda: c("M 0"))

    with pytest.raises(ValueError, match="It must get the machine as an argument of its own"):
        PathSum(f)


def test_compute_with_an_object_that_cannot_be_pickled():
    class Table:
        def __init__(self):
            self.lock = threading.Lock()

        def __call__(self, rows):
            return rows.any(axis=1)

    table = Table()

    @dynamic
    def f(c):
        a, b = c("H 0 1\nM 0 1")
        c.fail(c.compute(table, a, b))

    assert PathSum(f).failed == pytest.approx(0.75)
