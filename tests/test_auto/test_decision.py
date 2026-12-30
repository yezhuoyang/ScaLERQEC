"""Does the front door choose well, keep its time, and notice when something is wrong?

The first half plays with stand-ins for the methods, which return what the test wants without any
work. The second half solves problems whose exact answer is known.
"""

import gc
import itertools
import re
import time
import weakref
from math import comb
from types import SimpleNamespace

import numpy as np
import pytest
import stim

from scalerqec import auto
from scalerqec.auto import logical_error_rate
from scalerqec.decoding import Guesses
from scalerqec.leakage import LeakageExperiment
from scalerqec.rare import Estimate, Exact, Experiment, ladder, monte_carlo
from scalerqec.rare.estimate import Z95, Spectrum, Stratum
from scalerqec.rare.strata import TooLittleTime

from ..test_rare.small import (
    Hidden,
    Quiet,
    burst,
    coin_toss,
    exclusive,
    loops,
    repetition,
    surface,
    toric,
)


class Stage:
    """Stand-ins for all methods, and for the clock: a run takes no time, it only advances the
    clock. A method finds `ler` with the relative error `error` after one second; `lers` are the
    values that it returns one after the other (0: it gives up after `patience` seconds, with the
    `high` = `limit`), `refuses` what it raises instead. At the scale s of the noise its error is
    s^-fade times as large, and the logical error rate is proportional to the cube of the noise. The
    decoder takes `decode` seconds for a syndrome. `calls` lists every run: method, seconds,
    rel_err, scales, seed; `tables` how long the tables of `min_weight` might have taken. `common`:
    which part of the failures at strong noise come from as many faults as those that decide here.
    """

    def __init__(self, monkeypatch, ler=1e-6, speed=1e6, loud=10.0, decode=1e-5):
        (
            self.ler,
            self.speed,
            self.now,
            self.calls,
            self.methods,
            self.tables,
            self.common,
            self.repeated,
        ) = ler, speed, 0.0, [], {}, [], 1.0, []
        monkeypatch.setattr(
            auto, "time", SimpleNamespace(perf_counter=lambda: self.now, sleep=lambda seconds: None)
        )
        # the errors of these stand-ins are exactly proportional to 1 / sqrt(time)
        monkeypatch.setattr(auto, "LONGER", {})
        monkeypatch.setattr(auto, "_common", lambda e, scale: self.common)
        monkeypatch.setattr(auto._Decision, "free", lambda decision, wanted: None)
        monkeypatch.setattr(auto._Decision, "decode_seconds", decode)
        monkeypatch.setattr(
            auto._Decision,
            "tables",
            lambda decision, *seconds: self.tables.append(seconds) or "min_weight" in self.methods,
        )
        monkeypatch.setattr(auto._Decision, "frequent", lambda decision: loud)
        monkeypatch.setattr(
            auto._Decision,
            "stratified",
            lambda decision, known, seconds: (
                self.methods["stratified"]["error"] / np.sqrt(seconds)
                if "stratified" in self.methods
                else np.inf
            ),
        )
        monkeypatch.setattr(
            auto, "chains_of", lambda e, seconds: self if "min_weight" in self.methods else None
        )
        monkeypatch.setattr(auto, "monte_carlo", self.monte_carlo)
        # instead of an experiment: `monte_carlo` below only needs the scale
        monkeypatch.setattr(auto, "louder", lambda e, scale: scale)
        monkeypatch.setattr(
            auto,
            "METHODS",
            {
                name: lambda e, name=name, **options: self.run(name, **options)
                for name in auto.METHODS
            },
        )
        monkeypatch.setattr(auto._Decision, "loud", lambda decision, ladder: self.loud(decision))

    def add(self, method, error, lers=(), refuses=(), limit=1e-4, patience=1.0, fade=0):
        self.methods[method] = {
            "error": error,
            "lers": list(lers),
            "refuses": list(refuses),
            "limit": limit,
            "patience": patience,
            "fade": fade,
        }
        return self

    def loud(self, decision):
        return self.found(
            "monte_carlo",
            self.ler * decision.loudest**3 * getattr(self, "trouble", 1.0),
            0.05,
            scale=decision.loudest,
            shots=getattr(self, "shots", 10**6),
            seconds=getattr(self, "took", 0),
        )

    @staticmethod
    def found(method, ler, error, scale=1.0, **more):
        return Estimate(
            ler,
            ler * np.exp(-Z95 * error),
            min(1.0, ler * np.exp(Z95 * error)),
            method,
            ler * error,
            scale=scale,
            **more,
        )

    def monte_carlo(self, scale, failures=None, shots=None, seconds=None, seed=0):
        if shots is not None:  # a check once more
            self.now += shots / self.speed
            self.repeated.append(shots)
            return self.found(
                "monte_carlo",
                self.ler
                * scale**3
                * getattr(self, "really", getattr(self, "trouble", 1.0) if scale > 1 else 1.0),
                1 / np.sqrt(shots * self.ler * scale**3),
                scale,
                shots=shots,
            )
        self.calls.append(("monte_carlo", seconds, failures, scale, seed))
        ler = self.ler * scale**3
        shots = min(
            np.inf if seconds is None else self.speed * seconds,
            np.inf if failures is None else failures / ler,
        )
        k = shots * ler
        self.now += shots / self.speed
        details = {"kept": shots, "failures": int(k), "speed": self.speed}
        if k < 1:
            return Estimate(
                0.0,
                0.0,
                3.69 / shots,
                "monte_carlo",
                shots=shots,
                seconds=shots / self.speed,
                details=details,
            )
        return self.found(
            "monte_carlo",
            ler,
            1 / np.sqrt(k),
            scale,
            shots=shots,
            seconds=shots / self.speed,
            details=details,
        )

    def run(self, method, seconds, rel_err, scales, seed, rough=()):
        assert not rough or method == "ladder"
        self.calls.append((method, seconds, rel_err, tuple(scales), seed))
        scales = (*scales, *rough)
        me = self.methods.get(method)
        if me is None:
            raise ValueError(f"{method} cannot do this")
        if me["refuses"] and (error := me["refuses"].pop(0)) is not None:
            raise error
        ler = me["lers"].pop(0) if me["lers"] else self.ler
        if ler == 0:
            used = min(seconds or np.inf, me["patience"])
            self.now += used
            return Estimate(
                0.0,
                0.0,
                me["limit"],
                method,
                seconds=used,
                max_scale=max(scales),
                curve=tuple(Estimate(0.0, 0.0, me["limit"], method, scale=s) for s in scales),
            )
        used = min(seconds or np.inf, (me["error"] / rel_err) ** 2 if rel_err else np.inf)
        self.now += used
        curve = tuple(
            self.found(
                method,
                ler * s**3,
                me["error"] * s ** -me["fade"] / np.sqrt(used or 1.0),
                s,
                seconds=used,
            )
            for s in scales
        )
        return auto.replace(curve[0], curve=curve, max_scale=max(scales))

    def of(self, method):
        return [call for call in self.calls if call[0] == method]


ANY = Experiment(repetition(3, 1, 0.01))  # what the stand-ins are asked about


def solve(seconds=100.0, rel_err=None, e=ANY, **options):
    start = auto.time.perf_counter()
    answer = logical_error_rate(e, seconds=seconds, rel_err=rel_err, **options)
    assert answer.seconds == auto.time.perf_counter() - start and (
        seconds is None or answer.seconds < 1.1 * seconds
    )
    return answer


def test_the_smallest_promised_error_wins_if_it_is_worth_the_assumptions(monkeypatch):
    # relative errors after one second; that of Monte Carlo is 1 (one failure per second)
    def choice(**errors):
        stage = Stage(monkeypatch)
        for name, error in errors.items():
            stage.add(name, error)
        return solve().method

    assert choice() == "monte_carlo"
    # what the pilot of the ladder is worth does not matter then
    assert choice(ladder=0.9) == "monte_carlo" and solve().checks == ()
    # 0: it is exact here
    assert choice(ladder=0.85) == choice(ladder=0.7) == choice(ladder=0.0) == "ladder"
    assert (
        choice(ladder=0.7, stratified=0.7) == "stratified"
        and choice(ladder=0.5, stratified=0.7) == "ladder"
    )
    assert choice(ladder=0.5, stratified=0.7, min_weight=0.45) == "ladder"
    assert choice(ladder=0.5, stratified=0.7, min_weight=0.3) == "min_weight"
    # real pilots spend much of their time on preparations
    monkeypatch.setattr(auto, "LONGER", {"ladder": 0.6})
    (promise,) = [c.rel_err for c in solve().plan if c.method == "ladder"]
    assert promise == pytest.approx(0.6 * 0.5 / np.sqrt(0.9 * 75))


def test_pilots_plan_and_check_but_never_enter_the_result(monkeypatch):
    stage = Stage(monkeypatch).add("ladder", 0.1, lers=[1.02e-6, 0.97e-6]).add("min_weight", 0.3)
    answer = solve()
    pilot, main = stage.of("ladder")
    assert answer.ler == 0.97e-6 and answer.method == "ladder"
    # a tenth of the time; what the three pilots left, without a part for the check
    assert pilot[1] == pytest.approx(10) and main[1] == pytest.approx(0.95 * 75)
    # the interval of the method
    assert (answer.low, answer.high) == pytest.approx(
        [0.97e-6 * np.exp(sign * Z95 * 0.1 / np.sqrt(main[1])) for sign in (-1, 1)]
    )
    seeds = [call[-1] for call in stage.calls]
    assert len(set(seeds)) == len(seeds)
    assert [(c.method, c.against, c.scale) for c in answer.checks] == [
        ("monte_carlo", "ladder", 1),
        ("min_weight", "ladder", 1),
        ("monte_carlo", "ladder", 10),
    ]
    assert all(
        c.expected == pytest.approx(0.97e-6 * c.scale**3) and c.passed for c in answer.checks
    )
    assert solve(seed=1).method == "ladder" and {
        call[-1] for call in stage.calls[len(seeds) :]
    }.isdisjoint(seeds)


def test_monte_carlo_is_enough_if_it_reaches_the_precision_in_time(monkeypatch):
    stage = Stage(monkeypatch, ler=1e-3).add("ladder", 0.001)
    answer = solve(rel_err=0.05)
    assert (
        answer.method == "monte_carlo"
        and stage.of("ladder") == []
        and "precise enough" in answer.reason
        and answer.checks == ()
    )
    # it stops at this failure
    assert stage.of("monte_carlo")[1][2] == pytest.approx(2 + 0.999 / 0.05**2, abs=1)
    # With 20 failures in the pilot, the logical error rate can be 1.6 times smaller than it seems.
    # So the 400 failures, at 1e6 shots per second, take 6 or 10 s, but perhaps 10 or 16 s, and
    # pilots and checks take about 10 s. A longer limit is no reason to take more time.
    for seconds in (30, 1000, None):
        for ler, method in ((4e-5, "ladder"), (6.6e-5, "monte_carlo")):
            assert (
                Stage(monkeypatch, ler=ler).add("ladder", 0.001)
                and solve(seconds, rel_err=0.05).method == method
            )
    Stage(monkeypatch, ler=6.6e-5).add("ladder", 0.001)
    assert solve(8, rel_err=0.05).method == "ladder"
    answer = solve(rel_err=None) if Stage(monkeypatch, ler=0.3).add("ladder", 0.001) else None
    assert answer.method == "monte_carlo" and "frequent" in answer.reason


def test_the_most_precise_pilot_tells_how_rare_failures_are(monkeypatch):
    """Monte Carlo saw five failures.

    The ladder says that they are rarer: first it saw little itself, then it is sure.
    """
    for error, ler, right, method in (
        (4.0, 3e-8, 1e-6, "monte_carlo"),
        (0.1, 1e-7, 1e-7, "ladder"),
    ):
        Stage(monkeypatch).add("ladder", error, lers=[ler])
        answer = solve()
        (promise,) = [c.rel_err for c in answer.plan if c.method == "monte_carlo"]
        assert answer.method == method and promise == pytest.approx(
            1 / np.sqrt(right * 1e6 * 0.9 * 85), rel=0.01
        )


def test_every_scale_gets_the_method_that_knows_most_there(monkeypatch):
    """Before, one method was chosen for all of them: with code capacity noise and d = 25 the answer
    at 0.3 times the noise was only a `high`, while the pilot of `min_weight` had the value within
    3 %.
    """
    # so the one is good at strong noise, the other at weak noise
    Stage(monkeypatch, ler=1e-9).add("ladder", 0.5, fade=1.2).add("min_weight", 30.0, fade=-2)
    answer = solve(scales=(1, 0.1), rel_err=0.05)
    weak = answer.at(0.1)
    assert (answer.method, weak.method, weak.reason) == (
        "ladder",
        "min_weight",
        "At this scale it found more than the ladder.",
    )
    # the main run, for comparison
    assert (
        auto._error(weak) < 0.3 < 0.9 < auto._error(answer.curve[1])
        and answer.curve[1].scale == 0.1
    )
    # it could not see anything there
    assert weak.warnings == () and ("monte_carlo", "min_weight", 0.1) not in {
        (c.method, c.against, c.scale) for c in answer.checks
    }


def test_every_scale_counts(monkeypatch):
    # Failures are a thousand times rarer at a tenth of the noise, and there Monte Carlo would need
    # 400 s.
    Stage(monkeypatch, ler=1e-3).add("ladder", 0.1)
    assert (
        solve(rel_err=0.05).method == "monte_carlo"
        and solve(rel_err=0.05, scales=(1, 0.1)).method == "ladder"
    )
    Stage(monkeypatch, ler=1e-3).add("ladder", 0.1)
    answer = solve(seconds=10, scales=(1, 0.1))
    assert answer.method == "ladder"
    shots = sum((1 - e.ler) / e.ler / e.rel_err**2 for e in (answer, answer.at(0.1)))
    # at 1e6 shots per second
    assert (
        f"about {shots:.0e} shots for this accuracy at all scales, {auto._duration(shots / 1e6)} "
        "here" in answer.reason
    )
    Stage(monkeypatch, ler=1e-9).add("ladder", 9.0)
    # an interval as wide as this one takes hardly a shot, but that would not help anybody
    assert re.fullmatch(
        r"Plain Monte Carlo saw no failures in 5e\+06 shots, and nothing else promised more; the ladder took \d+ s\.",
        solve().reason,
    )
    # the ladder is better at the first scale, and much worse at the second
    Stage(monkeypatch).add("ladder", 0.1, fade=1).add("min_weight", 0.3)
    assert solve().method == "ladder" and solve(scales=(1, 0.1)).method == "min_weight"


def test_a_precision_out_of_reach_is_said_and_the_time_is_used(monkeypatch):
    stage = Stage(monkeypatch, ler=1e-9).add("ladder", 1.0)
    answer = solve(rel_err=0.01)
    # the method must not stop early because of a precision that it cannot reach
    assert stage.of("ladder")[-1][2] is None
    (warning,) = answer.warnings
    assert re.match(r"the relative error is 1\d %, not 1 %: that takes about \d hours", warning)
    # precise enough at the first scale, but not at the second
    Stage(monkeypatch, ler=1e-9).add("ladder", 0.1, fade=1)
    (warning,) = solve(rel_err=0.05, scales=(1, 0.1)).warnings
    assert re.match(
        r"the relative error is 10 % at 0\.1 times the noise, not 5 %: that takes about \d minutes",
        warning,
    )
    stage = Stage(monkeypatch, ler=1e-9).add("ladder", 0.1)
    assert solve(rel_err=0.05).warnings == () and stage.of("ladder")[-1][2] == 0.05
    Stage(monkeypatch, ler=1e-9).add("ladder", 8.0)
    answer = solve(rel_err=0.01, scales=(1, 0.1))
    assert [w[:21] for w in answer.warnings] == ["the relative error is", "hardly more than the "]
    # such times were wrong by factors of up to 200
    assert answer.warnings[0].endswith(
        "that takes more than ten times as long, but from such a rough result nobody can tell"
    )
    # what was said about scale 1 is not repeated
    assert [w[:29] for w in answer.at(0.1).warnings] == ["at 0.1 times the noise hardly"]
    assert str(answer.at(0.1)).startswith("at 0.1 times the noise: LER = 1.")
    # how long it takes, nobody can tell from such a pilot
    assert "monte_carlo: hardly a failure in the time left" in map(str, answer.plan)
    # after 10 s of 100 their own errors are 63 % and 32 %
    for error, promise in ((2.0, "of the order of 23 %"), (1.0, "11 %")):
        Stage(monkeypatch, ler=1e-9).add("ladder", error)
        assert f"ladder: relative error {promise} in the time left" in map(str, solve().plan)
    Stage(monkeypatch, ler=1e-9).add("ladder", 0.1)
    assert (
        "monte_carlo: hardly a failure in the time left, 5 days for the precision asked for"
        in map(str, solve(rel_err=0.05).plan)
    )


@pytest.mark.parametrize("rel_err", [0.05, 0.002])
def test_pilots_stop_at_twice_the_error_that_was_asked_for(rel_err, monkeypatch):
    """Those that stopped at 5 % at the latest told that `min_weight` needs 67 s for 0.2 %.

    It needs 6 s, and used 54, because the precision seemed to be out of reach.
    """
    stage = Stage(monkeypatch, ler=1e-9).add("ladder", 0.001)
    assert solve(rel_err=rel_err).method == "ladder" and [
        call[2] for call in stage.of("ladder")
    ] == [2 * rel_err, rel_err]


def test_the_main_run_leaves_time_for_a_check_if_it_can(monkeypatch):
    """The ladder had too little time for its pilot.

    `min_weight` needs 9 s for the precision that was asked for, or 25 or 64 s: then a check could
    cost precision.
    """

    def runs():
        """For every case the time of the main run, and how often the ladder was asked."""
        for method, error, strength, late, options in (
            ("min_weight", 0.15, 1.0, True, {"rel_err": 0.05}),
            ("min_weight", 0.4, 1.0, True, {"rel_err": 0.05}),
            ("min_weight", 0.25, 1.0, True, {"rel_err": 0.05}),
            ("min_weight", 0.15, 1.0, True, {"rel_err": 0.05, "check": False}),
            ("min_weight", 0.15, 1.0, True, {}),  # nobody says which precision is enough
            # the pilot of the ladder can check it
            ("min_weight", 0.15, 0.5, False, {"rel_err": 0.05}),
            ("ladder", 9.0, 1.0, False, {"rel_err": 0.2}),  # the ladder cannot check itself
        ):
            stage = (
                Stage(monkeypatch, ler=1e-12, loud=None)
                .add("ladder", strength, refuses=[TooLittleTime("the ladder", 40)] * late)
                .add("min_weight", error)
            )
            assert solve(**options).method == method
            yield stage.of(method)[1][1], len(stage.of("ladder"))

    some = list(runs())
    # then the main run always has all the time that is left
    monkeypatch.setattr(auto, "SPARE", np.inf)
    most = list(runs())
    assert (
        some[0] == (pytest.approx(most[0][0] - 0.95 * (0.05 * auto.QUICK + auto.MORE * 40)), 2)
        and some[1:] == most[1:]
    )
    # the second one took 64 s: that is hardly enough for the check, but it is tried
    assert [n for _, n in some] == [2, 2, 2, 1, 1, 1, 2]


def test_a_main_run_is_not_much_shorter_than_its_pilot(monkeypatch):
    """The pilot of `min_weight` took 0.45 s and was precise to 1.3 %.

    So 0.02 s would do for 5 %, said the forecast. When the check needed nearly all the time, the
    main run got 0.08 s, spent them on its preparations, and ended at 3 to 13 %.
    """
    stage = Stage(monkeypatch)
    decision = auto._Decision(ANY, 0.05, 10.0, (1.0,), 0, True)
    decision.pilots["min_weight"], decision.plan["min_weight"] = (
        stage.found("min_weight", 1e-9, 0.013, seconds=0.45),
        auto.Candidate("min_weight", 0.002, 0.02),
    )
    # what the ladder needs for a check
    for decision.short, rest in ((8.5, 9.5), (8.0, 0.95 * (10 - 0.5 - auto.MORE * 8))):
        assert decision.time_for("min_weight") == pytest.approx(rest)


def test_refusals(monkeypatch):
    late = TooLittleTime("the ladder", 15)
    # a little more time for the pilot, and it works
    stage = Stage(monkeypatch, ler=1e-9).add("ladder", 1.0, refuses=[late])
    assert solve().method == "ladder" and [call[1] for call in stage.of("ladder")][:2] == [
        10,
        pytest.approx(auto.MORE * 15),
    ]
    # also if `min_weight` is there, which is worse
    stage.add("ladder", 1.0, refuses=[late]).add("min_weight", 9.0)
    assert solve().method == "ladder" and len(stage.of("ladder")) == 6
    # if `min_weight` is better, this is only a check, which may take a fifth of the time
    for needs, runs in ((17, 2), (19, 1)):
        stage = (
            Stage(monkeypatch, ler=1e-9)
            .add("ladder", 1.0, refuses=[TooLittleTime("the ladder", needs)])
            .add("min_weight", 0.1)
        )
        assert solve().method == "min_weight" and len(stage.of("ladder")) == runs
    # too long for a pilot, but not for the main run
    stage = Stage(monkeypatch, ler=1e-9).add(
        "ladder", 1.0, refuses=[TooLittleTime("the ladder", 40)]
    )
    assert solve().method == "ladder" and len(stage.of("ladder")) == 2
    stage = (
        Stage(monkeypatch, ler=1e-9)
        .add("ladder", 1.0, refuses=[late])
        .add("min_weight", 1.0, refuses=[TooLittleTime("min_weight", 1000)])
    )
    # without a rival a longer pilot could not change anything
    assert solve().method == "ladder" and len(stage.of("ladder")) == 2
    # not worth it: Monte Carlo will reach 3 %, and the ladder about 20 %
    stage = Stage(monkeypatch, ler=1e-5).add("ladder", 1.0, refuses=[late])
    assert solve().method == "monte_carlo" and len(stage.of("ladder")) == 1
    # Both ask for too much time for a pilot, and nothing is known about them. For the toric code
    # with d = 8, `min_weight` then reached 5 % within 10 s, and the ladder 13 to 29 %. But if Monte
    # Carlo sees failures, this is not so clear, and it promises 10 % here.
    for ler, method in ((1e-9, "min_weight"), (1.4e-6, "monte_carlo")):
        stage = (
            Stage(monkeypatch, ler=ler)
            .add("ladder", 1.0, refuses=[TooLittleTime("the ladder", 40)])
            .add("min_weight", 0.3)
        )
        monkeypatch.setattr(
            auto._Decision,
            "tables",
            lambda decision, *seconds: (
                seconds[1] > 40 or decision.refused("min_weight", TooLittleTime("min_weight", 40))
            ),
        )
        assert solve().method == method
    # Refused in the main run: the next best method takes over.
    stage = (
        Stage(monkeypatch, ler=1e-9)
        .add("ladder", 0.1, refuses=[None, ValueError("no")])
        .add("min_weight", 0.3)
    )
    answer = solve()
    assert answer.method == "min_weight" and "ladder: no" in map(str, answer.plan)
    # It asks for more than there is, but nothing else promises a value, so it may try, and it
    # works. Or it does not, and Monte Carlo has the rest.
    for again, method, runs in (
        ([], "ladder", 2),
        ([TooLittleTime("the ladder", 80)], "monte_carlo", 2),
    ):
        stage = Stage(monkeypatch, ler=1e-12).add(
            "ladder", 1.0, refuses=[TooLittleTime("the ladder", 150), *again]
        )
        answer = solve()
        assert (
            answer.method == method
            and len(stage.of("ladder")) == runs
            and (answer.ler > 0) == (method == "ladder")
        )
        assert ("ladder: no prediction" in map(str, answer.plan)) == (method == "ladder")
    # Nothing works: only a `high`, and how much time would be needed.
    stage = Stage(monkeypatch, ler=1e-12).add(
        "ladder", 1.0, refuses=[TooLittleTime("the ladder", 1000)] * 2
    )
    answer = solve()
    assert (
        len(stage.of("ladder")) == 1
        and answer.method == "monte_carlo"
        and answer.ler == answer.low == 0
        and 0 < answer.high < 1e-7
    )
    assert "the ladder would need about 17 minutes" in answer.warnings
    with pytest.raises(ValueError, match="cannot do this"):
        Stage(monkeypatch), solve(method="splitting")


def test_importance_sampling_is_tried_where_matching_cannot_help(monkeypatch):
    for refusal, method in (
        (ValueError("no failing list grows from a shorter one"), "importance"),
        (TooLittleTime("the ladder", 1000), "stratified"),
    ):
        stage = (
            Stage(monkeypatch)
            .add("ladder", 0.1, refuses=[refusal])
            .add("stratified", 0.7)
            .add("importance", 0.1)
        )
        answer = solve()
        assert answer.method == method and len(stage.of("importance")) == (
            2 if method == "importance" else 0
        )
    stage = Stage(monkeypatch).add("ladder", 0.5).add("importance", 0.1)
    assert solve().method == "importance" and len(stage.of("importance")) == 2
    stage.add("min_weight", 0.2)
    assert solve().method == "min_weight" and len(stage.of("importance")) == 2


def test_shots_with_one_or_two_faults_are_tried_if_nothing_is_proven_about_the_decoder(monkeypatch):
    # hardly a shot has so few
    nine = Experiment("REPEAT 20 {\n X_ERROR(0.3) 0\n}\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]")
    # there is a proof for matching
    for e, others, tried in ((ANY, {}, 1), (nine, {}, 0), (ANY, {"min_weight": 0.5}, 0)):
        stage = (
            Stage(monkeypatch, ler=1e-9)
            .add("ladder", 0.1)
            .add("importance", 0.5)
            .add("stratified", 0.5)
        )
        for name, error in others.items():
            stage.add(name, error)
        assert solve(e=e).method == "ladder" and len(stage.of("stratified")) == tried


def test_no_time_is_lost_with_methods_that_cannot_help(monkeypatch):
    # so many faults in every shot
    nine = Experiment("REPEAT 20 {\n X_ERROR(0.3) 0\n}\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]")
    # in the last case its pilot sees failures
    for e, ler, method, tried in (
        (ANY, 1e-9, "ladder", 1),
        (nine, 1e-9, "ladder", 0),
        (nine, 1e-5, "monte_carlo", 1),
    ):
        stage = (
            Stage(monkeypatch, ler=ler)
            .add("stratified", 9.0)
            .add("ladder", 0.1, refuses=[TooLittleTime("the ladder", 40)])
            .add("splitting", 0.1)
        )
        answer = solve(e=e)
        assert answer.method == method and len(stage.of("stratified")) == tried
        assert not stage.of("splitting")  # it needs three times as long as the ladder at least
        assert (
            "stratified: not tried, because 9 faults in every shot are too many for it"
            in map(str, answer.plan)
        ) == (not tried)
    Stage(monkeypatch, ler=1e-9).add("stratified", 9.0)
    assert solve(e=nine, method="stratified").method == "stratified"  # but who asks for it gets it
    for e, refuses, tried in (
        (ANY, [], 2),
        (nine, [], 0),
        (nine, [ValueError("no failing list grows from a shorter one")], 2),
    ):
        stage = (
            Stage(monkeypatch, ler=1e-9).add("ladder", 0.5, refuses=refuses).add("importance", 0.1)
        )
        assert (
            solve(e=e).method == ("importance" if tried else "ladder")
            and len(stage.of("importance")) == tried
        )
    assert solve(e=nine, method="importance").method == "importance"
    for needs, asked in ((4, 1), (6, 0)):  # splitting has 15 s
        stage = (
            Stage(monkeypatch, ler=1e-12, loud=None)
            .add("ladder", 0.1, refuses=[TooLittleTime("the ladder", needs)])
            .add("min_weight", 9.0)
            .add("splitting", 0.1)
        )
        assert solve().method == "ladder" and len(stage.of("splitting")) == asked


def test_a_scale_at_which_importance_sampling_has_no_result(monkeypatch):
    """It leaves out a scale that does not suit the rates that it has learned."""
    Stage(monkeypatch).add("importance", 0.1)
    everything = auto.METHODS["importance"]
    monkeypatch.setitem(
        auto.METHODS,
        "importance",
        lambda e, scales, **options: everything(e, scales=scales[:1], **options),
    )
    for method in ("auto", "importance"):
        answer = solve(scales=(1, 0.1), method=method)
        assert (
            answer.method == "importance"
            and answer.ler == 1e-6
            and [c.scale for c in answer.checks] == [1]
        )
        assert (answer.at(0.1).ler, answer.at(0.1).low, answer.at(0.1).high) == (0, 0, 1)
    Stage(monkeypatch).add("ladder", 0.5).add("importance", 0.1)
    monkeypatch.setitem(
        auto.METHODS,
        "importance",
        lambda e, scales, **options: everything(e, scales=scales[:1], **options),
    )
    assert solve(scales=(1, 0.1)).method == "ladder" and solve().method == "importance"
    # there is nothing to compare at 0.1
    assert {
        c.scale
        for c in solve(scales=(1, 0.1), method="importance").checks
        if c.against == "importance"
    } == {1}


def test_a_very_slow_decoder_leaves_all_the_time_to_monte_carlo(monkeypatch):
    for ler in (1e-9, 0.02):
        stage = (
            Stage(monkeypatch, ler=ler, speed=10, decode=0.11)
            .add("ladder", 0.1)
            .add("stratified", 0.5)
        )
        answer = solve()  # 900 syndromes in 100 s
        assert (
            answer.method == "monte_carlo"
            and stage.of("ladder") == stage.of("stratified") == []
            and stage.now > 99
        )
        assert (
            "ladder: the ladder needs about 110 s here: give it more time or use `monte_carlo`"
            in map(str, answer.plan)
        )
    # of the last one, which found something
    assert answer.reason == (
        "No other method promised a result in this time: the ladder would need about 110 s."
    )
    large = Experiment(surface(7, 7, 1e-3))  # 192 detectors need more syndromes: 192^1.5
    assert large.sees.sum() == 192 and any(
        "the ladder needs about 293 s" in str(c) for c in solve(e=large).plan
    )
    two = Experiment(ANY.text)
    two.workers = 2
    # nobody waits for processes that are not there
    monkeypatch.setattr(Experiment, "map", lambda self, function, jobs: ())
    assert (
        solve(seconds=120).method == solve(seconds=60, e=two).method == "ladder"
        and solve(seconds=60).method == "monte_carlo"
    )
    stage.calls.clear()
    with pytest.raises(TooLittleTime, match="the ladder needs about 110 s here") as refusal:
        solve(method="ladder")
    assert refusal.value.seconds > 100
    # it has all the time that it needs
    assert (
        stage.of("ladder") == []
        and solve(method="ladder", seconds=None, rel_err=0.02).method == "ladder"
    )


def test_with_thousands_of_faults_per_shot_only_monte_carlo_is_tried(monkeypatch):
    many = Experiment("REPEAT 20000 {\n X_ERROR(0.3) 0\n}\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]")
    stage = Stage(monkeypatch).add("ladder", 0.1).add("min_weight", 0.1)
    answer = solve(e=many)
    assert answer.method == "monte_carlo" and {call[0] for call in stage.calls} == {"monte_carlo"}
    assert "ladder: the ladder can deal with 4000 faults in a shot, and here are about 9163" in map(
        str, answer.plan
    )
    with pytest.raises(ValueError, match="here are about 9163"):
        solve(e=many, method="ladder", seconds=None, rel_err=0.1)


def test_a_method_that_finds_nothing_makes_room_for_another(monkeypatch):
    Stage(monkeypatch, ler=1e-9).add("ladder", 1.0, lers=[1e-9, 0.0]).add("min_weight", 1.5)
    answer = solve()
    assert answer.method == "min_weight" and answer.ler == 1e-9
    assert any("ladder: it found no failure" in str(c) for c in answer.plan)
    # Nobody finds anything: the smallest `high`, here that of Monte Carlo after about 85
    # s with 1e6 shots per second. In the first case the pilot of the ladder has a lower limit than
    # that of Monte Carlo, in the second one the ladder would take all the time.
    for limit, patience in ((3e-7, 1.0), (1e-4, np.inf)):
        Stage(monkeypatch, ler=1e-12).add(
            "ladder", 1.0, lers=[0.0] * 9, limit=limit, patience=patience
        ).add("min_weight", 1.0, lers=[0.0] * 9)
        answer = solve()
        assert (
            answer.method == "monte_carlo"
            and answer.ler == answer.low == 0
            and 3.6e-8 < answer.high < 5e-8
        )
    # A value somewhere between 1e-22 and 0.01 is no better: then the pilot of Monte Carlo has the
    # smallest `high`.
    Stage(monkeypatch, ler=1e-12).add("ladder", 100.0).add("min_weight", 140.0)
    answer = solve()
    assert (
        answer.high == pytest.approx(3.69 / 5e6)
        and answer.ler == 0
        and "the smallest `high`" in answer.reason
    )
    assert any(
        c.method == "ladder" and re.match("it found too few failures in ", c.refusal)
        for c in answer.plan
    )


def test_what_a_pilot_knows_is_not_lost(monkeypatch):
    """A method that promised much finds nothing in all its time.

    Before, the answer was LER = 0 then, although two pilots had the value.
    """
    stage = (
        Stage(monkeypatch, ler=1e-12)
        .add("ladder", 1.0, lers=[1e-12, 0.0], patience=np.inf)
        .add("min_weight", 1.4)
    )
    answer = solve()
    assert (answer.method, answer.ler, answer.reason) == (
        "ladder",
        1e-12,
        "The main run found less than this pilot of 10 s.",
    )
    assert answer.high == pytest.approx(1e-12 * np.exp(Z95 * 1.0 / np.sqrt(10))) and all(
        c.passed for c in answer.checks
    )
    # Or it finds hardly anything, more than its pilot had feared: then this pilot does not count
    # either, but that of somebody else does.
    everything = auto.METHODS["ladder"]
    wide = lambda r: auto.replace(r, low=r.low / 100, high=r.high * 100)
    monkeypatch.setitem(
        auto.METHODS,
        "ladder",
        lambda e, **options: (
            wide(everything(e, **options)) if stage.of("ladder") else everything(e, **options)
        ),
    )
    stage.add("ladder", 1.0).calls.clear()
    answer = solve()
    assert len(stage.of("ladder")) == 2 and (answer.method, answer.ler, answer.reason) == (
        "min_weight",
        1e-12,
        "The main run found less than this pilot of 10 s.",
    )
    stage.calls.clear(), stage.methods.pop("min_weight")
    answer = solve()
    assert (
        answer.method == "ladder"
        and answer.high > 1e-10
        and any(
            "hardly more than the order of magnitude" in w or "probably below `high`" in w
            for w in answer.warnings
        )
    )


def test_a_method_that_needs_a_while_is_not_started_again_when_the_time_is_over(monkeypatch):
    """`min_weight` takes 1.3 s for some circuits, whatever its limit is.

    Before, that was done twice.
    """
    stage = Stage(monkeypatch, ler=1e-9, loud=None).add("min_weight", 0.1)
    quick = auto.METHODS["min_weight"]

    def slow(e, **options):
        stage.now += 1.3
        result = quick(e, **options)
        return auto.replace(result, seconds=result.seconds + 1.3)

    monkeypatch.setitem(auto.METHODS, "min_weight", slow)
    for seconds, runs in ((0.3, 1), (2, 1), (10, 2)):
        stage.calls.clear()
        answer = logical_error_rate(ANY, seconds=seconds, rel_err=None)
        assert (
            answer.method == "min_weight"
            and answer.ler == 1e-9
            and len(stage.of("min_weight")) == runs
            and answer.seconds < max(2, 1.1 * seconds)
        )


@pytest.mark.parametrize("kept", (None, 0.5))
def test_the_standard_error_contains_what_nobody_has_measured(monkeypatch, kept):
    known = {"cov": np.zeros((4, 4)), "more": np.zeros(4)}
    found = Estimate(
        0,
        0,
        1,
        "ladder",
        spectrum=Spectrum(0.1, np.array([0, 0, 0, 1e-6]), **known),
        acceptance=kept and Spectrum(0.1, np.full(4, kept), **known),
    ).at(1)
    monkeypatch.setitem(auto.METHODS, "ladder", lambda e, **options: found)
    answer = logical_error_rate(ANY, method="ladder", check=False)
    assert answer.std_err == pytest.approx(answer.high - answer.low, rel=1e-3) and any(
        "probably below `high`" in w for w in answer.warnings
    )
    assert answer.at(0.5).std_err == pytest.approx(answer.at(0.5).high - answer.low, rel=1e-3)


def test_another_scale_has_warnings_of_its_own(monkeypatch, clock):
    """Monte Carlo sees no failure at a millionth of the noise, but it does see some at the other
    scale. The ladder: at a tenth of the noise, failures of two faults may matter that are not worth
    a word here.
    """
    answer = logical_error_rate(
        repetition(3, 1, 0.05),
        method="monte_carlo",
        check=False,
        seconds=0.2,
        rel_err=None,
        scales=(1e-6, 1),
    )
    assert (
        answer.ler == 0 < answer.at(1).ler
        and answer.warnings[0].startswith("no failure was seen")
        and answer.at(1).warnings == ()
    )
    nothing, hidden = np.zeros(4), np.array([0, 0, 2e-4, 0])
    spectrum = Spectrum(
        0.1,
        np.array([0, 0, 0, 0.5]),
        np.diag([0, 0, 0, 1e-4]),
        nothing,
        joint=np.array([0, 0, 0, 1e-4]),
        hidden=hidden,
    )
    found = Estimate(0, 0, 1, "ladder", spectrum=spectrum).at(1)
    monkeypatch.setitem(auto.METHODS, "ladder", lambda e, **options: found)
    answer = logical_error_rate(ANY, method="ladder", check=False)
    (warning,) = answer.at(0.1).warnings
    assert (
        answer.warnings == ()
        and "than those that were met (3 or more): at noise scale 0.1 they could add up to 3.7e-08,"
        in warning
    )
    assert (
        "at noise scale 0.01 they could" in answer.at(0.1).at(0.01).warnings[0]
        and answer.at(0.1).at(1).warnings == ()
    )


def test_a_result_that_contradicts_another_one_is_not_sold_as_right(monkeypatch):
    # The main run of the ladder is ten times too low; the pilot of another method knows better.
    Stage(monkeypatch, loud=None).add("ladder", 0.05, lers=[1e-6, 1e-7]).add("min_weight", 0.2)
    answer = solve(scales=(1.0, 0.1))
    assert (
        answer.ler == 1e-7
        and answer.warnings[0].startswith("NOT consistent: ")
        and "min_weight gives" in answer.warnings[0]
    )
    assert answer.low < 1e-7 < 1e-6 < answer.high and any(not c.passed for c in answer.checks)
    # also at the other scale
    assert answer.at(0.1).high > 1e-9 and answer.at(0.1).warnings[0] == answer.warnings[0]
    # Three checks with 2.9 standard errors would be seen in one of a hundred right answers, so this
    # is the limit.
    for distance, passed in ((2.8, True), (3.1, False)):
        error = np.hypot(0.2 / np.sqrt(10), 0.05 / np.sqrt(0.95 * 75))
        Stage(monkeypatch).add("ladder", 0.05, lers=[1e-6, 1e-6 * np.exp(-distance * error)]).add(
            "min_weight", 0.2
        ).trouble = np.exp(-distance * error)
        answer = solve()
        assert len(answer.checks) == 3 and [
            c.passed for c in answer.checks if c.method == "min_weight"
        ] == [passed]
    # Monte Carlo at amplified noise does not find what the ladder says.
    Stage(monkeypatch).add("ladder", 0.05).trouble = 3.0
    answer = solve()
    assert answer.warnings[0].startswith(
        "NOT consistent: at 10 times the noise, Monte Carlo gives 0.003"
    )
    assert answer.high > 2.5e-6 and answer.low < 1e-6
    answer = solve(check=False)
    assert answer.warnings == answer.checks == ()


def test_a_check_that_fails_by_chance_is_repeated(monkeypatch):
    """One right answer in a hundred fails its checks.

    So a check that counts failures gets four times as many new shots, and only these count.
    """
    for trouble, really, passed in ((1.5, 1.05, True), (3.0, 3.0, False)):
        stage = Stage(monkeypatch).add("ladder", 0.05)
        stage.trouble, stage.really, stage.shots = trouble, really, 100_000
        answer = solve()
        (check,) = (c for c in answer.checks if c.scale > 1)
        assert (
            stage.repeated == [400_000]
            and check.passed == passed
            and check.ler == pytest.approx(0.001 * really)
        )
        assert (
            (answer.warnings == ())
            == passed
            == (
                "A first check by Monte Carlo, with 100,000 shots, gave 0.0015 [" in answer.reason
                and "It was repeated with 400,000 new shots, and this one agrees." in answer.reason
            )
        )
    # There is no time for it.
    stage = Stage(monkeypatch).add("ladder", 0.05)
    stage.trouble, stage.shots, stage.took = 1.5, 100_000, 50
    assert solve().warnings[0].startswith("NOT consistent: ") and stage.repeated == []


def test_few_failures_that_were_counted_can_contradict_a_precise_result(monkeypatch):
    """A decoder can be wrong about one pattern of faults only as long as no other fault comes
    along. No longer list of faults shows this to the ladder.
    """
    Stage(monkeypatch, ler=1e-9, loud=None).add("ladder", 0.05).add("stratified", 2.5, lers=[1e-6])
    answer = solve(rel_err=0.05, scales=(1, 0.1))
    assert (answer.method, answer.ler) == (
        "ladder",
        1e-9,
    ) and answer.low < 1e-9 < 1e-6 < answer.high
    (warning,) = answer.warnings  # and nothing about the width of the interval
    assert (
        warning.startswith("NOT consistent: stratified sampling gives 1e-06 [")
        and answer.at(0.1).warnings == answer.warnings
    )


def test_what_was_not_met_does_not_spoil_the_value(monkeypatch):
    """The method knows best why its interval is so wide, and how precise it is otherwise.

    Then the front door says nothing about the width.
    """
    said = (
        "kinds of failure that were not met may decide at noise scale 1 and 0.1: only `high` "
        "allows for them. If there are none, the relative error is 0.1 and 0.1"
    )
    stage = Stage(monkeypatch, ler=1e-12, loud=None).add("ladder", 0.1)
    wide = lambda e: auto.replace(
        e, high=1e4 * e.ler, warnings=(said,), curve=tuple(map(wide, e.curve))
    )
    monkeypatch.setitem(
        auto.METHODS, "ladder", lambda e, **options: wide(stage.run("ladder", **options))
    )
    answer = solve(rel_err=0.05, scales=(1, 0.1, 0.01))
    assert (
        answer.method == "ladder"
        and answer.at(0.1).warnings
        == ("no independent check was possible in this time", said)
        == answer.warnings[::-2]
    )
    assert answer.warnings[1].startswith(
        "the relative error is 235 % at 0.01 times the noise, not 5 %"
    )
    assert "and nothing else promised more" in answer.reason and answer.at(0.01).warnings[2:] == (
        "at 0.01 times the noise all that is known is that the rate is probably below `high`",
    )
    # If the value itself is as rough, this is no excuse.
    stage.add("ladder", 20.0)
    answer = solve(rel_err=0.05)
    assert "the smallest `high`" in answer.reason and any(
        w == "all that is known is that the rate is probably below `high`" for w in answer.warnings
    )


def test_where_nothing_is_proved_the_precision_has_a_condition(monkeypatch):
    """Failures that need fewer faults than all that were met could add more than the interval
    contains, and the method says so. The user learns nevertheless that the precision was missed,
    but every statement about the interval names the condition.
    """
    said = (
        "nothing excludes failures with fewer faults than those that were met: at noise scale 0.01 "
        "they could add up to 1.0e-08, which is not in the interval"
    )
    stage = Stage(monkeypatch, ler=1e-12, loud=None).add("ladder", 0.1)
    unproved = lambda e, factor: auto.replace(
        e,
        high=factor * e.ler,
        possible=1e-8,
        warnings=(said,),
        curve=tuple(unproved(c, factor) for c in e.curve),
    )
    given = " if there are no such failures"
    for factor, width in (
        (1.6, ()),
        (
            12,
            (
                f"hardly more than the order of magnitude is known{given}: the interval spans a "
                "factor of 12",
            ),
        ),
        (5e3, (f"all that is known is that the rate is probably below `high`{given}",)),
    ):
        monkeypatch.setitem(
            auto.METHODS,
            "ladder",
            lambda e, factor=factor, **options: unproved(stage.run("ladder", **options), factor),
        )
        answer = solve(rel_err=0.05)
        precision = (
            f"the relative error is {auto._percent(auto._error(answer))}{given}, not 5 %: that "
            "takes "
        )
        assert (
            answer.method == "ladder"
            and answer.warnings[0] == said
            and answer.warnings[1].startswith(precision)
        ), answer.warnings
        assert answer.warnings[2:-1] == width and answer.warnings[-1].startswith(
            "no independent check"
        ), answer.warnings


def test_plain_monte_carlo_gets_the_time_that_is_left(monkeypatch):
    """Two surface codes side by side, one of them larger and noisier: an older version of
    `min_weight` gave the failures of the smaller one alone, 14 times too few. The main run was
    quick, no other method could check it, and then most of the time was not used.
    """
    nothing = "no independent check was possible in this time"
    for ler, warning in ((8e-7, "NOT consistent: "), (8e-8, nothing)):
        stage = Stage(monkeypatch, ler=ler, loud=None).add("min_weight", 0.05, lers=[8e-8, 8e-8])
        answer = solve(rel_err=0.05)
        (check,) = answer.checks
        assert (
            len(stage.of("monte_carlo")) == 2
            and stage.now < (14 if stage.repeated else 5)
            and answer.warnings[0].startswith(warning)
        )
        assert (check.method, check.against, check.passed) == (
            "monte_carlo",
            "min_weight",
            warning == nothing,
        ) and answer.low <= 8e-8 <= max(ler, 8e-8) < answer.high * 1.2
    # what this can exclude, and what not
    assert "Monte Carlo gives no failure, so less than 1.6e-06, and min_weight 8e-08" in str(check)
    # it cannot see anything in this time
    stage = Stage(monkeypatch, ler=1e-10, loud=None).add("min_weight", 0.05)
    assert solve(rel_err=0.05).warnings == (nothing,) and len(stage.of("monte_carlo")) == 1
    # nor at a tenth of the noise, and the ladder knows the value here
    stage = (
        Stage(monkeypatch, ler=8e-8, loud=None).add("ladder", 0.5, fade=1).add("min_weight", 0.05)
    )
    assert (
        solve(rel_err=0.05, scales=(1, 0.1)).warnings == ()
        and len(stage.of("monte_carlo")) == 2
        and len(stage.of("ladder")) == 2
    )


def test_a_check_with_other_numbers_of_faults_is_none(monkeypatch):
    """Monte Carlo at much stronger noise tests failures of many faults.

    If it did not look at those that decide here, a value that was wrong by a factor of 2 passed 336
    of 336 times.
    """
    for common, warnings in (
        (
            0.1,
            (
                "no independent check was possible in this time: the one at 10 times the noise "
                "does not test the failures of few faults that decide here",
            ),
        ),
        (0.3, ()),
    ):
        Stage(monkeypatch, ler=1e-12).add("ladder", 0.1).common = common
        answer = solve()
        assert answer.warnings == warnings and [(c.method, c.scale) for c in answer.checks] == [
            ("monte_carlo", 10)
        ]


def test_without_any_evidence_the_answer_says_so(monkeypatch):
    stage = Stage(monkeypatch, ler=1e-12, loud=None).add("ladder", 0.1)
    assert solve().warnings == ("no independent check was possible in this time",)
    # splitting refused at once, so its time is free
    assert stage.of("ladder")[-1][1] == pytest.approx(0.95 * 85)
    # with a second opinion there is nothing to say
    stage = Stage(monkeypatch, ler=1e-12, loud=None).add("ladder", 0.1).add("splitting", 0.5)
    answer = solve(scales=(1, 0.1))
    assert answer.warnings == () and [(c.method, c.against, c.scale) for c in answer.checks] == [
        ("splitting", "ladder", s) for s in (1, 0.1)
    ]
    assert stage.of("splitting")[0][1] == 15 and stage.of("ladder")[-1][1] == pytest.approx(
        0.95 * 70
    )
    # in its part of the time it could not say anything
    stage = Stage(monkeypatch, ler=1e-12, loud=None).add("ladder", 2.0).add("splitting", 4.0)
    assert solve().warnings[
        -1
    ] == "no independent check was possible in this time" and not stage.of("splitting")
    # A ladder that knows nothing is no check, although Monte Carlo agrees with it where failures
    # are frequent.
    Stage(monkeypatch, ler=1e-12).add("ladder", 9.0).add("min_weight", 0.1)
    answer = solve()
    assert (answer.method, answer.checks, answer.warnings) == (
        "min_weight",
        (),
        (
            "no independent check was possible in this time: the ladder needs about 5 minutes for "
            "one",
        ),
    )
    # The ladder had too little time for its pilot, or for a useful one. If the main run is quick,
    # it gets twice that, if so much is left, and no precision to stop at. (Pilots and checks are
    # planned as if there were 20 s, if a precision is asked for. So the first one has 2 s, and 93 s
    # are left for the last one.)
    for error, refuses, needs, late in (
        (1.0, [TooLittleTime("the ladder", 50)], 50, 93),
        (2.5, [], 25, 2 * auto.MORE * 25),
    ):
        for rel_err, times in ((0.05, [2, late]), (None, [10])):
            stage, runs = (
                Stage(monkeypatch, ler=1e-12)
                .add("ladder", error, refuses=refuses)
                .add("min_weight", 0.1),
                len(times),
            )
            answer = solve(rel_err=rel_err)
            assert answer.method == "min_weight" and [
                call[1] for call in stage.of("ladder")
            ] == pytest.approx(times)
            assert runs == 1 or stage.of("ladder")[1][2] is None
            checks = (
                [("ladder", "min_weight", 1), ("monte_carlo", "ladder", 10)] if runs == 2 else []
            )
            assert [(c.method, c.against, c.scale) for c in answer.checks] == checks
            assert answer.warnings == (
                ()
                if checks
                else (
                    "no independent check was possible in this time: the ladder needs about "
                    f"{needs} s for one",
                )
            )
    # It tries although it has asked for a little more than the 93 s that are left, but not for much
    # more.
    for needs, runs in ((1.4 * 93, 2), (1.6 * 93, 1)):
        stage = (
            Stage(monkeypatch, ler=1e-12)
            .add("ladder", 1.0, refuses=[TooLittleTime("the ladder", needs)])
            .add("min_weight", 0.1)
        )
        assert len(solve(rel_err=0.05).checks) == 2 * (runs - 1) and [
            call[1] for call in stage.of("ladder")
        ] == pytest.approx([2, 93][:runs])
    # but not if somebody else checks, if it has had that time, or if nobody wants a check
    for needs, error, options, runs in (
        (50, 1.0, {"method": "stratified"}, 1),
        (15, 9.0, {}, 2),
        (50, 1.0, {"check": False}, 1),
    ):
        stage = (
            Stage(monkeypatch, ler=1e-12)
            .add("ladder", error, refuses=[TooLittleTime("the ladder", needs)])
            .add("min_weight", 0.1)
            .add("stratified", 0.2)
        )
        assert (
            solve(rel_err=0.05, **options).method == options.get("method", "min_weight")
            and len(stage.of("ladder")) == runs
        )
    # It can ask for more again, or its result can be too rough.
    for error, asks, said in ((1.0, (50, 170), "3 minutes"), (9.0, (15,), "5 minutes")):
        stage = (
            Stage(monkeypatch, ler=1e-12)
            .add("ladder", error, refuses=[TooLittleTime("the ladder", needs) for needs in asks])
            .add("min_weight", 0.1)
        )
        assert (
            solve(rel_err=0.05).warnings
            == (
                f"no independent check was possible in this time: the ladder needs about {said} "
                "for one",
            )
            and len(stage.of("ladder")) == 2
        )


def test_an_error_inside_a_method_is_no_refusal(monkeypatch):
    """The other methods go on, but the answer tells it. Before, only `answer.plan` did."""
    for broken in (
        lambda: np.random.default_rng(0).multinomial(5, [2, -1]),
        lambda: np.zeros(3) + np.zeros(4),
        lambda: int("x"),
        lambda: ().__getitem__(1),
        lambda: 1 / 0,
    ):
        Stage(monkeypatch).add("ladder", 0.1)
        monkeypatch.setitem(auto.METHODS, "stratified", lambda e, **options: broken())
        # want of memory is a refusal
        monkeypatch.setitem(auto.METHODS, "importance", lambda e, **options: np.zeros(10**18))
        answer = solve()
        assert answer.method == "ladder" and [w.split(":")[0] for w in answer.warnings] == [
            "stratified ended with an error, please report it"
        ]
        monkeypatch.setitem(auto.METHODS, "ladder", lambda e, **options: broken())
        answer = solve()
        assert answer.method == "monte_carlo" and any(
            w.startswith("ladder ended with an error, please report it: ") for w in answer.warnings
        )
        # nobody else can help who asks for this method
        with pytest.raises(ValueError, match="ladder ended with an error, please report it: "):
            solve(method="ladder")


def test_the_tables_of_min_weight_may_only_take_long_where_failures_are_rare(monkeypatch):
    for ler, share in ((1e-4, 0.35), (0.05, 0.05)):
        stage = Stage(monkeypatch, ler=ler).add("ladder", 0.1).add("min_weight", 0.1)
        solve()
        assert stage.tables == [pytest.approx([share * 90] * 2, rel=0.01)]
    # The main run makes longer ones itself, if they are worth it. But if there were none for want
    # of time, it needs more time for them.
    for refuses, times in (
        ([], [(0.35 * 90,) * 2]),
        ([TooLittleTime("min_weight", 40)], [(0.35 * 90,) * 2, (0.35 * 85, 0.6 * 85)]),
    ):
        stage = (
            Stage(monkeypatch, ler=1e-9).add("ladder", 3.0).add("min_weight", 0.1, refuses=refuses)
        )
        assert solve().method == "min_weight" and np.ravel(stage.tables) == pytest.approx(
            np.ravel(times), rel=0.1
        )


def test_longer_tables_are_made_if_the_ladder_would_be_busy_for_much_longer(monkeypatch):
    """The toric code with d = 8 needs 8 s for the tables, a little more than they may take of the
    time that is planned with, and the ladder asked for more time, too. So two guesses were
    compared, and the ladder ended with errors of 5 %, and 17 to 33 % at a tenth of the noise.
    `min_weight` gives 5 and 2 %.
    """

    def choice(ladder, needs=8.0, refuses=()):
        def tables(decision, seconds, last):
            # longer tables than necessary do not get more time than before
            assert seconds <= 0.35 * auto.QUICK
            decision.plan |= (
                {}
                if last >= needs
                else {
                    "min_weight": auto.Candidate(
                        "min_weight", seconds=needs, refusal="its tables take longer"
                    )
                }
            )
            return last >= needs

        Stage(monkeypatch).add("ladder", ladder, refuses=refuses).add("min_weight", 0.1)
        monkeypatch.setattr(auto._Decision, "tables", tables)
        return solve(rel_err=0.05, check=False).method

    assert choice(ladder=1.0) == "min_weight"
    assert choice(ladder=0.1) == "ladder"  # it is done after four seconds
    # the tables would take too much of the whole time
    assert choice(ladder=0.8, needs=40.0) == "ladder"
    late = lambda seconds: (TooLittleTime("the ladder", seconds, "`monte_carlo`"),)
    # nobody knows more of it than that it needs 3 s for a rough value
    assert choice(ladder=0.2, refuses=late(3.0)) == "min_weight"
    assert choice(ladder=0.2, refuses=late(1.0)) == "ladder"


def test_tables_that_would_take_too_long_are_not_made():
    decision = auto._Decision(Experiment(surface(5, 2, 1e-3)), None, 60.0, (1.0,), 0, True)
    assert not decision.tables(1e-5, 1e-5) and decision.plan["min_weight"].seconds > 1e-5
    # the shortest ones, which it cannot do without, may take longer
    assert decision.tables(1e-5, 60.0) and decision.run("min_weight", 1.0, None).ler > 0


@pytest.mark.parametrize("seconds", [None, 1e4])
def test_a_method_that_is_exact_needs_no_longer_pilots(seconds, monkeypatch):
    """`stratified` may promise an error of 0, and then it needs 0 seconds.

    This was taken for "nobody knows": the pilots began again with four times the time, twice.
    """
    stage = Stage(monkeypatch, ler=1e-7).add("ladder", 0.1).add("stratified", 0.0)
    assert solve(seconds=seconds, rel_err=0.1).method == "stratified"
    assert len(stage.of("monte_carlo")) == len(stage.of("ladder")) == 1
    stage = Stage(monkeypatch, ler=1e-7).add("splitting", 1.0).add("stratified", 0.0)
    # and the check needs no more time than it would get in 20 s
    assert (
        solve(seconds=seconds, rel_err=0.1).method == "stratified"
        and stage.of("splitting")[0][1] == 3
    )


def test_a_method_can_be_asked_for(monkeypatch):
    stage = Stage(monkeypatch, ler=1e-3).add("splitting", 0.5).add("ladder", 0.1)
    answer = solve(method="splitting")
    assert answer.method == "splitting" and {c.method for c in answer.checks} == {
        "monte_carlo",
        "ladder",
    }
    answer = solve(method="monte_carlo")
    assert answer.method == "monte_carlo" and answer.reason == "It was asked for."
    stage.calls.clear()
    answer = solve(method="ladder", check=False)
    assert answer.checks == () and len(stage.calls) == 1


def test_without_a_time_limit_it_tries_longer_and_longer(monkeypatch):
    nothing = (
        r"no method has found the logical error rate in \d+ s\. They go on for up to three hours"
    )
    stage = Stage(monkeypatch, ler=1e-9).add(
        "ladder", 1.0, refuses=[TooLittleTime("the ladder", 1000)] * 2
    )
    with pytest.warns(UserWarning, match=nothing):
        answer = solve(seconds=None, rel_err=0.1)
    assert (
        answer.method == "ladder"
        and answer.rel_err == pytest.approx(0.1)
        and stage.of("ladder")[-1][1] is None
    )
    Stage(monkeypatch, ler=1e-9).add("ladder", 1.0)
    with pytest.warns(
        UserWarning, match="the ladder needs about 3 hours for a relative error of 1 %"
    ) as said:
        assert solve(seconds=None, rel_err=0.01).rel_err == pytest.approx(0.01)
    # nothing will ever work
    Stage(monkeypatch, ler=1e-15).add("ladder", 1.0, refuses=[TooLittleTime("the ladder", 1e6)] * 9)
    with pytest.warns(UserWarning, match=nothing) as also:
        answer = solve(seconds=None, rel_err=0.1)
    assert (
        answer.ler == 0
        and answer.high > 0
        and answer.seconds < 3 * 3600
        and "the ladder would need about 12 days" in answer.warnings
    )
    # both point to the line that called `logical_error_rate`
    assert [w.filename for w in (*said, *also)] == [__file__] * 2


# Real problems, small enough for an exact answer.

# fails with a probability of 7e-9, and with 9e-4 at 20 times the noise
RARE = Experiment(repetition(7, 2, 1e-3))
REFEREE = Exact(RARE)


def agrees(answer, exact, sigmas=5):
    """Whether the exact value lies in the 95 % interval after it was stretched to so many standard
    errors.
    """
    if answer.ler == 0:
        # seeing none where 15 are expected is as unlikely as 5 standard errors
        return answer.low == 0 and exact < 4 * answer.high
    low, high = (
        np.log(end / answer.ler) * sigmas / Z95 if end else -np.inf
        for end in (answer.low, answer.high)
    )
    return low - 1e-9 <= np.log(exact / answer.ler) <= high + 1e-9


class Other(Experiment):
    """Not a plain experiment, so nothing may be assumed about how it samples."""


class Slow(Hidden):
    """A decoder that takes so many seconds for every syndrome, or for so many `together`, for every
    `call`, and for the `first` syndrome with a detection event.
    """

    def __init__(self, circuit, clock, each, together=1, call=0.0, first=0.0):
        super().__init__(circuit)
        fast = self.decode_batch

        def slow(det):
            nonlocal first
            clock.now += call + each * np.ceil(len(det) / together)
            if first and det.any():
                clock.now, first = clock.now + first, 0.0
            return fast(det)

        self.decode_batch = slow


def test_small_circuits_are_solved_exactly():
    e = Experiment(repetition(5, 2, 1e-3))
    answer, referee = logical_error_rate(e, scales=(1, 0.1)), Exact(e)
    assert (
        answer.method == "exact"
        and answer.std_err == 0
        and "4096 patterns of the 12 detectors" in answer.reason
    )
    for s in (1, 0.5, 0.1):  # also where nobody asked for it
        assert answer.at(s).ler == answer.at(s).high == pytest.approx(referee.ler(s), rel=1e-9)
    assert [s.f for s in answer.strata[:7]] == pytest.approx(referee.f(6))
    for scale in (-1, np.inf, np.nan, "1", None):
        with pytest.raises(ValueError, match="scale must be a factor for the noise"):
            answer.at(scale)


def test_a_tiny_exact_answer_has_no_error():
    """f(n) is cut off where it does not matter as a rule. Here it did: `high` was 4000 times
    the value, with a warning of a relative error of 443 %.
    """
    text = (
        "".join(f"X_ERROR(1e-{q + 1}) {q}\n" for q in range(12))
        + "M "
        + " ".join(map(str, range(12)))
    )
    text += "".join(f"\nDETECTOR rec[-{q + 1}] rec[-{q + 2}]" for q in range(11))
    answer = logical_error_rate(
        text + "\nOBSERVABLE_INCLUDE(0) rec[-1]", seconds=5, scales=(1, 0.5)
    )
    assert answer.method == "exact" and answer.warnings == () and 1e-38 < answer.ler < 1e-36
    for scale in (1, 0.5):
        assert answer.at(scale).high == answer.at(scale).ler > 0


def test_many_exclusive_channels_do_not_break_the_time_limit():
    """An exact answer takes a moment, but the failure spectrum of 900 such channels took 51 s of 5."""
    channels = (
        "REPEAT 900 {\nE(0.1) X0\nELSE_CORRELATED_ERROR(0.1) X1\nELSE_CORRELATED_ERROR(0.1) "
        "X2\nTICK\n}"
    )
    start = time.process_time()
    answer = logical_error_rate(
        f"R 0 1 2\n{channels}\nM 0 1 2\nDETECTOR rec[-1] rec[-2]\nDETECTOR rec[-2] "
        "rec[-3]\nOBSERVABLE_INCLUDE(0) rec[-1]",
        seconds=5,
    )
    assert (
        answer.method == "exact"
        and answer.ler == pytest.approx(0.5)
        and time.process_time() - start < 5
    )


def test_frequent_failures(no_exact_answers, clock):
    e = Experiment(surface(3, 1, 0.15))
    answer = logical_error_rate(e, rel_err=0.02)
    assert (
        answer.method == "monte_carlo"
        and answer.reason.startswith("Failures are frequent")
        and answer.checks == ()
    )
    assert agrees(answer, Exact(e).ler()) and answer.rel_err < 0.021


def test_nearly_every_shot_fails(no_exact_answers, clock):
    """Before, three failures were enough for a relative error of 5 %, and often there was nothing
    else: then the error was 0.
    """
    e = Experiment("X_ERROR(0.97) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]", Quiet())
    answers = [logical_error_rate(e, seed=seed) for seed in range(100)]
    assert all(
        a.method == "monte_carlo"
        and a.std_err > 0
        and a.details["failures"] > 20
        and agrees(a, 0.97)
        for a in answers
    )
    assert np.mean([a.low <= 0.97 <= a.high for a in answers]) > 0.9 and np.sqrt(
        np.mean([(a.ler - 0.97) ** 2 for a in answers])
    ) < 1.3 * np.mean([a.std_err for a in answers])


def test_rare_failures(no_exact_answers, clock):
    answer = logical_error_rate(RARE, seconds=None, rel_err=0.03, scales=(1, 0.1))
    assert answer.method in ("stratified", "ladder", "min_weight")
    for s in (1, 0.1):
        assert (
            type(answer.at(s)) is auto.Answer
            and agrees(answer.at(s), REFEREE.ler(s))
            and answer.at(s).rel_err < 0.04
        )
    assert {c.method for c in answer.checks} >= {"monte_carlo"} and all(
        abs(c.z) < 5 for c in answer.checks
    )
    assert "NOT" not in str(answer) and {c.method for c in answer.plan} == {
        "monte_carlo",
        "stratified",
        "ladder",
        "min_weight",
    }
    (shots,) = re.findall(
        r"Plain Monte Carlo would need about (\S+) shots for this accuracy at all scales",
        answer.reason,
    )
    # it is rounded to one digit
    assert float(shots) == pytest.approx(
        sum(1 / REFEREE.ler(s) / answer.at(s).rel_err ** 2 for s in (1, 0.1)), rel=0.34
    )


def test_what_a_pilot_did_not_find_may_still_be_there(clock):
    """The prediction for `stratified`: no failure among lists of two events means f(2) = 0 only if
    all of them were tried, by the pilot or by the run in question. That run tries 500 sets of
    faults if there is time for 5000 shots, and there are 903 pairs.
    """

    def predicted(pairs, seconds, **others):
        f = np.array([0, 0, 0, 1e-3, 1e-2, 0.05, 0.1, 0.1])
        sources = ["enumerated", "enumerated", pairs, *["ladder"] * 5]
        strata = tuple(
            Stratum(n, x, x, x or 0.01, source=source)
            for n, (x, source) in enumerate(zip(f, sources))
        )
        pilot = Estimate(
            1e-9,
            0,
            1,
            "min_weight",
            strata=strata,
            spectrum=Spectrum(RARE.total_rate, f, np.zeros((8, 8)), np.zeros(8)),
        ).at(1)
        decision = auto._Decision(RARE, None, 1.0, (1.0,), 0, True)
        decision.pilots = others | {"min_weight": pilot}
        decision.promise("stratified", seconds)
        return decision.plan["stratified"].rel_err

    faults = np.count_nonzero(RARE.rates)
    # at most 50,000 sets
    assert [
        auto._Decision(RARE, None, 1.0, (1.0,), 0, True).tried(10 * x)
        for x in (1, faults, faults + 1, comb(faults, 2), 1e9)
    ] == [1, 1, 2, 2, 4]
    assert predicted("ladder", 0.1) > 4 * predicted("enumerated", 0.1) > 0
    assert predicted("ladder", 1.0) == pytest.approx(predicted("enumerated", 1.0), rel=0.1)
    decision = auto._Decision(RARE, None, 1.0, (1.0,), 0, True)
    decision.pilots["ladder"] = Estimate(0.0, 0.0, 1e-3, "ladder")  # who found nothing is not asked
    assert decision.promise("stratified", 1.0) == np.inf and not decision.plan
    # The most precise pilot tells how rare failures are. Its own counts only if it promises more
    # than this formula, which fears that pairs may fail.
    rough, good = (
        measured("ladder", [0, 0, 0, 1e-6, 0.5, 0.5], error, 0.1) for error in (1.0, 1e-3)
    )
    assert (
        predicted("enumerated", 0.1, ladder=rough)
        == pytest.approx(predicted("enumerated", 0.1), rel=0.1)
        == predicted("enumerated", 0.1, stratified=rough)
    )
    assert predicted("ladder", 0.1, stratified=good) < 2e-3


class Majorities:
    """Reports a failure if in most of five rows most of five detectors fired: nine at least."""

    def decode_batch(self, det):
        return ((det.reshape(-1, 5, 5).sum(axis=2) > 2).sum(axis=1) > 2).astype(np.uint8)[:, None]


def test_stratified_sampling_keeps_what_was_promised(clock):
    """The ladder met no failure of up to eight faults.

    That is no proof, so `stratified` has to look there itself. Before, the forecast took it for
    one: it was 19 times too good here, this method was chosen, and half of the answers had no
    value.
    """
    bits = " ".join(map(str, range(25)))
    e = Experiment(
        f"X_ERROR(0.05) {bits}\nM {bits} 25\n"
        + "\n".join(f"DETECTOR rec[{i - 26}]" for i in range(25))
        + "\nOBSERVABLE_INCLUDE(0) rec[-1]",
        Majorities(),
    )
    decision = auto._Decision(e, None, 10.0, (1.0,), 0, True)
    decision.pilots["ladder"] = decision.run("ladder", 2.0, None)
    decision.promise("stratified", 8.0)
    reached = np.median([auto._error(decision.run("stratified", 8.0, None)) for _ in range(3)])
    assert 0.5 < reached / decision.plan["stratified"].rel_err < 2


def measured(method, f, error, seconds, decodes=0):
    """A result of this method: every f(n) with the same relative error, and no failure with more
    faults.
    """
    f = np.append(f, np.zeros(12))
    return Estimate(
        1.0,
        0,
        1,
        method,
        decodes=decodes,
        seconds=seconds,
        spectrum=Spectrum(RARE.total_rate, f, np.diag((error * f) ** 2), np.zeros(len(f))),
    ).at(1)


def test_a_longer_run_knows_more_exactly():
    """Ten times as many shots, 10,000, are enough to try out all single faults and pairs: then f(2)
    has no error.
    """
    decision = auto._Decision(RARE, None, 1.0, (1.0,), 0, True)
    decision.pilots["ladder"] = pilot = measured("ladder", [0, 0, 1e-3], 0.1, 1.0, decodes=1000)
    promised = [
        decision.promise("ladder", seconds) or decision.plan["ladder"].rel_err
        for seconds in (4, 9, 10)
    ]
    assert promised == pytest.approx(
        [
            auto.LONGER["ladder"] * auto._error(pilot) / 2,
            auto.LONGER["ladder"] * auto._error(pilot) / 3,
            0,
        ],
        rel=0.02,
    )


def test_a_hundred_times_the_work_gives_a_tenth_of_the_error():
    pilot = ladder(RARE, shots=20_000, scales=(20,))
    assert auto._error(pilot, 0.01) == pytest.approx(0.1 * auto._error(pilot), rel=0.2)


def test_a_method_that_comes_too_late_says_how_long_it_needs(clock):
    decision = auto._Decision(RARE, None, 1.0, (1.0,), 0, True)
    assert (
        decision.run("monte_carlo", -1e-16, None).shots > 0
        and decision.run("ladder", -1e-16, None) is None
    )
    assert (
        decision.plan["ladder"].seconds > 0.01
        and "give it more time" in decision.plan["ladder"].refusal
    )


def test_a_busy_moment_is_not_taken_for_a_slow_decoder(clock, monkeypatch):
    """One of the calls takes much longer. A syndrome takes 20 microseconds."""
    fails, waits = Experiment.fails, []

    def busy(self, *given):
        clock.now += waits.pop() if waits else 0.0
        return fails(self, *given)

    monkeypatch.setattr(Experiment, "fails", busy)
    for call in range(20):
        waits[:] = [0.04, *[0.0] * call]
        assert auto._Decision(ANY, None, 1, (1.0,), 0, True).decode_seconds == pytest.approx(2e-5)
        if waits:  # there were not so many calls
            break
    assert 10 < call < 20


def test_a_trivial_syndrome_is_not_taken_for_a_fast_decoder(clock, monkeypatch):
    """The first two shots have nothing to decode. All others take a millisecond."""
    fails, trivial = Experiment.fails, [0.0, 0.0]

    def slow(self, events, counts, seeds=None):
        clock.now += trivial.pop() if trivial else 1e-3 * len(counts)
        return fails(self, events, counts, seeds)

    monkeypatch.setattr(Experiment, "fails", slow)
    assert (
        auto._Decision(ANY, None, 1, (1.0,), 0, True).decode_seconds == pytest.approx(1.02e-3)
        and not trivial
    )


def test_a_decoder_that_works_on_many_syndromes_at_once(clock):
    circuit = surface(3, 3, 3e-3)
    e = Experiment(circuit, Slow(circuit, clock, 0.02, together=16))
    # it gets some syndromes twice, because it may guess
    assert 0.02 / 16 < auto._Decision(e, None, 60, (1.0,), 0, True).decode_seconds < 2.1 * 0.02 / 16


def test_the_decoder_is_timed_with_as_many_faults_as_usual(clock, monkeypatch):
    """Or with more: half as many as there are detectors that matter, but 100 at most.

    It gets there in steps, because a decoder may need minutes for so many.
    """
    fails, seen = Experiment.fails, []

    def quick(self, events, counts, coins=None):
        clock.now += 1e-5 * len(counts)
        seen.append(counts[0])
        return fails(self, events, counts, coins)

    monkeypatch.setattr(Experiment, "fails", quick)
    # 9.2 faults in every shot
    often = "REPEAT 20 {\n X_ERROR(0.3) 0\n}\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]"
    for circuit, faults in (
        (often, 10),
        (surface(3, 3, 1e-3), 8),
        (surface(7, 7, 1e-3), 96),
        (surface(7, 9, 1e-3), 100),
    ):
        e = Experiment(circuit)
        assert auto._Decision(e, None, 1, (1.0,), 0, True).decode_seconds > 0 and (
            seen[0],
            seen[-1],
        ) == (int(e.total_rate) + 1, faults)
        assert all(b <= 1.25 * a + 1 for a, b in itertools.pairwise(seen))
        seen.clear()


def test_the_noise_for_the_check_is_as_weak_as_possible():
    """A few per cent of the shots that are kept must fail.

    With this post-selection not even one per cent of all shots can, and hardly any of the 100 shots
    that are tried is kept: so sometimes the noise is stronger.
    """
    for postselect in ((), range(6)):
        e = Experiment(repetition(5, 2, 1e-3), postselect=postselect)
        found = [
            Exact(e).ler(auto._Decision(e, None, 60.0, (1.0,), seed, True).frequent())
            for seed in range(9)
        ]
        assert min(found) > 0.005 and np.median(found) < 0.25 and (postselect or max(found) < 0.3)


def test_what_the_ladder_does_not_know_is_not_checked():
    decision, result = (
        auto._Decision(RARE, None, 1.0, (1.0,), 0, True),
        ladder(RARE, shots=20_000, scales=(1, 20)),
    )
    decision.loudest = 20.0
    loud = decision.loud(result)
    assert agrees(loud, REFEREE.ler(loud.scale)) and loud.scale > 2
    # without its longest lists, as if the time had ended before them: what fails with 5 faults or
    # more is not known
    s = result.spectrum
    assert (
        decision.loud(
            auto.replace(
                result, spectrum=Spectrum(s.total_rate, s.f[:5], s.cov[:5, :5], s.more[:5], s.df)
            )
        )
        is None
    )
    # Or it knows nothing about noise of medium strength: then the check has to be made with more
    # noise.
    decision.seconds = decision.loudest = 60.0
    gap = SimpleNamespace(
        at=lambda scale: Stage.found("ladder", REFEREE.ler(scale), 2.0 if scale < 40 else 0.1)
    )
    assert decision.loud(gap).scale == pytest.approx(40)


def test_how_much_two_noise_scales_have_in_common():
    """With 20 times the noise, failures come from more faults.

    In 15 problems, `ladder` was wrong by a factor of 3 on purpose for the numbers of faults that
    decide: the check noticed it nearly always if this share was above 0.25, and never if it was
    below 0.1.
    """
    referee = Estimate(
        0,
        0,
        1,
        "ladder",
        spectrum=Spectrum(RARE.total_rate, REFEREE.f(20), np.zeros((21, 21)), np.zeros(21)),
    ).at(1)
    shares = [auto._common(referee, scale) for scale in (1, 2, 5, 20, 100)]
    assert (
        shares[0] == pytest.approx(1)
        and all(a > b for a, b in itertools.pairwise(shares))
        and shares[1] > 0.5
        and shares[-1] < 0.1
    )


@pytest.mark.parametrize("seed", range(2))
def test_a_burst_next_to_failures_of_many_faults(seed):
    """One fault in 1e9 shots flips a whole code of 17 qubits, and 20 such codes fail a fifth as
    often, but with nine faults at least. An older version of `min_weight` lost one of the two, or
    took minutes.
    """
    circuit, exact = loops((20, (17, 0.02)))
    circuit = stim.Circuit(
        str(circuit).replace("\n", "\nE(1e-9) " + " ".join(f"X{q}" for q in range(17)) + "\n", 1)
    )
    start = time.process_time()
    answer = logical_error_rate(circuit, seconds=4, seed=seed)
    assert (
        time.process_time() - start < 6
        and agrees(answer, exact() + 1e-9)
        and auto._error(answer) < 0.1
    )


DIFFICULT = {
    "a rare burst": lambda: Experiment(burst(repetition(5, 2, 1e-3), 1e-6, (0, 2, 4))),
    "exclusive errors": lambda: Experiment(exclusive(5, 2, 3e-3)),
    "a random measurement": lambda: Experiment(coin_toss(5, 2, 3e-3)),
    "a torus": lambda: Experiment(toric(3, 4, 3e-3)),
    "a decoder that nobody knows": lambda: Experiment(
        repetition(5, 2, 2e-3), Hidden(repetition(5, 2, 2e-3))
    ),
    "post-selection": lambda: Experiment(surface(3, 2, 3e-3), postselect=(0, 1, 2)),
}


@pytest.mark.parametrize("name", DIFFICULT)
def test_difficult_problems(name, no_exact_answers, clock):
    e = DIFFICULT[name]()
    referee = Exact(e)
    answer = logical_error_rate(e, seconds=None, rel_err=0.1, scales=(1, 0.2))
    for s in (1, 0.2):
        assert agrees(answer.at(s), referee.ler(s)), (answer.at(s), referee.ler(s))
    assert answer.rel_err < 0.11 and all(abs(c.z) < 5 for c in answer.checks), answer


@pytest.mark.parametrize(
    "name", [*(name for name in auto.METHODS if name != "sectors"), "exact", "monte_carlo"]
)
def test_every_method_can_be_asked_for(name, clock):
    answer = logical_error_rate(RARE, method=name, seconds=10, rel_err=0.1, scales=(20,))
    assert answer.method == name and agrees(answer, REFEREE.ler(20)) and answer.rel_err < 0.2


@pytest.mark.parametrize(
    "each, call, seconds, least",
    [
        (0.02, 0, 1, 20),
        (0.02, 0, 10, 350),
        (0.02, 0, 60, 2000),
        (1.0, 0, 60, 40),
        (5.0, 0, 5, 1),
        (1e-6, 0.5, 30, 500_000),
    ],
)
def test_slow_decoders_keep_the_time_limit(each, call, seconds, least, no_exact_answers, clock):
    """BP+OSD needs 20 ms for a syndrome of a small LDPC code, a second if there are 24 rounds of
    [[108,8,8]], and the most-likely-error decoder tesseract may need 5 s. A decoder that is another
    program may need half a second for every call, and hardly any time for a syndrome.
    """
    circuit = surface(3, 3, 3e-3)
    e = Experiment(circuit, Slow(circuit, clock, each, call=call))
    start = clock.now
    answer = logical_error_rate(e, seconds=seconds, rel_err=None)
    assert clock.now - start < 1.1 * seconds + each and answer.shots >= least, answer
    # matching, which is hidden in `Slow`, but not here
    assert agrees(answer, Exact(Experiment(circuit)).ler()), answer


def test_the_first_syndrome_counts_unless_the_decoder_was_not_ready(no_exact_answers, clock):
    """If every syndrome takes 3 s, there is time for three of them in 10 s, and one is decoded
    before the pilots. But if only this one takes so long, because the decoder is compiled then, it
    belongs to the preparation.
    """
    circuit = surface(3, 3, 3e-3)
    for each, first, least, most in ((3.0, 0.0, 8, 11), (1e-4, 3.0, 12.9, 14)):
        e, start = Experiment(circuit, Slow(circuit, clock, each, first=first)), clock.now
        answer = logical_error_rate(e, seconds=10, rel_err=None)
        assert least < clock.now - start < most and (
            "ladder" in {c.method for c in answer.plan if not c.refusal}
        ) == (each < 1)


def test_a_decoder_that_is_compiled_at_its_first_syndrome_can_have_an_exact_answer(clock):
    # 4096 syndromes: 0.4 s, or an hour if all of them took as long as the first one
    circuit = repetition(5, 2, 1e-2)
    assert (
        logical_error_rate(
            Experiment(circuit, Slow(circuit, clock, 1e-4, first=3.0)), seconds=10
        ).method
        == "exact"
    )


@pytest.mark.parametrize("each, seconds", [(0.02, 10), (1.0, 60)])
@pytest.mark.parametrize("name", auto.METHODS)
def test_a_slow_decoder_and_a_method_that_was_asked_for(name, each, seconds, clock):
    circuit = surface(3, 3, 3e-3)
    e = Experiment(circuit, Slow(circuit, clock, each))
    start = clock.now
    try:
        answer = logical_error_rate(e, method=name, seconds=seconds)
    except ValueError:  # too little time, in most cases
        answer = None
    assert clock.now - start < 1.1 * seconds
    assert answer is None or agrees(answer, Exact(Experiment(circuit)).ler()), answer


@pytest.mark.parametrize("make", [Experiment, Other])
def test_monte_carlo_at_amplified_noise(make):
    for circuit, options in (
        (repetition(3, 2, 0.01), {}),
        (coin_toss(3, 2, 0.01), {}),
        (surface(3, 1, 0.01), {"postselect": (0, 1)}),
    ):
        e = make(circuit, **options)
        for scale in (0.7, 4.0):
            assert agrees(monte_carlo(auto.louder(e, scale), shots=100_000), Exact(e).ler(scale))


class GivesUp(Hidden):
    """Matching with a time limit: in 2 % of the cases it predicts no flip, and chance decides in
    which ones. Its logical error rate is a mean of two.
    """

    def __init__(self, circuit, often=0.02):
        super().__init__(circuit)
        matching, random = self.decode_batch, np.random.default_rng(1)
        self.decode_batch = lambda det: matching(det) * (random.random((len(det), 1)) >= often)


@pytest.mark.parametrize(
    "notices, options",
    [
        ("the exact answer", {}),
        ("a pilot", {}),
        ("Monte Carlo", {}),
        ("with leakage", {}),
        ("a pilot", {"seconds": None, "rel_err": 0.1}),
        ("Monte Carlo", {"method": "monte_carlo", "check": False}),
    ],
)
def test_a_decoder_that_guesses(notices, options, clock, monkeypatch):
    """All methods judge equal shots only once, so with this decoder they can find any value from 0
    to the right one, without a warning. Only plain Monte Carlo can do without that. With several
    processes, those with a decoder that remembers must end before.
    """
    often, scales, closed, runs = notices == "Monte Carlo", (1, 0.5), [], []
    circuit, limits = (
        repetition(5, 2, 0.1 if often else 0.01),
        {"seconds": 3 if often else 20, "rel_err": None} | options,
    )
    e = (LeakageExperiment if notices == "with leakage" else Experiment)(
        str(circuit), GivesUp(circuit)
    )
    if notices != "the exact answer":
        monkeypatch.setattr(auto._Decision, "free", lambda decision, wanted: None)
    monkeypatch.setattr(Experiment, "close", lambda self: closed.append(len(runs)))
    monkeypatch.setattr(
        auto,
        "monte_carlo",
        lambda *given, **more: runs.append(given) or monte_carlo(*given, **more),
    )
    answer = logical_error_rate(e, scales=scales, **limits)
    rarely, always = (Exact(Experiment(circuit, GivesUp(circuit, share))) for share in (0, 1))
    for s in scales:
        assert (
            agrees(answer.at(s), 0.98 * rarely.ler(s) + 0.02 * always.ler(s))
            and answer.at(s).rel_err < 0.11
        )
    assert (
        answer.method == "monte_carlo"
        and "the decoder does not always predict the same for the same detectors" in answer.reason
    )
    assert (
        len(closed) == 1 and closed[0] < len(runs) and clock.now < 1.1 * (limits["seconds"] or 100)
    )
    with pytest.raises(Guesses, match="gives different predictions for the same detectors"):
        logical_error_rate(e, method="ladder")


@pytest.mark.parametrize("rounds, each, looks", [(2, 1e-3, 5000), (1, 0.5, 4)])
def test_an_exact_answer_of_a_slow_decoder_that_guesses_now_and_then(rounds, each, looks, clock):
    """It is asked again for a twentieth of the time, but for no longer: also if there are only 16
    syndromes and each of them takes half a second.
    """
    circuit, asked = repetition(3, rounds, 0.01), []

    class Now(Slow):
        def __init__(self, never):
            super().__init__(circuit, clock, each)
            slow = self.decode_batch

            def decode(det):
                asked.append(len(det))
                # one shot of 4000
                now = np.arange(sum(asked) - len(det), sum(asked)) % 4000 == 3999
                return slow(det) ^ (now[:, None] & (not never))

            self.decode_batch = decode

    answer = logical_error_rate(Experiment(circuit, Now(True)), seconds=100)
    assert answer.method == "exact" and looks < sum(asked) < 4 * looks + 200 and clock.now < 25
    if looks > 4000:
        asked.clear()
        answer = logical_error_rate(Experiment(circuit, Now(False)), seconds=100)
        assert (
            answer.method == "monte_carlo"
            and "the decoder does not always predict the same" in answer.reason
        )


def test_a_decoder_that_always_guesses(no_exact_answers, clock):
    """It is noticed whenever somebody looks.

    So nobody may look again after that, not even to measure its time.
    """
    circuit = repetition(5, 2, 0.01)
    answer = logical_error_rate(
        Experiment(circuit, GivesUp(circuit, 0.5)), seconds=10, rel_err=None
    )
    right, never = (Exact(Experiment(circuit, GivesUp(circuit, share))).ler() for share in (0, 1))
    assert (
        answer.method == "monte_carlo"
        and agrees(answer, (right + never) / 2)
        and answer.rel_err < 0.05
    )


def test_what_other_methods_found_does_not_count_if_the_decoder_guesses(monkeypatch):
    """The third pilot notices it.

    The ladder had asked for a little more time, but nobody except Monte Carlo gets any.
    """
    stage = (
        Stage(monkeypatch, ler=1e-12)
        .add("ladder", 0.1, refuses=[TooLittleTime("the ladder", 100)])
        .add("stratified", 0.1, refuses=[Guesses("different predictions")])
    )
    answer = solve()
    assert [call[0] for call in stage.calls] == [
        "monte_carlo",
        "ladder",
        "stratified",
        "monte_carlo",
        "monte_carlo",
    ]
    assert (answer.method, answer.ler, answer.checks) == ("monte_carlo", 0, ()) and stage.calls[-1][
        1
    ] == pytest.approx(100 - 5 - 1e-3 - 5, abs=0.1)


def test_two_workers(no_exact_answers):
    # 5e-11: at p = 1e-3 (7e-9) a fast machine needs 15 s with Monte Carlo, and then no other method
    with auto.experiment(repetition(7, 2, 3e-4), workers=2) as e:
        answer = logical_error_rate(e, seconds=None, rel_err=0.2)
    assert (
        agrees(answer, REFEREE.ler(0.3))
        and len(answer.checks) > 1
        and all(abs(c.z) < 5 for c in answer.checks)
    )
    assert not next(c for c in answer.plan if c.method == "min_weight").refusal


@pytest.mark.parametrize("given", [str, Experiment])
@pytest.mark.parametrize(
    "circuit, method",
    [
        (surface(3, 2, 1e-3), "min_weight"),
        (burst(surface(3, 2, 1e-3), 1e-8, range(2, 9)), "ladder"),
    ],
)
def test_the_memory_is_free_when_the_answer_is_there(given, circuit, method, clock, monkeypatch):
    """The tables of large codes take up to 1.5 GB, and they stayed until Python looked for circles.

    So the next code found no memory.
    """
    made, make = [], auto.experiment
    monkeypatch.setattr(
        auto,
        "experiment",
        lambda *given, **options: made.append(weakref.ref(e := make(*given, **options))) or e,
    )
    gc.disable()  # it may come much too late
    try:
        answer = logical_error_rate(given(circuit), seconds=1.0, scales=(1, 0.5), method=method)
        assert answer.ler > 0 and made[0]() is None
    finally:
        gc.enable()


def test_what_is_printed(no_exact_answers, clock):
    lines = str(logical_error_rate(RARE.text, seconds=None, rel_err=0.1)).split("\n  ")
    assert re.fullmatch(
        r"LER = \d\.\d\d+e-\d\d, 95 % interval \[\d\.\d+e-\d\d, \d\.\d+e-\d\d\]", lines[0]
    )
    assert lines.pop(1) == "event: L ≠ c: the observable L0 is not what the decoder answers, c"
    assert re.match(
        r"method: (stratified|ladder|min_weight)\. Plain Monte Carlo would need about", lines[1]
    )
    assert (
        all(
            re.fullmatch(r"check: .* gives \S+ \[\S+, \S+\] and .* \(z = -?\d\.\d\)", line)
            for line in lines[2:-1]
        )
        and "Monte Carlo gives" in lines[-2]
    )
    assert re.fullmatch(
        r"noise: the noise in the circuit; decoder: PyMatching; \S+ (s|minutes)", lines[-1]
    )


def test_an_experiment_that_has_decoded_many_syndromes_at_once(no_exact_answers):
    """The duration of that call was taken for the time of one syndrome if this run did not need the
    decoder itself. Then all methods but Monte Carlo seemed too slow.
    """
    e = Experiment(surface(3, 2, 3e-3), postselect=range(16))
    # as after the exact method on a slow computer
    e.decoder.decoded, e.decoder.seconds, e.decoder.quickest = 1 << 16, 0.5, 0.5
    answer = logical_error_rate(e, seconds=5, rel_err=None)
    # which of the others it is depends on the speed of the machine
    assert answer.method in ("stratified", "min_weight") and answer.rel_err < 0.1
