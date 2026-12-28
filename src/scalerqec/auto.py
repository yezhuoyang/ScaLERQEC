"""The front door: the logical error rate of any circuit, by the method that suits it, with a check.

    from scalerqec import logical_error_rate
    print(logical_error_rate("surface7.stim", p=1e-4))

`logical_error_rate` tries the methods for a short time on the circuit at hand, predicts how precise
each would be at the end of the time, and lets the best one run. There are no rules of the kind "use
this one below p = 0.001".

The trial runs, called pilots, have other random numbers than the main run. So they decide, and they
serve as checks. They do not enter the result, because a method would then be chosen when its pilot
was lucky. A pilot is the answer only if there is no time for another run, or at a noise scale at
which the main run found less.
"""

from __future__ import annotations

import json
import os
import time
import traceback
import warnings
import weakref
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields, replace
from functools import cached_property
from math import comb
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.special import ndtri

from .decoding import Guesses
from .inputs import _duration, experiment
from .pages import opened, version, written
from .postselection import OBSERVABLE, Discard, only_reports
from .rare.chains import chains_of
from .rare.cross_check import METHODS, _distance
from .rare.elimination import Elimination
from .rare.estimate import (
    Z95,
    AtScale,
    Estimate,
    Share,
    Spectrum,
    Stratum,
    gamma_interval,
    plain,
    poisson_weights,
    restored,
    sensible,
    two_digits,
)
from .rare.exact import Exact
from .rare.experiment import Experiment
from .rare.min_weight import _kinds
from .rare.monte_carlo import louder, monte_carlo
from .rare.sectors import suits
from .rare.strata import MANY, Run, TooLittleTime, allocate, longest

if TYPE_CHECKING:
    from .diagnosis import Diagnosis
    from .feedback.diagnosis import ProgramDiagnosis

FORMAT = "scalerqec answer 1"  # of saved answers
# the fewest assumptions first
ORDER = ("monte_carlo", "sectors", "stratified", "ladder", "min_weight", "importance", "splitting")
NAMES = {
    "monte_carlo": "Monte Carlo",
    "stratified": "stratified sampling",
    "ladder": "the ladder",
    "importance": "importance sampling",
    "sectors": "the sum over sectors",
}
# so begins the warning of all methods that the precision was not reached
IMPRECISE = "the relative error is"
# If a precision is asked for, pilots and checks are planned as if there were QUICK seconds, so that
# a generous limit does not make them long. Longer ones, for four times as much, are worth it if no
# method promises a value, or if the best one will be busy for more than LONG times what was planned
# with.
QUICK, LONG = 20.0, 5

# 1. Free answers. DOUBT is the share of the time in which an unknown decoder is asked again before
# an answer is called exact. With 20 ms, one that gives up in 0.5 % of the cases got an exact answer
# without an error bar in 1 of 200 runs, on a busy computer. With 60 s and 0.1 ms for a syndrome,
# this is 30,000 times.
DOUBT = 0.05
# Bytes: an exact method that needs more must be asked for, and with more than a quarter of it, it
# is only used if no other one promises a result as soon
MEMORY = 2 << 30

# 2. and 3. Monte Carlo
PILOT_FAILURES = 20  # end of its pilot: they give the logical error rate to 24 %
# above this logical error rate nothing beats it by much: for the same number of shots by 1.1 to 1.8
# (seven small codes), at 0.05 by 1.5 to 2.9
FREQUENT = 0.2

# 4. The other methods and their promises So many syndromes must fit into the whole time, or only
# Monte Carlo is of use: `stratified` finds nothing with 300 of them and reaches an error of 0.2
# with 1000 (surface codes). The shortest run of the ladder takes about (number of detectors)^LADDER
# of them, right within a factor of 2.3 for the color code 5 (500 to 700 syndromes) and surface
# codes with d = 7 (2400 to 2700), 9 (6000 to 15,000), 11 (15,000 to 28,000), 13 (33,000 to 58,000)
# and 17 (220,000). [[72,12,6]] needs 3 to 5 times fewer (800 to 1600).
SYNDROMES, LADDER = 1000, 1.5
# with more failures than this `min_weight` was hardly better than Monte Carlo (1.2 times as precise
# for d = 5, 0.9 times for d = 9), so its tables may not take long. With 0.2 to 0.7 % of failures it
# was 1.5 to 5 times as precise (d = 5 to 11)
RARE = 0.01
# More faults than this in every shot are too many for two methods, so they get no pilot:
# * `stratified`, if Monte Carlo saw no failure in its pilot. Long lists of faults are nothing rare
#   then, and it found nothing, or nothing useful (17 runs with 3 to 67 faults, surface codes d = 9
#   to 17). With up to 1.2 faults it did in 14 of 19 runs.
# * `importance`, if the ladder works. Where it was the best, there were 0.01 to 1.3 (12 problems of
#   the calibration). With 2.8 to 52 (bicycle codes) it refused in 14 of 17 runs, and in the others,
#   with 1 to 3 % of failures, its error was three times that of Monte Carlo.
CROWDED = 2
# If a tenth of the time is too short for the start of a method, it gets up to START of it for that:
# the ladder for a longer pilot (at d = 11 it asks for 5 to 6.5 s, which is possible with 20 s) and
# `min_weight` for its tables (at d = 17 they take 2.4 to 3 s, which is possible with 10 s). A pilot
# that can only be a check may take CHECK of the time.
START, CHECK = 0.35, 0.2
# so many times what it asked for is enough for the ladder: it then refused again after 8 of 166
# pilots, which had 0.2 to 0.9 of the time that it needs (exactly as much: 18, 1.25 times: 4)
MORE = 1.1
# its relative error then is 0.28 (median of 34 runs, half of them 0.15 to 0.36), and a longer run
# gains the factor LONGER, too
SHORTEST = 0.2
# `min_weight` has its tables then. Its error is smaller by RARER if failures are rare: 0.04 to 0.18
# for LERs of 4e-9 to 1.3e-6 (6 runs, distances 8 to 17), but 0.13 to 1.1 for 9e-6 to 1e-3 (6 runs).
# So if plain Monte Carlo promises better than SHORTEST, it must not lose against such a guess.
RARER = 0.5
# A pilot spends much of its short time on preparations. So the error of a longer run is smaller
# than that of the pilot times sqrt(time ratio), by these factors. For the ladder it was found with
# 20 pairs of runs, of 1 or 3 s and of seven times as much (surface codes d = 5 and 7, color code 5,
# [[72,12,6]], repetition code 9): with this factor, 60 % of the predictions were right within 1.3,
# 85 % within 1.5 and all within 2. For `min_weight` with 38 pairs, of 1 and 7 s (surface codes d =
# 5 to 13, repetition code 9) or of 6 and 42 s (d = 17): 63 % within 1.3, 79 % within 1.5 and 95 %
# within 2. One second is hardly enough for d = 11 and 13, so there the long runs were 1.5 to 2.6
# times more precise than this.
LONGER = {"ladder": 0.7, "min_weight": 0.6}
# from a result with a larger relative error nobody can tell how long a precise one takes: such
# times were wrong by factors of 25 to 200, others right within 1.3 (15 runs)
VAGUE = 0.4
# a method with more assumptions must promise an error that is smaller by this factor. The one that
# is chosen then reached 1.014 times the smallest error (geometric mean of 92 choices for 46
# problems, worst 1.34), as with 1.0 to 1.2. With 1.25 it was 1.027 (1.44), with 1.5 1.047 (2.1)
PREFER = 1.15

# 5. The main run If nothing promises a value, the ladder gets a chance although it has asked for up
# to so many times the time that is left. Its forecast is not good if its pilot was much too short:
# with 6 s for d = 17 it asked for 29 to 104 s (24 pilots, median 58 s), and it needs 35 to 40 s. If
# it refuses again, it does so soon, and Monte Carlo has the rest of the time.
BOLD = 3
# so many times the time that its pilot promises is enough for a method: `min_weight` took 0.75 to
# 3.05 times as long until it had the precision (14 runs, 0.2 to 5 %, median 1.85)
SPARE = 2.5

# 6. The check
CHANCE = 0.01  # how often a right answer may fail its checks
# a result with a larger relative error checks nothing: it rests on fewer than four counts or so,
# and its interval may be too narrow
ROUGH = 0.5
# Monte Carlo is a check if so many failures are to be expected: then it sees 3.7 if the value is 30
# times too small, and none of them with probability 0.025
SEEN = 0.12
LOUD_FAILURES = 200  # of the Monte Carlo check at amplified noise
# A Monte Carlo check that failed is repeated with so many times as many shots, and only this one
# counts: one in a hundred right answers fails the first
AGAIN = 4
# Such a check says something about the answer if so much of the logical error rate comes from the
# same numbers of faults there and here (`_common`). The f(n) that carry 95 % of the failures were
# made wrong by a factor of 2 or 3 on purpose (15 problems): with 0.42 to 1 in common this was
# noticed in 99 % of the runs, with 0.26 to 0.33 in 74 %, below 0.09 never.
SAME = 0.2
# When the main run is over, the time that is left has no other use. So the ladder gets it for a
# check although it has asked for up to so many times as much. With 0.65 or 0.8 of what it asked
# for, its result was good enough in 17 of 40 runs (six circuits, and d = 17), with 0.5 or 0.6 in
# none of 22. If it refuses again, it does so after a third of the time or sooner.
EAGER = 1.5
# so many times as large as that of the ladder was the error of `splitting` after the same time (25
# pairs of runs: median 2.5, half of them between 2.1 and 3.1)
SPLITTING = 2.5
# so many times what the ladder asks for is enough for `splitting` to check something: its error was
# 0.09 to 0.4 in 14 of 16 runs. With half of this time it was below ROUGH in 9 of 16
SLOWER = 3


@dataclass(frozen=True)
class Candidate:
    """A method that was considered."""

    method: str
    # the relative standard error that it promised for the time that was left
    rel_err: float | None = None
    # the time that it would need for the precision that was asked for, if its pilot can tell
    seconds: float | None = None
    refusal: str = ""  # why it cannot be used
    rough: bool = False  # its pilot saw so little that this is only a guess

    def __str__(self) -> str:
        if self.refusal:
            return f"{self.method}: {self.refusal}"
        if self.rel_err is None:
            return f"{self.method}: no prediction"
        promise = (
            f"relative error {'of the order of ' * self.rough}{_percent(self.rel_err)}"
            if self.rel_err < 1
            else "hardly a failure"
        )
        needs = (
            ""
            if self.seconds is None
            else f", {_duration(self.seconds)} for the precision asked for"
        )
        return f"{self.method}: {promise} in the time left{needs}"


@dataclass(frozen=True)
class Check:
    """A second result, with random numbers of its own, next to the one that it checks."""

    method: str
    against: str  # the method of the result
    scale: float  # of the noise at which the two were compared
    ler: float
    low: float
    high: float
    expected: float  # what the checked method says there
    # distance in standard errors, on the logarithmic scale; positive if the checked method gave
    # more
    z: float
    limit: float  # a right answer exceeds this |z| in one of the checks with probability CHANCE

    @property
    def passed(self) -> bool:
        """Whether the two results agree."""
        return abs(self.z) <= self.limit

    def __str__(self) -> str:
        where = (
            ""
            if abs(self.scale - 1) < 0.005
            else f"at {self.scale:{'.0f' if self.scale > 100 else '.3g'}} times the noise, "
        )
        found = (
            f"{self.ler:.3g} [{self.low:.2g}, {self.high:.2g}]"
            if self.ler
            else f"no failure, so less than {self.high:.2g},"
        )
        return (
            f"{where}{NAMES.get(self.method, self.method)} gives {found} and "
            f"{NAMES.get(self.against, self.against)} {self.expected:.3g} (z = {self.z:.1f})"
        )


@dataclass(eq=False)
class Answer(Estimate):
    """A logical error rate, how it was found, and what speaks for it.

    `print(answer)` shows all of it.

    It is the `Estimate` of the method that was chosen, so `strata`, `spectrum` and `at(scale)` are
    there if this method has them.
    """

    reason: str = ""  # why this method
    checks: tuple[Check, ...] = ()
    plan: tuple[Candidate, ...] = ()  # all methods that were considered
    noise: str = ""  # what was simulated
    decoder: str = ""
    decoder_reason: str = ""  # why this one, or how it splits errors
    unscaled: str = ""  # noise that is the same at all scales
    # the detectors, observables and conditions that discard a shot
    postselect: tuple[int | str | Discard, ...] = ()
    # what other methods found, at scales at which this one says little
    others: tuple[Estimate, ...] = ()
    # factors on the two ends of the interval because a check failed
    doubt: tuple[float, float] = (1.0, 1.0)
    event: str = ""  # what it is the probability of

    @property
    def kept(self) -> Share | None:
        """The share of the shots that the post-selection keeps at this scale, with its 95 %
        interval `kept.low` to `kept.high`. Without post-selection it is 1.
        """
        return super().kept if self.postselect else Share(1, 1, 1)

    def at(self, scale: float) -> Answer:
        """The answer for all fault rates times `scale`, from the same run and with the same
        decoder.
        """
        if not (isinstance(scale, Real) and 0 <= scale < np.inf):
            raise ValueError(f"scale must be a factor for the noise, such as 0.1, not {scale!r}")
        if abs(scale - self.scale) <= 1e-9 * scale:
            return self
        other = next((o for o in self.others if abs(o.scale - scale) <= 1e-9 * scale), None)
        e = other or super().at(scale)
        reason = (
            f"The same run as for the scale {self.scale:g}."
            if other is None
            else f"At this scale it found more than {NAMES.get(self.method, self.method)}."
        )
        always = (w for w in self.warnings if not isinstance(w, AtScale))
        values = {f.name: getattr(e, f.name) for f in fields(Estimate)}
        values |= {
            "low": e.low * self.doubt[0],
            "high": min(1.0, np.nan_to_num(e.high * self.doubt[1], nan=1.0)),
        }
        values["warnings"] = tuple(
            w for w in dict.fromkeys((*always, *e.warnings)) if not w.startswith(IMPRECISE)
        )
        there = replace(self, **values, reason=reason)
        # else two results made the interval wide
        there.warnings += _vague(there) if all(c.passed for c in self.checks) else ()
        there.warnings += (AtScale(self.unscaled),) if self.unscaled else ()
        return there

    def diagnose(self, seconds: float = 30.0, **options: Any) -> Diagnosis | ProgramDiagnosis:
        """Why does it fail?

        See `scalerqec.diagnose`: a budget of the errors, the patterns behind the failures, and what
        would help. `answer.diagnose()` alone shows them in a notebook, and
        `answer.diagnose().save("report.html")` makes a page of them.
        """
        from .diagnosis import diagnose

        asked = {**self.__dict__.get("_asked", {"source": None})}
        if isinstance(asked["source"], weakref.ref):
            asked["source"] = asked["source"]()
        if asked["source"] is None:
            raise ValueError(
                "this answer does not know its circuit any more: it is for another scale of the "
                "noise, comes from a file, or its Experiment is gone. Use scalerqec.diagnose(...)"
            )
        return diagnose(**asked, seconds=seconds, answer=self, **options)

    def __getstate__(self) -> dict[str, Any]:
        """The circuit and the decoder stay here."""
        return {name: value for name, value in self.__dict__.items() if name != "_asked"}

    # Files

    def to_dict(self) -> dict[str, Any]:
        """Everything as numbers and text, ready for `json.dumps`."""
        about = {"format": FORMAT, "version": version()}
        return {**about, **plain(self), "kept": plain(self.kept)}

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Writes all of it as numbers (.json), which `load` reads, or the text (.txt), and returns
        the path.

        Raises:
            ValueError: If the name of the file has another ending.
        """
        return written(
            path,
            {
                ".json": lambda: json.dumps(self.to_dict(), indent=1, allow_nan=False),
                ".txt": lambda: str(self) + "\n",
            },
        )

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> Answer:
        """Reads what `save` wrote into a .json file.

        The answer is equal to the one that was saved, and `at(scale)` works. The circuit is not
        there, so `diagnose` does not. A condition that discards shots has only its name.

        Raises:
            ValueError: If it is another kind of file.
        """
        data = restored(opened(path, "saved answer of logical_error_rate", FORMAT))
        try:
            data = {"event": "", **data}  # files of older versions do not have it
            values: dict[str, Any] = {f.name: data[f.name] for f in fields(cls)}
            values |= _pieces(data)
            values["checks"] = tuple(Check(**x) for x in data["checks"])
            values["plan"] = tuple(Candidate(**x) for x in data["plan"])
            values["others"] = tuple(Estimate(**x | _pieces(x)) for x in data["others"])
            values["doubt"] = tuple(data["doubt"])
            values["postselect"] = tuple(
                Discard(_only_a_name, name=x)
                if isinstance(x, str) and not OBSERVABLE.fullmatch(x)
                else x
                for x in data["postselect"]
            )
            return cls(**values)
        except (KeyError, TypeError) as error:
            raise ValueError(f"{os.fspath(path)} is damaged: {error}") from error

    def __str__(self) -> str:
        head, *warnings = super().__str__().split("\n  ")
        head = head.removeprefix(self.method + ": ").split(" decodes")[0].rsplit(", ", 1)[0]
        head = head if self.scale == 1 else f"at {self.scale:g} times the noise: {head}"
        lines = [
            head,
            *([f"event: {self.event}"] if self.event else []),
            *warnings,
            f"method: {self.method}. {self.reason}",
            *(f"check: {check}" for check in self.checks),
        ]
        because = self.decoder_reason and f" ({self.decoder_reason})"
        selected = f"{self._selected()}; " if self.postselect else ""
        return "\n  ".join(
            [
                *lines,
                f"noise: {self.noise}; decoder: {self.decoder}{because}; "
                f"{selected}{_duration(self.seconds)}",
            ]
        )

    def _selected(self) -> str:
        """What the post-selection was, and which share of the shots it keeps."""
        numbers = [
            (sum(isinstance(x, kind) for x in self.postselect), one)
            for kind, one in ((int, "detector"), (str, "observable"))
        ]
        what = [f"{n} {one}{'s' * (n > 1)}" for n, one in numbers if n] + [
            str(x) for x in self.postselect if isinstance(x, Discard)
        ]
        text, kept = (
            "post-selection on " + " and ".join(filter(None, [", ".join(what[:-1]), what[-1]])),
            self.kept,
        )
        if n := self.details.get("reports"):
            text += f" ({n} detector{'s that are only reports do' if n > 1 else ' that is only a report does'} not count)"
        return text if kept is None else f"{text}, which keeps {kept.text(100, ' %')} of the shots"

    __repr__ = __str__


def _pieces(data: dict[str, Any]) -> dict[str, Any]:
    """The fields of an `Estimate` that are more than numbers, from a saved one."""

    def spectrum(x: dict[str, Any] | None) -> Spectrum | None:
        parts: dict[str, Any] = {
            k: np.array(y) if isinstance(y, list) else y for k, y in (x or {}).items()
        }
        return Spectrum(**parts) if parts else None

    return {
        "strata": tuple(Stratum(**x) for x in data["strata"]),
        "warnings": tuple(data["warnings"]),
        "spectrum": spectrum(data["spectrum"]),
        "acceptance": spectrum(data["acceptance"]),
        "curve": tuple(Estimate(**x | _pieces(x)) for x in data["curve"]),
    }


def _only_a_name(events: np.ndarray) -> np.ndarray:
    raise ValueError("a file has only the name of this condition: give the condition itself")


def logical_error_rate(
    source: Any,
    p: float | None = None,
    *,
    noise: Any = None,
    decoder: Any = None,
    rel_err: float | None = 0.05,
    seconds: float | None = 60.0,
    postselect: Any = (),
    scales: Sequence[float] = (1.0,),
    workers: int = 1,
    seed: int = 0,
    method: str = "auto",
    check: bool = True,
    **options: Any,
) -> Answer:
    """The logical error rate of a circuit with a decoder, by the method that suits it.

    Args:
        source, p, noise, decoder, postselect, workers, options: What to simulate, see `experiment`.
            With a `Theorem`, the event in its ℙ[…] is measured, beside what it says:
            ``logical_error_rate(memory, p=0.1, x=1)``.
            One of the options is ``unproved=True``, for what has a specification without a proof.
            p=0.001 is short for noise=SIDNoiseModel(0.001), uniform depolarizing noise.
            SD6NoiseModel is the usual, stronger one.
        rel_err: Stop when the relative standard error is this small. The 95 % interval is then
            about four times as wide. None: use the whole time.
        seconds: Stop after this time; compiling the circuit comes on top. None: go on until
            `rel_err` is reached.
        scales: Factors for all rates of the noise. The answer is for the first of them, and
            `Answer.at(scale)` gives the others from the same run. The decoder stays the one for
            scale 1. A decoder that is made for the weaker noise can be better: ask for `p` ten
            times smaller instead of the scale 0.1 to get that one.
        seed: Starts the random numbers. The time decides how many of them are used, so two runs
            with the same seed can differ within their errors.
        method: "auto", or the name of a method of `scalerqec.rare`: then nothing is chosen, only
            checked.
        check: Whether to spend up to a fifth of the time on an independent check.
    """
    if rel_err is None and seconds is None:
        raise ValueError("give rel_err, seconds or both: without either the run would have no end")
    for name, value in (("rel_err", rel_err), ("seconds", seconds)):
        if value is not None and not (isinstance(value, Real) and 0 < value < np.inf):
            raise ValueError(f"{name} must be a positive number or None, not {value!r}")
    factors = tuple(float(s) if isinstance(s, Real) else 0.0 for s in np.atleast_1d(scales))
    if not factors or not all(0 < s < np.inf for s in factors):
        raise ValueError(
            f"scales must be positive factors for the noise, such as (1, 0.1), not {scales!r}"
        )
    sensible(seed=seed)
    if method not in ("auto", "exact", "monte_carlo", *METHODS):
        raise ValueError(
            f"unknown method {method!r}: choose from auto, exact, monte_carlo, {', '.join(METHODS)}"
        )
    if isinstance(measure := getattr(source, "measured", None), Callable):
        own = dict(noise=noise is None, decoder=decoder is None, postselect=postselect == ())
        own |= dict(scales=factors == (1.0,), method=method in ("auto", "monte_carlo"))
        if other := next((name for name, usual in own.items() if not usual), None):
            raise ValueError(
                f"a theorem has its own program, noise and decoder, and is measured shot by shot: "
                f"leave out {other}"
            )
        return measure(p, rel_err=rel_err, seconds=seconds, seed=seed, **options)
    # what a noise model has to say belongs into the answer
    with warnings.catch_warnings(record=True) as heard:
        warnings.simplefilter("always", UserWarning)
        e = experiment(
            source,
            p,
            noise=noise,
            decoder=decoder,
            postselect=postselect,
            workers=workers,
            **options,
        )
    try:
        said = tuple(str(w.message) for w in heard if issubclass(w.category, UserWarning))
        answer = _Decision(e, rel_err, seconds, factors, seed, check, said).answer(method)
        # An experiment needs much memory, and this must be free when nobody else has it any more.
        vars(answer)["_asked"] = (
            dict(source=weakref.ref(source))
            if e is source
            else dict(
                source=source,
                p=p,
                noise=noise,
                decoder=decoder,
                postselect=postselect,
                workers=workers,
                **options,
            )
        )
        return answer
    finally:
        if e is not source:
            e.close()


class _Decision:
    """The way to an answer, step by step as in docs/automatic.md:

    1. `free`: can it be known without sampling?
    2. `pilot` tries plain Monte Carlo first.
    3. `enough`: will that do?
    4. `try_others` gives the other methods a trial run, `promise` predicts how precise each will
       be, and `best` chooses.
    5. `main` lets this one run with new random numbers.
    6. `verdict` compares the result with everything that did not go into it.
    7. `remarks` says what is missing, if nothing worked well enough.

    It keeps the clock, the pilots and the plan.
    """

    def __init__(
        self,
        experiment: Experiment,
        rel_err: float | None,
        seconds: float | None,
        scales: tuple[float, ...],
        seed: int,
        check: bool,
        said: tuple[str, ...] = (),
    ):
        self.experiment, self.rel_err, self.scales, self.seed, self.check = (
            experiment,
            rel_err,
            scales,
            seed,
            check,
        )
        # this can take seconds for a large code, so it belongs to the preparation
        self.said = (*said, *experiment.decoder.warnings)
        # by others, who may have used this experiment already
        self.before = experiment.decoder.decoded
        # whether the worker processes have been started. An answer without sampling needs none
        self.staffed = False
        self.woke = self.wake()
        self.start, self.runs, self.decided = time.perf_counter(), 0, 0.0
        self.limit = np.inf if seconds is None else seconds
        # the time that is planned with: pilots and checks have shares of it
        self.seconds = self.limit if rel_err is None else min(self.limit, QUICK)
        self.loudest: float | None = None
        # the time that the ladder has asked for when it had too little for any result
        self.short = 0.0
        # whether the ladder may be tried although it asked for more time than there is
        self.bold = True
        self.guesses = False  # the decoder does not always predict the same for the same detectors
        self.pilots: dict[str, Estimate] = {}
        self.plan: dict[str, Candidate] = {}
        self.late: dict[str, TooLittleTime] = {}  # methods that need more time than there is
        # an exact method that takes too long to be the first choice, and the seconds that it needs
        self.last_resort: tuple[Elimination, float] | None = None

    def wake(self) -> float:
        """Shows a first syndrome to the decoder: some compile themselves then.

        Returns the time for it.
        """
        start = time.perf_counter()
        _first_shot(self.experiment, 0.0)
        return time.perf_counter() - start

    def staff(self) -> None:
        """Starts the worker processes, if there are to be any, and shows a first syndrome to their
        decoders. This does not count as time for the answer.
        """
        e, start = self.experiment, time.perf_counter()
        if e.workers > 1 and not self.staffed:
            deque(e.map(_first_shot, [(0.1,)] * 2 * e.workers), 0)
            self.start += time.perf_counter() - start
        self.staffed = True

    @property
    def rest(self) -> float:
        """Seconds until the end.

        The first syndrome counts, too, unless others take less than half of its time: then the
        decoder was not ready before.
        """
        return (
            self.start
            + self.limit
            - time.perf_counter()
            - (self.woke if self.experiment.decoder.quickest > self.woke / 2 else 0.0)
        )

    @property
    def left(self) -> float:
        """The same, but a method that overran must not leave nothing for the others.

        If there is no end, the time that is planned with.
        """
        return self.seconds if self.limit == np.inf else max(self.rest, 0.05 * self.limit)

    @property
    def near(self) -> float:
        """The time that is left of what is planned with."""
        return min(self.left, self.seconds)

    def answer(self, method: str) -> Answer:
        try:
            return self.decide(method)
        except Guesses:
            if method not in ("auto", "monte_carlo"):
                raise
        # All other methods judge equal shots only once. Whatever they have found is wrong, and only
        # Monte Carlo can do without.
        self.guesses = True
        self.experiment.decoder.forget()
        self.experiment.close()  # its processes still remember
        self.staffed = False
        self.wake()
        return self.decide("auto")

    def decide(self, method: str) -> Answer:
        if (
            method in ("auto", "exact")
            and not self.guesses
            and (free := self.free(method == "exact"))
        ):
            return free
        self.staff()
        if method != "auto" and not self.check:
            return self.result(
                self.run(method, self.limit, self.rel_err, refuse=True), "It was asked for."
            )
        while not self.pilot(method) and self.seconds < self.limit:
            if self.seconds > 5000:  # nothing works, but there must be an end
                self.limit = time.perf_counter() - self.start + self.seconds
                break
            if (
                self.limit == np.inf
                and self.seconds == 4 * QUICK
                and not any(c.rel_err for c in self.plan.values())
            ):
                so_far = _duration(time.perf_counter() - self.start)
                warnings.warn(
                    f"no method has found the logical error rate in {so_far}. They go on for up "
                    "to three hours; with seconds=... this stops earlier",
                    stacklevel=4,
                )
            self.seconds = min(4 * self.seconds, self.limit)
        return self.main(method)

    # 1. Free answers

    def free(self, wanted: bool) -> Answer | None:
        """An answer without sampling, if there is one."""
        e, start = self.experiment, time.perf_counter()
        if e.total_rate == 0 and e.worlds(1):
            failed, kept = e.failures(1, 0)
            if not kept:
                raise ValueError(
                    "the post-selection discards every shot, so there is no logical error rate"
                )
            spectrum = Spectrum(0.0, np.array([float(failed)]), np.zeros((1, 1)), np.zeros(1))
            result = Estimate(
                failed,
                failed,
                failed,
                "exact",
                0.0,
                spectrum=spectrum,
                strata=(Stratum(0, failed, failed, failed),),
                max_scale=np.inf,
            )
            return self.result(result, "No fault can change the outcome, so it is always the same.")
        if self.scales == (1.0,):
            limit = self.rest if wanted else 0.1 * self.near
            if (found := e.exact(limit, wanted)) is not None:
                return self.result(*found)
        referee = None
        try:
            referee = self.referee(wanted)
            return None if referee is None else self.summed(referee, start)
        except (TooLittleTime, MemoryError) as error:  # it takes more than expected
            if wanted:
                raise
            if isinstance(referee, Elimination) and isinstance(error, TooLittleTime):
                self.last_resort = referee, error.seconds
            return None

    def summed(self, referee: Exact | Elimination, start: float) -> Answer:
        """The answer of an exact method, whose work began at `start`."""
        e, detectors = self.experiment, int(self.experiment.sees.sum())
        values = [referee.ler(s) for s in self.scales]
        if np.isnan(values).any():
            raise ValueError(
                "the post-selection discards (nearly) every shot, so there is no logical error rate"
            )
        unanswered = referee.warnings()
        curve = tuple(
            Estimate(
                v, v, v, "exact", 0.0, scale=s, max_scale=max(self.scales), warnings=unanswered
            )
            for v, s in zip(values, self.scales)
        )
        for r in curve:
            r.details["sum over"] = "faults" if isinstance(referee, Elimination) else "patterns"
            if e.postselect:
                r.details["kept"] = referee.acceptance(r.scale)
        if isinstance(referee, Elimination):
            result = replace(
                curve[0], curve=curve, decodes=referee.patterns, seconds=time.perf_counter() - start
            )
            return self.result(
                result,
                "Every detector was dropped after the last fault that flips it, so there were "
                f"never more than {referee.width} of them at the same time, "
                "and the probabilities of all their patterns were added up: there is no "
                "statistical error.",
            )
        result = replace(
            curve[0], curve=curve, decodes=2**detectors, seconds=time.perf_counter() - start
        )
        known = np.zeros(0) if e.postselect else Run(e, 0).known(50_000)
        top = longest(e.total_rate, self.scales, known)
        if not e.postselect and top < 1.2 * MANY and referee.seconds(top) < 0.5 * self.left:
            f = referee.f(top)
            f[: len(known)] = known[: top + 1]
            spectrum = Spectrum(e.total_rate, f, np.zeros((top + 1, top + 1)), np.zeros(top + 1))
            # else the logical error rate is so small that what lies beyond `top` matters
            if all(
                r.ler == 0 or spectrum.interval(r.scale)[2] <= (1 + 1e-6) * r.ler for r in curve
            ):
                result.spectrum = spectrum
                result.strata = tuple(
                    Stratum(n, x, x, x, source="exact") for n, x in enumerate(f.tolist())
                )
        reason = (
            f"All {2**detectors} patterns of the {detectors} detector{'s' * (detectors > 1)} were "
            "decoded"
            if detectors
            else "No detector matters, so nothing is decoded"
        )
        return self.result(
            result, reason + ", and the probabilities were added up: there is no statistical error."
        )

    def referee(self, wanted: bool) -> Exact | Elimination | None:
        """One of the two exact methods, if the circuit is small enough for it.

        If nobody has asked for it, it must be quick, too, else it can only be the `last_resort`.
        With post-selection, `Elimination` has less to do. Without it, `Exact` gives f(n), too. Both
        look at the clock, because the time for a syndrome can be longer than expected:
        `decode_seconds` is the mean of all shots, and post-selection discards most of them before
        the decoder sees them.
        """
        e, limit = self.experiment, self.rest if wanted else min(0.25 * self.left, 15)
        detectors, bits = int(e.sees.sum()), int(e.sees.sum()) + e.model.num_observables
        # seconds for every pattern
        adding = 4e-6 + 2e-8 * np.count_nonzero(e.rates) * len(self.scales)
        doubt, small = DOUBT * self.left, e.cancels and bits <= 22
        if e.postselect or not small:
            try:
                referee = Elimination(e, doubt=doubt, seconds=limit)
                decoding = referee.patterns > 1  # then the patterns are added up once more
                needs = (len(self.scales) + decoding) * referee.seconds
                needs += decoding * referee.patterns * self.decode_seconds
                if wanted or needs < limit and referee.memory <= MEMORY / 4:
                    return referee
                self.last_resort = referee, needs
            except ValueError:
                if wanted and not small:
                    raise
        return (
            Exact(e, doubt=doubt, seconds=limit)
            if small
            and (wanted or 2.0**detectors * self.decode_seconds + adding * 2.0**bits < limit)
            else None
        )

    @cached_property
    def decode_seconds(self) -> float:
        """The time that the decoder takes for one syndrome of many faults, not fewer than usual,
        among 16 or more if there is time to try so many.
        """
        e, rng = self.experiment, np.random.default_rng(0)
        # too slow for more tests, and only Monte Carlo will be of use
        if 0.01 * self.seconds < 4 * e.decoder.quickest and e.decoder.decoded > self.before + 1:
            return e.decoder.quickest

        def measure(n: int, shots: int) -> float:
            """Any call can meet a moment in which the computer is busy with something else.

            So there are two, unless they take too long, and the shorter time counts.
            """
            took = np.inf
            for _ in range(2):
                start = time.perf_counter()
                e.fails(
                    e.draw(rng, n * shots),
                    np.full(shots, n),
                    rng.integers(0, 2**64, shots, np.uint64) if e.seeded else None,
                )
                took = min(took, time.perf_counter() - start)
                if took > 0.05 * self.seconds:
                    break
            return took / shots

        # Some decoders need minutes for many faults, so their number grows, as long as there may be
        # time for enough syndromes like these.
        n, most = (
            (int(e.total_rate) + 1, min(max(2, int(e.sees.sum()) // 2), 100))
            if e.total_rate
            else (0, 0)
        )
        shots, each = 1, measure(n, 1)
        while n < most and SYNDROMES * each < self.left:
            n = min(n + n // 4 + 1, most)
            each = measure(n, 1)
        # BP+OSD decodes 16 syndromes at the same time: a single one takes 3 to 5 times as long as
        # one of many. And a single one can be trivial and take no time, so what a few of them took
        # does not count if there is time for more.
        while shots * each < 0.005 or shots < 16 and 4 * shots * each < 0.01 * self.seconds:
            shots *= 4
            each = measure(n, shots)
        return each

    # 2. to 4. Pilots

    def run(
        self,
        method: str,
        seconds: float,
        rel_err: float | None,
        failures: int | None = None,
        refuse: bool = False,
    ) -> Estimate | None:
        """One run of a method, with new random numbers.

        If it refuses, the plan says why, and the result is None.
        """
        # if the time is over, the method says how much it needs
        seed, scales, seconds = self.new_seed(), self.scales, max(seconds, 1e-3)
        try:
            if method != "monte_carlo":
                # a fit cannot know how good it will get
                options = {} if method == "ansatz" else {"rel_err": rel_err}
                if method == "ladder" and self.loudest:
                    # for the check: this scale takes no time from the others
                    options["rough"] = (self.loudest,)
                result = METHODS[method](
                    self.experiment,
                    seconds=None if seconds == np.inf else seconds,
                    scales=scales,
                    seed=seed,
                    **options,
                )
                # `importance` leaves out a scale that does not suit the rates that it has learned:
                # there, nothing is known
                lost = (
                    {*scales} - {e.scale for e in (result, *result.curve)}
                    if result.spectrum is None
                    else ()
                )
                return replace(
                    result,
                    curve=(
                        *result.curve,
                        *(Estimate(0.0, 0.0, 1.0, method, np.inf, scale=s) for s in lost),
                    ),
                )
            start, curve = time.perf_counter(), []
            # one after the other, each with an equal share of the time that is left
            for i, scale in enumerate(scales):
                share = max(1e-3, (seconds - (time.perf_counter() - start)) / (len(scales) - i))
                one = monte_carlo(
                    louder(self.experiment, scale),
                    failures=failures or self.failures(scale, rel_err),
                    seconds=share,
                    seed=seed + i,
                )
                curve.append(replace(one, scale=scale))
            return replace(
                curve[0],
                curve=tuple(curve),
                max_scale=max(scales),
                seconds=time.perf_counter() - start,
            )
        except Guesses:
            raise
        # the others can go on, and the answer names it if it was no refusal
        except Exception as error:
            # it comes from the decoder of the user
            foreign = any(
                frame.name == "_run" for frame in traceback.extract_tb(error.__traceback__)
            )
            if refuse and isinstance(error, MemoryError) and not foreign:
                raise ValueError(
                    f"{NAMES.get(method, method)} needs more memory than there is"
                    + ": use `monte_carlo`" * (method != "monte_carlo")
                ) from error
            if refuse:
                raise
            self.refused(method, error)
            return None

    def trial(
        self, method: str, seconds: float, rel_err: float | None, failures: int | None = None
    ) -> Estimate | None:
        """The same, only to choose a method or to check another one."""
        result = self.run(method, seconds, rel_err, failures)
        if result is not None:
            self.pilots[method] = result
        return result

    def new_seed(self) -> int:
        self.runs += 1
        return int(np.random.SeedSequence([self.seed, self.runs]).generate_state(1)[0])

    def refused(self, method: str, error: Exception) -> None:
        # A method refuses with `raise`. If something else ended it, such as a function of numpy, it
        # is broken, and somebody should hear of it.
        text, where = str(error) or "not enough memory", traceback.extract_tb(error.__traceback__)
        if (
            where
            and not (where[-1].line or "").startswith("raise ")
            and not isinstance(error, MemoryError)
        ):
            text = (
                f"{method} ended with an error, please report it: {type(error).__name__}: {error}"
            )
            self.said = (*self.said, text)
        self.late.pop(method, None)
        if isinstance(error, TooLittleTime):
            self.late[method] = TooLittleTime(*error.args)  # without the frames, for the memory
        self.plan[method] = Candidate(
            method,
            seconds=error.seconds if isinstance(error, TooLittleTime) else None,
            refusal=text,
        )
        self.short = (self.plan[method].seconds or 0.0) if method == "ladder" else self.short

    def known(self, scale: float) -> Estimate | None:
        """The most precise pilot, if any of them saw a failure."""
        return min(
            (e for e in (pilot.at(scale) for pilot in self.pilots.values()) if e.ler > 0),
            key=_error,
            default=None,
        )

    def guess(self, scale: float) -> float:
        return known.ler if (known := self.known(scale)) else 0.0

    def failures(self, scale: float, rel_err: float | None) -> int | None:
        """So many must be seen for this relative error.

        If nearly every shot fails, a few of them are enough, but then `low` has to be near 1.
        """
        if rel_err is None:
            return None
        rarest = known.low if (known := self.known(scale)) else 0.0
        return max(3, int(np.ceil(2 + (1 - rarest) / rel_err**2)))

    def pilot(self, method: str) -> bool:
        """Tries the methods, and writes into the plan what each of them promises.

        Returns whether the choice can be made. Longer pilots are worth their time if nobody
        promises a value, or if the best method will be busy for much longer than was planned with.
        """
        self.pilots, self.plan, self.short = {}, {}, 0.0
        for name in METHODS if self.guesses else ():
            self.refused(
                name,
                ValueError(
                    "the decoder does not always predict the same for the same detectors, and it "
                    "judges equal shots only once"
                ),
            )
        self.pilots["monte_carlo"] = mc = self.run(
            "monte_carlo", 0.05 * self.seconds, None, PILOT_FAILURES, refuse=True
        )
        if method == "monte_carlo" or method == "auto" and (self.enough(mc) or self.too_slow(mc)):
            self.promise("monte_carlo", self.left)
            return True
        if not self.guesses and not self.only_monte_carlo():
            self.try_others(method)
        for name in ORDER:
            self.promise(name, 0.9 * self.left)
        return self.settled(method)

    def try_others(self, method: str) -> None:
        """A pilot for every method but plain Monte Carlo that may be of use."""
        e, seconds = self.experiment, 0.1 * self.seconds
        # If a precision was asked for, it may soon be reached: then a pilot can stop at twice this
        # error. (Not at a larger one: pilots that all stopped at 5 % told that `min_weight` needs
        # 67 s for 0.2 %, where it needs 6.)
        precise = None if self.rel_err is None else 2 * self.rel_err
        self.loudest = self.frequent() if self.check else None
        # It takes seconds to prepare itself, and then its error falls faster than that of random
        # samples. So it gets more time, and the whole precision is its aim
        if suits(e):
            self.trial("sectors", START * self.near, self.rel_err)
        ladder = self.trial("ladder", seconds, precise)
        if "sectors" in self.pilots:
            return
        chains, share = (
            chains_of(e, 0.1 * self.near),
            START if min(map(self.guess, self.scales)) < RARE else 0.05,
        )
        if chains is None:
            self.plan["min_weight"] = Candidate(
                "min_weight",
                refusal="min_weight needs minimum-weight matching, and a decoding graph that is not too large for this time",
            )
        elif self.tables(share * self.near, share * self.busy()):
            self.trial("min_weight", seconds, precise)
        # if there is none, the ladder needs no pilot: it gets all the time anyway
        rival = chains is None or "min_weight" in self.pilots
        # a little more time, and it works
        if rival and 0 < (needs := MORE * self.short) < START * self.near:
            error, plain, paths = (
                SHORTEST * np.sqrt(needs / self.left),
                self.promise("monte_carlo", self.left),
                self.promise("min_weight", self.left),
            )
            # but only if it can become the best method, or a cheap check of `min_weight`
            if PREFER * error < plain and (error < PREFER * paths or needs < CHECK * self.limit):
                ladder = self.trial("ladder", needs, precise)
        # The pilots above also tell what `stratified` can do. With matching, `importance` was never
        # the best (21 problems), and if the ladder lacks time, so does it.
        alone, faults = len(self.pilots) == 1, min(self.scales) * e.total_rate
        # If faults are rare and nothing is known about the decoder, only shots with one or two
        # faults show that these do no harm.
        useful = {
            "stratified": alone or chains is None and faults < 1,
            "importance": (alone or chains is None) and not (ladder is None and self.short),
        }
        hopeless = {
            "stratified": self.guess(min(self.scales)) == 0,
            "importance": ladder is not None,
        }
        for name in (name for name, wanted in useful.items() if wanted):
            if faults > CROWDED and hopeless[name] and name != method:
                self.refused(
                    name,
                    ValueError(
                        f"not tried, because {faults:.0f} faults in every shot are too many for it"
                    ),
                )
            else:
                self.trial(name, seconds, precise)

    def settled(self, method: str) -> bool:
        """Whether the pilots were long enough for a choice."""
        best = min(
            (c for c in self.plan.values() if c.rel_err is not None),
            key=lambda c: c.rel_err,
            default=None,
        )
        if method != "auto" or best is None or best.rel_err > ROUGH:
            return method != "auto"
        return (
            self.rest if best.seconds is None else min(best.seconds, self.rest)
        ) < LONG * self.seconds

    def only_monte_carlo(self) -> bool:
        """Whether nothing else can be tried, because a shot has too many faults or the decoder is
        too slow. The plan then says so.
        """
        e = self.experiment
        faults, each = max(self.scales) * e.total_rate, self.decode_seconds / e.workers
        for name, needed in {
            "stratified": SYNDROMES,
            "ladder": max(SYNDROMES, float(e.sees.sum()) ** LADDER),
        }.items():
            if faults > MANY:
                self.refused(
                    name,
                    ValueError(
                        f"{NAMES[name]} can deal with {MANY} faults in a shot, and here are about "
                        f"{faults:.0f}"
                    ),
                )
            elif self.left < SYNDROMES * each:
                self.refused(name, TooLittleTime(NAMES[name], needed * each, "`monte_carlo`"))
        self.short = 0.0  # it had no pilot, so nobody has to try whether it asked for too much
        return bool(self.plan)

    def busy(self) -> float:
        """The time that the ladder needs for the precision that was asked for, as far as its pilot
        can tell. If this is long, `min_weight` is worth a while for its tables: 7 s for the toric
        code with d = 8, where a minute of the ladder gives 23 % at a tenth of the noise, and a
        minute of `min_weight` 2 %.
        """
        pilot = self.pilots.get("ladder")
        error, seconds = (
            (SHORTEST, MORE * self.short)
            if pilot is None
            else (
                LONGER.get("ladder", 1.0) * max(_error(pilot.at(s)) for s in self.scales),
                pilot.seconds,
            )
        )
        needs = self.needs(error, seconds)
        return self.left if needs is None else min(self.left, needs)

    def tables(self, seconds: float, last: float) -> bool:
        """Makes the tables of `min_weight`, which then stay with the experiment: the longest that
        are ready after so many seconds, and at least the shortest ones that it can work with, if
        they are ready after `last` seconds. If not, this is soon clear.
        """
        now = time.perf_counter()
        try:
            _kinds(self.experiment, now + seconds, now + last)
            return True
        except Exception as error:
            self.refused("min_weight", error)
            return False

    def frequent(self) -> float | None:
        """A noise scale at which a few per cent of the shots that are kept fail, if there is one."""
        e, start = self.experiment, time.perf_counter()
        # syndromes of many faults, as in `decode_seconds`
        shots = int(np.clip(0.005 * self.seconds / self.decode_seconds, 20, 100))
        # below one fault per shot hardly any fails
        scale = max(*self.scales, 1 / e.total_rate) if e.total_rate else np.inf
        while scale * e.total_rate < 5000 and time.perf_counter() - start < 0.03 * self.seconds:
            failed, kept = e.failures_at(scale, shots, self.seed)
            if failed and failed >= 0.04 * kept:
                return scale
            scale *= 1.5
        return None

    def too_slow(self, mc: Estimate) -> bool:
        """Whether there is no time for more than the shortest pilot.

        The clock alone decides this, so it is no choice of a lucky result.
        """
        return mc.seconds > self.limit / 3

    def enough(self, mc: Estimate) -> bool:
        """Whether Monte Carlo will do, whatever the other methods could: failures are frequent, or
        it needs hardly longer than their pilots, even if its own saw too many failures by chance.
        """
        results = [mc.at(s) for s in self.scales]
        if min(r.ler for r in results) > FREQUENT:
            return True
        if self.rel_err is None or min(r.low for r in results) <= 0:
            return False
        return sum(
            (1 - r.low) / r.low / self.rel_err**2 / r.details["speed"] for r in results
        ) < min(self.left, 0.5 * self.seconds)

    def promise(self, method: str, seconds: float) -> float:
        """Predicts the relative error of a method after so many seconds, from the pilots.

        Infinite: nobody knows, or it cannot be used.
        """
        # with every forecast, the results that it is made from
        pilot, forecasts = self.pilots.get(method), []
        if pilot is None and method in self.plan:  # it refused
            needs = MORE * (self.plan[method].seconds or np.inf)
            # but only for want of time; `stratified` may then find nothing
            if needs < seconds and method != "stratified":
                rare = method == "min_weight" and self.promise("monte_carlo", seconds) > SHORTEST
                self.plan[method] = Candidate(
                    method, SHORTEST * (RARER if rare else 1) * np.sqrt(needs / seconds), rough=True
                )
            return self.plan[method].rel_err or np.inf
        if method == "monte_carlo":
            known, each = [self.known(s) for s in self.scales], seconds / len(self.scales)
            if all(known):
                forecasts.append(
                    (
                        max(
                            np.sqrt((1 - e.ler) / (e.ler * pilot.at(s).details["speed"] * each))
                            for s, e in zip(self.scales, known)
                        ),
                        known,
                    )
                )
        # 0 if the method happens to be exact here, infinite if it found nothing
        elif pilot is not None:
            own, tried = (
                [pilot.at(s) for s in self.scales],
                self.tried(pilot.decodes / pilot.seconds * seconds) if pilot.seconds else 0,
            )
            forecasts.append(
                (
                    LONGER.get(method, 1.0)
                    * max(_error(e, pilot.seconds / seconds, tried) for e in own),
                    own,
                )
            )
        best = min(
            (
                self.pilots[name]
                for name in ("ladder", "min_weight", "stratified")
                if name in self.pilots
            ),
            key=_error,
            default=None,
        )
        # also if it had a pilot: the shots of a short one are not where they are needed most
        if method == "stratified" and best and best.ler > 0:
            forecasts.append((self.stratified(best, seconds), [best]))
        error, known = min(forecasts, key=lambda forecast: forecast[0], default=(np.inf, []))
        if np.isfinite(error):
            rough = bool(max(map(_error, known)) > VAGUE)
            self.plan[method] = Candidate(
                method, float(error), None if rough else self.needs(error, seconds), rough=rough
            )
        elif pilot is not None:
            self.plan[method] = Candidate(method)
        return float(error)

    def needs(self, error: float, seconds: float) -> float | None:
        """The time for the precision that was asked for, if so many seconds give this relative
        error.
        """
        return None if self.rel_err is None else float(seconds * (error / self.rel_err) ** 2)

    def tried(self, shots: float) -> int:
        """The methods try out all sets of 0, 1, 2, ... faults, as long as this takes less than a
        tenth of the shots. So many f(n) are exact then.
        """
        faults, sets, n = np.count_nonzero(self.experiment.rates), 1, 0
        while self.experiment.sets and n <= faults and sets <= min(0.1 * shots, 50_000):
            n += 1
            sets += comb(faults, n)
        return n

    def stratified(self, known: Estimate, seconds: float) -> float:
        """The relative error that `stratified` would reach if the f(n) are those of another method.

        It does not know them itself: a stratum in which its own pilots find nothing may matter, so
        it gets shots, and what a single failure there would add belongs to the error.
        """
        f = np.clip(np.nan_to_num(known.spectrum.f, nan=0.5), 0, 1)  # an exact one can be 1 + 1e-16
        weights = np.array(
            [poisson_weights(s * known.spectrum.total_rate, len(f) - 1) for s in self.scales]
        )
        exact = np.zeros(len(f), bool)
        # `min_weight` also counts sets of faults that fail, too many to try them
        exact[[s.n for s in known.strata if s.source == "enumerated" and s.f == 0]] = True
        spread = lambda f: np.where(exact, 0, np.sqrt(f * (1 - f)))
        few, _ = allocate(
            weights,
            f,
            spread(np.maximum(f, 1e-9)),
            np.clip(0.01 * self.seconds / self.decode_seconds, 50, 2000),
        )
        if not few.any():
            return 0.0  # every stratum that matters is known
        run = Run(self.experiment, self.seed)
        run.count(few)
        shots = run.speed * self.experiment.workers * seconds
        exact[: self.tried(shots)] = True
        # from here on as in rare/stratified.py, with as many failures as are to be expected
        m = np.where(exact, 0, np.clip(0.03 * shots / len(f), 10, 200))
        for part in (0.05, 0.1, 0.8):
            guess = np.where(exact, f, (m * f + 0.5) / (m + 1))
            more, _ = allocate(weights, guess, spread(guess), part * shots)
            m = m + more
        # the result comes from the last run alone
        per_shot = weights / np.where(more > 0, more, np.inf)
        return max(
            _width(w @ f, *gamma_interval(w @ f, w * f * (1 - f) @ x, x.max()))
            for w, x in zip(weights, per_shot)
        )

    # 5. The main run

    def main(self, method: str) -> Answer:
        self.decided = time.perf_counter() - self.start
        if method in ("auto", "monte_carlo") and len(self.plan) == 1:
            return self.plain(method)
        if method == "auto" and (answer := self.all_of_it()):
            return answer
        asked, counted = self.plan.get(method, Candidate(method)), self.pilots["monte_carlo"]
        if asked.refusal and not (asked.seconds or np.inf) < (
            np.inf if self.limit == np.inf else self.left
        ):
            raise self.late.get(method) or ValueError(asked.refusal)
        vague = [counted] if counted.ler == 0 else []  # results that only say "probably below"
        while True:
            name = self.best() if method == "auto" else method
            result = self.attempt(name, asked=method != "auto")
            if result is None:  # it refused, and now the plan knows it
                continue
            if method != "auto" or not _only_below(result):
                break
            vague.append(result)
            self.plan[name] = Candidate(
                name,
                refusal=f"it found {'no failure' if result.ler == 0 else 'too few failures'} in {_duration(result.seconds)}",
            )
            if name == "monte_carlo" or self.left < 0.1 * self.seconds:
                result = min(vague, key=lambda r: r.high)
                name = result.method
                break
        self.pilots[name] = result
        self.late_check(name)
        best = [self.knows_best(name, s) if method == "auto" else name for s in self.scales]
        others = tuple(
            self.pilots[other].at(s) for other, s in zip(best, self.scales) if other != best[0]
        )
        if best[0] != name:
            reason = (
                "The main run found less than this pilot of "
                f"{_duration(self.pilots[best[0]].seconds)}."
            )
        elif method == "auto" and _only_below(result):
            reason = (
                "No method that was tried found the logical error rate, and this one has the "
                "smallest `high`."
            )
        else:
            reason = self.why(name)
        return self.verdict(self.pilots[best[0]], reason, others)

    def all_of_it(self) -> Answer | None:
        """The exact value, if nothing else promises to be precise enough sooner and there is time
        and memory for it. If there is not, the plan says what it needs.
        """
        if self.last_resort is None:
            return None
        referee, needs = self.last_resort
        sooner = self.rel_err is not None and any(
            c.seconds is not None and c.seconds < needs and not c.refusal
            for c in self.plan.values()
        )
        fits = referee.memory <= MEMORY
        if not sooner and fits and needs < 0.9 * self.left:
            referee.start_again(np.inf if self.limit == np.inf else self.left)
            try:
                return self.summed(referee, time.perf_counter())
            except TooLittleTime as error:  # the computer is slower than expected
                needs = error.seconds
            except MemoryError:
                fits = False
        gigabytes = referee.memory / 2**30
        if not sooner:
            self.plan["exact"] = Candidate(
                "exact",
                refusal=(
                    f"it needs about {_duration(needs)}"
                    + f" and {two_digits(gigabytes)} GB" * (gigabytes > 0.1)
                    + ', and must be asked for with method="exact"' * (not fits)
                ),
            )
        return None

    def plain(self, method: str) -> Answer:
        """Monte Carlo, because it is enough. It assumes nothing, so it needs no check."""
        counted = self.pilots["monte_carlo"]
        if self.too_slow(counted):
            return self.result(
                counted,
                f"There was only time for {counted.shots} shot{'s' * (counted.shots > 1)}, which "
                f"took {_duration(counted.seconds)}.",
            )
        result = self.run(
            "monte_carlo", np.inf if self.limit == np.inf else self.left, self.rel_err, refuse=True
        )
        reason = (
            "Failures are frequent"
            if counted.ler > FREQUENT
            else "It is precise enough in a short time"
        )
        return self.result(
            result,
            "It was asked for." if method != "auto" else reason + ", and it assumes nothing.",
        )

    def attempt(self, name: str, asked: bool) -> Estimate | None:
        """The main run of this method, or None if it refuses.

        If the user has `asked` for it, its refusal ends everything.
        """
        endless, pilot = self.limit == np.inf, self.pilots.get(name)
        if (
            name == "min_weight"
            and pilot is None
            and not self.tables(START * self.left, np.inf if endless else 0.6 * self.left)
        ):
            if asked:
                raise self.late.get(name) or ValueError(self.plan[name].refusal)
            return None
        # another run would be shorter, or end much too late
        if pilot is not None and pilot.seconds > self.left:
            return pilot
        promised = self.plan.get(name, Candidate(name))
        # From here on, checks have shares of the time that the answer will take.
        self.seconds = min(
            self.limit,
            max(
                self.seconds,
                time.perf_counter()
                - self.start
                + (self.left if promised.seconds is None else promised.seconds),
            ),
        )
        if (
            name not in ("monte_carlo", "splitting")
            and self.check
            and not self.second_opinion(name)
        ):
            self.try_splitting(promised.rel_err or 0.0)
        if endless and (promised.seconds or 0) > 600:
            warnings.warn(
                f"{NAMES.get(name, name)} needs about {_duration(promised.seconds)} for a "
                f"relative error of {_percent(self.rel_err)}; with seconds=... it stops earlier",
                stacklevel=6,
            )
        # If the precision is out of reach, a method that does not know of it uses the whole time.
        seconds = (
            np.inf if endless and (promised.rel_err is not None or asked) else self.time_for(name)
        )
        rel_err = (
            None
            if seconds < np.inf and self.rel_err and (promised.rel_err or 0.0) > self.rel_err
            else self.rel_err
        )
        return self.run(name, seconds, rel_err, refuse=asked or name == "monte_carlo")

    def best(self) -> str:
        """The method with the smallest promised error, where more assumptions must be worth it."""
        best = Candidate("monte_carlo", np.inf)
        for name in ORDER:
            c = self.plan.get(name)
            if c is not None and c.rel_err is not None and PREFER * c.rel_err < best.rel_err:
                best = c
        # nobody promises a value
        if best.rel_err == np.inf and self.bold and 0 < self.short < BOLD * self.left:
            self.bold, self.plan["ladder"] = False, Candidate("ladder")
            return "ladder"
        if best.rel_err == np.inf:  # then the smallest `high` is all there will be
            return min(
                (name for name in self.pilots if name in self.plan and not self.plan[name].refusal),
                key=lambda name: self.pilots[name].high,
            )
        return best.method

    def time_for(self, name: str) -> float:
        """All the time that is left, except for what the check needs."""
        if not self.check or name == "monte_carlo":
            return self.left
        needs = (
            self.plan[name].seconds
            if name in self.plan and name != "ladder" and not self.second_opinion(name)
            else None
        )
        # With more time than it needs a method is more precise than was asked for. A check is worth
        # more than that. (0.95, because it may take a little longer.)
        rest = 0.95 * (self.left - 0.05 * self.seconds - MORE * self.for_a_check())
        # Every run has to prepare itself, so nobody knows what one can do that is much shorter than
        # the pilot.
        shortest = 0.5 * self.pilots[name].seconds if name in self.pilots else 0.0
        return (
            rest if needs is not None and SPARE * max(needs, shortest) < rest else 0.95 * self.left
        )

    def knows_best(self, name: str, scale: float) -> str:
        """The method of the main run.

        Or another one, if it says little at this scale, and a pilot knows the value: that is better
        than none, although it is not free of choice.
        """
        own = self.pilots[name].at(scale)
        if _error(own) <= ROUGH or _explained(own):
            return name
        best = min(self.pilots, key=lambda method: _error(self.pilots[method].at(scale)))
        return best if _error(self.pilots[best].at(scale)) < min(ROUGH, _error(own) / 2) else name

    def why(self, name: str) -> str:
        """The reason for this method."""
        if name == "monte_carlo":
            others = [c for c in self.plan.values() if c.method != name and c.rel_err is not None]
            if others:
                return (
                    "No other method promised to be much better: "
                    f"{min(others, key=lambda c: c.rel_err)}."
                )
            # its own words are for those who asked for the ladder
            ladder = self.plan["ladder"]
            if ladder.seconds:
                return f"No other method promised a result in this time: {_needs(ladder.seconds)}."
            return (
                "No other method promised a result: "
                f"{ladder.refusal or 'the ladder found no failure in its pilot'}."
            )
        shots, seconds, it, took = (
            0.0,
            0.0,
            NAMES.get(name, name),
            _duration(self.pilots[name].seconds),
        )
        for r, counted in (
            (self.pilots[name].at(s), self.pilots["monte_carlo"].at(s)) for s in self.scales
        ):
            if not (0 < r.rel_err < np.inf and _error(r) < ROUGH):
                seen = (
                    f"{counted.details['failures'] or 'no'} "
                    f"failure{'s' * (counted.details['failures'] != 1)} in {counted.shots:.0e} "
                    "shots"
                )
                return (
                    f"Plain Monte Carlo saw {seen}, and nothing else promised more; {it} took "
                    f"{took}."
                )
            # so many shots must survive the post-selection
            kept = (1 - r.ler) / r.ler / r.rel_err**2
            shots += kept * counted.shots / max(counted.details["kept"], 1)
            seconds += kept / counted.details["speed"]
        accuracy = "this accuracy" + " at all scales" * (len(self.scales) > 1)
        return (
            f"Plain Monte Carlo would need about {shots:.0e} shots for {accuracy}, "
            f"{_duration(seconds)} here; {it} took {took}."
        )

    # 6. The check

    def second_opinion(self, name: str, scales: Sequence[float] = ()) -> bool:
        """Whether a pilot of another method knows the logical error rate at these scales, or at all
        of them.
        """
        return any(
            self.knows(pilot, scales) for other, pilot in self.pilots.items() if other != name
        )

    def knows(self, pilot: Estimate, scales: Sequence[float] = ()) -> bool:
        """Whether it gives the logical error rate better than within a factor of two or so."""
        return max(_error(pilot.at(s)) for s in scales or self.scales) < ROUGH

    def for_a_check(self) -> float:
        """The time that the ladder needs for a result that can check something, if it had too
        little for any result, or if this was too rough.
        """
        pilot = self.pilots.get("ladder")
        return (
            self.short
            if pilot is None
            else pilot.seconds * (max(_error(pilot.at(s)) for s in self.scales) / ROUGH) ** 2
        )

    def try_splitting(self, promised: float) -> None:
        """A pilot of `splitting`, only for the check: it needs too much time to be the best.

        `promised` is the error of the method that is to be checked.
        """
        part = min(0.5 * self.left, 0.15 * self.seconds)
        hopeless = (
            SLOWER * self.short > part or SPLITTING * promised * np.sqrt(self.left / part) > ROUGH
        )
        if not hopeless and "splitting" not in {*self.pilots, *self.plan}:
            self.trial("splitting", part, None)

    def late_check(self, name: str) -> None:
        """If the main run was quick, there may be time for a second opinion now."""
        if not self.check or name == "monte_carlo" or self.second_opinion(name):
            return
        # The ladder must not stop when it seems to be precise enough: this is when it has not met
        # the rare lists that carry much. At d = 17, four such runs had 0.51, 0.54, 0.59 and 1.31
        # times the right value.
        if name != "ladder" and 0 < (needs := self.for_a_check()) < EAGER * (
            left := self.left - 0.05 * self.seconds
        ):
            self.trial("ladder", min(2 * MORE * needs, left), None)
        # Plain Monte Carlo counts failures of every kind. So it can contradict a value that is too
        # low by a large factor, in the time that everything has taken so far.
        seconds = min(self.left - 0.05 * self.seconds, time.perf_counter() - self.start)
        if (
            not self.second_opinion(name, self.scales[:1])
            and self.pilots["monte_carlo"].details["speed"] * seconds * self.pilots[name].ler > SEEN
        ):
            self.trial("monte_carlo", seconds, None, PILOT_FAILURES)

    def loud(self, ladder: Estimate) -> Estimate | None:
        """Monte Carlo at a noise scale as low as possible, so that it tests the strata that matter,
        but with enough failures, and where the ladder itself knows the logical error rate. None if
        there is no such scale up to the loudest one.
        """
        first, shots, start = louder(self.experiment, self.loudest), 25, time.perf_counter()
        while time.perf_counter() - start < min(0.02, 0.002 * self.seconds):
            shots, start = 4 * shots, time.perf_counter()
            first.failures(shots, 0)
        possible = shots / (time.perf_counter() - start) * 0.05 * self.seconds
        low, high = max(self.scales), self.loudest
        for _ in range(30):
            known = ladder.at(middle := np.sqrt(low * high))
            low, high = (
                (middle, high)
                if known.ler < LOUD_FAILURES / possible or _error(known) > ROUGH
                else (low, middle)
            )
        if _error(ladder.at(high)) > ROUGH:
            return None
        result = monte_carlo(
            louder(self.experiment, high),
            failures=LOUD_FAILURES,
            seconds=0.05 * self.seconds,
            seed=self.new_seed(),
        )
        return replace(result, scale=float(high))

    def again(self, e: Estimate) -> Estimate | None:
        """The same Monte Carlo run with new and more shots, or None if there is no time for it."""
        if AGAIN * e.seconds > self.left:
            return None
        second = monte_carlo(
            louder(self.experiment, e.scale),
            shots=AGAIN * e.shots,
            seconds=self.left,
            seed=self.new_seed(),
        )
        return replace(second, scale=e.scale)

    def verdict(self, result: Estimate, reason: str, others: tuple[Estimate, ...] = ()) -> Answer:
        """Compares the result with everything that is independent of it.

        `others`: the results at scales where another method knows more.
        """
        if not self.check:
            return self.result(result, reason, others=others)
        # method, its result, the method that it checks, its result there
        found: list[tuple[str, Estimate, str, Estimate]] = []
        tested = result.method == "monte_carlo"  # it needs no check
        for s in dict.fromkeys((self.scales[0], min(self.scales))):
            there = next((e for e in others if e.scale == s), None) or result.at(s)
            for other, pilot in self.pilots.items():
                e = pilot.at(s)
                # Two methods count failures, so even a single one says something, and for Monte
                # Carlo it does if there should have been some.
                expected = there.ler * e.details["kept"] if other == "monte_carlo" else 0.0
                counts = e.ler > 0 and other in ("monte_carlo", "stratified") or expected > SEEN
                if (
                    there.method not in (other, "monte_carlo")
                    and there.std_err < np.inf
                    and (counts or _error(e) < ROUGH)
                ):
                    found.append((other, e, there.method, there))
                    tested |= e.ler > 0 or expected > 1
        ladder, more, used = (
            self.pilots.get("ladder"),
            "",
            {result.method, *(e.method for e in others)} - {"monte_carlo"},
        )
        # If the ladder is only a check, this is a check of the check.
        if (
            ladder is not None
            and self.loudest
            and ("ladder" in used or used and self.knows(ladder))
            and (e := self.loud(ladder)) is not None
        ):
            found.append(("monte_carlo", e, "ladder", ladder.at(e.scale)))
            tested |= _common(ladder.at(self.scales[0]), e.scale) > SAME
            more = (
                f": the one at {e.scale:.3g} times the noise does not test the failures of few "
                "faults that decide here"
            )
        elif result.method != "ladder" and 0 < (needs := self.for_a_check()) < np.inf:
            more = f": the ladder needs about {_duration(needs)} for one"
        elif result.method == "sectors" and result.ler > 0:  # no other method can do this
            needs = 3 / result.ler / self.pilots["monte_carlo"].details["speed"]
            more = f": Monte Carlo would need about {_duration(needs)} to see three failures"
        limit = float(ndtri(1 - CHANCE / 2 / max(1, len(found))))
        checks = []
        for method, e, against, there in found:
            z = _distance(there, e)
            if abs(z) > limit and method == "monte_carlo" and (second := self.again(e)) is not None:
                if abs(_distance(there, second)) <= limit:
                    # `shots` counts the rest of the last batch, too
                    until = (
                        f"which stopped at its {e.details['stopped_after']}th failure"
                        if "stopped_after" in e.details
                        else f"with {e.shots:,} shots"
                    )
                    reason += (
                        f" A first check by Monte Carlo, {until}, gave {e.ler:.3g} [{e.low:.2g}, "
                        f"{e.high:.2g}] (z = {z:.1f}). It was repeated with {second.shots:,} new "
                        "shots, and this one agrees."
                    )
                e, z = second, _distance(there, second)
            checks.append(
                Check(method, against, e.scale, e.ler, e.low, e.high, there.ler, z, limit)
            )
        checks, failed = tuple(checks), [c for c in checks if not c.passed]
        if not tested:
            self.said = ("no independent check was possible in this time" + more, *self.said)
        if not failed:
            return self.result(result, reason, checks, others)
        low, high = result.low, result.high
        for c in failed:  # what is wrong there may be wrong here by the same factor
            ratio = 1.0 if c.scale == self.scales[0] or not c.expected else c.expected / result.ler
            low, high = min(low, c.low / ratio), max(high, min(1.0, c.high / ratio))
        worst = max(failed, key=lambda c: abs(c.z))
        alarm = (
            f"NOT consistent: {worst}. The interval contains both results; do not use them before "
            "you know why"
        )
        doubt = (
            low / result.low if result.low > 0 else 1.0,
            high / result.high if result.high > 0 else np.inf,
        )
        return self.result(
            replace(result, low=low, high=high), reason, checks, others, doubt, (alarm,)
        )

    def result(
        self,
        result: Estimate,
        reason: str,
        checks: tuple[Check, ...] = (),
        others: tuple[Estimate, ...] = (),
        doubt: tuple[float, float] = (1.0, 1.0),
        alarm: tuple[str, ...] = (),
    ) -> Answer:
        if np.isnan(result.ler):  # the post-selection kept no shot
            result = replace(result, ler=0.0, low=0.0, high=1.0, std_err=np.inf)
        e, values = self.experiment, {f.name: getattr(result, f.name) for f in fields(Estimate)}
        unproved = tuple(filter(None, [e.decoder.doubt]))
        warned = (*alarm, *self.remarks(result, others, bool(alarm)), *self.said)
        values |= {
            "warnings": (*unproved, *(w for w in warned if w not in unproved)),
            "seconds": time.perf_counter() - self.start,
        }
        values["details"] = (
            e.details
            | result.details
            | {"seconds": {"pilots": self.decided, "main run": result.seconds}}
        )
        said = {
            "decoder": e.decoder.name,
            "decoder_reason": e.decoder.reason,
            "postselect": e.postselect,
            "unscaled": getattr(e, "unscaled", ""),
        }
        said["noise"] = getattr(e, "noise", "that of the experiment")
        if e.postselect and (reports := only_reports(e.postselect, e.text)):
            values["details"]["reports"] = reports
        if 0 < e.model.num_detectors == sum(isinstance(x, int) for x in e.postselect):
            said["decoder_reason"] = "with nothing to decode: every detector discards"
        return Answer(
            **values,
            **said,
            reason=reason,
            checks=checks,
            plan=tuple(self.plan.values()),
            others=others,
            doubt=doubt,
            event=e.event,
        )

    def remarks(self, result: Estimate, others: tuple[Estimate, ...], alarm: bool) -> list[str]:
        """The warnings of the method, and what is missing for the precision that was asked for."""
        # A method without a spectrum speaks about this scale only.
        found: list[str] = [
            w if result.spectrum else AtScale(w)
            for w in result.warnings
            if not w.startswith(IMPRECISE)
        ]
        if not alarm:  # an interval that contains two results is not wide for want of time
            at = [
                next((o for o in others if o.scale == s), None) or result.at(s) for s in self.scales
            ]
            # of the others, the methods have said that nobody knows how precise they are
            sure = [r for r in at if self.rel_err and not _explained(r)]
            error, worst, given = max(
                ((_error(r), r.scale, _given(r)) for r in sure if _error(r) < np.inf),
                default=(0.0, 1.0, ""),
            )
            if error > 1.5 * (self.rel_err or np.inf):
                where = f" at {worst:g} times the noise" * (len(self.scales) > 1) + given
                takes = (
                    "more than ten times as long, but from such a rough result nobody can tell"
                    if error > VAGUE
                    else f"about {_duration(self.needs(error, result.seconds))}"
                )
                found.append(
                    AtScale(
                        f"{IMPRECISE} {_percent(error)}{where}, not {_percent(self.rel_err)}: that "
                        f"takes {takes}"
                    )
                )
            found += _vague(result)
        if result.ler == 0 and result.high > 0 and result.rel_err > 0:
            known = [c for c in self.plan.values() if c.seconds is not None and not c.refusal]
            if best := min(known, key=lambda c: c.seconds, default=None):
                found.append(
                    AtScale(
                        f"{best.method} would need about {_duration(best.seconds)} for the "
                        "precision asked for"
                    )
                )
            elif ladder := self.plan.get("ladder"):
                found.append(AtScale(_needs(ladder.seconds) if ladder.seconds else ladder))
        if "exact" in self.plan and not _error(result) <= 1.5 * (self.rel_err or 0.0):
            found.append(f"an exact sum is possible, but {self.plan['exact'].refusal}")
        return [*found, *self.experiment.remarks]


def _needs(seconds: float) -> str:
    return f"the ladder would need about {_duration(seconds)}"


def _first_shot(e: Experiment, seconds: float) -> None:
    """Wakes the decoder, and waits."""
    e.wake()
    time.sleep(seconds)


def _common(e: Estimate, scale: float) -> float:
    """How much of the logical error rate here and at another noise scale comes from the same
    numbers of faults: 0 if nothing, 1 if all.
    """
    f = np.nan_to_num(e.spectrum.f)
    here, there = (
        w / max(w.sum(), 1e-300)
        for w in (
            f * poisson_weights(s * e.spectrum.total_rate, len(f) - 1) for s in (e.scale, scale)
        )
    )
    return float(np.minimum(here, there).sum())


def _width(ler: float, low: float, high: float) -> float:
    """Half the width of a 95 % interval on the logarithmic scale, in units of 1.96: a relative
    standard error. If it rests on few counts, the lower side is the longer one, but it soon gets
    shorter with more work: it counts only as far as the upper side. So K counts give about 1 /
    sqrt(K), also for K = 1.
    """
    if ler <= 0:
        return np.inf
    up = np.log(high / ler)
    return float((up + min(up, np.log(ler / low) if low > 0 else np.inf)) / 2 / Z95)


def _error(e: Estimate, share: float = 1.0, exact: int = 0) -> float:
    """The relative error of a result after 1 / share times the work, which makes so many of the
    f(n) exact. It is read off the interval, because `rel_err` does not include all that the method
    may have missed.
    """
    if e.spectrum is None:
        return _width(e.ler, e.low, e.high) * np.sqrt(share)
    if share != 1:
        s, still = e.spectrum.after(1 / share), np.arange(len(e.spectrum.f)) >= exact
        groups, joint, tops = (
            None if x is None else x * still[: x.shape[-1]] for x in (s.groups, s.joint, s.tops)
        )
        e = replace(
            e,
            spectrum=replace(
                s,
                cov=s.cov * np.outer(still, still),
                more=s.more * still,
                groups=groups,
                joint=joint,
                tops=tops,
            ),
        ).at(e.scale)
    return _width(e.ler, e.low, e.high)


def _explained(e: Estimate) -> bool:
    """Whether the method has said itself why `high` is so large at this scale, and how precise the
    value is without that.
    """
    return e.rel_err < ROUGH and any(
        " not met may decide " in w and f"{e.scale:g}" in w.split(":")[0].split()
        for w in e.warnings
    )


def _only_below(e: Estimate) -> bool:
    """Whether the interval is so wide that it only says what the rate is probably below."""
    return e.high > 1000 * e.low and not _explained(e)


def _given(e: Estimate) -> str:
    """The condition for every statement about the interval, if the method warns that failures with
    fewer faults than all that were met could add more than it contains.
    """
    return " if there are no such failures" if e.possible > e.high else ""


def _vague(e: Estimate) -> tuple[AtScale, ...]:
    """A warning if the value means little, and the method has not said why."""
    if e.ler == 0 or e.high < 10 * e.low or _explained(e):
        return ()
    where = "" if e.scale == 1 else f"at {e.scale:g} times the noise "
    if _only_below(e):
        return (
            AtScale(
                f"{where}all that is known is that the rate is probably below `high`{_given(e)}"
            ),
        )
    return (
        AtScale(
            f"{where}hardly more than the order of magnitude is known{_given(e)}: the interval "
            f"spans a factor of {two_digits(e.high / e.low)}"
        ),
    )


def _percent(x: float) -> str:
    return f"{100 * x:.{'2g' if x < 0.1 else '0f'}} %"
