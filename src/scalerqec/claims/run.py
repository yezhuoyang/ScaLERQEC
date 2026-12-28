"""`Test`: it is built from Python or read from a text, it measures, and it says which claims hold."""

from __future__ import annotations

import inspect
import textwrap
import time
import warnings
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import replace
from datetime import datetime
from fractions import Fraction
from typing import Any, NamedTuple

import numpy as np
import stim

from ..auto import NAMES, Answer, logical_error_rate
from ..curves import own_seed
from ..event import event
from ..feedback.experiment import GROUPS, ProgramExperiment
from ..feedback.program import Dynamic
from ..inputs import DECIDES, _trial, experiment
from ..language.expressions import Apply, Name, Range
from ..language.shown import Shown, Text, listed
from ..logicalq import Trial
from ..logicalq._built import used
from ..pages import version
from ..rare.estimate import Share
from ..rare.experiment import Experiment
from ..sampling import circuit_text
from .parts import GIVEN, Parts, condition, numeral, unknown, value
from .syntax import (
    ACCEPT,
    FAIL,
    GIVEN_UP,
    Block,
    Claim,
    Numbers,
    Reader,
    Values,
    Written,
    check,
    filled,
    fraction,
    read_claims,
    read_head,
    resolved,
)
from .words import CONFIRMED, OPEN, REFUTED, SURE, Outcome, judged, number

UNKNOWN = "nobody has measured it yet"
PROOF = "only a proof can say it for all these numbers"
SHORT = 10  # claims in a `repr`
SEARCH = 12  # steps to a crossing, each at most by a factor of 4.5
SIDE = 0.4  # so far from it, in the logarithm, are the two rates that tell the slope


class Built(NamedTuple):
    """An experiment, for which case and with how many workers it is, how it was asked for, and what was said then."""

    experiment: Experiment
    case: str
    workers: int
    asked: dict[str, Any]
    said: tuple[str, ...]


class Test(Shown):
    """A program with its noise and its decoder, and what is claimed about them.

    ``print`` shows all of it, and the name alone the claims and what is known about them.

    With parameters it is a family. ``Test("Memory (d : Nat) (p : Real)", memory, SI1000NoiseModel, ...)`` calls the function
    ``memory`` with those of the numbers that it has as arguments, and the noise model with p. `at` gives one of the family,
    and `measure` measures all for which something is claimed.

    Args:
        name: The name of the test, and its parameters.
        program, noise, decoder, postselect, p, options: What is tested, as in `scalerqec.logical_error_rate`: a
            circuit, a program with ``if`` and ``while``, or logical operations. In a family, also functions of parameters.
        claims: Such as ``"P[fail] <= 1/100 by measure"``: one text, or several.
    """

    __test__ = False  # pytest would take it for a class with tests

    def __init__(
        self,
        name: str,
        program: Any,
        noise: Any = None,
        decoder: Any = None,
        *,
        claims: str | Iterable[str] = (),
        postselect: Any = (),
        p: float | None = None,
        **options: Any,
    ) -> None:
        title, parameters = read_head(name)
        parts = Parts(parameters)
        texts = [claims] if isinstance(claims, str) else claims
        tree = Written(
            title,
            parameters,
            tuple(claim for text in texts for claim in read_claims(text)),
            parts.program(program),
            parts.noise(noise, p),
            parts.decoder(decoder),
            parts.discard(postselect),
        )
        if isinstance(program, Trial) and program.unproved:
            options.setdefault("unproved", True)
        self._set(tree, parts.names, options)

    @classmethod
    def read(cls, text: str, names: Mapping[str, Any], **options: Any) -> Test:
        """See `test`."""
        tree = Reader(text).test()
        check(tree.claims, tree.parameters)
        unknown(tree, names)
        return cls._of(tree, dict(names), options)

    @classmethod
    def _of(
        cls,
        tree: Written,
        names: dict[str, Any],
        options: dict[str, Any],
        whole: Test | None = None,
    ) -> Test:
        made = cls.__new__(cls)
        made._set(tree, names, options, whole)
        return made

    def _set(
        self,
        tree: Written,
        names: dict[str, Any],
        options: dict[str, Any],
        whole: Test | None = None,
    ) -> None:
        self.tree, self.names, self.options = tree, names, options
        self.answer: Answer | None = None
        """What the last measurement has found, with its checks and its `diagnose`. None for a family."""
        self.found: dict[str, Share] = {}
        """The numbers that it has found: "ℙ[fail]", "ℙ[accept]", and so on. Empty for a family."""
        self.runs = 0
        """How often it was measured. The more often, the surer a claim must be before it gets its word."""
        self.how: dict[str, str] = {}
        """The method and the number of shots for each of them."""
        self.seed, self.seconds, self.when = 0, 0.0, ""
        self.where = ""
        """The place next to a crossing for which `answer` is."""
        self.df: dict[str, float] = {}
        """The degrees of freedom of the standard errors that come from few numbers."""
        self._built: Built | None = (
            None  # the last one: a family has one at a time, they need much memory
        )
        self._family = whole
        self._single = whole is not None or not tree.parameters
        self._cases: dict[tuple[tuple[str, Fraction], ...], Test] = {}
        self._divided: dict[Claim, list[tuple[Test, Claim]]] = {}
        if not whole:
            check(tree.claims, tree.parameters)
            for claim in tree.claims:
                self._divide(claim)

    # A family

    @property
    def _whole(self) -> Test:
        """The family. A reference to itself would keep the memory of this test until Python looks for such."""
        return self._family or self

    @property
    def name(self) -> str:
        """The name of the test."""
        return self.tree.name

    @property
    def claims(self) -> tuple[Claim, ...]:
        """What is claimed."""
        return self.tree.claims

    @property
    def cases(self) -> tuple[Test, ...]:
        """The tests in it: one for each set of numbers for which something is claimed. Without parameters it is the only
        one.
        """
        return (self,) if self._single else tuple(self._cases.values())

    def at(self, **numbers: float | Fraction | str) -> Test:
        """The test for these numbers, such as ``test.at(d=3, p="1/1000")``."""
        case = {name: numeral(x) for name, x in numbers.items()}
        if other := next((name for name in case if name not in self.tree.names), None):
            has = listed(self.tree.names) or "none"
            raise TypeError(f"{other} is no parameter of {self.name}: it has {has}")
        made = self._cases.get(self._key(case))
        if made and not made.tree.parameters:
            return made
        claims = [new for claim in self.claims if (new := _part(claim, case))]
        return Test._of(self.tree.filled(case, claims), self.names, self.options)

    def _key(self, case: Numbers) -> tuple[tuple[str, Fraction], ...]:
        return tuple((name, fraction(case[name])) for name in self.tree.names if name in case)

    def divided(self, claim: Claim) -> list[tuple[Test, Claim]]:
        """The cases of a claim, and what it says about each of them."""
        return [(self, claim)] if self._single else self._divided[claim]

    def _divide(self, claim: Claim) -> None:
        """Gives the claim to the tests for its cases."""
        if self._single:
            return
        self._divided[claim] = []
        wanted = {*self.tree.names} - {claim.at}
        for case in claim.cases or ():
            if case.keys() != wanted:
                return  # for all numbers
            key, one = self._key(case), resolved(claim, case)
            if key not in self._cases:
                tree = self.tree.filled(case, ())
                self._cases[key] = Test._of(tree, self.names, self.options, self)
                self._cases[key].numbers = ", ".join(str(Values(n, (x,))) for n, x in case.items())
            part = self._cases[key]
            self._divided[claim].append((part, one))
            if one not in part.claims:
                part.tree = replace(part.tree, claims=(*part.claims, one))

    numbers = ""
    """What the parameters are in this one of a family: "d = 3, p = 1/1000"."""

    # The numbers

    def experiment(self, workers: int = 1) -> Experiment:
        """The program with its noise and its decoder, ready for the methods of `scalerqec.rare`."""
        if left := self.tree.names:
            some = ", ".join(f"{name}={3 if name == 'd' else 0.001}" for name in left)
            raise ValueError(f"{self.name} is a family: say which one, as in test.at({some})")
        return self._experiment(workers).experiment

    def _experiment(self, workers: int) -> Built:
        built, tree, names = self._whole._built, self.tree, self.names
        if built is None or (built.case, built.workers) != (self.numbers, workers):
            with warnings.catch_warnings(record=True) as heard:
                warnings.simplefilter("always", UserWarning)
                asked = dict(
                    source=value(tree.program, names),
                    noise=tree.noise and value(tree.noise, names),
                    decoder=tree.decoder and value(tree.decoder, names),
                    postselect=[condition(x, names) for x in tree.discard],
                    workers=workers,
                    **self.options,
                )
                made = experiment(**asked)
            said = tuple(str(w.message) for w in heard)
            self._whole._built = built = Built(made, self.numbers, workers, asked, said)
        return built

    def _rate(self, workers: int, **options: Any) -> Answer:
        """ℙ[fail]. The answer makes the experiment again if it has to say why the program fails."""
        built = self._experiment(workers)
        answer = logical_error_rate(built.experiment, **options)
        answer.warnings += built.said
        vars(answer)["_asked"] = built.asked
        return answer

    def measure(
        self, seconds: float | None = 60.0, *, seed: int = 0, workers: int = 1, **options: Any
    ) -> Test:
        """Finds the numbers, with `scalerqec.logical_error_rate`. Then this test says what the claims are, and `answer` is
        what that function has returned.

        Args:
            seconds: Stop after this time. For a program with decisions, a tenth more is spent on the means. A family
                gives each of its tests the same part of it.
            seed: Starts the random numbers.
            workers, options: See `scalerqec.logical_error_rate`.
        """
        if "scales" in options:
            raise TypeError("a test has one noise: make another test, or use test.answer.at(scale)")
        if not self.cases:
            raise ValueError(
                f"{self.name} is a family, and nothing is claimed for one of it: say which one shall be measured, with "
                "test.at(...)"
            )
        each = None if seconds is None else seconds / len(self.cases)
        for case in self.cases:
            case._measure(each, seed, workers, options)
        return self

    def _measure(
        self, seconds: float | None, seed: int, workers: int, options: dict[str, Any]
    ) -> None:
        crossings = {claim.about: claim for claim in self.claims if claim.at}
        self.df, self.how, self.seed, start = {}, {}, seed, time.perf_counter()
        if self.tree.parameters:
            each = None if seconds is None else seconds / len(crossings)
            self.found = {
                name: self._crossing(claim, each, seed=seed, workers=workers, **options)
                for name, claim in crossings.items()
            }
            self.runs += 1
        else:
            self._rates(seconds, seed, workers, options)
        self.seconds = time.perf_counter() - start
        self.when = f"{datetime.now():%Y-%m-%d %H:%M}, ScaLERQEC {version()}"

    def _rates(
        self, seconds: float | None, seed: int, workers: int, options: dict[str, Any]
    ) -> None:
        """Finds ℙ[fail], and for a program with decisions the other numbers. In a family, only those that are claimed."""
        e = self.experiment(workers)
        program = e if isinstance(e, ProgramExperiment) else None
        same = {str(claim.of): self._same(claim) for claim in self.claims if claim.of.compared}
        asked = {str(claim.of) for claim in self.claims}
        self.answer, found = None, {}
        try:
            if self._whole is self or not program or FAIL in asked:
                answer = self._rate(workers, seconds=seconds, seed=seed, **options)
                found[FAIL], self.answer = Share(answer.ler, answer.low, answer.high), answer
                self.df[FAIL], self.how[FAIL] = _freedom(answer), _how(answer)
                exact = answer.method == "exact"
                if program:
                    found |= (
                        exact
                        and _exact(answer.details)
                        or program.means((seconds or answer.seconds) / 10, seed)
                    )
                elif answer.kept is not None:
                    found[ACCEPT] = answer.kept
            else:
                all_ = program.exact((seconds or 60.0) / 10, False)
                exact = all_ is not None
                found = _exact(all_[0].details) if all_ else program.means(seconds or 60.0, seed)
        finally:
            e.close()
        self.found = found
        self.runs += not exact
        self.df |= {name: GROUPS - 1.0 for name in found if name[0] == "𝔼"}
        other = f"{program.used:,} ordinary shots" if program and not exact else _how(self.answer)
        self.how = dict.fromkeys(found, other) | self.how
        for name, why in same.items():
            self._named(name, why)

    def _named(self, name: str, why: str) -> None:
        """Gives ℙ[fail] one more name."""
        self.found[name], self.df[name], self.how[name] = self.found[FAIL], self.df[FAIL], why

    def _same(self, claim: Claim) -> str:
        """Why ℙ[L ≠ x] is ℙ[fail] here: no other line of the specification can fail.

        Raises:
            ValueError: If this is not so.
        """
        assert claim.of.compared
        built, (result, given) = self._whole._built, claim.of.compared
        ready = built.asked["source"] if built and built.case == self.numbers else None
        trial = _trial(ready or value(self.tree.program, self.names), {})
        line = f"(−1)^{given} ↦ (−1)^{result}"
        if trial is None or trial.repeat > 1:
            raise ValueError(
                f"{claim.of} is for one run of a program with a specification, in which the line {line} stands"
            )
        lines, named = trial.program.definition.flows, trial.named
        fail = [f for f in lines if (used(f.after) & named if named else str(f.before) != "1")]
        index = str(fail[0].after).removeprefix(f"(−1)^{result}") if len(fail) == 1 else ""
        line = f"(−1)^{given}{index} ↦ (−1)^{result}{index}"
        if [f"{f.before} ↦ {f.after}" for f in fail] != [line] or index[:1] not in ("", "["):
            raise ValueError(
                f"{claim.of} is known only if (−1)^{given} ↦ (−1)^{result} is the one line of the specification that can "
                f"fail. Here, {listed(map(str, fail)) or 'none'} can. Write {FAIL}, or test only the lines about {result} "
                f"with trial(observables=[{result!r}])"
            )
        return f"the same as {FAIL}, because {line} is the only line that can fail{trial.given}"

    def _crossing(self, claim: Claim, seconds: float | None, **options: Any) -> Share:
        """The value of a parameter at which ℙ[fail] is what the claim says.

        Newton's method for the logarithm of the ratio of the two, as a function of the logarithm of the parameter. When it
        is near, a parabola through the rates there and at both sides tells the slope and a better place. The last rate, for
        which most of the time is, is measured there, and tells how far away the crossing is.
        """
        assert claim.crosses and claim.value
        wanted, where = claim.crosses, claim.at

        def ratio(x: float, part: float, **more: Any) -> tuple[float, float]:
            """The logarithm of the ratio, and its standard error. Without a failure, it is that of `high`, and the error is
            infinite.
            """
            here = {where: numeral(float(np.exp(x)))}
            one = Test._of(self.tree.filled(here, ()), self.names, self.options)
            e = one.experiment(options["workers"])
            try:
                if claim.of.compared and not shots:
                    same.append(f". {claim.of} is {one._same(claim)}")
                # other random numbers at every place, so that the errors of the rates have nothing to do with each other
                own = {"seed": own_seed(options["seed"], len(shots), float(np.exp(x)))}
                self.answer = one._rate(seconds=seconds and part * seconds, **options | more | own)
            finally:
                e.close()
            a, goal = self.answer, float(fraction(filled(wanted, here)))
            shots.append(a.shots)
            if not a.ler:
                return float(np.log(a.high / goal)), np.inf
            return float(np.log(a.ler / goal)), float(
                np.log(a.high / max(a.low, a.ler / 100))
            ) / 3.92

        shots: list[int] = []
        same: list[str] = []
        quick = {"rel_err": 0.1, "check": False}
        x, slope, part = float(np.log(float(fraction(claim.value)))), 1.0, 0.05
        at, now = x, np.inf
        for _ in range(SEARCH):
            before, (new, error) = now, ratio(x, part, **quick)
            if new >= 0 and error == np.inf:  # no failure, and the time was too short to say more
                part = min(2 * part, 0.4)
                continue
            if (
                np.isfinite(before) and abs(x - at) > 0.3
            ):  # nearer, two rates known to 10 % say little about it
                slope = float(np.clip((new - before) / (x - at), 0.3, 30))
            at, now = x, new
            x = float(min(x - np.clip(now / slope, -1.5, 1.5), -1e-9))
            if abs(now) < 0.2:
                break
        else:
            if now == np.inf:
                raise ValueError(
                    f"no failure was seen at {where} = {np.exp(x):.3g}: take more seconds"
                )
            raise ValueError(
                f"no {where} with {claim.of} = {wanted} was found near {claim.value}: at {where} = {np.exp(at):.3g} "
                f"their ratio is {np.exp(now):.3g}"
            )
        part, back = 0.6, False
        for left in (2, 1, 0):  # until the crossing is well inside the two places
            part -= 0.1
            (below, low), (middle, near), (above, high) = (
                ratio(x + side, 0.1, check=False) for side in (-SIDE, 0.0, SIDE)
            )
            slope, unsure = (above - below) / (2 * SIDE), np.hypot(low, high) / (2 * SIDE)
            if not slope > 3 * unsure + 1e-6:
                if left and not back and abs(middle) > 3 * near + 1e-6:
                    # the quick rates led too far, to where both grow alike, but the side of the crossing is known
                    back, x = True, float(min(x - np.copysign(2 * SIDE, middle), -1e-9))
                    continue
                raise ValueError(
                    f"{claim.of} does not grow surely faster than {wanted} near {where} = {np.exp(x):.3g}: take more seconds"
                )
            bend = ((above + below) / 2 - middle) / SIDE**2
            root = np.sqrt(max(slope**2 - 4 * bend * middle, slope**2 / 4))
            step = float(np.clip(-2 * middle / (slope + root), -SIDE, SIDE))
            x += step
            if abs(step) < SIDE / 2:
                break
        here, error = ratio(x, part)
        self.where = f"{where} {number(Share(*[float(np.exp(x))] * 3))}"
        self.how[claim.about] = _how(self.answer)
        if error:
            self.how[claim.about] += f" at the last of {len(shots)} places, {sum(shots):,} at all"
        self.how[claim.about] += "".join(same)
        steep = float(np.clip(slope + 2 * bend * step, slope / 2, 2 * slope))
        if not error:  # it was computed, so more steps are exact, too
            while abs(here) > 1e-9:
                x -= here / steep
                here, _ = ratio(x, 0.1)
            return Share(*[float(np.exp(x))] * 3)
        half = 1.96 * np.hypot(error, here * unsure / slope) / steep
        half += abs(bend) * (here / steep) ** 2 / steep
        middle = x - here / steep
        return Share(*np.exp([middle, middle - half, middle + half]).tolist())

    # The claims

    def claim(self, text: str) -> Outcome:
        """Adds one more claim, and says what is known about it."""
        new = read_claims(text)
        if len(new) > 1:
            raise ValueError("this adds one claim: call it once for each")
        check(new, self.tree.parameters)
        self.tree = replace(self.tree, claims=(*self.claims, *new))
        self._divide(new[0])
        return self._outcome(new[0])

    @property
    def size(self) -> int:
        """How many numbers the test has that can be wrong by chance: those of all its cases together."""
        numbers = 0
        for case in self._whole.cases:
            measured = {name for name, x in case.found.items() if x.high > x.low}
            all_ = measured | {claim.about for claim in case.claims}
            twice = {str(claim.of) for claim in case.claims if claim.of.compared and not claim.at}
            numbers += len(all_ - twice | {FAIL} if twice else all_)
        return max(numbers, 1)

    @property
    def tail(self) -> float:
        """How likely the truth may be below the interval that decides, or above it, for one number in this run.

        For run k it is SURE / (k (k + 1)), divided by the `size` of the test. For all numbers and all runs together this is
        no more than SURE, however many there are.
        """
        k = max(self.runs, 1)
        return SURE / (k * (k + 1) * self.size)

    def _outcome(self, claim: Claim) -> Outcome:
        """What is known about a claim."""
        if self._single:
            return self._judged(claim)
        cases = self.divided(claim)
        found = [case._judged(one) for case, one in cases]
        if not found:
            return Outcome(claim, OPEN, PROOF)
        words = {x.word for x in found}
        word = next(w for w in (REFUTED, OPEN, CONFIRMED) if w in words)
        some = {case.numbers: x.why for (case, _), x in zip(cases, found) if x.word == word}
        if len({*some.values()}) == 1 and (len(cases) == 1 or len(some) == len(cases)):
            return replace(found[0], claim=claim)
        return Outcome(claim, word, "; ".join(f"for {n}: {why}" for n, why in some.items()))

    def _judged(self, claim: Claim) -> Outcome:
        """The same for one case."""
        if claim.of.compared and claim.about not in self.found and FAIL in self.found:
            self._named(claim.about, self._same(claim))
        found, answer = self.found.get(claim.about), self.answer
        if found is not None:
            return judged(claim, found, self.tail, self.df.get(claim.about, np.inf))
        if not self.found or str(claim.of) == FAIL or claim.of.compared:
            why = UNKNOWN
        elif claim.of.sign == "𝔼":
            why = f"the program counts {listed(x[2:-1] for x in self.found if x[0] == '𝔼') or 'nothing'}"
        elif str(claim.of) == GIVEN_UP:
            why = "without if and while, nothing can give up"
        else:
            why = f"{answer.method if answer else 'the measurement'} does not tell this"
        return Outcome(claim, OPEN, why)

    @property
    def outcomes(self) -> tuple[Outcome, ...]:
        """What is known about each claim."""
        return tuple(map(self._outcome, self.claims))

    @property
    def confirmed(self) -> bool:
        """Whether all claims are CONFIRMED: ``assert test.confirmed`` is a line for a test suite."""
        return all(x.word == CONFIRMED for x in self.outcomes)

    # The texts

    @property
    def spec(self) -> Text:
        """The name and the claims."""
        return Text(self.tree.head())

    @property
    def program(self) -> Text:
        """The whole program."""
        what, names = self.tree.program, self.names
        if isinstance(what, Block):
            return Text(what.text)
        name = str(getattr(what, "head", what))
        if name in names:
            return Text(_source(names[name]))
        if self.tree.parameters or isinstance(what, Name):
            return Text(str(what))
        made = value(what, names)
        return Text(str(made) if isinstance(made, stim.Circuit) else circuit_text(made))

    @property
    def text(self) -> str:
        """The whole test: `test` reads it again. Behind each claim stands what is known about it."""
        given = [
            line
            for name, x in self.names.items()
            if name != GIVEN
            for line in (f"{name} is this:", *textwrap.indent(_source(x), "  ").split("\n"))
        ]
        rest = [f"-- {line}".rstrip() for line in (*self._more, *given)]
        return "\n".join([self.tree.head(self._notes, " ≔"), self.tree.body, *rest])

    @property
    def brief(self) -> str:
        """The claims, and what is known about them."""
        more = ".review says what was tested, print(…) shows the program"
        if not any(case.found for case in self.cases):
            more = ".measure(seconds=60) finds the numbers, " + more
        head = self.tree.head(self._notes)
        if len(self.claims) > SHORT:
            head = f"{self.tree.head().splitlines()[0]} {self.summary}"
            rest = [x for x in self.outcomes if x.word != CONFIRMED]
            shown = [f"\n  {x.claim}\n    -- {x.word}: {x.why}" for x in rest[:SHORT]]
            head += "".join(shown) + f"\n  and {len(rest) - SHORT} more" * (len(rest) > SHORT)
        return "\n".join([head, *(f"-- {x}" for x in (*self._more, more))])

    @property
    def summary(self) -> str:
        """``24 claims: 23 CONFIRMED, 1 OPEN``."""
        words = Counter(x.word for x in self.outcomes)
        parts = [f"{words[w]} {w}" for w in (CONFIRMED, REFUTED, OPEN) if words[w]]
        return f"{len(self.claims)} claims: {', '.join(parts)}"

    @property
    def _notes(self) -> list[str]:
        """What stands behind each claim."""
        if not any(case.found for case in self.cases):
            return []
        return [f"{x.word}: {x.why}" for x in self.outcomes]

    @property
    def _more(self) -> list[str]:
        """Whether the program is used without a proof, and the logical error rate, if nothing is claimed about it."""
        claimed = any(claim.about == FAIL for claim in self.claims)
        more = [
            "THE SPECIFICATION OF THE PROGRAM, ITS NOISE OR ITS DECODER MAY HAVE NO PROOF: this was allowed with "
            "unproved=True"
        ]
        more *= bool(self.options.get("unproved"))
        if FAIL in self.found and not claimed:
            more.append(f"{FAIL} {number(self.found[FAIL])}")
        asked = claimed or FAIL in self.found or any(FAIL in str(x) for x in self.claims)
        return more + self._event * asked + self._input

    @property
    def _input(self) -> list[str]:
        """The bits that go into the program. A theorem speaks about all their values, and about the noise of the gates that
        set them. A measurement does not.
        """
        built, program = self._whole._built, self.tree.program
        name = str(program.head if isinstance(program, Apply) else program)
        given = self.names.get(GIVEN if isinstance(program, Block) else name)
        trial = _trial(built.asked["source"] if built else given, {})
        some = ", ".join(f"{x} = 0" for x in trial.zeros) if trial else ""
        return [f"input: {some}, set without noise"] if some else []

    @property
    def _event(self) -> list[str]:
        """What ``fail`` is, as a formula. Nothing if only the finished program tells it."""
        built, program = self._whole._built, self.tree.program
        if built is not None and not self.tree.names:
            return [f"fail ≔ {built.experiment.event}"]
        name = str(program.head if isinstance(program, Apply) else program)
        given = self.names.get(GIVEN if isinstance(program, Block) else name)
        if built is not None:
            decides = isinstance(built.experiment, ProgramExperiment)
        elif isinstance(program, Block) and not isinstance(given, Dynamic):
            decides = bool(DECIDES.search(program.text))
        elif inspect.isroutine(given):
            return []
        else:
            decides = isinstance(given, Dynamic)
        return [f"fail ≔ {event(decides=decides)}"]

    @property
    def review(self) -> Text:
        """One page: what was tested, what a failure is, how each number is known, and what one has to trust."""
        from .review import review

        return review(self)


def _part(claim: Claim, case: Numbers) -> Claim | None:
    """What a claim says about some numbers, or None."""
    left = []
    for one in claim.over:
        name = getattr(one, "name", "")
        if name not in case:
            left.append(one)
            continue
        values = one.values if isinstance(one, Values) else None
        wanted = fraction(case[name])
        if values is not None and wanted not in map(fraction, values):
            return None
        if isinstance(one, Range) and not fraction(one.first) <= wanted <= fraction(one.last):
            return None
    if not claim.over and not claim.at or claim.at in case:
        return None
    return filled(replace(claim, over=tuple(left)), case)


def _source(of: Any) -> str:
    """The text of something that has only a name in the text of a test."""
    if isinstance(of, Dynamic):
        return of.source
    if isinstance(of, Shown):
        return of.text
    try:
        return textwrap.dedent(inspect.getsource(of)).rstrip()
    except (OSError, TypeError):  # Python cannot find it, or it is no function
        shown = repr(of)
        return f"an object of the class {type(of).__name__}" if " at 0x" in shown else shown


def _how(answer: Answer | None) -> str:
    """Such as ``stratified sampling, 116,593 shots``. None is the exact sum for a program without its answer."""
    if answer is None or answer.method == "exact":
        return "computed"
    return f"{NAMES.get(answer.method, answer.method)}, {answer.shots:,} shots"


def _freedom(answer: Answer) -> float:
    """The degrees of freedom of the standard error."""
    df = getattr(answer.spectrum, "df", np.inf)
    if np.isfinite(df):  # as in `gamma_interval`
        return max(1.0, 1 / (1 / (df + 1) + answer.rel_err**2) - 1)
    return answer.details.get("families", np.inf) - 1


def _exact(details: dict[str, Any]) -> dict[str, Share]:
    """The other numbers of a program, if all of them were computed."""
    program = details["program"]
    # paths that are too unlikely were not followed: they may give up
    limit, counts = program["ends"]["limit"] or program["lost"], program["counts"]
    means = {f"𝔼[{name}]": Share(x, x, x) for name, x in counts.items()}
    return {ACCEPT: details["kept"], GIVEN_UP: Share(limit, limit, limit), **means}


def test(text: str, *, unproved: bool = False, **names: Any) -> Test:
    """Reads a test::

        test Memory (d : ℕ) (p : ℝ) ⊨ ℙ[fail] ≤ 1/100 for d ∈ {3, 5}, p = 1/1000 by measure ≔
          memory(surface_code(d), d)  |  SI1000(p)  |  pymatching

    Behind ``≔`` stand the program, its noise and its decoder, and perhaps ``discard if`` and a condition. The program is an
    expression with the functions of `scalerqec.codes`, or a circuit in braces. Everything else that has a name there is given
    here: ``test(text, cat=cat)``. With ``unproved=True``, a program of `scalerqec.logicalq`, its noise and its decoder are
    also used if their specifications are not proved, and the review says so.

    Every sign has a second spelling for a normal keyboard: ``|=`` is ⊨ and ``:=`` is ≔.

    Raises:
        LanguageError: If the text is wrong. The message begins with the place.
    """
    return Test.read(text, names, **({"unproved": True} if unproved else {}))


test.__test__ = False  # type: ignore[attr-defined]
