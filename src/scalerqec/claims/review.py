"""One page about a test, for a person who has to decide whether to believe its numbers."""

from __future__ import annotations

import textwrap
from collections.abc import Iterable
from importlib.metadata import version as installed
from typing import Any

import numpy as np

from ..auto import NAMES, Answer, Check
from ..feedback.experiment import ProgramExperiment
from ..feedback.program import DEFAULTS
from ..feedback.text import UNLIMITED
from ..language.checked import Checked
from ..language.expressions import Apply, Name
from ..language.shown import Text, listed, many
from ..logicalq import Noise, Trial
from ..logicalq import Program as Specified
from ..rare.estimate import Share
from ..rare.experiment import Experiment
from .parts import value
from .run import UNKNOWN, Test
from .syntax import ACCEPT, FAIL, WIDTH, Block
from .words import number

INDENT = 20
UNPROVED = "No specification yet"
UNASKED = "✗ NOT PROVED: there is no record that Lean has checked it"
KNOWS = "It knows the noise of the test"
BY_HAND = "Nobody has proved that this is what the program is for"
ENDS = {"fail": "fails", "discard": "is discarded"}
# The words of the table "What is verified" in the README
RATES = "the formulas for the rates of the noise"
SHOTS = "the law of the shots, and the C code of the inner loops that draws them"
PROVED = {
    "monte_carlo": (RATES, SHOTS),
    "stratified": (RATES, SHOTS, "that stratified sampling is unbiased"),
    "ladder": (RATES, SHOTS, "that the ladder is unbiased"),
    "importance": (RATES, SHOTS, "that importance sampling is unbiased"),
    "splitting": (RATES, SHOTS),
    "faults": (RATES, "that this sum over the faults gives the exact probabilities"),
}
FLIPS = "what every error flips in this circuit (verified/tools/certify.py in the repository can prove it)"
AROUND = "the C++ and Python around it"

Rows = dict[str, list[str]]


def review(test: Test) -> Text:
    """What was tested, what a failure is, how each number is known, and what one has to trust."""
    measured = [case for case in test.cases if case.found]
    cases = {case.numbers: _rows(case) for case in measured or test.cases[:1]}
    titles = list(dict.fromkeys(title for rows, _ in cases.values() for title in rows))
    lines = [str(test.tree.head()).split(" ⊨")[0].removeprefix("test ")]
    if len(cases) < len(test.cases):
        lines.append(f"Measured are {len(measured)} of {len(test.cases)} cases.")
    for n, title in enumerate(titles, 1):
        lines += _together(
            f"{n}. {title}", {case: rows.get(title) for case, (rows, _) in cases.items()}
        )
    marks = [f"{len(titles) + 1}. The claims", *[""] * len(test.claims)]
    lines += [_row(mark, [str(x)]) for mark, x in zip(marks, [*test.outcomes, *_decided(test)])]
    for title in dict.fromkeys(title for _, rest in cases.values() for title in rest):
        lines += _together(title, {case: rest.get(title) for case, (_, rest) in cases.items()})
    remarks = dict.fromkeys(x for case in measured if case.answer for x in case.answer.warnings)
    lines += [_row(f"⚠ Remark {n}", [x]) for n, x in enumerate(remarks, 1)]
    return Text("\n".join(lines), prose=True)


def _rows(test: Test) -> tuple[Rows, Rows]:
    """What is said about one case: before the claims, and behind them."""
    if test.tree.parameters:  # the crossing of two curves: its last rate is near it
        rows, _ = _rows(near := test.at(**dict.fromkeys(test.tree.names, 0.001)))
        rows = {title: x for title, x in rows.items() if title != FAIL}
        if test.tree.noise:
            _, *promises = rows["The noise"][0].partition(" ⊨ ")
            rows["The noise"][0] = "".join([str(test.tree.noise), *promises])
        for name, x in test.found.items():
            last = f"The last rate on the way there, at {test.where}, is {_fail(test)[0]}"
            rows[name] = [number(x), last]
        return rows, _joint(_about(test, near))
    about = _about(test, test)
    rows = {
        "The program": about.program(),
        "The code": about.code(),
        "The noise": about.noise(),
        "The decoder": about.decoder(),
        "A failure is": about.failure(),
        ACCEPT: about.accept(),
        **({FAIL: _fail(test)} if test.answer or not test.found else {}),
        **{
            name: [", ".join(filter(None, (number(x), test.how.get(name))))]
            for name, x in test.found.items()
            if name != ACCEPT and not (name == FAIL and test.answer)
        },
    }
    return rows, _joint(about)


def _about(test: Test, case: Test) -> _About:
    """What the review says about a test, with the numbers of one case."""
    e = case.experiment()
    if isinstance(e, ProgramExperiment):
        return _Program(test, e, case)
    program = case.tree.program
    source = None if isinstance(program, Block) else value(program, case.names)
    if isinstance(source, Specified):
        source = source.trial()
    if isinstance(source, Trial):
        return _Specified(test, e, case, source)
    return _About(test, e, case)


def _joint(about: _About) -> Rows:
    return {title: ["; ".join(parts)] for title, parts in about.trust().items() if parts}


def _together(title: str, rows: dict[str, list[str] | None]) -> list[str]:
    """One row if all cases say the same, else one for each thing that is said."""
    said: dict[str, list[str]] = {}
    for case, sentences in rows.items():
        if sentences:
            said.setdefault(_joined(sentences), []).append(case)
    if len(said) == 1:
        return [_row(title, [*said])]
    return [
        _row(title if not n else "", [f"For {'; '.join(cases)}: {text}"])
        for n, (text, cases) in enumerate(said.items())
    ]


def _decided(test: Test) -> list[str]:
    """How sure a word is."""
    runs = max(case.runs for case in test.cases) if test.cases else 0
    if not runs or not test.claims:
        return []
    size, left = test.size, 200 * max(case.tail for case in test.cases if case.runs)
    digits = int(np.ceil(-np.log10(left) - 1e-9))
    how = f"A claim is decided with the {100 - left:.{digits}f} % interval"
    how += f", because the test has {size} numbers" if size > 1 else ""
    said = [how, "Those shown here are of 95 %"]
    if any(claim.published for claim in test.claims):
        said.append(
            "A published number is REFUTED if it is farther from ours than both errors explain"
        )
    if runs > 1:
        said.append(
            f"This is run {runs}, and each one must be surer than the one before, because more runs are more chances"
        )
    return [_joined(said)]


def _fail(test: Test) -> list[str]:
    a = test.answer
    if a is None:
        return [UNKNOWN]
    value = number(Share(a.ler, a.low, a.high))
    note = f"⚠ {many(len(a.warnings), 'remark')} at the end of this page" if a.warnings else ""
    if a.method == "exact":
        return [f"{value}, computed {test.when}", a.reason, note]
    return [
        f"{value}, measured with {NAMES.get(a.method, a.method)}: {a.shots:,} shots, seed {test.seed}, {test.when}",
        *map(_checked, a.checks),
        "" if a.checks else "No second method was compared",
        note,
    ]


class _About:
    """What the review says about a circuit."""

    def __init__(self, test: Test, experiment: Any, case: Test) -> None:
        self.test, self.of, self.case = test, experiment, case

    def program(self) -> list[str]:
        """What it is."""
        m = self.of.model
        what = f"{many(m.num_detectors, 'detector')} and {many(m.num_observables, 'observable')}"
        return [f"a circuit with {what}", UNPROVED]

    def code(self) -> list[str]:
        """Which one it is, if the text says it."""
        program = self.test.tree.program
        ours = {"memory", "stability"} - self.test.names.keys()
        if isinstance(program, Apply) and str(program.head) in ours:
            return [str(program.arguments[0]), UNPROVED]
        return ["not named: nothing here says which one it is"]

    def noise(self) -> list[str]:
        """Which one it is, and what is proved about it."""
        model = self.model()
        if model is None:
            return [self.of.noise, "Faults do not depend on each other", UNPROVED]
        promises = _promises(model.definition.specification)
        instead = self.of.noise.partition(", INSTEAD")
        return [f"{model.name}{instead[1]}{instead[2]} ⊨ {promises}", _status(model.proof)]

    def model(self) -> Noise | None:
        """The noise model, if it has a specification."""
        tree = self.case.tree.noise
        if tree is None:
            return None
        model = value(tree, self.case.names)
        model = model if isinstance(model, Noise) else getattr(model, "written", None)
        return model if isinstance(model, Noise) and model.definition.promises else None

    def decoder(self) -> list[str]:
        """What it sees and what it knows."""
        d, all_ = self.of.decoder, self.of.model.num_detectors
        used = int(np.count_nonzero(d.sees))
        uses = f"all {all_}" if used == all_ else f"{used} of the {all_}"
        given = self.test.tree.decoder
        made = isinstance(given, Name) and hasattr(self.test.names.get(given.text), "decode_batch")
        knows = "It was made before: nobody here knows for which noise" if made else KNOWS
        return [_named(d.name), d.reason, f"It uses {uses} detectors", knows, UNPROVED]

    def failure(self) -> list[str]:
        """When a shot fails."""
        n = self.of.model.num_observables
        what = "the observable" if n == 1 else f"any of the {n} observables"
        return [f"L ≠ c: {what} L at the end is not what the decoder answers, c", BY_HAND]

    def accept(self) -> list[str]:
        """Which shots count, with and without noise."""
        if not self.of.postselect:
            return ["= 1: nothing is discarded"]
        found, quiet = self.test.found.get(ACCEPT), self.quiet()
        return [
            UNKNOWN if found is None else number(found),
            f"Without noise it is {quiet:.3g}",
            "" if quiet > 0.5 else "⚠ A test that discards everything can claim anything",
        ]

    def quiet(self) -> float:
        """The share of the shots without faults that count."""
        return float(self.of.keeps_quiet)

    def trust(self) -> dict[str, Iterable[str]]:
        """What the numbers rest on, for the way that was taken."""
        rows: dict[str, Iterable[str]] = {}
        if self.test.found:
            proved, rows["Only tested"] = self.proved(self.test.answer)
            rows = {"Proved in Lean": proved or ["nothing about this way to the number"], **rows}
        if self.of.decoder.name != "none":
            rows["Compared"] = [
                "every answer of the decoder with the true values: it needs no trust"
            ]
        return {**rows, "Assumed": ["a machine has this noise"]}

    def proved(self, answer: Answer | None) -> tuple[Iterable[str], list[str]]:
        """What the README calls verified, and the rest."""
        if answer is None:
            return (), ["the whole way to the numbers, which are from a file"]
        if type(self.of) is not Experiment:
            return (), [
                "the rules for leakage, T gates and other rotations",
                "all that comes after them",
            ]
        exact = answer.method == "exact"
        way = answer.details.get("sum over", "") if exact else answer.method
        proved = PROVED.get(way, (RATES,))
        if exact:
            return proved, [FLIPS, "the sum, which is made of floating-point numbers"]
        name = NAMES.get(way, way)
        method = [] if len(proved) > 2 or way == "monte_carlo" else [f"the method, {name}"]
        return proved, [FLIPS, *method, AROUND, "the random numbers", "the error bars"]


class _Specified(_About):
    """What the review says about a program whose detectors and observables are the lines of its specification."""

    def __init__(self, test: Test, experiment: Any, case: Test, trial: Trial) -> None:
        super().__init__(test, experiment, case)
        self.trial = trial

    def program(self) -> list[str]:
        of, m = self.trial.program, self.of.model
        size = f"{many(m.num_detectors, 'detector')} and {many(m.num_observables, 'observable')}"
        return [
            f"{self.trial.between}: {size}{self.trial.given}",
            f"{of.title} ⊨ {_promises(of.definition.named().specification)}",
            _status(self.trial.proof if self.repeated else of.proof)
            + f", about {self.trial.covers if self.repeated or self.trial.repeat == 1 else 'one run, ends perfect'}",
        ]

    @property
    def repeated(self) -> bool:
        """Whether there are several rounds, and it is known that they do what one round does."""
        proof = self.trial.proof
        return self.trial.repeat > 1 and not proof.gap and proof.recorded

    def codes(self) -> dict[str, Any]:
        """The codes of its blocks."""
        return self.trial.program.cases[0].codes

    def code(self) -> list[str]:
        """The code of every block."""
        return [
            sentence
            for name, code in self.codes().items()
            for sentence in (f"{name} ⊨ {_promises(code.spec.text)}", _status(code.proof))
        ] or ["none: the qubits are not encoded"]

    def failure(self) -> list[str]:
        """Which lines of the specification the event is about."""
        some = self.trial.observables
        lines = f"about {some}̄" if isinstance(some, str) else "about a logical operator"
        if self.trial.named:
            lines = f"about {listed(sorted(self.trial.named))}"
        return [
            f"L ≠ c: a line of the specification {lines} does not hold at the end, after the correction with the answer c",
            "This is what the program is for: the detectors and the observables are the lines of its specification",
        ]

    def trust(self) -> dict[str, Iterable[str]]:
        """What the numbers rest on, and what of this is not proved."""
        parts: dict[str, Checked] = {self.trial.program.name: self.trial.program.proof}
        parts |= {name: code.proof for name, code in self.codes().items()}
        if model := self.model():
            parts[model.title] = model.proof
        known = [name for name, proof in parts.items() if not proof.gap and proof.recorded]
        lost = [name for name in parts if name not in known]
        rows = super().trust()
        repeat, some = self.trial.repeat, self.trial.observables
        rounds = [f"that {repeat} rounds do what one round does"] * (repeat > 1)
        bars = f"{some}̄" if isinstance(some, str) else "X̄ and Z̄"
        around = (
            f"what stands around {'the rounds' if repeat > 1 else 'the program'} and has no noise: "
            f"the measurements of all checks, and of {bars} together with qubits without noise, "
            "before and after"
        )
        return {
            "Proved in Lean": [
                *([f"what {listed(known)} promise{'s' * (len(known) == 1)}"] if known else []),
                *(["that any number of rounds does what one round does"] * self.repeated),
                *rows.pop("Proved in Lean", ()),
            ],
            "⚠ Not proved": [f"what {listed(lost)} promise{'s' * (len(lost) == 1)}"] * bool(lost),
            "Only tested": [
                *rounds * (not self.repeated),
                around,
                *rows.pop("Only tested", ()),
            ],
            **rows,
        }


class _Program(_About):
    """What the review says about a program with decisions."""

    def program(self) -> list[str]:
        nodes = [node for node, _ in self.of.counting.sampler.pieces]
        asks = {node.lines[-1] for node in nodes if node.piece and node.piece.kind == "ask"}
        return [f"a program that decides at {many(len(asks), 'place')}", UNPROVED]

    def decoder(self) -> list[str]:
        d = self.of.decoder
        if d.name == "none":
            return [d.reason or "none: the program corrects itself"]
        return [_named(d.name), d.reason, KNOWS, UNPROVED]

    def failure(self) -> list[str]:
        most, then, _ = self.of.counting.reading.program.settings(*DEFAULTS)
        ends = f"A loop gives up after {most} turns: then the shot {ENDS[then]}"
        ends = "Every WHILE says itself when it gives up" if most == UNLIMITED else ends
        return [
            "the program itself says so, or L ≠ c: an observable L at the end is not what the decoder answers, c",
            ends,
            BY_HAND,
        ]

    def quiet(self) -> float:
        ends = self.of.counting.quiet
        return 1 - ends["discard"] / ends.total()

    def proved(self, answer: Answer | None) -> tuple[Iterable[str], list[str]]:
        sum_ = "the sum over all paths, results and faults"
        way = ["the random numbers", "the error bars"] if self.test.runs else [sum_]
        return (), ["the engine for programs with if and while", *way]


def _promises(specification: str) -> str:
    """What stands behind ⊨, in one line."""
    return " ".join(specification.partition("⊨")[2].split()).replace(" , ", ", ")


def _status(proof: Checked) -> str:
    """Whether it is proved. A page about a test does not start Lean: this was done before the test, or never."""
    return str(proof.status.text) if proof.gap or proof.recorded else UNASKED


def _checked(check: Check) -> str:
    """What a second method has said."""
    if not check.passed:
        return f"⚠ A CHECK FAILED: {check}"
    where = "" if abs(check.scale - 1) < 0.005 else f" at {check.scale:.3g} times the noise"
    found = number(Share(check.ler, check.low, check.high))
    return f"Checked by {NAMES.get(check.method, check.method)}{where}: {found}"


def _named(decoder: str) -> str:
    """A decoder with the version of its package."""
    package = "pymatching" if decoder.startswith("PyMatching") else ""
    return f"{decoder} {installed(package)}" if package else decoder


def _joined(sentences: Iterable[str]) -> str:
    return ". ".join(s.rstrip(".") for s in sentences if s)


def _row(title: str, sentences: Iterable[str]) -> str:
    first = f"{title:<{INDENT}}" if len(title) < INDENT else f"{title}  "
    return textwrap.fill(
        _joined(sentences), WIDTH, initial_indent=first, subsequent_indent=" " * INDENT
    )
