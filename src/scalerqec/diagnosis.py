"""Why does a circuit fail? What the failing shots have in common, and what would help.

.. code-block:: python

    from scalerqec import SI1000NoiseModel, codes, diagnose

    circuit = codes.surface_code(5).memory(5, common_readout=True)
    report = diagnose(circuit, noise=SI1000NoiseModel(0.001))
    print(report)                                    # a summary in words and numbers
    report.save("report.html")                       # an interactive page. In a notebook, `report` alone shows it
    report.what_if({"readout": 0.5})                 # the logical error rate if this noise were half as strong
    report.to_dict()                                 # everything as numbers and text, for programs and AI agents

It works on a sample of failing shots with all their faults, also where failures are too rare for
ordinary shots (see `rare.failures`).

**The error budget is exact.** Faults of the kind k happen independently, r_k of them in a shot on
average. Then

    d ln(LER) / d ln(r_k) = E[faults of the kind k in a failing shot] - E[the same in a shot that is
    kept].

So this difference says by which power the logical error rate follows the strength of this noise.
The sum over all kinds is the power for all noise together, about (d + 1) / 2 for a code of distance
d at low noise. The parts of this sum are the budget. The same holds for the noise of one qubit, of
one round, or of one step in the rounds. The same sample also tells what happens if some noise
changes by any factor a_k: every failing shot gets the weight of the product of a_k over its faults,
and nothing has to be sampled again. The decoder stays the same in all this.

**The core of a failure.** Most faults in a failing shot are bystanders. They are taken away one
after the other, as long as the shot still fails. What is left is a core: without any of its faults,
the decoder would have been right. The cores show where failures come from, and which faults act
together.
"""

from __future__ import annotations

import copy
import math
import os
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from functools import cached_property
from numbers import Real
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import sparse

from .auto import Answer, logical_error_rate
from .inputs import _doubtful, experiment
from .logical import Program, cost
from .pages import Shown, opened, version
from .places import Fault, Places
from .rare.estimate import Z95, Share, about_shots, next_one, not_proved
from .rare.experiment import Experiment
from .rare.failures import Sample, failing_shots, kept_shots
from .rare.strata import TooLittleTime

if TYPE_CHECKING:
    from .feedback.diagnosis import ProgramDiagnosis

FAILURES = 5000  # failing shots in the sample, about
CORES = 2000  # of them are searched for cores, at most
PATTERNS = 30  # kinds of cores in the report
EXAMPLES = 3  # of every kind
SHOTS = 2000  # failing shots in the data of the page, for the sliders
FORMAT = "scalerqec diagnosis 1"

# a qubit is named in the findings if it matters so many times as much as others like it, and so are
# a pair of qubits, and a round or a step. In a surface code with the same noise everywhere, a qubit in
# the middle has up to 1.7 times the usual power.
QUBIT, PAIR, MOMENT = 2.0, 3.0, 2.0
SURE = 4.0  # if its power is so many standard errors above theirs
SEEN = 10  # and if so many independent failing shots contain a fault of it
WORTH = 0.01  # and if it has so much of the error budget

__all__ = ["Change", "Diagnosis", "Example", "Part", "Pattern", "diagnose"]


@dataclass(frozen=True)
class Part:
    """A part of the noise: one kind of it, one qubit, one round, or one step of the rounds.

    Attributes:
        name: Such as "CX", "readout", "reset" or "idle", or the tag of the noise instructions in
            the circuit.
        rate: How many of these faults a shot has on average, of those that somebody can see.
        power: d ln(LER) / d ln(rate): with 10 % less of this noise, the logical error rate falls by
            about 10 % times this number.
        error: The standard error of `power`.
        share: The part of `power` in the sum of all.
        in_cores: Its part of the faults in the cores.
    """

    name: str
    rate: float
    power: float
    error: float
    share: float
    in_cores: float


@dataclass(frozen=True)
class Example:
    """A core that was seen.

    Attributes:
        faults: Its faults.
        detectors: The detectors that fire if exactly these faults happen.
        observables: The observables that the decoder predicts wrongly then.
        share: Its part of all failures.
    """

    faults: tuple[Fault, ...]
    detectors: tuple[int, ...]
    observables: tuple[int, ...]
    share: float


@dataclass(frozen=True)
class Pattern:
    """A kind of failure: the noise in its cores.

    Attributes:
        share: Its part of all failures.
        size: How many faults its cores have.
        kinds: How many faults of every kind of noise.
        observables: The observables about which the decoder is wrong in some of these failures.
        distinct: How many different cores of this kind were seen.
        examples: The most frequent ones.
    """

    share: float
    size: int
    kinds: dict[str, int]
    observables: tuple[int, ...]
    distinct: int
    examples: tuple[Example, ...]


@dataclass(frozen=True, repr=False)
class Change:
    """The logical error rate after a change of the noise, and by which factor it differs from the
    one before.

    Attributes:
        ler: The logical error rate.
        factor: How many times as high it is as before.
        error: The relative standard error of `factor` alone, with an allowance for shots that have
            more faults than all in the sample. That of `ler` is `rel_err`.
        kept: The share of the shots that the post-selection keeps.
        low, high: The 95 % interval of `ler`. It contains the error of `factor`, and that of the
            logical error rate before the change.
    """

    ler: float
    factor: float
    error: float
    kept: float | None = None
    low: float = 0.0
    high: float = 1.0

    @classmethod
    def of(
        cls, before: tuple[float, float, float], factor: float, error: float, kept: float | None
    ) -> Change:
        """A change of a logical error rate that is given with its 95 % interval.

        `diagnose` finds the factor with shots of its own. So the two errors are independent, and
        the squares of the errors of the logarithms add up.
        """
        value, low, high = before
        ler = value * factor
        if not (ler > 0 and error < np.inf):  # nobody knows
            return cls(ler, factor, error, kept)
        down, up = (
            math.exp(math.hypot(math.log(x), Z95 * error))
            for x in (value / low if low > 0 else math.inf, high / value)
        )
        return cls(ler, factor, error, kept, ler / down, min(ler * up, max(ler, 1.0)))

    def part(self, of: Callable[[float], float], before: float) -> Change:
        """The same for a part of a shot, such as a round: of(ler) is its logical error rate, and
        `before` is what it was.
        """
        ler, low, high = (of(min(x, 1.0)) for x in (self.ler, self.low, self.high))
        # near 1/2 the rate of a round changes faster than that of a shot
        more = of(min(self.ler * (1 + self.error), 1.0)) / ler - 1 if ler > 0 else 0.0
        return Change(ler, ler / before, max(self.error, more), self.kept, low, high)

    @property
    def rel_err(self) -> float:
        """The relative standard error of `ler`, that of the longer side of its interval."""
        if not self.low > 0:
            return math.inf
        return math.log(max(self.high / self.ler, self.ler / self.low)) / Z95

    @property
    def reliable(self) -> bool:
        """Whether the sample tells enough about noise that is so different."""
        return self.error < 0.3

    def __float__(self) -> float:
        return self.ler

    def __str__(self) -> str:
        kept = "" if self.kept is None else f", keeps {100 * self.kept:.3g} % of the shots"
        doubt = (
            ""
            if self.reliable
            else ". This change is too large for the sample: run the changed noise itself"
        )
        return (
            f"{self.ler:.3g} [{self.low:.2g}, {self.high:.2g}] (times {self.factor:.3g}, +- "
            f"{_percent(self.error)} %){kept}{doubt}"
        )

    def __repr__(self) -> str:
        return str(self)


class Report(Shown):
    """What the diagnosis of a circuit and that of a program have in common."""

    answer: Answer
    power: float
    error: float
    budget: tuple[Part, ...]
    sizes: dict[int, float]
    patterns: tuple[Pattern, ...]
    findings: tuple[str, ...]
    sample: Sample
    cores: int
    seconds: float
    smallest: tuple[tuple[Fault, ...], tuple[int, ...]] | None = None

    @property
    def acceptance(self) -> float | None:
        """The share of the shots that count, if some are discarded."""
        raise NotImplementedError

    def what_if(self, noise: Mapping[str, float] | float) -> Change:
        """The logical error rate if some kinds of noise had other strengths, from the shots that
        were already sampled and with the same decoder.

        `noise` gives factors: {"CX": 0.5, "idle": 0} means CX errors half as often, and no idle
        errors. A number is the factor for all noise.
        """
        names = [part.name for part in self.budget]
        if isinstance(noise, Mapping):
            factors = noise
        elif isinstance(noise, Real):
            factors = dict.fromkeys(names, float(noise))
        else:
            raise TypeError(
                f'the noise is a number, or factors such as {{"readout": 0.5}}, not {noise!r}'
            )
        if unknown := [name for name in factors if name not in names]:
            raise ValueError(
                f"there is no noise with the name {unknown[0]!r}: the kinds are {', '.join(names)}"
            )
        if not all(isinstance(a, Real) and 0 <= a < np.inf for a in factors.values()):
            raise ValueError("the factors for the noise must be numbers that are not negative")
        (ratio, error, kept), a = self._changed(factors), self.answer
        before = float(a.ler), float(a.low), float(a.high)
        return Change.of(before, float(ratio), float(error), None if kept is None else float(kept))

    def _changed(self, factors: Mapping[str, float]) -> tuple[float, float, float | None]:
        """The factor of the logical error rate, its relative error, and what is kept."""
        raise NotImplementedError

    def __str__(self) -> str:
        return self._text

    __repr__ = __str__

    @property
    def _text(self) -> str:
        raise NotImplementedError

    def _beginning(self) -> list[str]:
        """The first lines of the text: the logical error rate, the findings, and the budget."""
        a, width = self.answer, max(5, *(len(part.name) for part in self.budget))
        kept = self.acceptance
        some = "" if kept is None else f", and {100 * kept:.3g} % of the shots are kept"
        lines = [
            f"logical error rate {a.ler:.3g} [{a.low:.2g}, {a.high:.2g}]{some}",
            *([f"event: {a.event}"] if a.event else []),
            *(f"* {said}" for said in (*self.findings, *about_shots(a), *not_proved([a]))),
            "",
        ]
        lines += [f"{'noise':{width}}  faults/shot  share  LER if halved  if doubled"]
        for part in self.budget:
            half, twice = (self.what_if({part.name: a}) for a in (0.5, 2.0))
            lines.append(
                f"{part.name:{width}}  {part.rate:11.3g}  {_whole(part.share):3} %  {'times':>7} "
                f"{half.factor:5.2f}  {'times' if twice.reliable else 'about':>5} "
                f"{twice.factor:4.3g}"
            )
        return lines

    def _end(self) -> list[str]:
        """The last lines: the cores, and how all this was found."""
        lines = ["", "failures by their cores"]
        for p in self.patterns[:8]:
            lines.append(
                f"{100 * p.share:5.1f} %  {_mix(p.kinds)} ({p.distinct} different "
                f"{'ones' if p.distinct > 1 else 'one'})"
            )
        if len(self.patterns) > 8:
            lines.append(
                f"These 8 kinds of cores are {_part(sum(p.share for p in self.patterns[:8]))} % of "
                "the failures."
            )
        how = (
            f"{len(self.sample)} failing shots ({self.sample.method}), the cores of {self.cores} "
            f"of them, {self.seconds:.0f} s"
        )
        return [*lines, "", how]

    def _row(self, part: Part) -> dict[str, Any]:
        changes = {
            name: self.what_if({part.name: a})
            for name, a in (("removed", 0.0), ("halved", 0.5), ("doubled", 2.0))
        }
        return {
            "name": part.name,
            **_numbers(part),
            "if": {
                name: {
                    key: _short(getattr(c, key))
                    for key in ("factor", "error", "ler", "low", "high")
                }
                for name, c in changes.items()
            },
        }

    def _shared(self) -> dict[str, Any]:
        """What `to_dict` says for both."""
        a = self.answer
        patterns = []
        for p in self.patterns:
            shown = [
                {
                    "share": _short(x.share),
                    "faults": [asdict(f) for f in x.faults],
                    "detectors": [*x.detectors],
                    "observables": [*x.observables],
                }
                for x in p.examples
            ]
            patterns.append(
                {
                    "share": _short(p.share),
                    "size": p.size,
                    "kinds": p.kinds,
                    "observables": [*p.observables],
                    "distinct": p.distinct,
                    "examples": shown,
                }
            )
        return {
            "version": version(),
            "ler": {
                "value": a.ler,
                "low": a.low,
                "high": a.high,
                "method": a.method,
                "kept": self.acceptance,
                "checks": [str(c) for c in a.checks],
                "warnings": [*a.warnings],
            },
            "sample": {
                "failures": len(self.sample),
                "effective": _short(self.sample.effective),
                "method": self.sample.method,
                "cores": self.cores,
                "seconds": _short(self.seconds),
            },
            "text": self._text,
            "findings": [*self.findings],
            "power": {"value": _short(self.power), "error": _short(self.error)},
            "budget": [self._row(part) for part in self.budget],
            "sizes": {str(n): _short(x) for n, x in self.sizes.items()},
            "patterns": patterns,
        }


@dataclass(eq=False, repr=False)
class Diagnosis(Report):
    """What `diagnose` has found. Print it, `save` it as a page, or ask `what_if`.

    Attributes:
        answer: The logical error rate, as from `logical_error_rate`.
        power, error: By which power the logical error rate follows the strength of all noise
            together, and the standard error.
        budget: The kinds of noise, the one that matters most first.
        qubits, rounds, steps: The same for every qubit, every round, and every step of the rounds.
        blocks: The same for groups of qubits: those of a `Program`, or those that were given to
            `diagnose`.
        couplers: The same for pairs of qubits, such as "3-7": the noise that hits both of them
            together, which is that of the gates between them.
        sizes: Which part of the cores has so many faults.
        patterns: The kinds of failures, the most frequent first.
        smallest: The smallest logical error that was found that no detector notices: its faults,
            and the observables that it flips. None if there was no search.
        observables: For every observable, the part of the failures in which the decoder is wrong
            about it.
        findings: The most important of all this in sentences.
        selection: How the acceptance of the post-selection follows every kind of noise, d ln(kept)
            / d ln(rate).
        sample, kept: The failing shots, and with post-selection also shots that are kept.
    """

    answer: Answer
    power: float
    error: float
    budget: tuple[Part, ...]
    qubits: tuple[Part, ...]
    rounds: tuple[Part, ...]
    steps: tuple[Part, ...]
    blocks: tuple[Part, ...]
    couplers: tuple[Part, ...]
    sizes: dict[int, float]
    patterns: tuple[Pattern, ...]
    observables: tuple[float, ...]
    findings: tuple[str, ...]
    selection: dict[str, float]
    sample: Sample = field(repr=False)
    kept: Sample | None = field(repr=False)
    places: Places = field(repr=False)  # None after `load`: a file does not contain the circuit
    # [detectors, 2]: how often each of them fires, and how often in a failing shot
    detectors: np.ndarray = field(repr=False)
    cells: np.ndarray = field(repr=False)  # [qubits, rounds]: the parts of the faults in the cores
    groups: Mapping[str, list[int]] = field(repr=False, default_factory=dict)
    smallest: tuple[tuple[Fault, ...], tuple[int, ...]] | None = None
    cores: int = 0
    seconds: float = 0.0
    # What `load` has read. Then `places` is None, because the file does not contain the circuit.
    _saved: dict[str, Any] | None = field(default=None, repr=False, kw_only=True)

    @property
    def can_fail(self) -> int:
        """The number of observables that make a shot fail: all but those that discard it."""
        return sum(f"L{k}" not in self.answer.postselect for k in range(len(self.observables)))

    @property
    def acceptance(self) -> float | None:
        """The share of the shots that the post-selection keeps, if there is one."""
        return None if self.kept is None else self.answer.kept

    @cached_property
    def footprint(self) -> int | None:
        """How many qubits are in use at the same time, at most. None for an error model, which has
        no qubits.
        """
        return None if self.places.model else cost(self.places.circuit).qubits

    @cached_property
    def _mixture(self) -> tuple[Any, np.ndarray, list[str]]:
        """What every column of the table of faults consists of, by kinds, how often it happens, and
        the names of the kinds.
        """
        places = self.places
        return (
            places.share(places.kind, len(places.kinds)),
            np.bincount(places.column, places.rate, places.columns),
            places.kinds,
        )

    def _changed(self, factors: Mapping[str, float]) -> tuple[float, float, float | None]:
        share, rates, kinds = self._mixture
        factor = share @ np.array([float(factors.get(name, 1.0)) for name in kinds])
        with np.errstate(divide="ignore"):
            logs = np.log(factor)
        less = float(rates @ (factor - 1))
        ratio, error = _reweighted(self.sample, logs)
        kept = self.acceptance
        if self.kept is not None:
            stays, more = _reweighted(self.kept, logs)
            kept = None if kept is None else min(1.0, kept * stays * np.exp(-less))
            ratio, error = ratio / stays if stays else np.nan, float(np.hypot(error, more))
        else:
            ratio *= np.exp(-less)
        return ratio, error, kept

    _view, _title = "diagnosis", "Why it fails: a ScaLERQEC diagnosis"

    @cached_property
    def _text(self) -> str:
        return "\n".join([*self._beginning(), *self._end()])

    def to_dict(self) -> dict[str, Any]:
        """Everything as numbers, text, lists and dictionaries, ready for `json.dumps`.
        docs/diagnosis_reference.md says what is where.
        """
        if self._saved is not None:
            return copy.deepcopy(self._saved)
        where, a, places = self.places.positions, self.answer, self.places
        size = [
            0 if places.model else sum(role != "unused" for role in places.roles),
            len(self.detectors),
            len(self.observables),
        ]
        qubits = [
            {
                "id": int(part.name),
                "x": _short(where[int(part.name)][0]),
                "y": _short(where[int(part.name)][1]),
                "role": places.roles[int(part.name)],
                **_numbers(part),
            }
            for part in self.qubits
        ]
        cells = [
            [int(q), int(t), _short(self.cells[q, t])] for q, t in zip(*np.nonzero(self.cells))
        ]
        detectors = [
            {
                "id": i,
                "coordinates": [*map(_short, xyz)],
                "qubits": [*qs],
                "round": t,
                "rate": _short(rate),
                "in_failures": _short(there),
            }
            for i, ((xyz, qs, t), (rate, there)) in enumerate(zip(places.detectors, self.detectors))
        ]
        return {
            "format": FORMAT,
            **self._shared(),
            "experiment": {
                "event": a.event,
                "noise": a.noise,
                "decoder": a.decoder,
                "postselect": [x if isinstance(x, (int, str)) else str(x) for x in a.postselect],
                "qubits": size[0],
                "qubits_at_once": self.footprint,
                "detectors": size[1],
                "observables": size[2],
                "rounds": len(self.rounds),
                "faults_per_shot": _short(float(places.rate.sum())),
            },
            "selection": {name: _short(x) for name, x in self.selection.items()},
            "qubits": qubits,
            "links": [[*pair] for pair in places.links],
            "layers": [{"name": name, "qubits": some} for name, some in places.layers],
            "couplers": [
                {"name": part.name, "qubits": [*map(int, part.name.split("-"))], **_numbers(part)}
                for part in self.couplers
            ],
            "rounds": [{"name": part.name, **_numbers(part)} for part in self.rounds],
            "steps": [{"name": part.name, **_numbers(part)} for part in self.steps],
            "blocks": [
                {"name": part.name, "qubits": self.groups[part.name], **_numbers(part)}
                for part in self.blocks
            ],
            "cells": cells,
            "detectors": detectors,
            "observables": [_short(x) for x in self.observables],
            "smallest": None
            if self.smallest is None
            else {
                "faults": [asdict(f) for f in self.smallest[0]],
                "observables": [*self.smallest[1]],
            },
            "reweight": self._reweight(),
        }

    @classmethod
    def load(cls, file: str | os.PathLike[str]) -> Diagnosis:
        """Reads what `save` wrote into a .json file.

        The summary, the page and `to_dict` are as before. `what_if` works with the shots that are
        in the file, 2000 at most. The circuit is not there, so `places` is None, and the answer
        cannot be asked `at` another scale.

        Raises:
            ValueError: If it is another kind of file.
        """
        return cls.from_dict(opened(file, "saved diagnosis", FORMAT))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Diagnosis:
        """The diagnosis from what `to_dict` returned."""
        about, again = data["experiment"], data["reweight"]

        def shots(x: Mapping[str, Any]) -> Sample:
            counts = np.array([*map(len, x["faults"])])
            return Sample(
                np.concatenate(x["faults"]).astype(np.int64),
                counts,
                None,
                np.full(len(counts), 1 / len(counts)),
                np.array(x["family"]),
                data["sample"]["method"],
            )

        cells = np.zeros((max((x["id"] for x in data["qubits"]), default=0) + 1, about["rounds"]))
        for q, t, x in data["cells"]:
            cells[q, t] = x
        smallest = data["smallest"]
        found = cls(
            **_common(data),
            qubits=_parts(data["qubits"], "id"),
            rounds=_parts(data["rounds"]),
            steps=_parts(data["steps"]),
            blocks=_parts(data["blocks"]),
            couplers=_parts(data["couplers"]),
            groups={x["name"]: x["qubits"] for x in data["blocks"]},
            observables=tuple(data["observables"]),
            selection=data["selection"],
            sample=shots(again["failing"]),
            kept=None if again["kept"] is None else shots(again["kept"]),
            places=None,  # type: ignore[arg-type]
            detectors=np.array([(x["rate"], x["in_failures"]) for x in data["detectors"]], float),
            cells=cells,
            smallest=None
            if smallest is None
            else (tuple(map(_fault, smallest["faults"])), tuple(smallest["observables"])),
            _saved=data,
        )
        # what these properties would compute from all shots, and read from `places`
        vars(found)["_text"] = data["text"]
        vars(found)["footprint"] = about["qubits_at_once"]
        vars(found)["_mixture"] = (
            np.array(again["mixtures"], float),
            np.array(again["rates"], float),
            again["kinds"],
        )
        return found

    def _reweight(self) -> dict[str, Any]:
        """What `what_if` needs, for the sliders of the page: which mixture of the kinds of noise
        every fault of the shots stands for.
        """
        share = self.places.share(self.places.kind, len(self.places.kinds)).toarray().round(3)
        mixtures, which = np.unique(share, axis=0, return_inverse=True)
        which = which.ravel()
        rates = np.bincount(which[self.places.column], self.places.rate, len(mixtures))

        def shots(sample: Sample) -> dict[str, Any]:
            chosen = _spread(sample.weights, min(SHOTS, len(sample)), 0.5)
            return {
                "family": sample.family[chosen].tolist(),
                "faults": [np.sort(which[sample.events[sample.shot(i)]]).tolist() for i in chosen],
            }

        return {
            "kinds": self.places.kinds,
            "mixtures": mixtures.round(3).tolist(),
            "rates": [_short(r) for r in rates],
            "failing": shots(self.sample),
            "kept": None if self.kept is None else shots(self.kept),
        }


def _common(data: Mapping[str, Any]) -> dict[str, Any]:
    """The attributes that every diagnosis has, from what `to_dict` returned."""
    ler, about = data["ler"], data["experiment"]
    kept = ler["kept"]
    answer = Answer(
        ler["value"],
        ler["low"],
        ler["high"],
        ler["method"],
        std_err=(ler["high"] - ler["low"]) / (2 * Z95),
        warnings=tuple(ler["warnings"]),
        details={} if kept is None else {"kept": Share(kept, kept, kept)},
        noise=about["noise"],
        decoder=about["decoder"],
        postselect=tuple(about["postselect"]),
        event=about.get("event", ""),
    )
    patterns = tuple(
        Pattern(
            x["share"],
            x["size"],
            x["kinds"],
            tuple(x["observables"]),
            x["distinct"],
            tuple(
                Example(
                    tuple(map(_fault, one["faults"])),
                    tuple(one["detectors"]),
                    tuple(one["observables"]),
                    one["share"],
                )
                for one in x["examples"]
            ),
        )
        for x in data["patterns"]
    )
    return {
        "answer": answer,
        "power": data["power"]["value"],
        "error": data["power"]["error"],
        "budget": _parts(data["budget"]),
        "sizes": {int(n): x for n, x in data["sizes"].items()},
        "patterns": patterns,
        "findings": tuple(data["findings"]),
        "cores": data["sample"]["cores"],
        "seconds": data["sample"]["seconds"],
    }


def _parts(rows: Iterable[Mapping[str, Any]], name: str = "name") -> tuple[Part, ...]:
    numbers = "rate", "power", "error", "share", "in_cores"
    return tuple(
        Part(str(x[name]), *(np.nan if x[k] is None else x[k] for k in numbers)) for x in rows
    )


def _fault(x: Mapping[str, Any]) -> Fault:
    return Fault(**{**x, "qubits": tuple(x["qubits"])})


def diagnose(
    source: Any,
    p: float | None = None,
    *,
    noise: Any = None,
    decoder: Any = None,
    postselect: Iterable[int | str] = (),
    blocks: Mapping[str, Iterable[int]] | None = None,
    seconds: float = 60.0,
    workers: int = 1,
    seed: int = 0,
    answer: Answer | None = None,
    **options: Any,
) -> Diagnosis | ProgramDiagnosis:
    """Finds out why a circuit with a decoder fails, or a program with decisions.

    Args:
        source, p, noise, decoder, postselect, workers, options: What to look at, as for
            `logical_error_rate`, also with ``unproved=True``.
        blocks: Names for groups of qubits, such as {"left": range(17)}: the report then says how
            much each of them matters. A `Program` brings its own.
        seconds: The time for all of it, about: a third for the logical error rate, a third for
            failing shots, a third for their cores.
        seed: Starts the random numbers.
        answer: The logical error rate, if it is known already. `Answer.diagnose` does the same.

    A program made with `dynamic` gets a `ProgramDiagnosis`.
    """
    if not (isinstance(seconds, Real) and 0 < seconds < np.inf):
        raise ValueError(f"seconds must be a positive number, not {seconds!r}")
    e = experiment(
        source, p, noise=noise, decoder=decoder, postselect=postselect, workers=workers, **options
    )
    _doubtful(getattr(e, "noise", ""))
    groups = (
        source.parts
        if blocks is None and isinstance(source, Program)
        else {str(name): [*map(int, some)] for name, some in (blocks or {}).items()}
    )
    # a program with decisions has a report of its own
    own = getattr(e, "examine", None)
    try:
        if own and blocks is not None:
            raise ValueError(
                "blocks are for circuits: the report of a program has every line and qubit"
            )
        if not (e.cancels or own):
            raise ValueError(
                "a diagnosis needs a circuit that Stim can read: leakage and rotations such as T "
                "are not supported yet"
            )
        start = time.perf_counter()
        if answer is None:
            answer = logical_error_rate(e, seconds=seconds / 3, rel_err=0.03, seed=seed)
        if not answer.ler > 0:
            raise ValueError(
                "no failure is known, so there is nothing to explain: give more seconds, or look "
                "at stronger noise"
            )
        # worker processes may have needed much of it to start
        left = max(0.6 * seconds, seconds - (time.perf_counter() - start))
        return own(answer, left, seed) if own else examine(e, answer, left, seed, groups)
    finally:
        if e is not source:
            e.close()


def _failing(e: Experiment, seconds: float, seed: int) -> Sample:
    """The failing shots that a diagnosis is about."""
    try:
        return failing_shots(e, size=FAILURES, seconds=seconds, seed=seed)
    except TooLittleTime as error:
        raise TooLittleTime(
            "a diagnosis",
            3 * error.seconds,
            f"stronger noise, because {error.what.partition('(')[2].rstrip(')')} shots so far",
        ) from None


def examine(
    e: Experiment,
    answer: Answer,
    seconds: float,
    seed: int = 0,
    groups: Mapping[str, list[int]] | None = None,
) -> Diagnosis:
    """The diagnosis of an experiment whose logical error rate is known."""
    start, rng = time.perf_counter(), np.random.default_rng([seed, 0xD1A6])
    places = Places(e)
    sample = _failing(e, 0.5 * seconds, seed)
    kept = (
        kept_shots(e, size=FAILURES, seconds=0.1 * seconds, seed=seed + 1) if e.postselect else None
    )
    cores = _cores(e, sample, max(0.1 * seconds, seconds - (time.perf_counter() - start)), rng)

    def parts(names: list[str], share: Any) -> tuple[Part, ...]:
        """What the sample says about parts of the noise. share[c, k] is the part of the faults of
        column c that belongs to the k-th one.
        """
        rate = e.rates @ share
        power, error = sample.faults(share)
        there, more = (rate, 0.0) if kept is None else kept.faults(share)
        inside, _ = cores.faults(share)
        return tuple(
            Part(n, *map(float, x))
            for n, *x in zip(
                names,
                rate,
                power - there,
                np.hypot(error, more),
                (power - there) / whole,
                inside / cores.counts.mean(),
            )
        )

    whole = 1.0  # the power of all noise
    whole = (
        every := parts(["all"], places.share(np.zeros(len(places.rate), np.int64), 1))[0]
    ).power
    budget = parts(places.kinds, places.share(places.kind, len(places.kinds)))
    used = [q for q, role in enumerate(places.roles) if role != "unused"]
    qubits = parts([str(q) for q in used], places.by_qubit[:, used])
    groups, count = groups or {}, int(places.rounds.max()) + 1
    if any(not 0 <= q < places.number for some in groups.values() for q in some):
        raise ValueError(
            f"blocks names a qubit that does not exist: the circuit has {places.number} of them"
        )
    member = sparse.csr_array(
        (
            np.ones(sum(map(len, groups.values()))),
            (
                [q for some in groups.values() for q in some],
                np.repeat(np.arange(len(groups)), [*map(len, groups.values())]),
            ),
        ),
        (places.number, len(groups)),
    )
    names, step = _steps(places)
    inside, _ = cores.faults(places.by_cell(places.round, count))
    selection = (
        {}
        if kept is None
        else dict(
            zip(
                places.kinds,
                (
                    kept.faults(places.share(places.kind, len(places.kinds)))[0]
                    - e.rates @ places.share(places.kind, len(places.kinds))
                ).tolist(),
            )
        )
    )
    couples, which = places.pairs
    d = Diagnosis(
        answer=answer,
        power=every.power,
        error=every.error,
        budget=tuple(sorted(budget, key=lambda part: -part.power)),
        qubits=qubits,
        rounds=parts([str(t) for t in range(count)], places.share(places.round, count)),
        steps=parts(names, places.share(step, len(names))),
        blocks=tuple(
            sorted(parts([*groups], places.by_qubit @ member), key=lambda part: -part.power)
        )
        if groups
        else (),
        couplers=()
        if places.model or not couples
        else parts(
            [f"{a}-{b}" for a, b in couples],
            places.share(which, len(couples) + 1)[:, : len(couples)],
        ),
        groups=groups,
        sizes={int(n): float(x) for n, x in enumerate(np.bincount(cores.counts) / len(cores)) if x},
        patterns=_patterns(e, places, cores, rng),
        observables=tuple(_wrong(e, sample).tolist()),
        findings=(),
        selection=selection,
        sample=sample,
        kept=kept,
        places=places,
        detectors=_firing(places, sample, rng),
        cells=inside.reshape(places.number, count) / inside.sum(),
        smallest=_smallest(places, answer),
        cores=len(cores),
    )
    d.findings = tuple(_findings(d))
    d.seconds = time.perf_counter() - start
    return d


def _reweighted(sample: Sample, logs: np.ndarray) -> tuple[float, float]:
    """The mean over the shots of the product of the factors of their faults, and its relative
    standard error.

    For much stronger noise, the shots that would matter most have more faults than any in the
    sample. Their scatter does not show this, but the largest products do: `next_one` tells from
    their tail how large the next one could be, and the error allows for it.
    """
    total = np.zeros(len(sample))
    np.add.at(total, sample.rows, logs[sample.events])
    values = np.exp(total)
    if np.ptp(values) <= 1e-9 * values[0]:
        return float(values[0]), 0.0
    mean, error = sample.mean(values)
    if not mean[0] > 0:
        return float(mean[0]), np.inf
    return float(mean[0]), float(np.hypot(error[0], _next(sample.weights * values)) / mean[0])


def _next(values: np.ndarray) -> float:
    """How large one more of these values could be."""
    return next_one(np.partition(values, -min(len(values), 1000))[-1000:], len(values))[0]


def _spread(weights: np.ndarray, size: int, start: float) -> np.ndarray:
    """So many numbers of shots, each in proportion to its weight."""
    ends = np.cumsum(weights)
    return np.minimum(
        np.searchsorted(ends / ends[-1], (start + np.arange(size)) / size), len(weights) - 1
    )


def _cores(e: Experiment, sample: Sample, seconds: float, rng: np.random.Generator) -> Sample:
    """The cores of some of the failing shots."""
    chosen, pace = (
        rng.permutation(_spread(sample.weights, min(CORES, len(sample)), rng.random())),
        0.0,
    )

    def jobs() -> Iterator[tuple]:
        at, step = 0, 20
        while at < len(chosen):
            some = chosen[at : at + step]
            lists = np.full((len(some), int(sample.counts[some].max())), -1, np.int64)
            for row, i in zip(lists, some):
                row[: sample.counts[i]] = sample.events[sample.shot(i)]
            yield (
                lists,
                None if sample.seeds is None else sample.seeds[some],
                int(rng.integers(2**63)),
            )
            at += len(some)
            step = int(np.clip(0.1 * seconds / pace if pace else step, 1, 500))

    start, found, done = time.perf_counter(), [], 0
    for part in e.map(_shrink, jobs(), start + seconds):
        found.append(part)
        done += len(part[1])
        pace = (time.perf_counter() - start) * e.workers / done
    events, counts = (np.concatenate(x) for x in zip(*found))
    seeds = None if sample.seeds is None else sample.seeds[chosen[:done]]
    return Sample(
        events.astype(np.uint32),
        counts.astype(np.uint32),
        seeds,
        np.full(done, 1 / done),
        np.arange(done) * min(done, 32) // done,
        sample.method,
    )


def _shrink(
    e: Experiment, lists: np.ndarray, seeds: np.ndarray | None, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """The faults that remain if as many as possible are taken away such that every shot still
    fails, and their numbers. At the end, none of them can be spared alone.

    First larger groups of faults go, chosen by chance, and then single ones until nothing changes
    any more.
    """
    alive, rng = lists >= 0, np.random.default_rng(seed)

    def still(trial: np.ndarray, shots: np.ndarray) -> np.ndarray:
        return e.fails(
            lists[shots][trial].astype(np.uint32),
            trial.sum(axis=1).astype(np.uint32),
            None if seeds is None else seeds[shots],
        )

    size = max(1, 2 ** int(np.log2(max(1, lists.shape[1] // 4))))
    while True:
        # the remaining faults of every shot in random order, then the others
        order = np.argsort(np.where(alive, rng.random(lists.shape), 2.0), axis=1)
        left, changed = alive.sum(axis=1), False
        for at in range(0, int(np.max(left, initial=0)), size):
            shots = np.flatnonzero(left > at)
            trial = alive[shots].copy()
            np.put_along_axis(trial, order[shots, at : at + size], False, axis=1)
            good = still(trial, shots)
            alive[shots[good]] = trial[good]
            changed |= bool(good.any())
        if size == 1 and not changed:
            return lists[alive], alive.sum(axis=1)
        size = max(1, size // 2)


def _wrong(e: Experiment, sample: Sample) -> np.ndarray:
    """In which part of the shots the decoder is wrong about every observable."""
    wrong = np.zeros(e.model.num_observables)
    for a in range(0, len(sample), 1000):
        b = min(a + 1000, len(sample))
        rows = e._render(
            sample.events[sample.ends[a] : sample.ends[b]],
            sample.counts[a:b].astype(np.uint32),
            None if sample.seeds is None else sample.seeds[a:b],
        )
        wrong += sample.weights[a:b] @ np.unpackbits(
            e.decoder.mistakes(*e._split(rows)), axis=1, count=len(wrong), bitorder="little"
        )
    return wrong


def _firing(places: Places, sample: Sample, rng: np.random.Generator) -> np.ndarray:
    """How often every detector fires, and how often in the shots of the sample: [detectors, 2].

    It fires if an odd number of its faults happens.
    """
    detectors, odd = len(places.unseen), lambda rate: -np.expm1(-2 * rate) / 2
    faults = sparse.csr_array(
        (np.ones(len(sample.events), np.int64), places.origin(sample.events, rng), sample.ends),
        (len(sample), len(places.rate)),
    )
    flips = (faults @ places.flips).tocoo()
    fired = np.bincount(
        flips.col, sample.weights[flips.row] * (flips.data % 2), places.flips.shape[1]
    )[:detectors]
    more = odd(places.unseen)
    found = np.stack(
        [
            odd(places.unseen + (places.rate @ places.flips)[:detectors]),
            fired * (1 - more) + (1 - fired) * more,
        ],
        axis=1,
    )
    found[places.coins] = 0.5
    return found


def _steps(places: Places) -> tuple[list[str], np.ndarray]:
    """The steps of a round, with a number and what happens in them, and the step of every origin.

    The steps of the first and the last round that the others do not have, such as a readout of all
    data qubits, have names of their own.
    """
    rounds = places.rounds
    first = np.searchsorted(rounds, np.arange(rounds.max() + 1))
    length = np.diff(np.append(first, len(rounds)))
    usual = int(np.median(length[1:-1])) if len(length) > 2 else int(length.min())
    at = np.arange(len(rounds)) - first[rounds]
    before = length[0] - usual  # the first round may begin with a preparation
    at[rounds == 0] -= max(0, before) if len(length) > 1 else 0
    label = np.where(at < 0, -1, np.where(at >= usual, usual, at))
    present = np.unique(label)
    names = []
    for s in present.tolist():
        what = Counter(places.steps[t] for t in np.flatnonzero(label == s)).most_common(1)[0][0]
        names.append(
            "before the first round"
            if s < 0
            else "after the last round"
            if s == usual
            else f"{s + 1}: {what}"
        )
    return names, np.searchsorted(present, label)[places.tick]


def _patterns(
    e: Experiment, places: Places, cores: Sample, rng: np.random.Generator
) -> tuple[Pattern, ...]:
    origins = places.origin(cores.events, rng)
    rows = e._render(cores.events, cores.counts, cores.seeds)
    det, obs = e._split(rows)
    wrong = np.unpackbits(
        e.decoder.mistakes(det, obs), axis=1, count=e.model.num_observables, bitorder="little"
    )
    groups: dict[tuple, dict[tuple, list[int]]] = defaultdict(lambda: defaultdict(list))
    for i in range(len(cores)):
        count = Counter(places.kinds[k] for k in places.kind[origins[cores.shot(i)]])
        groups[tuple(sorted(count.items(), key=lambda x: (-x[1], x[0])))][
            tuple(sorted(cores.events[cores.shot(i)].tolist()))
        ].append(i)
    found = []
    for kinds, same in groups.items():
        shown = []
        for shots in sorted(same.values(), key=len, reverse=True)[:EXAMPLES]:
            mine = origins[cores.shot(shots[0])]
            shown.append(
                Example(
                    tuple(
                        sorted(map(places.fault, mine.tolist()), key=lambda f: (f.tick, f.qubits))
                    ),
                    tuple(
                        np.flatnonzero(
                            places.flips[mine].sum(axis=0)[: e.model.num_detectors] % 2
                        ).tolist()
                    ),
                    tuple(np.flatnonzero(wrong[shots[0]]).tolist()),
                    len(shots) / len(cores),
                )
            )
        members = [i for shots in same.values() for i in shots]
        found.append(
            Pattern(
                len(members) / len(cores),
                sum(n for _, n in kinds),
                dict(kinds),
                tuple(np.flatnonzero(wrong[members].any(axis=0)).tolist()),
                len(same),
                tuple(shown),
            )
        )
    return tuple(sorted(found, key=lambda x: -x.share)[:PATTERNS])


def _usual(d: Report, what: str = "circuit with this decoder") -> list[str]:
    """The findings about the faults and the kinds of noise."""
    said, sizes = [], d.sizes
    if d.sample.effective < 100:
        said.append(
            f"The sample is small: the {len(d.sample)} failing shots are worth "
            f"{d.sample.effective:.0f} independent ones. So all numbers here are rough: give more "
            "seconds."
        )
    smallest = min(sizes)
    typical = max(sizes, key=lambda n: sizes[n])
    needs = (
        f"{_part(sizes[smallest])} % of the failures need only {smallest} "
        f"fault{'s' * (smallest > 1)}"
        + ("" if typical == smallest else f", most often there are {typical}")
    )
    said.append(
        f"The logical error rate grows like the power {d.power:.2f} of the noise (+- "
        f"{d.error:.1g}). {needs[0].upper()}{needs[1:]}.{_possible(d, smallest)}"
    )
    if smallest == 1 and (single := [p for p in d.patterns if p.size == 1]):
        worst = "; ".join(str(p.examples[0].faults[0]) for p in single[:3])
        said.append(
            f"One fault alone can cause a logical error, so the {what} is not "
            f"fault-tolerant. For example: {worst}."
        )
    top = d.budget[0]
    if len(d.budget) > 1:
        half = d.what_if({top.name: 0.5})
        said.append(
            f"{top.name} matters most, with {100 * top.share:.0f} % of the error budget: half as "
            f"much of it would multiply the logical error rate by {half.factor:.2f}."
        )
        cheap = max(
            d.budget,
            key=lambda part: part.power / part.rate if part.rate and part.share > 0.03 else 0,
        )
        if cheap.name != top.name:
            said.append(
                f"Fault by fault, {cheap.name} does the most harm: "
                f"{cheap.power / cheap.rate / (d.power / sum(p.rate for p in d.budget)):.1f} times "
                "as much as an average fault."
            )
    return said


def _findings(d: Diagnosis) -> list[str]:
    """What a colleague would say after a look at all of it."""
    said = _usual(d)
    if len(d.blocks) > 1:
        said.append(
            "Among the blocks, most of the error budget belongs to "
            + ", ".join(
                f"{part.name} ({100 * part.share:.0f} %)"
                for part in d.blocks[:3]
                if part.share > 0.05
            )
            + "."
        )
    said += _ends([part.share for part in d.rounds]) + _moments(d) + _hot(d) + _coupled(d)
    left = [k for k in range(len(d.observables)) if f"L{k}" not in d.answer.postselect]
    order = sorted(left, key=lambda k: -d.observables[k])
    if len(left) > 1 and d.observables[order[0]] > 2 * d.observables[order[-1]]:
        said.append(
            f"The observables are not equal: the decoder is wrong about L{order[0]} in "
            f"{100 * d.observables[order[0]]:.0f} % of the failures, and about L{order[-1]} in "
            f"{100 * d.observables[order[-1]]:.0f} %."
        )
    if d.selection and (kept := d.acceptance) is not None:
        worst_name = min(d.selection, key=lambda name: d.selection[name])
        said.append(
            f"The post-selection keeps {100 * kept:.3g} % of the shots. {worst_name} causes "
            f"{100 * d.selection[worst_name] / sum(d.selection.values()):.0f} % of the losses."
        )
    return said


def _smallest(places: Places, answer: Answer) -> tuple[tuple[Fault, ...], tuple[int, ...]] | None:
    """The smallest logical error that no detector notices, if the search is quick and the
    post-selection keeps this shot.
    """
    found = None if places.model or len(places.rate) > 200_000 else places.undetected()
    return None if found is None or any(f"L{k}" in answer.postselect for k in found[1]) else found


def _possible(d: Report, smallest: int) -> str:
    """Whether another decoder could correct so few faults.

    If D faults are a logical error that no detector notices, D / 2 of them can mislead every
    decoder.
    """
    if d.answer.postselect or d.smallest is None:
        return ""
    found = len(d.smallest[0])
    enough = (found + 1) // 2
    if smallest < enough:
        return (
            f" The smallest logical error that was found has {found} faults, so another decoder "
            f"might correct {smallest} fault{'s' * (smallest > 1)}."
        )
    return (
        f" {found} fault{'s' * (found > 1)} can be a logical error that no detector notices, so no "
        f"decoder can {f'always correct {enough}' if found > 1 else 'correct it'}."
    )


def _ends(shares: Sequence[float]) -> list[str]:
    """A sentence about the first and the last round, if they are not like the others."""
    if len(shares) < 5:
        return []
    usual = float(np.median(shares[1:-1]))
    ends = [
        (name, x) for name, x in (("first", shares[0]), ("last", shares[-1])) if x > 2.5 * usual
    ]
    if not ends or sum(x for _, x in ends) < 0.3:
        return []
    which = " and ".join(f"the {name} round has {100 * x:.0f} %" for name, x in ends)
    return [
        f"{which[0].upper()}{which[1:]} of the error budget, and one in the middle "
        f"{100 * usual:.0f} %: much of this is the end of the experiment, not the memory. More "
        "rounds show the memory."
    ]


def _clear(
    d: Diagnosis, parts: Sequence[Part], times: float, average: float = 0.0
) -> list[tuple[float, Part]]:
    """The parts that matter so many times as much as the median of these ones and as this average,
    beyond any chance, and how many times the median it is. A part of a large circuit that matters more
    than others, but hardly at all, is left out.

    The standard error of a power comes from the differences between families of shots. For a part
    that is in few failing shots it can be too small by chance. So it is taken to be at least that of
    a count: a part with m faults in a failing shot has the error (m / n)^0.5 from n independent
    shots.
    """
    if len(parts) < 3:
        return []
    usual, shots = float(np.median([part.power for part in parts])), d.sample.effective
    found = []
    for part in parts:
        there = max(0.0, part.power + part.rate)
        error = max(part.error, (there / shots) ** 0.5)
        if (
            there * shots >= SEEN
            and part.share >= WORTH
            and usual > 0
            and part.power > times * max(usual, average)
            and part.power - SURE * error > usual
        ):
            found.append((part.power / usual, part))
    return sorted(found, key=lambda x: -x[1].power)


def _moments(d: Diagnosis) -> list[str]:
    """Sentences about a round in the middle, and about a step of the rounds, that matters clearly
    more than others like it. The rounds of a program differ anyway.
    """
    said = []
    rounds = d.rounds[1:-1]
    if not d.groups and (found := _clear(d, rounds, MOMENT)):
        worst = found[0][1]
        usual = float(np.median([part.share for part in rounds]))
        said.append(
            f"Round {worst.name} has {_part(worst.share)} % of the error budget, and others in the "
            f"middle about {_part(usual)} %: look at what happens there."
        )
    alike: dict[str, list[Part]] = defaultdict(list)
    for part in d.steps:
        _, colon, what = part.name.partition(": ")
        if colon:
            gates = [x for x in what.split(" and ") if x not in ("readout", "reset", "idle")]
            alike[gates[0] if gates else what].append(part)
    steps = [(x, what) for what, some in alike.items() for _, x in _clear(d, some, MOMENT)]
    if steps:
        worst, what = max(steps, key=lambda x: x[0].power)
        usual = float(np.median([part.share for part in alike[what]]))
        said.append(
            f"Step {worst.name.partition(':')[0]} of the rounds has {_part(worst.share)} % of the "
            f"error budget, and other steps with {what} about {_part(usual)} %: look at the noise "
            "in this step, and at the order of the gates."
        )
    return said


def _hot(d: Diagnosis) -> list[str]:
    """Qubits that matter clearly more than others with the same role in the same block."""
    groups, home, mean = defaultdict(list), _home(d), _mean(d.qubits)
    for part in d.qubits:
        q = int(part.name)
        groups[d.places.roles[q], home.get(q)].append(part)
    hot = [(*x, role) for (role, _), parts in groups.items() for x in _clear(d, parts, QUBIT, mean)]
    if not hot:
        return []
    hot.sort(key=lambda x: -x[1].power)
    ratio, part, role = hot[0]
    what = "detectors" if d.places.model else "qubits"
    return [
        f"Some {what} matter more than others of their kind: {_names(x for _, x, _ in hot)}. "
        f"{what[:-1].capitalize()} {part.name}{'' if d.places.model else f' ({role})'} has "
        f"{_times(ratio)} the usual influence."
    ]


def _coupled(d: Diagnosis) -> list[str]:
    """Pairs of qubits with gates that matter clearly more than the others in the same block."""
    groups, home, mean = defaultdict(list), _home(d), _mean(d.couplers)
    for part in d.couplers:
        groups[tuple(home.get(int(q)) for q in part.name.split("-"))].append(part)
    hot = [x for parts in groups.values() for x in _clear(d, parts, PAIR, mean)]
    if not hot:
        return []
    ratio, part = max(hot, key=lambda x: x[1].power)
    return [
        f"Some pairs of qubits matter more than others: {_names(x for _, x in hot)}. The noise on "
        f"{part.name} together has {_times(ratio)} the usual influence."
    ]


def _home(d: Diagnosis) -> dict[int, str]:
    """The block of every qubit that is in one. A block can matter more than another as a whole."""
    return {q: name for name, some in d.groups.items() for q in some}


def _mean(parts: Sequence[Part]) -> float:
    return sum(part.power for part in parts) / max(1, len(parts))


def _names(parts: Iterable[Part]) -> str:
    names = [part.name for part in parts]
    return ", ".join(names[:6]) + (f" and {len(names) - 6} more" if len(names) > 6 else "")


def _times(ratio: float) -> str:
    return f"{ratio:.1f} times" if ratio < 20 else "far more than"


def _mix(kinds: Mapping[str, int]) -> str:
    return " + ".join(f"{n} x {name}" if n > 1 else name for name, n in kinds.items())


def _part(x: float) -> str:
    """A part of a whole in percent, without a false 100 and with one digit below 1 %."""
    if 0.995 <= x < 1 - 1e-9:
        return "more than 99"
    return f"{100 * x:.0f}" if x >= 0.0095 else f"{100 * x:.1g}"


def _whole(x: float) -> int:
    """The same as a whole number."""
    return round(100 * x) if np.isfinite(x) else 0


def _percent(x: float) -> str:
    """An error in percent, with one digit, or as a whole number from 10 % on."""
    return f"{100 * x:.1g}" if x < 0.095 else f"{100 * x:.0f}"


def _numbers(part: Part) -> dict[str, float | None]:
    return {name: _short(value) for name, value in asdict(part).items() if name != "name"}


def _short(x: float | None) -> float | None:
    """Four digits are enough for a picture."""
    return None if x is None or not np.isfinite(x) else float(f"{x:.4g}")
