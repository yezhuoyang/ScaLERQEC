"""Why does a program with decisions fail?

`scalerqec.diagnose` returns a `ProgramDiagnosis` for a program. It has the same idea as for a circuit:
a sample of failing shots with all their faults, and their cores. Two things are new.

**A shot passes only some of the faults that the program has.** So the error budget compares what has
happened in a shot with what could happen on its own path:

    d ln(LER) / d ln(r_k) = E[N_k - R_k | the shot fails] - E[N_k - R_k | the shot counts],

where N_k is the number of faults of the kind k in the shot, and R_k is the sum of their rates on its
path. The same holds for the noise of a line of the program, or of a qubit. docs/dynamic.md has the
proof. The second term is 0 if no shot is discarded.

**The program decides.** So the report also says which answers and which paths the failing shots have
more often than others, and how these shots end.
"""

from __future__ import annotations

import copy
import inspect
import itertools
import linecache
import os
import re
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property, reduce
from operator import xor
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import numpy as np
import stim
from scipy import sparse
from scipy.special import xlogy

from .. import _engine
from ..diagnosis import (
    EXAMPLES,
    PATTERNS,
    SHOTS,
    Example,
    Part,
    Pattern,
    Report,
    _common,
    _cores,
    _failing,
    _next,
    _numbers,
    _part,
    _parts,
    _short,
    _spread,
    _usual,
    _whole,
)
from ..pages import opened
from ..places import Fault, Places
from ..rare.failures import Sample
from .experiment import NONE, ProgramExperiment, random_seeds
from .fast import CODES, LIMIT, WRONG, Sampler
from .inside import Verdict
from .paths import Judge
from .program import Where

if TYPE_CHECKING:
    from ..auto import Answer
    from .reading import Node

FORMAT = "scalerqec program diagnosis 1"
ORDINARY = 1 << 18  # shots that show what usually happens, at most
STEPS = 20_000_000  # and so many pieces on all their paths
WAYS = 12  # paths in the report
TURNS = 12  # so often a decision can say yes in a shot until the report counts no further
OFTEN, MUCH = (
    2.0,
    0.1,
)  # a decision is in the findings if failures are so many times as frequent after
# a yes, and if so many of them have one
CLOSE = 0.1  # the logical error rate of a part of the shots is told if this part is known so well
AT_THE_END = "an observable is wrong at the end"
NOWHERE = "every answer was right"
CELL = re.compile(r"[\\/]ipykernel_\d+[\\/]\d+\.py$")  # where the text of a cell in a notebook is

__all__ = ["Decision", "ProgramDiagnosis", "Way"]


@dataclass(frozen=True)
class Decision:
    """A line of the program that asks for the value of results.

    The pairs are for all shots that count, and for the failing ones.

    Attributes:
        name: The number of the line.
        text: The line.
        asked: How often it is asked in a shot, on average.
        yes: How often the answer is 1.
        some: Which part of the shots gets a 1 there at least once. If too few ordinary shots do (then
            `ler` is nan), the first number may be too small.
        turns: Which part of the shots gets 0, 1, 2, ... times a 1. The last pair is for all larger
            numbers.
        ler: The logical error rate of the shots that get a 1 there, or nan if too few ordinary shots
            do.
    """

    name: str
    text: str
    asked: tuple[float, float]
    yes: tuple[float, float]
    some: tuple[float, float]
    turns: tuple[tuple[float, float], ...]
    ler: float


@dataclass(frozen=True)
class Way:
    """A path through the program: the answers that a shot has got.

    Attributes:
        answers: The number of the line and the answer, for each question.
        share: The part of all shots that count, and of the failing ones.
        ler: The logical error rate of the shots on this path, or nan if too few ordinary shots take
            it.
    """

    answers: tuple[tuple[str, int], ...]
    share: tuple[float, float]
    ler: float


@dataclass(eq=False, repr=False)
class ProgramDiagnosis(Report):
    """What `diagnose` has found about a program. Print it, `save` it as a page, or ask `what_if`.

    Attributes:
        answer: The logical error rate, as from `logical_error_rate`.
        power, error: By which power the logical error rate follows the strength of all noise
            together, and the standard error.
        budget: The kinds of noise, the one that matters most first.
        lines: The same for every line of the program that runs a noisy circuit.
        qubits: The same for every qubit.
        decisions: What the program asks, and which answers failing shots get.
        ways: The paths of the failing shots, the most frequent first.
        paths: How many different paths were seen among the ordinary shots, and among the failing ones.
        shots: How many ordinary shots that count were looked at.
        ends: How failing shots end: which part of them has a wrong observable at the end, and which
            parts have ended before it, with the line of the program.
        mistakes: If the program asks a decoder: for each line that does, in which part of the failing
            shots the answer was wrong, and at last the part in which every answer was right.
        sizes: Which part of the cores has so many faults.
        patterns: The kinds of failures, the most frequent first.
        source: The program: for every file its name, and lines with their numbers.
        selection: How the share of the shots that count follows every kind of noise, d ln(kept) / d
            ln(rate), if some are discarded.
        findings: The most important of all this in sentences.
        sample: The failing shots.
    """

    answer: Answer
    power: float
    error: float
    budget: tuple[Part, ...]
    lines: tuple[Part, ...]
    qubits: tuple[Part, ...]
    decisions: tuple[Decision, ...]
    ways: tuple[Way, ...]
    paths: tuple[int, int]
    shots: int
    ends: dict[str, float]
    mistakes: dict[str, float]
    sizes: dict[int, float]
    patterns: tuple[Pattern, ...]
    source: tuple[tuple[str, dict[int, str]], ...]
    selection: dict[str, float]
    # what `what_if` needs: failing shots, and those that count if some are discarded
    failing: Weighted = field(repr=False)
    counted: Weighted | None = field(repr=False)
    findings: tuple[str, ...] = ()
    cores: int = 0
    seconds: float = 0.0
    sample: Sample = field(default=None, repr=False)  # type: ignore[assignment]  # None after `load`
    _saved: dict[str, Any] | None = field(default=None, repr=False, kw_only=True)

    _view: ClassVar[str] = "program"
    _title: ClassVar[str] = "Why the program fails: a ScaLERQEC diagnosis"

    @property
    def acceptance(self) -> float | None:
        """The share of the shots that count, if the program discards some."""
        return None if self.counted is None or self.answer.kept is None else float(self.answer.kept)

    def _changed(self, factors: Mapping[str, float]) -> tuple[float, float, float | None]:
        each = np.array([float(factors.get(part.name, 1.0)) for part in self.budget])
        (ratio, error), kept = self.failing.mean(each), self.acceptance
        if self.counted is not None:
            stays, more = self.counted.mean(each)
            kept = None if kept is None else min(1.0, kept * stays)
            ratio, error = ratio / stays if stays else np.nan, float(np.hypot(error, more))
        return ratio, error, kept

    @cached_property
    def _text(self) -> str:
        texts = _texts(self.source)
        names = [*(part.name for part in self.lines), *(d.name for d in self.decisions)]
        width = max(4, *map(len, names))
        out = [*self._beginning(), "", f"{'line':>{width}}  share of the budget"]
        for part in sorted(self.lines, key=lambda part: -part.power)[:8]:
            text = _cut(texts(part.name), 70)
            out.append(f"{part.name:>{width}}  {_whole(part.share):3} %  {text}".rstrip())
        if self.decisions:
            out += ["", f"{'line':>{width}}  true in all shots  in failing ones  LER then"]
            for d in self.decisions[:12]:
                ler = "" if (unknown := np.isnan(d.ler)) else f"{d.ler:.2g}"
                # if at most one of the shots is there, the true average is hardly more than five
                few = unknown and d.some[0] * self.shots < 1.5
                usual = f"< {_part(5 / self.shots)}" if few else _part(d.some[0])
                out.append(
                    f"{d.name:>{width}}  {usual:>15} %  {_part(d.some[1]):>13} %  {ler:>8}  "
                    f"{_cut(d.text, 50)}".rstrip()
                )
        return "\n".join([*out, *self._end()])

    def to_dict(self) -> dict[str, Any]:
        """Everything as numbers, text, lists and dictionaries, ready for `json.dumps`.
        docs/dynamic.md says what is where.
        """
        if self._saved is not None:
            return copy.deepcopy(self._saved)
        a = self.answer

        def pair(some: Iterable[float]) -> list[float | None]:
            return [*map(_short, some)]

        return {
            "format": FORMAT,
            **self._shared(),
            "experiment": {
                "event": a.event,
                "noise": a.noise,
                "decoder": a.decoder,
                "decoding": a.decoder_reason,
                "postselect": [*map(str, a.postselect)],
                "paths": [*self.paths],
                "shots": self.shots,
                "faults_per_shot": _short(sum(part.rate for part in self.budget)),
            },
            "selection": {name: _short(x) for name, x in self.selection.items()},
            "lines": [{"name": part.name, **_numbers(part)} for part in self.lines],
            "qubits": [{"name": part.name, **_numbers(part)} for part in self.qubits],
            "decisions": [
                {
                    "name": d.name,
                    "text": d.text,
                    "asked": pair(d.asked),
                    "yes": pair(d.yes),
                    "some": pair(d.some),
                    "turns": [*map(pair, d.turns)],
                    "ler": _short(d.ler),
                }
                for d in self.decisions
            ],
            "ways": [
                {"answers": [[*x] for x in w.answers], "share": pair(w.share), "ler": _short(w.ler)}
                for w in self.ways
            ],
            "ends": {name: _short(x) for name, x in self.ends.items()},
            "mistakes": {name: _short(x) for name, x in self.mistakes.items()},
            "source": [
                {
                    "file": file,
                    "lines": [
                        {"name": _name(self.source, file, n), "text": text}
                        for n, text in lines.items()
                    ],
                }
                for file, lines in self.source
            ],
            "reweight": {
                "kinds": [part.name for part in self.budget],
                "mixtures": np.eye(len(self.budget), dtype=int).tolist(),
                "rates": [0] * len(self.budget),  # they are different for every shot
                "failing": self.failing.to_dict(),
                "kept": None if self.counted is None else self.counted.to_dict(),
            },
        }

    @classmethod
    def load(cls, file: str | os.PathLike[str]) -> ProgramDiagnosis:
        """Reads what `save` wrote into a .json file.

        All is as before, but `sample` is None, and `what_if` works with the shots that are in the
        file, 2000 at most.

        Raises:
            ValueError: If it is another kind of file.
        """
        return cls.from_dict(opened(file, "saved diagnosis of a program", FORMAT))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProgramDiagnosis:
        """The diagnosis from what `to_dict` returned."""
        again = data["reweight"]

        def known(x: float | None) -> float:
            return np.nan if x is None else x

        def decision(d: dict[str, Any]) -> Decision:
            pairs = {k: tuple(d[k]) for k in ("asked", "yes", "some")}
            turns = tuple(map(tuple, d["turns"]))
            return Decision(**{**d, **pairs, "turns": turns, "ler": known(d["ler"])})

        found = cls(
            **_common(data),
            lines=_parts(data["lines"]),
            qubits=_parts(data["qubits"]),
            decisions=tuple(map(decision, data["decisions"])),
            ways=tuple(
                Way(tuple((n, x) for n, x in w["answers"]), tuple(w["share"]), known(w["ler"]))
                for w in data["ways"]
            ),
            paths=tuple(data["experiment"]["paths"]),
            shots=data["experiment"]["shots"],
            ends=data["ends"],
            mistakes=data["mistakes"],
            source=tuple(
                (
                    x["file"],
                    {int(y["name"].rpartition(":")[2]): y["text"] for y in x["lines"]},
                )
                for x in data["source"]
            ),
            selection=data["selection"],
            failing=Weighted.from_dict(again["failing"]),
            counted=None if again["kept"] is None else Weighted.from_dict(again["kept"]),
            _saved=data,
        )
        found.answer.decoder_reason = data["experiment"]["decoding"]
        vars(found)["_text"] = data["text"]
        return found


@dataclass(eq=False)
class Weighted:
    """What some shots say about other strengths of the noise.

    Attributes:
        faults: How many faults of each kind have happened: [shots, kinds].
        passed: How many could happen on average, on the path of the shot.
        weights, family: As in `Sample`.
    """

    faults: np.ndarray
    passed: np.ndarray
    weights: np.ndarray
    family: np.ndarray

    def mean(self, factors: np.ndarray) -> tuple[float, float]:
        """By which factor the probability of these shots changes if the rates of the kinds change by
        these factors, and the relative standard error.

        A shot with N faults of a kind, and with the rates R on its path, gets the weight
        a^N exp(-(a - 1) R).
        """
        if (factors == 1).all():
            return 1.0, 0.0
        values = np.exp((xlogy(self.faults, factors) - self.passed * (factors - 1)).sum(axis=1))
        mean, error = averages(values, self.weights, self.family)
        if not mean[0] > 0:
            return float(mean[0]), np.inf
        more = _next(self.weights * values)
        return float(mean[0]), float(np.hypot(error[0], more) / mean[0])

    def to_dict(self) -> dict[str, Any]:
        """Some of them, all with the same weight."""
        some = _spread(self.weights, min(SHOTS, len(self.weights)), 0.5)
        kinds = np.arange(self.faults.shape[1])
        return {
            "family": self.family[some].tolist(),
            "faults": [np.repeat(kinds, row).tolist() for row in self.faults[some].astype(int)],
            "passed": [[*map(_short, row)] for row in self.passed[some].tolist()],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Weighted:
        """What `to_dict` returned."""
        shots, passed = len(data["family"]), np.array(data["passed"], float)
        faults = [np.bincount(row, minlength=passed.shape[1]) for row in data["faults"]]
        weights = np.full(shots, 1 / shots)
        return cls(np.array(faults, float), passed, weights, np.array(data["family"]))


def averages(
    values: np.ndarray, weights: np.ndarray, family: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The mean of each column, and its standard error."""
    shots = Sample(NONE, np.zeros(len(weights), np.int64), None, weights, family, "")
    return shots.mean(values)


class Story(Places):
    """The faults of one text of a program: their kinds, their qubits, and their words."""

    def __init__(self, circuit: stim.Circuit, sites: dict[str, np.ndarray]):
        self._locate(circuit, sites, slice(None))


class Course(NamedTuple):
    """What some shots have passed, see `PathRun.route`."""

    shots: np.ndarray
    pieces: np.ndarray
    steps: np.ndarray
    columns: np.ndarray
    events: np.ndarray

    def __len__(self) -> int:
        """How many shots there are."""
        return len(self.shots) - 1

    @property
    def rows(self) -> np.ndarray:
        """The shot of every step."""
        return np.repeat(np.arange(len(self)), np.diff(self.shots).astype(np.int64))

    @property
    def last(self) -> np.ndarray:
        """The last piece of every shot."""
        return self.pieces[self.shots[1:].astype(np.int64) - 1]


class Atlas:
    """All faults and questions in some pieces of the engine.

    Attributes:
        begin: The number of the first fault of every piece.
        rate, place: The rate of every fault, and its line of the program in `places`. What a shot
            brings with it counts as a fault with the rate 0.
        origin: Its number among the faults of all texts, one after the other.
        kinds, kind: The names of all kinds of noise, and which one every origin has.
        qubits: The qubits of every origin: a matrix of ones.
        noise: What every fault is in its piece: the number of the noise location there, or that of the
            result that it changes, as -1, -2, ...; and which of the possible faults there.
        sizes: How many noise locations and how many results every piece has.
        asks, ask: The lines of the program that ask, and which of them every piece has, or -1.
        yes: The piece that comes after the answer 1.
        sure: Whether every shot with this answer fails at once.
    """

    def __init__(self, sampler: Sampler, pieces: Iterable[int]):
        self.pieces = np.array([*pieces])
        self.nodes = [sampler.pieces[i][0] for i in self.pieces]
        self.stories: list[Story] = []
        self.starts = [0]  # the first origin of every story
        self.kinds: list[str] = []
        self.places: list[Where] = []
        self.asks: list[Where] = []
        numbers: dict[tuple, int] = {}
        begin, rates, origins, places = [0], [np.zeros(0)], [np.zeros(0, int)], [np.zeros(0, int)]
        noise, self.sizes = [np.zeros((0, 2), int)], np.zeros((len(self.pieces), 2), int)
        self.ask, self.yes = np.full((2, len(self.pieces)), -1)
        self.sure = np.ones(len(self.pieces), bool)
        for i, (number, node) in enumerate(zip(self.pieces.tolist(), self.nodes)):
            written = sampler.written(number)
            table, sites = _engine.compile_sites(written.text)
            line = np.asarray(sites["line"]).astype(np.int64) - 1
            rate, (origin, place) = np.zeros(len(line)), np.zeros((2, len(line)), int)
            assert node.piece is not None
            texts = [
                (first, step.what.circuit)
                for first, step in zip(written.begins, node.piece.steps)
                if step.kind == "text"
            ]
            before = sampler.pieces[number][1].qubits
            atom, record = sites["atom"] - before, written.given - 1 - sites["record"]
            noise.append(
                np.stack([np.where(atom >= -before, atom, record), sites["outcome"]], axis=1)
            )
            self.sizes[i] = (
                sum(locations(circuit) for _, circuit in texts),
                node.results + node.piece.outputs,
            )
            bits, ends = sites["qubit_bits"], sites["qubit_start"].astype(np.int64)
            shape = len(line), int(np.max(bits, initial=0)) + 1
            on = sparse.csr_array((np.ones(len(bits)), bits, ends), shape)
            for (first, circuit), where in zip(texts, node.lines):
                mine = np.flatnonzero((first <= line) & (line < first + len(circuit)))
                # those that change something here: this depends on what comes before and after it
                there = {name: sites[name][mine] for name in ("outcome", "record")}
                there["line"] = line[mine] - first + 1
                there |= {"qubit_bits": on[mine].indices, "qubit_start": on[mine].indptr}
                key = id(circuit), *(x.tobytes() for x in there.values())
                if key not in numbers:
                    numbers[key] = len(self.stories)
                    self.stories.append(Story(circuit, there))
                    self.starts.append(self.starts[-1] + len(mine))
                k = numbers[key]
                rate[mine] = table.rate[mine]
                origin[mine] = self.starts[k] + np.arange(len(mine))
                place[mine] = _number(self.places, where)
            for all_, new in ((rates, rate), (origins, origin), (places, place)):
                all_.append(new)
            begin.append(begin[-1] + len(line))
            if node.piece.kind == "ask":
                self.ask[i] = _number(self.asks, node.lines[-1])
                self.yes[i] = sampler.number(node.after(True), written.after)
                self.sure[i] = _gives_up(node.after(True))
        self.begin = np.array(begin)
        self.rate, self.noise = np.concatenate(rates), np.concatenate(noise)
        self.origin, self.place = np.concatenate(origins), np.concatenate(places)
        kinds = [
            np.array([_number(self.kinds, x) for x in s.kinds], int)[s.kind] for s in self.stories
        ]
        self.kind = np.concatenate([np.zeros(0, int), *kinds])
        size = max((s.number for s in self.stories), default=0)
        rows = [
            sparse.csr_array(
                (s.qubits.data, s.qubits.indices, s.qubits.indptr), (len(s.line), size)
            )
            for s in self.stories
        ]
        self.qubits = sparse.csr_array(sparse.vstack(rows)) if rows else sparse.csr_array((0, size))
        self.of = sparse.csr_array(  # [pieces, faults]: the rates
            (self.rate, np.arange(len(self.rate)), self.begin), (len(self.pieces), len(self.rate))
        )

    def index(self, pieces: np.ndarray) -> np.ndarray:
        """The numbers of these pieces here."""
        return np.searchsorted(self.pieces, pieces)

    def faults(self, course: Course) -> np.ndarray:
        """The number of every fault that has happened."""
        steps = np.repeat(course.pieces, np.diff(course.steps).astype(np.int64))
        return self.begin[self.index(steps)] + course.columns

    def counts(self, course: Course) -> tuple[sparse.csr_array, sparse.csr_array]:
        """How often every shot has passed each piece, and how often each fault has happened in it:
        [shots, pieces] and [shots, faults].
        """
        visits = sparse.csr_array(
            (np.ones(len(course.pieces)), self.index(course.pieces), course.shots),
            (len(course), len(self.pieces)),
        )
        ends = course.steps[course.shots.astype(np.int64)]
        happened = sparse.csr_array(
            (np.ones(len(course.columns)), self.faults(course), ends),
            (len(course), len(self.rate)),
        )
        return visits, happened

    def label(self, labels: np.ndarray, size: int) -> sparse.csr_array:
        """[faults, labels]: a one where a fault has its label."""
        return sparse.csr_array(
            (np.ones(len(labels)), labels, np.arange(len(labels) + 1)), (len(labels), size)
        )

    @cached_property
    def by_kind(self) -> sparse.csr_array:
        """The same for the kinds of noise."""
        kind = self.kind[self.origin] if len(self.kind) else self.origin
        return self.label(kind, len(self.kinds))

    @cached_property
    def by_qubit(self) -> sparse.csr_array:
        """The same for the qubits. Half of a fault on two qubits belongs to each of them."""
        each = 1 / np.maximum(self.qubits.sum(axis=1), 1)
        return sparse.csr_array(sparse.diags_array(each) @ self.qubits)[self.origin]


def locations(circuit: stim.Circuit) -> int:
    """How many noise locations there are, without those of measurements."""
    found = 0
    for op in circuit:
        kind = stim.gate_data(op.name)
        if op.name in ("E", "ELSE_CORRELATED_ERROR"):
            found += 1
        elif kind.is_noisy_gate and (
            op.name.startswith("HERALDED") or not kind.produces_measurements
        ):
            found += len(op.target_groups())
    return found


def _number(names: list[Any], name: Any) -> int:
    """Its place in the list, at the end if it is new."""
    if name not in names:
        names.append(name)
    return names.index(name)


@dataclass(eq=False)
class Shots:
    """Shots with their weights and with all that they have passed."""

    course: Course
    weights: np.ndarray
    family: np.ndarray

    def mean(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The mean of each column, and its standard error."""
        return averages(values, self.weights, self.family)


@dataclass(eq=False, repr=False)
class Both:
    """Two samples: ordinary shots that count, and failing ones.

    Attributes:
        weights: With these weights, the shots of both samples together stand for all shots that count,
            see `_together`.
    """

    ordinary: Shots
    failing: Shots
    weights: tuple[np.ndarray, np.ndarray]

    def means(self, usual: np.ndarray, failing: np.ndarray) -> tuple[float, float]:
        """The mean over all shots, and over the failing ones, from the values in both samples."""
        a, b = self.weights
        return float(a @ usual + b @ failing), float(self.failing.weights @ failing)

    def ler(self, share: tuple[float, float], shots: int, sure: bool, answer: Answer) -> float:
        """The logical error rate of a part of the shots, from its share in all and in the failing ones.
        nan if so few of these `shots` are ordinary ones that nobody knows how many do not fail,
        unless it is `sure` that all fail.
        """
        there, failing = share
        error = 0.0 if sure else np.sqrt(shots + 1) * np.max(self.weights[0], initial=0)
        return min(1.0, failing * answer.ler / there) if there * CLOSE > error else np.nan


def examine(
    e: ProgramExperiment, answer: Answer, seconds: float, seed: int = 0
) -> ProgramDiagnosis:
    """The diagnosis of a program whose logical error rate is known."""
    start, rng = time.perf_counter(), np.random.default_rng([seed, 0xD1A6])
    sample = _failing(e, 0.5 * seconds, seed)
    ordinary, discards, failed = _ordinary(e, seed, 0.1 * seconds)
    cores = _cores(e, sample, max(0.1 * seconds, seconds - (time.perf_counter() - start)), rng)
    failing = Shots(_course(e, sample), sample.weights, sample.family)
    inside = Shots(_course(e, cores), cores.weights, cores.family)
    sampler = e.counting.sampler
    all_ = failing, ordinary, inside
    atlas = Atlas(sampler, np.unique(np.concatenate([x.course.pieces for x in all_])).tolist())
    counts = [atlas.counts(x.course) for x in all_]
    stops = {n.lines[-1] for n in atlas.nodes if n.piece and n.piece.kind == "stop"}
    source = _source({*atlas.places, *atlas.asks, *stops})
    codes = e._render(sample.events, sample.counts, sample.seeds)
    known = codes != WRONG if e.counting.decodes else np.ones(len(codes), bool)
    both = Both(ordinary, failing, _together(failed, failing.weights * known, answer.ler))

    def per_shot(labels: sparse.csr_array) -> list[tuple[np.ndarray, np.ndarray]]:
        """N and R of every label, for the shots of all three sorts."""
        rates = sparse.csr_array(atlas.of @ labels)
        return [((n @ labels).toarray(), (v @ rates).toarray()) for v, n in counts]

    def parts(names: list[str], labels: sparse.csr_array) -> tuple[Part, ...]:
        """What the shots say about parts of the noise."""
        (n, r), (n0, r0), (n1, _) = per_shot(labels)
        power, error = failing.mean(n - r)
        there, more = ordinary.mean(n0 - r0) if discards else (0.0, 0.0)
        in_cores = inside.mean(n1)[0]
        rows = (
            ordinary.mean(r0)[0],
            power - there,
            np.hypot(error, more),
            (power - there) / whole,
            in_cores / max(in_all, 1e-300),
        )
        return tuple(Part(name, *map(float, x)) for name, *x in zip(names, *rows))

    ones = atlas.label(np.zeros(len(atlas.rate), int), 1)
    whole, in_all = 1.0, float(inside.mean(per_shot(ones)[2][0])[0][0])
    whole = (every := parts(["all"], ones)[0]).power
    budget = parts(atlas.kinds, atlas.by_kind)
    order = sorted(range(len(budget)), key=lambda k: -budget[k].power)
    (n, r), (n0, r0), _ = per_shot(atlas.by_kind)
    selection = ordinary.mean(n0 - r0)[0]
    used = np.flatnonzero(atlas.qubits.sum(axis=0) > 0)
    names = [_called(source, w) for w in atlas.places]
    loud = np.flatnonzero(np.bincount(atlas.place, atlas.rate, len(names)))
    d = ProgramDiagnosis(
        answer=answer,
        power=every.power,
        error=every.error,
        budget=tuple(budget[k] for k in order),
        lines=parts([names[i] for i in loud], atlas.label(atlas.place, len(names))[:, loud]),
        qubits=parts([*map(str, used.tolist())], atlas.by_qubit[:, used]),
        decisions=_decisions(atlas, both, answer, source),
        ways=(),
        paths=(0, 0),
        shots=len(ordinary.course),
        ends=_ends(atlas, codes, failing, source),
        mistakes=_mistakes(e, atlas, failing, source),
        sizes={
            int(n): float(x)
            for n, x in enumerate(np.bincount(counts[2][1].sum(axis=1).astype(int)) / len(cores))
            if x
        },
        patterns=_patterns(atlas, inside.course, source),
        source=tuple((_label(source, file), lines) for file, lines in source),
        selection={atlas.kinds[k]: float(selection[k]) for k in order} if discards else {},
        failing=Weighted(n[:, order], r[:, order], failing.weights, failing.family),
        counted=Weighted(n0[:, order], r0[:, order], ordinary.weights, ordinary.family)
        if discards
        else None,
        cores=len(cores),
        sample=sample,
    )
    d.ways, d.paths = _ways(atlas, both, answer, source)
    d.findings = tuple(_findings(d))
    d.seconds = time.perf_counter() - start
    return d


# Shots with their paths


def _course(e: ProgramExperiment, sample: Sample) -> Course:
    """The way of shots with given faults."""
    assert sample.seeds is not None
    return Course(
        *e._play(sample.events, sample.counts, sample.seeds, route=True, judged=False)[0].route
    )


def _ordinary(e: ProgramExperiment, seed: int, seconds: float) -> tuple[Shots, bool, np.ndarray]:
    """Ordinary shots that count, whether others were discarded, and which of them are known to fail.
    As many as fit into the time.

    If a decoder has the last word, it would need too long for all of them. Then only the shots that
    have failed before the end are known to fail.
    """
    start, found, shots, codes = time.perf_counter(), [], 1 << 13, []
    played = steps = 0
    while played < ORDINARY and steps < STEPS:
        seeds, none = random_seeds(shots, seed, 0xD1A6, played), np.zeros(shots, np.uint32)
        run = _engine.PathRun.given(seeds, none, NONE, np.zeros(1, np.uint64), route=True)
        if e.counting.decodes:
            codes.append(CODES[e.counting.sampler.play(run, e.threads).each[0]])
        else:
            codes.append(e.counting.ends(run, e.threads))
        found.append(Course(*run.route))
        played, steps = played + shots, steps + len(found[-1].pieces)
        if time.perf_counter() - start > seconds / 2:
            break
        shots = min(2 * shots, ORDINARY - played)
    failed, stays = e._verdicts(np.concatenate(codes))
    course = _some(_joined(found), np.flatnonzero(stays))
    size = len(course)
    usual = Shots(course, np.full(size, 1 / size), np.arange(size) * 32 // size)
    return usual, not stays.all(), failed[stays]


def _together(failed: np.ndarray, known: np.ndarray, ler: float) -> tuple[np.ndarray, np.ndarray]:
    """Weights with which ordinary and failing shots together stand for all shots that count.

    Among the ordinary shots there may be few failing ones, or none. So they stand only for the shots
    that are not known to fail. The others come from the sample of failing shots, where they have the
    weights `known`: their probability is the logical error rate times their share there. So what is
    true exactly in the shots that fail has exactly the logical error rate.
    """
    usual, rare = np.where(failed, 0.0, 1.0), ler * known
    usual *= (1 - rare.sum()) / max(usual.sum(), 1.0)
    whole = usual.sum() + rare.sum()  # less than 1 if all ordinary shots fail
    return usual / whole, rare / whole


def _joined(parts: list[Course]) -> Course:
    """The shots of all of them."""

    def ends(which: list[np.ndarray]) -> np.ndarray:
        before = np.cumsum([0, *(x[-1] for x in which)])
        return np.concatenate([[0], *(x[1:] + b for x, b in zip(which, before))]).astype(np.int64)

    shots, pieces, steps, columns, events = map(list, zip(*parts))
    return Course(
        ends(shots), np.concatenate(pieces), ends(steps), *map(np.concatenate, (columns, events))
    )


def _some(course: Course, shots: np.ndarray) -> Course:
    """Only these shots."""
    if len(shots) == len(course):
        return course

    def ranges(ends: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The numbers from ends[i] to ends[i + 1], for these i, and where each i ends."""
        size = np.diff(ends).astype(np.int64)[rows]
        new = np.append(0, np.cumsum(size))
        return np.repeat(ends[rows].astype(np.int64) - new[:-1], size) + np.arange(new[-1]), new

    steps, ends = ranges(course.shots, shots)
    faults, until = ranges(course.steps, steps)
    return Course(ends, course.pieces[steps], until, course.columns[faults], course.events[faults])


# The parts of the report


def _answers(atlas: Atlas, course: Course) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All questions: the shot, the number of the line in `asks`, and the answer."""
    where = atlas.index(course.pieces)
    asked = np.flatnonzero(atlas.ask[where] >= 0)
    return (
        course.rows[asked],
        atlas.ask[where[asked]],
        course.pieces[asked + 1] == atlas.yes[where[asked]],
    )


def _gives_up(node: Node) -> bool:
    """Whether a shot that comes here fails. No shot has come if nobody knows how it goes on."""
    return node.piece is None or node.piece.kind == "stop" and node.piece.what[0] == "fail"


def _decisions(atlas: Atlas, both: Both, answer: Answer, source: Any) -> tuple[Decision, ...]:
    """What happens at every line that asks, in the order of the program."""
    size, found = len(atlas.asks), []
    if not size:
        return ()
    each = []  # for ordinary and failing shots: [shots, lines] for questions and for ones
    for shots in (both.ordinary, both.failing):
        rows, line, ones = _answers(atlas, shots.course)
        each.append(
            [
                np.bincount(
                    rows[of] * size + line[of], minlength=len(shots.weights) * size
                ).reshape(-1, size)
                for of in (slice(None), ones)
            ]
        )
    texts = {(file, n): text for file, lines in source for n, text in lines.items()}
    for k in sorted(range(size), key=lambda k: atlas.asks[k]):
        asked, yes, some = (
            both.means(a, b)
            for a, b in (
                (each[0][0][:, k], each[1][0][:, k]),
                (each[0][1][:, k], each[1][1][:, k]),
                (each[0][1][:, k] > 0, each[1][1][:, k] > 0),
            )
        )
        often = [np.minimum(x[1][:, k], TURNS) for x in each]
        turns = [both.means(*(x == n for x in often)) for n in range(TURNS + 1)]
        most = max(n for n, pair in enumerate(turns) if any(pair))
        lone = int(np.count_nonzero(each[0][1][both.weights[0] > 0, k]))
        where = atlas.asks[k]
        found.append(
            Decision(
                _called(source, where),
                texts.get((where.file, where.line), "").strip(),
                asked,
                yes,
                some,
                tuple(turns[: most + 1]),
                both.ler(some, lone, bool(atlas.sure[atlas.ask == k].all()), answer),
            )
        )
    return tuple(found)


def _ways(
    atlas: Atlas, both: Both, answer: Answer, source: Any
) -> tuple[tuple[Way, ...], tuple[int, int]]:
    """The most frequent paths of the failing shots, and how many there were."""
    names = [_called(source, w) for w in atlas.asks]
    random, samples = np.random.default_rng(0), (both.ordinary, both.failing)
    found: list[Any] = []
    codes = random.integers(1 << 64, size=2 * max(len(names), 1), dtype=np.uint64) | np.uint64(1)
    asked = [_answers(atlas, shots.course) for shots in samples]
    longest = max(int(np.max(np.bincount(rows, minlength=1))) for rows, _, _ in asked)
    places = random.integers(1 << 64, size=longest + 1, dtype=np.uint64) | np.uint64(1)
    for shots, (rows, line, yes) in zip(samples, asked):
        # equal sums belong to equal lists, but for a chance of about 2^-40
        first = np.searchsorted(rows, np.arange(len(shots.weights)))
        total = np.zeros(len(shots.weights), np.uint64)
        np.add.at(total, rows, places[np.arange(len(rows)) - first[rows]] * codes[2 * line + yes])
        keys, one, which = np.unique(total, return_index=True, return_inverse=True)
        found.append((keys, one, first[one], which.ravel()))
    (all_keys, *_, usual), (keys, one, begin, which) = found
    number = dict(zip(all_keys.tolist(), itertools.count()))
    share = np.bincount(which, both.failing.weights)
    rows, line, yes = asked[1]
    ways = []
    for i in np.argsort(-share, kind="stable")[:WAYS].tolist():
        end = begin[i]
        while end < len(rows) and rows[end] == rows[begin[i]]:
            end += 1
        there = usual == number.get(int(keys[i]), -1)
        shares = both.means(there, which == i)
        # a shot without any question begins where the next one does
        mine = range(begin[i], end) if keys[i] else ()
        lone = int(np.count_nonzero(both.weights[0][there]))
        sure = _gives_up(_end_of(atlas, both.failing.course.last[one[i]]))
        ways.append(
            Way(
                tuple((names[line[j]], int(yes[j])) for j in mine),
                shares,
                both.ler(shares, lone, sure, answer),
            )
        )
    return tuple(ways), (len(all_keys), len(keys))


def _end_of(atlas: Atlas, piece: int) -> Node:
    """What the program does last if it ends with this piece."""
    return atlas.nodes[int(atlas.index(np.array([piece]))[0])]


def _ends(atlas: Atlas, codes: np.ndarray, failing: Shots, source: Any) -> dict[str, float]:
    """How the failing shots end."""
    found: Counter[str] = Counter()
    for code, piece, weight in zip(codes.tolist(), failing.course.last, failing.weights.tolist()):
        if code == WRONG:
            found[AT_THE_END] += weight
            continue
        where = _end_of(atlas, piece).lines[-1]
        line = _line(_called(source, where))
        found[f"a loop has given up, {line}" if code >= LIMIT else f"c.fail(), {line}"] += weight
    return dict(found.most_common())


def _mistakes(e: ProgramExperiment, atlas: Atlas, shots: Shots, source: Any) -> dict[str, float]:
    """In which part of the shots a decoder in the program has decided wrongly, for every line that asks
    one, and in which part none has.

    The decoder has said whether the faults until then have flipped a value. Whether this is so
    follows from the faults of the shot and from the circuit of its path.
    """
    if not e.counting.inside:
        return {}
    keys, course = e.counting.sampler.reading.keys, shots.course
    asks = [
        keys.value(n.piece.what) if n.piece and n.piece.kind == "compute" else None
        for n in atlas.nodes
    ]
    lines = [
        _called(source, node.lines[-1]) if isinstance(ask, Verdict) and ask.middle else ""
        for node, ask in zip(atlas.nodes, asks)
    ]
    where, begin = atlas.index(course.pieces), course.steps.astype(np.int64)
    noise, waiting = atlas.noise[atlas.faults(course)], defaultdict(list)
    for shot, (a, b) in enumerate(itertools.pairwise(course.shots.astype(np.int64).tolist())):
        seen, until = np.zeros(2, int), []  # the size of the path, and the faults on it
        for step in range(a, b):
            for at, outcome in noise[begin[step] : begin[step + 1]].tolist():
                until.append((at + seen[0] if at >= 0 else at - seen[1], outcome))
            seen += atlas.sizes[where[step]]
            if lines[where[step]]:
                waiting[where[step]].append((shot, tuple(until)))
    wrong = {line: np.zeros(len(course), bool) for line in lines if line}
    for i, questions in waiting.items():
        verdict = asks[i]
        assert verdict is not None
        effects = _effects(verdict.judge)
        flips = [reduce(xor, (effects.get(f, 0) for f in faults), 0) for _, faults in questions]
        missed = verdict.missed(flips)
        wrong[lines[i]][[shot for (shot, _), bad in zip(questions, missed) if bad]] = True
    found = {line: float(shots.weights @ bad) for line, bad in wrong.items()}
    some = np.any([*wrong.values()], axis=0) if wrong else np.zeros(len(course), bool)
    return {**found, NOWHERE: float(shots.weights @ ~some)} if wrong else {}


def _effects(judge: Judge) -> dict[tuple[int, int], int]:
    """What every fault on the path of a decoder flips: a bit for each detector, and then one for the
    value that the decoder is asked for.
    """
    table, sites = _engine.compile_sites(str(judge.circuit))
    at = np.where(sites["atom"] >= 0, sites["atom"], -1 - sites["record"]).tolist()
    ends = table.start.astype(np.int64).tolist()
    flips = [sum(1 << b for b in table.bits[a:b].tolist()) for a, b in itertools.pairwise(ends)]
    return dict(zip(zip(at, sites["outcome"].tolist()), flips))


def _patterns(atlas: Atlas, course: Course, source: Any) -> tuple[Pattern, ...]:
    """The kinds of cores."""
    faults, ends = atlas.faults(course), course.steps[course.shots.astype(np.int64)].astype(int)
    groups: dict[tuple, dict[tuple, list[int]]] = defaultdict(lambda: defaultdict(list))
    for i, (a, b) in enumerate(itertools.pairwise(ends)):
        count = Counter(atlas.kinds[k] for k in atlas.kind[atlas.origin[faults[a:b]]])
        kinds = tuple(sorted(count.items(), key=lambda x: (-x[1], x[0])))
        groups[kinds][tuple(sorted(faults[a:b].tolist()))].append(i)
    found = []
    for kinds, same in groups.items():
        shown = sorted(same.values(), key=len, reverse=True)[:EXAMPLES]
        found.append(
            Pattern(
                sum(map(len, same.values())) / len(course),
                sum(n for _, n in kinds),
                dict(kinds),
                (),
                len(same),
                tuple(
                    Example(_words(atlas, course, some[0], source), (), (), len(some) / len(course))
                    for some in shown
                ),
            )
        )
    return tuple(sorted(found, key=lambda x: -x.share)[:PATTERNS])


def _words(atlas: Atlas, course: Course, shot: int, source: Any) -> tuple[Fault, ...]:
    """The faults of a shot in the order of time."""
    turns: Counter[int] = Counter()  # how often the shot was at each line until now
    found, first = [], int(course.shots[shot])
    for step in range(first, int(course.shots[shot + 1])):
        i = int(atlas.index(course.pieces[step : step + 1])[0])
        for column in course.columns[
            int(course.steps[step]) : int(course.steps[step + 1])
        ].tolist():
            fault = atlas.begin[i] + column
            place, origin = int(atlas.place[fault]), int(atlas.origin[fault])
            where, k = atlas.places[place], int(np.searchsorted(atlas.starts, origin, "right")) - 1
            turn = turns[place] + 1
            when = f"{_line(_called(source, where))}{f', time {turn}' if turn > 1 else ''}"
            words = atlas.stories[k].fault(origin - atlas.starts[k], when)
            found.append(replace(words, round=turn - 1, line=where.line))
        node = atlas.nodes[i]
        turns.update({atlas.places.index(w) for w in node.lines if w in atlas.places})
    return tuple(found)


# The source


def _source(places: set[Where]) -> tuple[tuple[str, dict[int, str]], ...]:
    """The functions in which these lines are, as far as their files can be read."""
    found: dict[str, dict[int, str]] = {}
    for file, first in sorted({(w.file, w.first) for w in places}):
        lines = found.setdefault(file, {})
        text = linecache.getlines(file)
        if first - 1 < len(text):
            block = (
                text if file.startswith("<") and first == 1 else inspect.getblock(text[first - 1 :])
            )
            lines.update((first + i, line.rstrip()) for i, line in enumerate(block))
    return tuple((file, dict(sorted(lines.items()))) for file, lines in found.items())


def _label(source: tuple[tuple[str, dict[int, str]], ...], file: str) -> str:
    """The name of a file without its folder, because people pass reports on. A cell of a notebook has none."""
    names = ["cell" if CELL.search(f) else Path(f).name for f, _ in source]
    at = [f for f, _ in source].index(file)
    before = names[:at].count(names[at])
    return names[at] + f" {before + 1}" * (before > 0)


def _name(source: tuple[tuple[str, dict[int, str]], ...], file: str, line: int) -> str:
    """The number of a line, with the file if there are several."""
    return str(line) if len(source) == 1 else f"{_label(source, file)}:{line}"


def _called(source: tuple[tuple[str, dict[int, str]], ...], where: Where) -> str:
    """The same for all lines of an expression, such as 3-7."""
    more = f"-{where.last}" if where.last > where.line else ""
    return _name(source, where.file, where.line) + more


def _line(name: str) -> str:
    return f"line{'s' * ('-' in name.rpartition(':')[2])} {name}"


def _times(x: float) -> str:
    return f"{x:.1f}" if x < 9.95 else f"{x:,.0f}"


def _texts(source: tuple[tuple[str, dict[int, str]], ...]) -> Callable[[str], str]:
    """A function that tells the text of a line from its name, or of the first line of several."""
    known = {
        _name(source, file, n): text.strip() for file, lines in source for n, text in lines.items()
    }

    def text(name: str) -> str:
        file, colon, line = name.rpartition(":")
        first, several, _ = line.partition("-")
        found = known.get(file + colon + first, "")
        return f"{found} ..." if several and found else found

    return text


def _cut(text: str, size: int) -> str:
    """The text, or its beginning if it is longer."""
    text = text.strip()
    return text if len(text) <= size else text[: size - 3].rstrip() + "..."


def _findings(d: ProgramDiagnosis) -> list[str]:
    """What a colleague would say after a look at all of it."""
    said = _usual(d, "program")
    texts = _texts(d.source)
    if len(d.lines) > 1:
        top = max(d.lines, key=lambda part: part.power)
        if top.share > 0.3:
            text, name = texts(top.name), _line(top.name)
            said.append(
                f"{name[0].upper()}{name[1:]}{f' ({_cut(text, 60)})' if text else ''} "
                f"ha{'ve' if name[4] == 's' else 's'} {_part(top.share)} % of the error budget."
            )
    odd = [
        x
        for x in d.decisions
        if x.some[1] > MUCH
        and x.ler > OFTEN * d.answer.ler
        # that such shots fail is no news
        and f"c.fail(), {_line(x.name)}" not in d.ends
    ]
    for x in sorted(odd, key=lambda x: -x.ler)[:2]:
        said.append(
            f"If {_line(x.name)}{f' ({_cut(x.text, 60)})' if x.text else ''} is true, a shot fails "
            f"{_times(x.ler / d.answer.ler)} times as often as on average. This is so in {_part(x.some[0])} % "
            f"of all shots, and in {_part(x.some[1])} % of the failing ones."
        )
    for how, share in d.ends.items():
        if how != AT_THE_END and share > 0.01:
            said.append(f"{_part(share)} % of the failing shots have ended early: {how}.")
    for name, share in d.mistakes.items():
        if name != NOWHERE and share > 0.01:
            text = texts(name)
            said.append(
                f"In {_part(share)} % of the failing shots the decoder was wrong at {_line(name)}"
                f"{f' ({_cut(text, 60)})' if text else ''}."
            )
    if d.selection and (kept := d.acceptance) is not None:
        worst = min(d.selection, key=lambda name: d.selection[name])
        said.append(
            f"The program discards {_part(1 - kept)} % of the shots. {worst} causes "
            f"{100 * d.selection[worst] / sum(d.selection.values()):.0f} % of the losses."
        )
    return said
