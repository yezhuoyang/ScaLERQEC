"""Which of several designs is best, by how much, and why.

.. code-block:: python

    from scalerqec import SI1000NoiseModel, codes, compare

    noise = SI1000NoiseModel(0.001)
    result = compare({
        "distance 5": codes.surface_code(5).memory(5, common_readout=True),
        "distance 7": codes.surface_code(7).memory(7, common_readout=True),
    }, noise=noise)
    print(result)                              # a ranking with reasons
    result.save("designs.html")                # an interactive page, with the diagnosis of every design
    result.what_if({"readout": 3})             # all of them if the readout were three times as noisy
    result.changes                             # which kind of noise would change the order, and from which strength on

A design is anything that `diagnose` accepts, or a `Diagnosis` that is there already. So designs can
differ in the code, the circuit, the schedule, the decoder or the post-selection. All of them get a
full diagnosis. What-ifs reweight its failing shots (see `diagnosis`), so they cost nothing.

A ranking is only as good as its unit. By default, the logical error rates are per shot.
`per={"distance 5": 5, "distance 7": 7}` divides the shots into so many parts, such as rounds or
logical qubits: see `scalerqec.curves.per_round` for the formula.

**Why one is better.** The budget of a design splits its logical error rate into the parts of the
kinds of noise. The kind whose part differs most between two designs is named, with both parts. The
powers of the budgets alone would not tell: a better code often follows every noise more steeply.
"""

from __future__ import annotations

import math
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import cached_property, partial
from numbers import Real
from typing import Any, ClassVar

import numpy as np
from scipy.special import ndtri

from .auto import Answer
from .curves import per_round
from .diagnosis import Change, Diagnosis, _percent, _short, diagnose
from .event import together
from .pages import Shown, opened, version
from .rare.estimate import Z95, about_shots, in_short, not_proved

STRENGTHS = np.geomspace(0.1, 10, 81)  # factors for the noise, for `changes`
FORMAT = "scalerqec comparison 1"
SAME = 1e-9  # exact results that differ by less are equal but for rounding

__all__ = ["Comparison", "Turn", "compare"]


@dataclass(frozen=True)
class Turn:
    """Beyond this strength of a kind of noise, another design is the best."""

    noise: str
    factor: float  # the kind of noise is so many times as strong as now
    best: str

    def __str__(self) -> str:
        return f"With {self.factor:.2g} times as much {self.noise}, {self.best} becomes the best"


@dataclass(frozen=True)
class Comparison(Shown):
    """What `compare` has found. Print it, `save` it as a page, or ask `what_if`.

    Attributes:
        designs: The diagnosis of every design.
        per: Into how many parts the logical error rate of a shot is divided.
        findings: The most important in sentences.
    """

    designs: dict[str, Diagnosis]
    per: dict[str, float] = field(default_factory=dict)

    _view: ClassVar[str] = "comparison"
    _title: ClassVar[str] = "Which design is best: a ScaLERQEC comparison"
    _needs: ClassVar[tuple[str, ...]] = ("diagnosis",)

    def ler(self, name: str) -> tuple[float, float, float]:
        """The logical error rate of a design and its 95 % interval, in the unit of the comparison."""
        a = self.designs[name].answer
        return (
            self._per_part(name, a.ler),
            self._per_part(name, a.low),
            self._per_part(name, a.high),
        )

    def _per_part(self, name: str, ler: float) -> float:
        return per_round(ler, self.per.get(name, 1), self.designs[name].can_fail)

    @property
    def ranking(self) -> list[str]:
        """The names of the designs, the lowest logical error rate first."""
        return sorted(self.designs, key=lambda name: self.ler(name)[0])

    def ratio(self, name: str, other: str) -> tuple[float, float]:
        """How many times as high the logical error rate of the first one is, and the standard error
        of the logarithm of this factor.
        """
        (a, *x), (b, *y) = self.ler(name), self.ler(other)
        wide = [math.log(high / low) / (2 * Z95) if low > 0 else math.inf for low, high in (x, y)]
        return a / b, math.hypot(*wide)

    def what_if(self, noise: Mapping[str, float] | float) -> dict[str, Change]:
        """The logical error rates of all designs after a change of the noise, see
        `Diagnosis.what_if`. A design without some of this noise is not changed by it.
        """
        if isinstance(noise, Real):
            return {name: self._scaled(name, d.what_if(noise)) for name, d in self.designs.items()}
        if unknown := [kind for kind in noise if kind not in self.kinds]:
            raise ValueError(
                f"no design has noise with the name {unknown[0]!r}: the kinds are "
                f"{', '.join(self.kinds)}"
            )
        return {
            name: self._scaled(
                name,
                d.what_if(
                    {
                        kind: x
                        for kind, x in noise.items()
                        if any(part.name == kind for part in d.budget)
                    }
                ),
            )
            for name, d in self.designs.items()
        }

    def _scaled(self, name: str, change: Change) -> Change:
        return change.part(partial(self._per_part, name), self.ler(name)[0])

    @cached_property
    def kinds(self) -> list[str]:
        """All kinds of noise, those first that matter most in any design."""
        most: dict[str, float] = {}
        for d in self.designs.values():
            for part in d.budget:
                most[part.name] = max(most.get(part.name, -math.inf), part.power)
        return sorted(most, key=lambda kind: -most[kind])

    @cached_property
    def changes(self) -> list[Turn]:
        """For every kind of noise, and for all of it, the next strength in both directions at which
        another design is the best. Only what the samples can tell.
        """
        found, best = [], self.ranking[0]
        for kind in [*self.kinds, "noise"]:
            for factors in STRENGTHS[STRENGTHS > 1], STRENGTHS[STRENGTHS < 1][::-1]:
                for x in map(float, factors):
                    now = self.what_if(x if kind == "noise" else {kind: x})
                    if not all(change.reliable for change in now.values()):
                        break
                    first = min(now, key=lambda name: now[name].ler)
                    if first != best and self._clearly(now, first, best):
                        # as in a file, so that a loaded comparison says the same
                        found.append(Turn(kind, _short(x), first))
                        break
        return found

    def _clearly(self, now: dict[str, Change], first: str, best: str) -> bool:
        error = math.hypot(now[first].error, now[best].error, self.ratio(first, best)[1])
        return math.log(now[best].ler / now[first].ler) > 2 * error if now[first].ler > 0 else False

    @cached_property
    def clear(self) -> bool:
        """Whether the first design of `ranking` is better than the next one by more than chance."""
        first, second = self.ranking[:2]
        ratio, error = self.ratio(second, first)
        # so that among many designs a difference by chance is not claimed more often
        limit = ndtri(1 - 0.025 / math.comb(len(self.designs), 2))
        return bool(math.log(ratio) > limit * error + SAME)

    @cached_property
    def findings(self) -> tuple[str, ...]:
        """What the diagnoses say about the best design and the next one, in sentences."""
        first, second = self.ranking[:2]
        ratio, error = self.ratio(second, first)
        if self.clear:
            low, high = (f"{ratio * math.exp(z * error):.3g}" for z in (-Z95, Z95))
            said = [
                f"{first} is the best: its logical error rate is {ratio:.3g} times lower than that "
                f"of {second}{f' (95 % interval {low} to {high})' if low != high else ''}.",
                *self._cause(first, second),
                *self._cores(first, second),
            ]
        elif error < SAME:
            said = [f"{first} and {second} have the same logical error rate."]
        else:
            said = [
                f"{first} and {second} cannot be told apart yet: the factor between them is "
                f"{ratio:.3g}, with an error of {_percent(error)} %. Give more seconds."
            ]
        said += other_decoders({name: d.answer for name, d in self.designs.items()})
        a, b = self.designs[first], self.designs[second]
        if abs(a.power - b.power) > max(0.1, 3 * math.hypot(a.error, b.error)):
            steep, other = (first, second) if a.power > b.power else (second, first)
            said.append(
                f"{steep} gains more from less noise: its logical error rate grows like the power "
                f"{self.designs[steep].power:.2f} of all noise, that of {other} like "
                f"{self.designs[other].power:.2f}."
            )
        said += [
            f"{turn}."
            for turn in sorted(self.changes, key=lambda turn: abs(math.log(turn.factor)))[:3]
        ]
        # at the same time
        qubits = {name: d.footprint or 0 for name, d in self.designs.items()}
        if self.clear and min(qubits.values()) and qubits[first] > 1.05 * min(qubits.values()):
            small = min(qubits, key=lambda name: qubits[name])
            said.append(
                f"{first} needs {qubits[first]} qubits at the same time, {small} only {qubits[small]}."
            )
        return (*said, *self.warnings)

    @property
    def warnings(self) -> tuple[str, ...]:
        """What is the matter with the decoders, in short: one had no answer for some shots, or is not
        proved. They are the last of the `findings`.
        """
        answers = {name: self.designs[name].answer for name in self.ranking}
        said = [
            f"Decoder of {name}: {in_short(w)}."
            for name, a in answers.items()
            for w in about_shots(a)
        ]
        return (*said, *not_proved(answers.values()))

    def _cause(self, first: str, second: str) -> list[str]:
        """The kinds of noise to which most of the difference of two logical error rates belongs."""
        parts: dict[str, dict[str, tuple[float, float]]] = {}
        for name in (first, second):
            d, (ler, low, high) = self.designs[name], self.ler(name)
            parts[name] = {
                part.name: (
                    ler * part.share,
                    math.hypot(ler * part.error / d.power, part.share * (high - low) / (2 * Z95)),
                )
                for part in d.budget
            }
        none = (0.0, 0.0)
        more = {
            kind: (
                parts[second].get(kind, none)[0] - parts[first].get(kind, none)[0],
                math.hypot(*(parts[name].get(kind, none)[1] for name in (first, second))),
            )
            for kind in self.kinds
        }
        order = sorted(more, key=lambda kind: -more[kind][0])
        most, error = more[order[0]]
        # together with those that may be as important
        named = [k for k in order if most - more[k][0] <= 2 * math.hypot(error, more[k][1])]
        whole = self.ler(second)[0] - self.ler(first)[0]
        if most < 3 * error or len(named) > 3 or sum(more[k][0] for k in named) < whole / 2:
            return []
        sums = (sum(parts[name].get(k, none)[0] for k in named) for name in (second, first))
        there, here = sums
        return [
            f"Most of the additional failures of {second} come with {' and '.join(named)}: by the "
            f"error budgets, {'they stand' if len(named) > 1 else 'it stands'} for a logical error "
            f"rate of {there:.2g} there and of {here:.2g} in {first}."
        ]

    def _cores(self, first: str, second: str) -> list[str]:
        """Whether the failures of the second design need fewer faults."""
        a, b = self.designs[first], self.designs[second]

        def up_to(d: Diagnosis, n: int) -> float:
            return min(1.0, sum(share for size, share in d.sizes.items() if size <= n))

        n = max(b.sizes, key=lambda n: up_to(b, n) - up_to(a, n))
        there, here = up_to(b, n), up_to(a, n)
        error = math.hypot(
            *(math.sqrt(x * (1 - x) / max(d.cores, 1)) for x, d in ((here, a), (there, b)))
        )
        if there - here < max(0.2, 3 * error):
            return []
        few = "only one fault" if n == 1 else f"at most {n} faults"
        return [
            f"{100 * there:.3g} % of the failures of {second} need {few}, and "
            f"{100 * here:.3g} % of those of {first}."
        ]

    def __str__(self) -> str:
        return self._text

    @cached_property
    def event(self) -> str:
        """What the logical error rates are the probabilities of."""
        return together([d.answer.event for d in self.designs.values()])

    @cached_property
    def _text(self) -> str:
        width = max(6, *map(len, self.designs))
        lines = [
            *(f"* {x}" for x in self.findings),
            *([f"event: {self.event}"] if self.event else []),
            "",
            f"{'design':{width}}  {'LER':>9}  {'95 % interval':>20}  {'kept':>6}  power  largest "
            "parts of the budget",
        ]
        for name in self.ranking:
            d, (ler, low, high) = self.designs[name], self.ler(name)
            top = ", ".join(f"{part.name} {100 * part.share:.0f} %" for part in d.budget[:3])
            kept = "" if d.acceptance is None else f"{100 * d.acceptance:.3g} %"
            lines.append(
                f"{name:{width}}  {ler:9.3g}  {f'{low:.2g} to {high:.2g}':>20}  {kept:>6}  "
                f"{d.power:5.2f}  {top}"
            )
        return "\n".join(lines)

    __repr__ = __str__

    def to_dict(self) -> dict[str, Any]:
        """Everything as numbers and text. docs/diagnosis_reference.md says what is where."""
        rows = [
            {
                "name": name,
                "per": self.per.get(name, 1),
                "ler": [*map(_short, self.ler(name))],
                "diagnosis": self.designs[name].to_dict(),
            }
            for name in self.ranking
        ]
        return {
            "format": FORMAT,
            "version": version(),
            "text": self._text,
            "event": self.event,
            "clear": self.clear,
            "findings": [*self.findings],
            "warnings": [*self.warnings],
            "kinds": self.kinds,
            "changes": [
                {"noise": x.noise, "factor": _short(x.factor), "best": x.best} for x in self.changes
            ],
            "designs": rows,
        }

    @classmethod
    def load(cls, file: str | os.PathLike[str]) -> Comparison:
        """Reads what `save` wrote into a .json file.

        The ranking, the findings and the table are as before. `what_if` works with the shots that
        are in the file, which are 2000 of every design at most, and see `Diagnosis.load`.

        Raises:
            ValueError: If it is another kind of file.
        """
        data = opened(file, "saved comparison", FORMAT)
        designs = {row["name"]: Diagnosis.from_dict(row["diagnosis"]) for row in data["designs"]}
        found = cls(designs, {row["name"]: row["per"] for row in data["designs"]})
        # what was found with all shots
        vars(found).update(
            _text=data["text"],
            kinds=data["kinds"],
            changes=[Turn(**x) for x in data["changes"]],
            findings=tuple(data["findings"]),
        )
        if "clear" in data:  # not before 1.3.0
            vars(found)["clear"] = data["clear"]
        return found


def other_decoders(answers: Mapping[str, Answer]) -> list[str]:
    """A sentence if the decoders differ and nobody has asked for that."""
    used = {name: a.decoder for name, a in answers.items()}
    chosen = [name for name, a in answers.items() if a.decoder_reason]
    if len({*used.values()}) < 2 or not chosen:
        return []
    each = ", ".join(f"{decoder} for {name}" for name, decoder in used.items())
    return [
        f"The decoders differ: {each}. ScaLERQEC chose that of {' and '.join(chosen)} itself. A decoder "
        "can make more difference than a circuit: give all of them the same decoder= to compare only "
        "the circuits."
    ]


def compare(
    designs: Mapping[str, Any],
    p: float | None = None,
    *,
    noise: Any = None,
    decoder: Any = None,
    postselect: Iterable[int | str] = (),
    per: Mapping[str, float] | None = None,
    seconds: float = 30.0,
    workers: int = 1,
    seed: int = 0,
    **options: Any,
) -> Comparison:
    """Diagnoses several designs and compares them.

    Args:
        designs: Names and what they stand for: anything that `diagnose` accepts, a finished
            `Diagnosis`, or a dictionary with the arguments of `diagnose`, such as {"source":
            circuit, "decoder": "bposd"}, for what differs between the designs.
        p, noise, decoder, postselect, workers, options: As for `diagnose`, for all designs that do
            not say it themselves, also with ``unproved=True``.
        per: Into how many parts a shot is divided, by name: rounds or logical qubits, for example.
            Then the logical error rates are per part, see `scalerqec.curves.per_round`.
        seconds: For each design, about.
        seed: Starts the random numbers.

    Raises:
        TypeError: If `designs` is no dictionary.
        ValueError: For fewer than two designs, for `per` with names or numbers that make no sense,
            and for circuits that `diagnose` refuses.
    """
    if not isinstance(designs, Mapping):
        raise TypeError(
            "designs must be a dictionary of names and circuits, such as "
            f'{{"A": circuit, "B": another}}, not {type(designs).__name__}'
        )
    if len(designs) < 2:
        raise ValueError("a comparison needs two or more designs, as a dictionary with their names")
    if unknown := [name for name in per or {} if name not in designs]:
        raise ValueError(f"per names a design that is not there: {unknown[0]!r}")
    if not all(isinstance(n, Real) and 0 < n < math.inf for n in (per or {}).values()):
        raise ValueError("per must give positive numbers")
    common = dict(
        p=p,
        noise=noise,
        decoder=decoder,
        postselect=postselect,
        seconds=seconds,
        workers=workers,
        seed=seed,
        **options,
    )
    found = {}
    for name, design in designs.items():
        if not isinstance(design, Diagnosis):
            own = dict(design) if isinstance(design, Mapping) else {"source": design}
            if "source" not in own:
                raise ValueError(f"the design {name!r} has no 'source', the circuit")
            design = diagnose(own.pop("source"), **{**common, **own})
        if not isinstance(design, Diagnosis):
            raise ValueError(
                f"compare is for circuits, and {name!r} is a program with decisions: diagnose explains it"
            )
        found[str(name)] = design
    return Comparison(found, {str(name): float(n) for name, n in (per or {}).items()})
