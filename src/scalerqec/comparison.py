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
logical qubits.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from numbers import Real
from typing import Any, ClassVar

import numpy as np
from scipy.special import ndtri

from .curves import per_round
from .diagnosis import Change, Diagnosis, _percent, _short, diagnose
from .logical import cost
from .pages import Shown
from .rare.estimate import Z95

STRENGTHS = np.geomspace(0.1, 10, 81)  # factors for the noise, for `changes`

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
        a, n = self.designs[name].answer, self.per.get(name, 1)
        return tuple(per_round(x, n) for x in (a.ler, a.low, a.high))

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
        now, was = per_round(min(change.ler, 1.0), self.per.get(name, 1)), self.ler(name)[0]
        return Change(now, now / was, change.error, change.kept)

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
                        found.append(Turn(kind, x, first))
                        break
        return found

    def _clearly(self, now: dict[str, Change], first: str, best: str) -> bool:
        error = math.hypot(now[first].error, now[best].error, self.ratio(first, best)[1])
        return math.log(now[best].ler / now[first].ler) > 2 * error if now[first].ler > 0 else False

    @cached_property
    def findings(self) -> tuple[str, ...]:
        order = self.ranking
        first, second = order[:2]
        ratio, error = self.ratio(second, first)
        # so that among many designs a difference by chance is not claimed more often
        sure = math.log(ratio) > ndtri(1 - 0.025 / math.comb(len(order), 2)) * error
        if sure:
            said = [
                f"{first} is the best: its logical error rate is {ratio:.3g} times lower than that "
                f"of {second} (95 % interval {ratio * math.exp(-Z95 * error):.2g} to "
                f"{ratio * math.exp(Z95 * error):.2g})."
            ]
        else:
            said = [
                f"{first} and {second} cannot be told apart yet: the factor between them is "
                f"{ratio:.3g}, with an error of {_percent(error)} %. Give more seconds."
            ]
        a, b = self.designs[first], self.designs[second]
        powers = {d: {part.name: part for part in self.designs[d].budget} for d in (first, second)}
        gaps = {
            kind: (powers[second][kind].power if kind in powers[second] else 0.0)
            - (powers[first][kind].power if kind in powers[first] else 0.0)
            for kind in self.kinds
        }
        kind = max(gaps, key=lambda name: abs(gaps[name]))
        errors = [powers[d][kind].error for d in (first, second) if kind in powers[d]]
        if abs(gaps[kind]) > 3 * math.hypot(*errors):
            said.append(
                f"The error budgets differ most in {kind}: 1 % more of it raises the logical error "
                f"rate of {second if gaps[kind] > 0 else first} by {abs(gaps[kind]):.2g} % more "
                "than that of the other one."
            )
        if abs(a.power - b.power) > 3 * math.hypot(a.error, b.error):
            steep = first if a.power > b.power else second
            said.append(
                f"{steep} gains more from less noise: its logical error rate grows like the power "
                f"{self.designs[steep].power:.2f} of all noise, that of the other one like "
                f"{min(a.power, b.power):.2f}."
            )
        said += [
            f"{turn}."
            for turn in sorted(self.changes, key=lambda turn: abs(math.log(turn.factor)))[:3]
        ]
        # at the same time
        qubits = {
            name: 0 if d.places.model else cost(d.places.circuit).qubits
            for name, d in self.designs.items()
        }
        if sure and min(qubits.values()) and qubits[first] > 1.05 * min(qubits.values()):
            small = min(qubits, key=lambda name: qubits[name])
            said.append(f"{first} needs {qubits[first]} qubits, {small} only {qubits[small]}.")
        return tuple(said)

    def __str__(self) -> str:
        width = max(6, *map(len, self.designs))
        lines = [
            *(f"* {x}" for x in self.findings),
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
        """Everything as numbers and text. docs/diagnosis.md says what is where."""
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
            "format": "scalerqec comparison 1",
            "findings": [*self.findings],
            "kinds": self.kinds,
            "changes": [
                {"noise": x.noise, "factor": _short(x.factor), "best": x.best} for x in self.changes
            ],
            "designs": rows,
        }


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
            not say it themselves.
        per: Into how many parts a shot is divided, by name: rounds or logical qubits, for example.
            Then the logical error rates are per part.
        seconds: For each design, about.
        seed: Starts the random numbers.
    """
    if len(designs) < 2:
        raise ValueError("a comparison needs two or more designs, as a dictionary with their names")
    if unknown := [name for name in per or {} if name not in designs]:
        raise ValueError(f"per names a design that is not there: {unknown[0]!r}")
    if not all(isinstance(n, Real) and n > 0 for n in (per or {}).values()):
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
        found[str(name)] = design
    return Comparison(found, {str(name): float(n) for name, n in (per or {}).items()})
