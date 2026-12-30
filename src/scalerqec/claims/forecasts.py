"""Before a proof: how close its ends can be, and what they have to count. The sampler says it in seconds.

A proof of both ends adds up cases by their number of errors. The lower end has the cases that were counted, and the upper end also everything that was not. The sampler
measures how many shots with n errors give c ≠ L, so it knows before the proof how far that leads. One run is enough for every smaller p.

Nothing here is an end. A value that was measured stands in no theorem.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any

import numpy as np

from ..auto import logical_error_rate
from ..language.shown import Shown
from ..logicalq import Noise, Program, Trial
from ..rare.estimate import poisson_weights

LINES = 9
"""So many rows of the table are printed."""


@dataclass(frozen=True)
class Errors:
    """What the shots with so many errors do.

    Attributes:
        errors: How many errors a shot has.
        often: The probability of so many.
        fails: How likely c ≠ L is then, measured.
        share: Which part of the error rate comes from them.
        low: The lower end, if all cases with so many errors at most are counted, and no other one.
        high: The upper end then: every case that is not counted could have c ≠ L.
        up_to: The largest p for which these ends are within the factor `Forecast.within`.
    """

    errors: int
    often: float
    fails: float
    share: float
    low: float
    high: float
    up_to: float

    @property
    def apart(self) -> float:
        """The upper end divided by the lower one."""
        return self.high / self.low if self.low > 0 else math.inf


class Forecast(Shown):
    """What a proof of both ends of an error rate has to count.

    Attributes:
        name: The program.
        p: The noise that was sampled.
        measured: The error rate and its 95 % interval, with all details of the run.
        within: How far apart the ends may be.
        named: Whether somebody gave the decoder.
    """

    def __init__(
        self, name: str, p: Fraction, measured: Any, within: float, named: bool = True
    ) -> None:
        self.name, self.p, self.measured, self.within = name, p, measured, within
        self.named = named
        self._fails = np.asarray(measured.spectrum.f, dtype=float)
        self._mean = measured.scale * measured.spectrum.total_rate

    def rate(self, p: float | Fraction | None = None) -> float:
        """The error rate at another p, from the same run."""
        return float(self._add(self._times(p))[0].sum())

    def rows(self, p: float | Fraction | None = None) -> list[Errors]:
        """One row for each number of errors, at p or at a smaller one."""
        times = self._times(p)
        counted, left, often = self._add(times)
        rate, rows = counted.sum(), []
        for n, (low, high) in enumerate(zip(np.cumsum(counted), left, strict=True)):
            fails = float(np.nan_to_num(self._fails[n]))
            share = float(counted[n] / rate) if rate else 0.0
            up_to = float(self.p) * self._largest(n)
            rows.append(Errors(n, float(often[n]), fails, share, float(low), float(high), up_to))
        return rows

    @property
    def least(self) -> int | None:
        """The fewest errors that were seen to give c ≠ L."""
        return next((n for n, f in enumerate(self._fails) if f > 0), None)

    def enough(self, p: float | Fraction | None = None) -> Errors | None:
        """The first row whose ends are within the factor `within`."""
        return next((row for row in self.rows(p) if row.apart <= self.within), None)

    def to_dict(self) -> dict[str, Any]:
        """Everything as numbers, for an agent."""
        said = self.measured
        return {
            "name": self.name,
            "p": str(self.p),
            "decoder": str(said.decoder),
            "measured": {k: float(getattr(said, k)) for k in ("ler", "low", "high")},
            "within": self.within,
            "rows": [{**asdict(x), "apart": x.apart if x.low else None} for x in self.rows()],
            "says": self.says,
        }

    @property
    def says(self) -> list[str]:
        """What follows for a proof, in sentences."""
        rows, least = self.rows(), self.least
        if least is None:
            return ["No shot gave c ≠ L: give it more seconds, or more noise."]
        first, most = rows[least], max(rows, key=lambda x: x.share)
        said = [
            f"The fewest errors that were seen to give c ≠ L are {least}. {_percent(first.share)} of the rate comes from them"
            + (
                f", and most of it from {most.errors} errors"
                if most is not first
                else ", more than from any other number"
            )
            + "."
        ]
        if first.share < 1 / self.within:
            said.append(
                f"So a lower end that counts only {least} errors is at least a factor of {1 / first.share:.2g} below the rate."
            )
        if enough := self.enough():
            said.append(
                f"Ends a factor of {enough.apart:.2g} apart need all cases with up to {enough.errors} errors, at p = {self.p}."
            )
        else:
            said.append(f"At p = {self.p} no number of errors here is enough. Take a smaller p.")
        if (few := rows[least]).up_to < self.p:
            said.append(
                f"With {least} errors alone, the ends are within a factor of {self.within:g} for p ≤ {few.up_to:.1e}."
            )
        return said

    @property
    def text(self) -> str:
        """The table and what follows from it."""
        said, rows, least = self.measured, self.rows(), self.least or 0
        end = next((x.errors for x in rows if x.low and x.apart < 1.02), len(rows) - 1)
        table = [
            f"{'errors':>6} {'so many':>9} {'then c ≠ L':>11} {'of the rate':>12}   {'ends, if all up to here are counted':<37} {'within ×' + format(self.within, 'g'):>9}"
        ]
        for x in rows[max(0, least - 1) : end + 1][:LINES]:
            apart = _times(x.apart) if x.low else ""
            ends = f"{f'{x.low:.3g} … {x.high:.3g}':<24}{apart:<13}"
            up_to = f"p ≤ {x.up_to:.1e}" if x.up_to else ""
            table.append(
                f"{x.errors:>6} {_percent(x.often):>9} {_percent(x.fails) if x.fails else '–':>11} {_percent(x.share) if x.share else '–':>12}   {ends} {up_to}"
            )
        head = f"{self.name} at p = {self.p}: ℙ[ c ≠ L ] ≈ {said.ler:.3g} ({said.low:.2g} to {said.high:.2g}), measured with {said.decoder} in {said.seconds:.2g} s"
        after = (
            "-- a forecast from samples, for a proof that puts every case it has not counted into the upper end. "
            "It is no part of a proof. Theorems that count chains, as `surface_memory`, can do with fewer errors"
        )
        if not self.named:
            head += ', the decoder that suits this circuit. For a paper name its own: decoder="pymatching"'
        return "\n".join([head, "", *table, "", *(f"→ {x}" for x in self.says), after])

    def plot(self, axes: Any = None) -> Any:
        """The ends that a proof can reach, against how many errors it counts. Draws with matplotlib, and returns the axes."""
        import matplotlib.pyplot as plt

        axes = plt.subplots(figsize=(6.5, 4.2))[1] if axes is None else axes
        rows = [x for x in self.rows() if x.low > 0]
        rows = rows[: next((i for i, x in enumerate(rows) if x.apart < 1.1), len(rows)) + 1]
        said, rate = self.measured, self.measured.ler
        for x in rows:
            axes.plot(
                [x.errors] * 2,
                [x.low, x.high],
                color="#257de0",
                lw=10,
                alpha=0.45,
                solid_capstyle="butt",
            )
            axes.annotate(
                _times(x.apart),
                (x.errors, x.high),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                color="#191919",
            )
        axes.axhspan(said.low, said.high, color="#f47230", alpha=0.25, lw=0)
        axes.axhline(rate, color="#f47230", lw=1.5)
        axes.annotate(
            "measured",
            (1, rate),
            xycoords=("axes fraction", "data"),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            color="#666666",
        )
        axes.set(
            yscale="log",
            xlabel="errors that a proof counts",
            ylabel="ℙ[ c ≠ L ]",
            xticks=[x.errors for x in rows],
        )
        axes.set_title(f"{self.name}, p = {self.p}: forecast of the ends", loc="left")
        axes.margins(x=0.15, y=0.12)
        for side in ("top", "right"):
            axes.spines[side].set_visible(False)
        return axes

    def _times(self, p: float | Fraction | None) -> float:
        times = 1.0 if p is None else float(p) / float(self.p)
        if not 0 < times <= 1:
            raise ValueError(f"p has to be between 0 and {self.p}, and it is {p}")
        return times

    def _add(self, times: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """For each number of errors: what is added to the rate, the upper end if the cases up to here are counted, and how likely so many are."""
        often = poisson_weights(times * self._mean, len(self._fails) - 1)
        counted = np.nan_to_num(self._fails) * often
        most = np.nan_to_num(self._fails, nan=1.0) * often
        rest = np.concatenate([np.cumsum(often[:0:-1])[::-1], [0.0]])
        rest += max(0.0, 1 - float(often.sum()))
        return counted, np.cumsum(most) + rest, often

    def _largest(self, n: int) -> float:
        """How much of the noise that was sampled may be there, so that the ends with n errors at most are within the factor."""

        def fits(times: float) -> bool:
            counted, high, _ = self._add(times)
            low = counted[: n + 1].sum()
            return bool(low > 0 and high[n] <= self.within * low)

        if fits(1.0) or not np.nan_to_num(self._fails[: n + 1]).any():
            return float(fits(1.0))
        low, high = -12.0, 0.0
        if not fits(10**low):
            return 0.0
        for _ in range(40):
            middle = (low + high) / 2
            low, high = (middle, high) if fits(10**middle) else (low, middle)
        return float(10**low)


def forecast(
    memory: Program | Trial,
    noise: Callable[..., Noise],
    p: float | Fraction | str,
    *,
    within: float = 2,
    seconds: float = 5,
    decoder: Any = None,
    **more: Any,
) -> Forecast:
    """What a proof of both ends has to count, and how close they can be. Ask this before you look for a proof.

    .. code-block:: python

        plan = forecast(memory_program(SurfaceRound)(5, 3), SD6, p="1/1000")
        print(plan)          # a row for each number of errors
        plan.enough(1e-4)    # how many errors are enough at a smaller p
        plan.plot()

    Args:
        memory: A program with a decoder, or a memory.
        noise: A noise model with one open number p.
        p: The largest p that you want to know about. The noise has to be small if p is.
        within: How far apart the ends may be.
        seconds: How long the sampler may take.
        decoder: The decoder, such as "pymatching". For a published number give the one of the paper: without a name it is the best one that suits the circuit, and that can
            have a lower rate.
        more: Other arguments for `logical_error_rate`, such as `seed`.
    """
    trial = memory if isinstance(memory, Trial) else memory.trial(unproved=True)
    here = p if isinstance(p, Fraction) else Fraction(str(p))
    said = logical_error_rate(
        trial, noise=noise(p=here), method="stratified", seconds=seconds, decoder=decoder, **more
    )
    program = trial.program
    values = ", ".join(map(str, program.numbers.values()))
    name = f"{program.definition.name}({values})" if values else program.definition.name
    return Forecast(name, here, said, float(within), decoder is not None)


def _times(x: float) -> str:
    """``× 1.6`` or ``× 4,800``"""
    return f"× {x:.2g}" if x < 99.5 else f"× {float(f'{x:.2g}'):,.0f}"


def _percent(x: float) -> str:
    """``8.4 %``, with two digits."""
    return f"{100 * x:.0f} %" if x >= 0.0995 else f"{100 * x:.2g} %"
