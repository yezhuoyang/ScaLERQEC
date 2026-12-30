"""The noise of :func:`scalerqec.certify.every_surface_memory`: any model whose rates are multiples of one ``p``.

:func:`rates_of` reads the rates of a noise model of ScaLERQEC. `Rates` is the same as ``Rates`` in ``LerProof/EveryRates.lean``, and its
prices are those of ``LerProof/EveryModel.lean``. :func:`strengths_of` looks for the numbers of the upper end, and Lean's kernel checks them.
"""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
from functools import cache
from math import ceil, exp, floor, lcm, log
from typing import TYPE_CHECKING, Any, NamedTuple

from ..QEC.noisemodel import NoiseModel, SD6NoiseModel, SI1000NoiseModel

if TYPE_CHECKING:
    import stim

Model = Callable[[float], NoiseModel]
"""From the strength p to the noise, such as the class `scalerqec.SI1000NoiseModel`."""


class Strength(NamedTuple):
    """The numbers of the upper end for one strength of the noise.

    Attributes:
        limit: The line of the theorem is about every ``p`` up to this one: p₀.
        gain: The upper end is so many times smaller for one more distance: μ.
        constant: K.
        x: One more number for Lean: at p₀, a step without an error costs 1/x.
    """

    limit: Fraction
    gain: Fraction
    constant: Fraction
    x: Fraction


class Rates(NamedTuple):
    """The rates of a noise model, as whole numbers over `unit`, times ``p``.

    Attributes:
        unit: What the other numbers are divided by.
        gate: Each of the 15 errors of a gate with two qubits.
        idle: Each of the 3 errors of a qubit without a gate, in one step.
        waits: Each of the 3 errors of a data qubit while the checks are measured and prepared, once for each layer of such errors.
        measure: A measurement tells the other value.
        reset: A preparation makes the other state.
    """

    unit: int
    gate: int
    idle: int
    waits: tuple[int, ...]
    measure: int
    reset: int

    @property
    def name(self) -> str:
        """How the theorem calls it: SD6, SI1000, or Noise for any other one."""
        return {rates_of(SD6NoiseModel): "SD6", rates_of(SI1000NoiseModel): "SI1000"}.get(
            self, "Noise"
        )

    @property
    def called(self) -> str:
        """The name, or the rates if it has none."""
        return self.name if self.name != "Noise" else f"({self})"

    def __str__(self) -> str:
        """The rates in words, as they are written in the table of a noise model."""
        whole = {
            "gate": 15 * self.gate,
            "idle": 3 * self.idle,
            "measure": self.measure,
            "reset": self.reset,
        }
        parts = [f"{k} {times_p(Fraction(x, self.unit))}" for k, x in whole.items()]
        waits = " and ".join(times_p(Fraction(3 * w, self.unit)) for w in self.waits)
        return ", ".join([*parts[:2], f"wait {waits or 0}", *parts[2:]])

    # the prices of `LerProof/EveryModel.lean`

    @property
    def one(self) -> int:
        """A gate has an X on one given qubit, and not on the other."""
        return 4 * self.gate

    @property
    def still(self) -> int:
        """A qubit without a gate has an X."""
        return 2 * self.idle

    def onward(self, near: bool, far: bool) -> int:
        """All steps from a place to the next level."""
        one, still, rest = self.one, self.still, 2 * sum(self.waits)
        spread = max(3 * one, still)

        def through(x: int, y: int) -> int:
            return max(self.reset + x, y + self.measure, rest + x + y)

        start, end = (0 if near else one), (still if far else one)
        across = through(spread + (0 if far else one), spread + (still if near else one))
        late = (still if near else one) + (0 if far else one) + one + max(still, one)
        return across + through(start, end) + late + start + end

    @property
    def side(self) -> int:
        """All steps from the near side to a place."""
        return self.onward(True, False)

    @property
    def inner(self) -> int:
        """All steps from a place to the next level, away from the sides."""
        return self.onward(False, False)

    @property
    def ahead(self) -> int:
        """All steps from a place to the next level, which can be the far side."""
        return max(self.inner, self.onward(False, True))

    @property
    def level(self) -> int:
        """All steps from a place on its level."""
        held = self.reset + self.measure + 2 * self.one + 2 * max(self.still, self.one)
        return 2 * held + 4 * self.one

    @property
    def shakes(self) -> Fraction:
        """What flips every data qubit in every layer at least, times p."""
        return Fraction(min(self.reset, self.measure, 2 * max(self.waits, default=0)), self.unit)

    @property
    def most(self) -> Fraction:
        """Up to this p, all rates are probabilities, and every flip has at most the probability 1/2."""
        parts = (
            15 * self.gate,
            3 * self.idle,
            2 * self.measure,
            2 * self.reset,
            *(4 * w for w in self.waits),
        )
        return min(Fraction(self.unit, max(*parts, 1)), Fraction(1))

    @property
    def lean(self) -> str:
        """The rates as Lean reads them."""
        return f"⟨{self.unit}, {self.gate}, {self.idle}, {list(self.waits)}, {self.measure}, {self.reset}⟩"


def times_p(x: Fraction) -> str:
    """A rate as text: 2p/3."""
    if not x:
        return "0"
    top = "p" if x.numerator == 1 else f"{x.numerator}p"
    return top if x.denominator == 1 else f"{top}/{x.denominator}"


@cache
def rates_of(noise: Model) -> Rates:
    """The rates of a noise model as multiples of ``p``.

    Raises:
        ValueError: If a rate is no multiple of p, or if the model has noise that the theorem does not know.
    """
    from ..codes import surface_code

    found: list[dict[str, Fraction]] = []
    for p in (2.0**-10, 2.0**-13):
        model = noise(p)
        if not isinstance(model, NoiseModel):
            raise TypeError(
                f"the noise has to be a function from p to a NoiseModel, such as SI1000NoiseModel, and it gives {type(model).__name__}"
            )
        rates = {k: Fraction(x) / Fraction(p) for k, x in model.rates.items() if x}
        near = {k: x.limit_denominator(10**6) for k, x in rates.items()}
        if any(abs(near[k] / x - 1) > Fraction(1, 10**14) for k, x in rates.items()):
            raise ValueError("each rate has to be a multiple of p with a small denominator")
        found.append(near)
    if found[0] != found[1]:
        other = sorted(
            k for k in found[0].keys() | found[1].keys() if found[0].get(k) != found[1].get(k)
        )
        raise ValueError(f"the rates have to be multiples of p, and these are not: {other}")
    if found[0].get("p_after_meas"):
        raise ValueError(
            "the theorem has flips before a measurement, and not the noise p_after_meas after it"
        )
    circuit = surface_code(3).memory(2, basis="Z", common_readout=True)
    names = ("p_2q", "p_meas", "p_reset", "p_idle", "p_resonator_idle")
    given = {k: float(found[0].get(k, 0)) * p for k in names}
    if str(NoiseModel(p, p_1q=0, **given).apply(circuit)) != str(model.apply(circuit)):
        raise ValueError(
            "this model does not have one rate for each of: gate, idle, wait, measure, reset"
        )
    gate, measure, reset, idle, wait = (found[0].get(k, Fraction(0)) for k in names)
    each = [gate / 15, idle / 3, idle / 3, wait / 3, measure, reset]
    unit = lcm(*(x.denominator for x in each))
    whole = [int(x * unit) for x in each]
    if not any(whole):
        raise ValueError("this model has no noise")
    return Rates(unit, whole[0], whole[1], tuple(x for x in whole[2:4] if x), whole[4], whole[5])


# the numbers of the upper end


def _squares(z: Any, k: Any, n: int) -> Any:
    """All gaps that lead n levels: `squares` in Lean."""
    i = 1 / (1 - z)
    return (n + k) ** 2 * i + 2 * (n + k) * z * i**2 + z * (1 + z) * i**3


def _closes(x: Any, gain: Any, p: Any, prices: tuple[Any, Any, Any]) -> Any:
    """What all gaps from one place and one error behind them cost. It has to be at most 1."""
    ahead, level, inner = prices
    error, k = ahead * gain + level + inner / gain, 1 + 2 / (x - 1)
    down, up = 1 / (gain * x), gain / x
    return p * x * error * (down * _squares(down, k, 1) + _squares(up, k, 0))


def _largest(x: float, p: float, prices: tuple[float, float, float]) -> float:
    """The largest gain for this x."""
    low, high = 1.0, x * 0.9999
    if _closes(x, low, p, prices) > 1:
        return 0.0
    for _ in range(40):
        middle = (low + high) / 2
        low, high = (middle, high) if _closes(x, middle, p, prices) <= 1 else (low, middle)
    return low


def strength(rates: Rates, p: Fraction) -> Strength | None:
    """The numbers with the largest gain at p₀ = p, rounded to the safe side. None if there are none with a gain."""
    prices = tuple(Fraction(x, rates.unit) for x in (rates.ahead, rates.level, rates.inner))
    rough = tuple(map(float, prices))
    most = log(8 / float(p) ** 0.6)
    low, step = 0.2, (most - 0.2) / 60
    best = 0.0
    for _ in range(4):  # around the best place, with smaller and smaller steps
        places = [low + i * step for i in range(1, 61)]
        gains = [_largest(exp(z), float(p), rough) for z in places]  # type: ignore[arg-type]
        best = max(gains)
        middle = places[gains.index(best)]
        low, step = max(middle - 2 * step, 0.01), step / 15
    if best <= 1:
        return None
    x = Fraction(round(100 * exp(middle)), 100)
    gain = Fraction(floor(1000 * _largest(float(x), float(p), rough)), 1000)  # type: ignore[arg-type]
    while gain > 1 and _closes(x, gain, p, prices) > 1:  # type: ignore[arg-type]
        gain -= Fraction(1, 1000)
    if gain <= 1:
        return None
    ahead, level, inner = prices
    error = ahead * gain + level + inner / gain
    constant = p * x * Fraction(rates.side, rates.unit) * gain + p * x * error * gain / (x - gain)
    return Strength(p, gain, Fraction(ceil(10000 * constant), 10000), x)


FINE = (*range(10, 20), *range(20, 100, 5))
COARSE = (10, 12, 15, 20, 25, 30, 40, 50, 70)
"""The first two digits of 1/p₀ in `strengths_of`, near the largest p₀ and for smaller ones."""


def strengths_of(rates: Rates) -> tuple[Strength, ...]:
    """The numbers for the largest p₀ with two digits in 1/p₀ and a gain of 1.1, and for some smaller ones down to 1/10⁶."""
    some = [n * 10**k for k in range(5) for n in range(10, 100)]  # 1/p₀
    some = [n for n in some if n * rates.most >= 1]
    low, high = 0, len(some) - 1  # the first one that is good, by halves
    while low < high:
        middle = (low + high) // 2
        found = strength(rates, Fraction(1, some[middle]))
        good = found is not None and found.gain >= Fraction(11, 10)
        low, high = (low, middle) if good else (middle + 1, high)
    first = some[low]
    chosen = [first]
    for n in some[low + 1 :]:
        steps = FINE if n <= 2 * first else COARSE if n <= 15 * first else (10, 20, 50)
        if int(str(n)[:2]) in steps:
            chosen.append(n)
    lines = [strength(rates, Fraction(1, n)) for n in [*chosen, 10**6]]
    return tuple(x for x in lines if x is not None)


# the graph of the decoder


def full_graph(distance: int, rounds: int) -> stim.DetectorErrorModel:
    """The detector error model with all steps of this memory: SD6 has each of them."""
    from ..codes import surface_code

    circuit = surface_code(distance).memory(rounds, basis="Z", common_readout=True)
    return SD6NoiseModel(1e-3).apply(circuit).detector_error_model(decompose_errors=True)
