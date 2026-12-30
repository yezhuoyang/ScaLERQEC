"""An assertion about a program with too many detectors for a sum over all their patterns: a memory of distance 5, or a stability experiment with many rounds.

Both ends of ℙ[ c ≠ L ] come from tables about what the errors of the program flip:

* The lower end holds for every decoder that gets `d`. It is a sum over regions of the detectors, see `Regions`, or over pairs of sets of errors with the same
  `d` and different values of L, as in `Walked`.
* The upper end holds for the decoders of the assertion. It adds up the chains of errors that a set close to a lightest one can lose.

So the two ends are apart, by a factor of 2 to 10. No table has a list of all patterns, so there can be more than a hundred detectors.

`d` has only the detectors that are connected with L. An error that flips others, too, would tell a decoder more, and then the regions are worth less. A decoder that
matches gives the same answer without the others: no edge connects both kinds.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cached_property
from typing import Any, NamedTuple, TypeVar

import stim

from ...certify import Unsupported, _model
from ...certify._regions import MOST, Regions
from ...decoder_language import longest
from ...logicalq import Noise, Program
from .form import ONE_PROGRAM
from .kept import NOTES, timed
from .near import USUAL, Near, bits_of
from .outputs import parities
from .walked import Walked, _unit

C = TypeVar("C", bound="Certified")
P = TypeVar("P", bound="CertifiedProgram")
SCALE = 10_000
"""`Blossom` and the table of the upper end have the same weights: 10000·ln((1 − P)/P), rounded. For more than 64 detectors they are as fine as `Blossom` allows."""
SIZES = (16, 18, MOST)
"""The search tries regions with so many detectors at most."""
CLOSER: dict[str, Any] = {"ratio": (33, 31), "cut": 0.0001, "steps": 30}
"""Smaller steps for a lower end from pairs of sets of errors. The end is a little larger, and Lean has more to compute."""
MANY = 90
"""With more detectors than this the text has the places of the bits of each set, because Lean is slow with many numbers above 2⁶⁴."""
BELOW = "Below"
"""The file with the regions."""


@dataclass(frozen=True)
class Certified(Walked):
    """Both ends of ℙ[ c ≠ L ] for a memory, where the decoder gets the checks that are of the same kind as L.

    Attributes:
        most: The largest number of detectors in a region. With 0 the lower end is from pairs of sets of errors.
        closer: The search for these pairs takes smaller steps. Then the lower end is a little larger, and Lean has more to compute.
    """

    most: int = 0
    closer: bool = False

    @classmethod
    def of(cls: type[C], base: Near) -> C:
        """The same memory with fine weights, a common unit of the shares, and the ends that the search finds."""
        given: dict[str, Any] = {x: getattr(base, x) for x in Near.__dataclass_fields__}
        given["scale"] = SCALE
        return cls(**given).set_up()

    def set_up(self: C, ends: tuple[str, str] | None = None) -> C:
        """The same with weights that are fine enough and a common unit of the shares, and then with these ends, or with the best ones that the search finds."""
        base = replace(self, scale=self._finest)
        rates = [(x / self.p).denominator for row in base._errors.shares for _, x in row]
        # Lean does not reduce a number such as 1.248/3: it is 1248/3000. The noise divides a rate by 15 at most.
        numbers = re.findall(r"\.num \d+ (\d+)", str(base.noisy(base.plain).proof.lean))
        digits = max(map(int, numbers), default=0)
        parts = math.lcm(*rates, 15 * 10**digits if digits else 1)
        base = replace(base, unit=parts * self.p.denominator)
        return replace(base, ends=ends) if ends else base._best()

    @property
    def _finest(self) -> int:
        """The scale of the weights. For many detectors it has two digits and is the largest one for which so many edges weigh less than the paths of `Blossom` may."""
        n = len(self.bits[0])
        if n <= USUAL:
            return SCALE
        heavy = max(math.log((1 - p) / p) for p in self._errors.chances)
        most = math.floor((longest(n + n % 2) - 1) / n / heavy) - 1
        unit = 10 ** (len(str(most)) - 2)
        return most // unit * unit

    def _best(self: C) -> C:
        """The lower end is that of the largest regions, or of smaller ones, or from pairs of sets of errors. A quicker way counts if it is nearly as good."""
        found: list[C] = []
        for most in (0, *SIZES):
            of = replace(self, most=most)
            of.__dict__["_chains"] = self._chains
            try:
                if of._lowest.bound > 0:
                    found.append(of)
            except (ValueError, ArithmeticError, Unsupported):
                continue  # such as a circuit without a pair of sets that the search can use
        if not found:
            raise ValueError(f"{self.name}: no lower end was found")
        highest = max(x._lowest.bound for x in found)
        return next(x for x in found if x._lowest.bound > highest * Fraction(49, 50))._closed()

    @cached_property
    def bits(self) -> tuple[list[list[int]], list[int]]:
        """The results whose sum is each bit of d, and those whose sum is L. The bit `x` that goes in has the number 0."""
        every, logical = bits_of(self.trial.circuit().flattened())
        m = max(x[1] - x[0] for x in every if len(x) == 2)  # so many checks has a round
        known = {b[0] for b in every if len(b) == 1}
        return [x for x in every if (min(x) - 1) % m + 1 in known], logical

    @property
    def _compared(self) -> tuple[int, int]:
        known = [b[0] - 1 for b in self.bits[0] if len(b) == 1]
        if known != [*range(known[0], known[-1] + 1)]:
            raise ValueError(f"{self.name}: the checks that count have no numbers in a row")
        return known[0], known[-1] - known[0]

    @cached_property
    def _bare(self) -> stim.Circuit:
        """The program without its notes."""
        ops = (op for op in self.trial.circuit().flattened() if op.name not in NOTES)
        return stim.Circuit("\n".join(map(str, ops)))

    @cached_property
    def plain(self) -> stim.Circuit:
        """The program without noise, where only the bits of d are detectors."""
        circuit = self._bare.copy()
        detectors, logical = self.bits
        last = 1 + circuit.num_measurements
        for bits in detectors:
            circuit.append("DETECTOR", [stim.target_rec(i - last) for i in bits])
        circuit.append("OBSERVABLE_INCLUDE", [stim.target_rec(i - last) for i in logical], 0)
        return circuit

    @cached_property
    def noised(self) -> stim.Circuit:
        """The same with noise."""
        return self.noisy(self.plain).circuit

    # The lower end

    @cached_property
    def regions(self) -> Regions:
        """The regions of the lower end, and what every decoder loses there."""
        return Regions.search(self._table, self.unit, self.most, table=True)

    @property
    def _table(self) -> _model.Program:
        """The table of the errors as `asCircuit` in Lean has it: every bit is a result, and errors flip results."""
        size = self.graph.detectors

        def fault(v: int, k: int) -> _model.Fault:
            flips = tuple(i for i in range(size + 1) if v >> i & 1)
            return _model.Fault(Fraction(k, self.unit), (), (), flips)

        faults: list[tuple[Any, ...]] = [
            ("noise", [fault(v, k) for v, k in row]) for row in self.shares
        ]
        return _model.Program(faults, [[d] for d in range(size)], [[size]], size + 1)

    @cached_property
    def _lowest(self) -> Any:
        if self.most:
            return self.regions
        return self._pairs(**CLOSER) if self.closer else super()._lowest

    @property
    def _found_low(self) -> Fraction:
        """Four digits are enough."""
        bound = super()._found_low
        unit = _unit(bound)
        return Fraction(math.floor(bound * unit), unit)

    @property
    def _low_files(self) -> dict[str, str]:
        if not self.most:
            return super()._low_files
        lines = ["import LerProof.Regions", "set_option Elab.async false", f"namespace {BELOW}"]
        return {
            "circuit.stim": _model.circuit_text(self.noised),
            f"{BELOW}.lean": "\n".join([*lines, *self.regions.tables(), f"end {BELOW}", ""]),
        }

    # The table of the program has its rows in the order of the circuit, so Lean compares both in one walk. To sort the errors would need 4 GB for 1500 places.
    _linked = "table"
    _compares = "LerProof.SameLaw"

    @property
    def _many(self) -> bool:
        return self.graph.detectors > MANY

    @property
    def _apart(self) -> list[str]:
        return ["-- part Known"] * self._many

    def _law(self, name: str, table: str) -> str:
        return f"theorem {name} : LerProof.sameTable {table} {self.unit} {self.graph.detectors} 1 shares = true := by decide +kernel"

    @property
    def _low_lines(self) -> tuple[list[str], list[str]]:
        if not self.most:
            laws, lines = super()._low_lines
            return laws, [*lines[:-1], f"  Rat.le_trans (by decide +kernel) ({lines[-1].strip()})"]
        says = "/-- **The errors of the circuit in the table flip the same as those of the program.** -/"
        table = f"{self.unit} {self.graph.detectors} shares"
        return [says], self.regions.last(space=f"{BELOW}.", table=table)

    @property
    def _sharp(self) -> str:
        """The rates can have many digits, so the weights come from the first 60 binary digits of each probability. The number after it says how many edges there are."""
        return f"Weighs.sharp_short 60 {(len(self.edges) - 1).bit_length() - 1} (by decide +kernel)"

    @property
    def _also(self) -> list[str]:
        return [
            *(["LerProof.Regions"] * bool(self.most)),
            "LogicalQ.SameTable",
            "LogicalQ.WeighsShort",
            *super()._also,
        ]


class Given(NamedTuple):
    """A program with its numbers, as `Near` needs it."""

    program: Program

    def circuit(self, noise: Noise | None = None) -> stim.Circuit:
        """The circuit of the program."""
        return self.program.trial(unproved=True).circuit(**({"noise": noise} if noise else {}))


@dataclass(frozen=True)
class CertifiedProgram(Certified):
    """The same for a program that is no memory. It gives the bit `L` and the bits `d`, which the decoder gets, and nothing goes in.

    Attributes:
        gets: The name of the bits that the decoder gets.
        logical: The name of the bit L.
    """

    gets: str = "d"
    logical: str = "L"

    link = ONE_PROGRAM
    _right = "Experiment.right_none rfl"

    @classmethod
    def at(
        cls: type[P],
        name: str,
        program: Program,
        noise: Noise,
        p: Fraction,
        *,
        delta: Fraction = Fraction(1, 100),
        ends: tuple[str, str] | None = None,
        most: int = 0,
        closer: bool = False,
    ) -> P:
        """The theorem about this program with this noise.

        Args:
            name: The name of the theorem.
            program: The program with its numbers.
            noise: The noise. The value of p is in it.
            p: The same value.
            delta: How much heavier than a lightest set the edges of a decoder may be.
            ends: Both ends, if they are known. Else the search finds them.
            most: For these ends: the largest number of detectors in a region, or 0 if the lower end is from pairs of sets of errors.
            closer: The search for these pairs takes smaller steps.
        """
        trial: Any = Given(program)
        base = cls(name, trial, noise, p, 0, 1, delta, scale=SCALE, most=most, closer=closer)
        return base.set_up(ends)

    @cached_property
    def bits(self) -> tuple[list[list[int]], list[int]]:
        """The results whose sum is each bit of d, and those whose sum is L."""
        program = self.trial.program
        (logical,) = parities(program, self.logical)
        return [[1 + i for i in x] for x in parities(program, self.gets)], [1 + i for i in logical]

    @cached_property
    def _names(self) -> list[str]:
        return [n for typed in self.trial.program.cases[0].returned for n in typed.names]

    @property
    def _memory(self) -> str:
        return timed(self.trial.program)

    @property
    def _event(self) -> str:  # type: ignore[override]
        return f".unequal (.is (.all {len(self._names)})) (.is (.all {self._names.index(self.logical)}))"

    @property
    def _call(self) -> str:
        given = ", ".join(f'⟨"{n}", none⟩' for n in self._names)
        return f'returns := [{given}], calls := "{self.title}", takes := [], program := .timed Checked.program Checked.steps'

    @property
    def _flow(self) -> str:
        return f"{{ any state }} {', '.join(self._names)} ← {self.title}() with errors T {{ {self.gets} = ∂T, L(T) = {self.logical} }}"

    @property
    def reads(self) -> str:
        """The bits that the decoder gets, by the number of this name."""
        return f".output {self._names.index(self.gets)}"

    @property
    def spec(self) -> str:
        """The assertion as people read it. Lean compares this text with the one that it writes itself."""
        event, end = self._says
        return f"""\
theorem {self.name} (p : ℝ)
p = {self.p}
{{ any state }}
{event}
{", ".join(self._names)} ← {self.title}()
{chr(10).join(self._noise)}
c ← D({self.gets}), for Blossom and every other decoder D with
  c = L(C), where ∂C = {self.gets}, and C is at most {self.delta} heavier than a lightest such set of edges
  an edge with the probability P under {self._noise[0]} weighs ln((1 − P)/P){end}"""
