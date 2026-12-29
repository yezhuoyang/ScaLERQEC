"""An assertion of `near.py` for a larger patch, where a sum over all patterns of detectors is not possible.

Both ends come from tables that `scalerqec.certify` finds for the circuit. The lower end holds for every decoder: it adds up pairs of sets of errors with the
same detectors and different values of L, and the answer of a decoder is L for only one of them. The upper end is for the decoders of the assertion: it adds up
the chains of errors that a set close to a lightest one can lose. So the ends are apart, here by a factor of 2 to 4.

The tables are about a circuit with gates, and the assertion is about the program. Lean lists what the errors of both flip, and these lists have to be the same.

A file of this kind has the text of the theorem and then the files of the two tables, each after a line `-- file NAME`. See `parts.py`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cached_property
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ...certify import _model, _strip
from .near import _EACH, _PROPER, Near, _derivation

MANY = 1500
"""With more places than this, Lean sorts both lists of errors before it compares them."""
LOWER, UPPER = "WalksProof", "Above"
"""The last file of each table."""
_ABOVE = """\
import LerProof.LoadFewest
set_option Elab.async false
set_option maxRecDepth 100000
circuit_certificate above "circuit.stim" "certificate.txt"
"""
_ANY = replace(
    _EACH,
    facts=("any", "some"),
    texts=("for every decoder that reads d: ℙ[E]", _EACH.texts[1]),
    before=(*_EACH.before, "theorem each : found.asked.each = true := by decide +kernel"),
    sums=(
        "H_sum_any (S := S) each (by decide) fair lower (by norm_num [Rate.at])",
        _EACH.sums[1].replace("(sum.upper id fun _ => rfl)", "upper"),
    ),
    rules=("H_weaken_any le_rfl (line4 V h)", _EACH.rules[1]),
)


@dataclass(frozen=True)
class Walked(Near):
    """The same assertion as `Near`, with both ends from tables about chains of errors.

    Attributes:
        ends: The lower and the upper end, as decimal numbers. They are given, because the search takes a minute and needs the extra "proofs". The search has to
            find the lower one, and Lean refuses an upper one that is less than what it computes from the table.
    """

    ends: tuple[str, str] = ("0", "1")

    @property
    def low(self) -> Fraction:
        """The lower end."""
        return Fraction(self.ends[0])

    @property
    def high(self) -> Fraction:
        """The upper end."""
        return Fraction(self.ends[1])

    @classmethod
    def of(cls, base: Near) -> Walked:
        """The same assertion with the ends that the search finds: the upper one rounded up to four digits."""
        given = {name: getattr(base, name) for name in Near.__dataclass_fields__}
        open_ = cls(**given)
        walks, chains = open_.search
        unit = 10 ** (3 - math.floor(math.log10(chains.bound)))
        high = Fraction(math.ceil(Fraction(chains.bound) * unit), unit)
        made = cls(**given, ends=(str(walks.bound), str(high)))
        made.__dict__["search"] = open_.search
        return made

    @cached_property
    def search(self) -> tuple[Any, Any]:
        """The table of the lower end and the one of the upper end, as they are found."""
        from scalerqec.certify import _fewest
        from scalerqec.certify._walks import proof

        circuit = self.trial.circuit(noise=self.noise)
        program, errors = _model.read_circuit(circuit), _model.error_model(circuit)[0]
        weight = {(tuple(sorted(at)), o): x for (at, o, _), x in zip(self.edges, self.fine)}
        strip = _strip.find_strip(
            [
                e._replace(
                    weight=weight[tuple(sorted(e.detectors)), sum(1 << o for o in e.observables)]
                )
                for e in _model.matching_graph(errors)
            ]
        )
        chains = _fewest.search(
            strip, _strip.edge_prices(strip, program), tolerance=self.tolerance[0]
        )
        return proof.find_walks(circuit, every=True, shared=True), chains

    @cached_property
    def files(self) -> dict[str, str]:
        """The files of both tables, by their names."""
        from scalerqec.certify import _fewest
        from scalerqec.certify._walks import proof

        walks, chains = self.search
        if walks.bound != self.low:
            raise ValueError(f"{self.name}: the search has the lower end {float(walks.bound)!r}")
        if not self.high * Fraction(99, 100) < chains.bound < self.high * Fraction(101, 100):
            raise ValueError(f"{self.name}: the search has the upper end {chains.bound!r}")
        with TemporaryDirectory() as folder:
            proof.write_walks(Path(folder), walks)
            out = {x.name: x.read_text(encoding="utf-8") for x in Path(folder).iterdir()}
        # Born's rule is applied to the program, and not to this circuit
        del out["WalksResults.lean"]
        last = out[f"{LOWER}.lean"].replace("import WalksResults\n", "")
        out[f"{LOWER}.lean"] = last[: last.index("/-- The lower end for every such decoder")]
        out["certificate.txt"] = _fewest.certificate_text(chains)
        return {f"{UPPER}.lean": _ABOVE, **dict(sorted(out.items()))}

    @property
    def _also(self) -> list[str]:
        return ["LerProof.SameQuick" if self._many else "LerProof.SameLaw", *super()._also]

    @property
    def _many(self) -> bool:
        return len(self.shares) > MANY

    @cached_property
    def _sum(self) -> tuple[list[str], list[str], list[str]]:
        graph, up = "(refined Blossom.board.graph fine)", self.tolerance[0]
        low, high = (f"({x.numerator} / {x.denominator} : ℚ)" for x in (self.low, self.high))
        same = "by decide +kernel"
        if self._many:
            same = f"LerProof.sameQuick_right ({same})"
        return (
            [self._circuit],
            [],
            [
                _PROPER,
                "/-- **The errors of the circuits in both tables flip the same as those of the program.** -/",
                f"theorem above_law : LerProof.sameLaw above.circuit circuit = true := {same}",
                f"theorem run_law : LerProof.sameLaw run.circuit circuit = true := {same}",
                f"theorem order : {graph}.Perm above.graph := List.isPerm_iff.1 (by decide +kernel)",
                "/-- How often every decoder gives another value than L(T), at least -/",
                f"theorem lower (D : ℕ → Option ℕ) : {low} ≤ circuit.expect fun s l => LerProof.ind (D s ≠ some l) :=",
                "  LerProof.Circuit.none_or_other_same run_law (LerProof.Circuit.shows_all _root_.proper) (_root_.lower_errors D)",
                "/-- How often a set close to a lightest one gives another value than L(T), at most -/",
                f"theorem upper : circuit.expect (fun s l => LerProof.ind (¬ ∀ x, {graph}.Best s x {up} → {graph}.observables x = l)) ≤ {high} :=",
                "  Rat.le_trans (LerProof.Circuit.near_same above_law above.chains order (look := id) fun _ => rfl) (by decide +kernel)",
            ],
        )

    def _derived(self, flow: str, about: list[str]) -> list[str]:
        return _derivation(self, self.unit, flow, about, _ANY, right=" right")
