"""The rate for every decoder that takes a smallest set, from the same lines as the rate for the one that the theorem names.

A decoder that finds a smallest set of errors does not say which one it takes if there are several. The lines of the derivation use only that the set is a smallest one.
So another decoder with this promise, which breaks ties in another way, has the same two ends of ``ℙ[E]``.
"""

from __future__ import annotations

from math import comb

from ..language.expressions import Expression, Name, Number
from ..logicalq._noise_lean import text as quoted
from .derived import _power, _times, says
from .fewest import _sum
from .given import GivenDerivation


class EveryDerivation(GivenDerivation):
    """A derivation that counts the sets with 0, 1, …, `size` errors, for each decoder that takes a smallest set."""

    size = 0

    @property
    def every_by(self) -> tuple[str, str, str]:
        """The theorem of the library, the name of what the kernel has counted, and the proofs that it is about the errors of the circuit."""
        raise NotImplementedError

    def _polynomial(self, many: list[int]) -> Expression:
        """``Σ mₖ·pᵏ·(1 − p)ⁿ⁻ᵏ``"""
        raise NotImplementedError

    def _value(self, many: list[int], of: Expression) -> str:
        """The proof for Lean that the sum is this number."""
        raise NotImplementedError

    @property
    def every_ends(self) -> tuple[list[int], list[int], Expression] | None:
        """For so many sets the event happens, at least and at most, and the last part of the upper end. Nothing if the ends of the theorem are not those of the lines."""
        if not (self.low and self.high and self.shared):
            return None
        low, high = ([self.shared.get(k, (0, 0))[i] for k in range(self.size + 1)] for i in (0, 1))
        n, t, tree = self.of.errors.count, self.size + 1, self.of.tree
        rest = _times(Number(comb(n, t)), _power(Name(self.of.parameter), t))
        if tree.low != self._polynomial(low) or tree.high != _sum(self._polynomial(high), rest):
            return None
        return low, high, rest

    @property
    def stated_for_every(self) -> list[str]:
        """The theorem about the rate for each such decoder, as Lean prints it."""
        tree = self.of.tree
        head, *lines, _ = says(self)
        answer, (got,) = tree.answer, tree.decoder.arguments
        return [
            head.replace(tree.name, f"{tree.name}Every", 1),
            *lines,
            f"{answer} ← D({got}), for {self.name} and every other decoder D with",
            f"  {answer} = L(C) if |C| ≤ {self.size}, where C is a smallest set of errors with ∂C = {got}",
        ]

    @property
    def for_every(self) -> list[str]:
        """The theorem about the rate for each such decoder, for Lean."""
        if not (ends := self.every_ends):
            return []
        low, high, rest = ends
        rule, counts, fits = self.every_by
        name, n, t = self.of.tree.name, self.of.errors.count, self.size
        a, b = self._polynomial(low), self._polynomial(high)
        few, more, whole = (self.rate(x) for x in (b, rest, _sum(b, rest)))
        many = 1 + next(i for i, line in enumerate(self.lines) if line.fact.startswith("(.many "))
        *first, last = used = self.shared_by[2]
        uses = " ".join(f"(fun V h => line{i} V (range V h).1 (range V h).2)" for i in used)
        lines = " and ".join((", ".join(map(str, first)), str(last)))
        said = ",\n  ".join(map(quoted, self.stated_for_every))
        return [
            "",
            f"#guard assertion.textForFewest {quoted(f'{name}Every')} {t} = [\n  {said}]",
            f"/-- The ends are the sums over all sets with at most {t} errors, and for the upper one line {many} for those with more. -/",
            f"theorem ends_are (V : Values) (h : assertion.InRange V) : assertion.EndsAre found {n} {t} {counts}.low {counts}.high V := by",
            "  obtain ⟨h0, h1⟩ := range V h",
            f"  have few : poly {n} (found.rate V) (fun k => List.getD {high} k 0) {t} = {few}.at V := {self._value(high, b)}",
            f"  have all : {few}.at V + {more}.at V = {whole}.at V := by unfold {few} {more} {whole}; values",
            f"  exact List.forall_mem_cons.2 ⟨.inl ⟨rfl, {self._value(low, a)}⟩, List.forall_mem_cons.2 ⟨.inr ⟨rfl, (congrArg₂ (· + ·) few (line{many} V h0 h1).1).trans all⟩, List.forall_mem_nil _⟩⟩",
            f"/-- **H-union** over the number of errors, for each decoder of a smallest set, from the lines {lines} -/",
            f"theorem {name}Every : assertion.HoldsForFewest {t} :=",
            f"  {rule} found checked Noise.Checked.fits {self.name}.program_sound {self.name}.program_sized (fun _ => rfl)",
            "    (fun V h => ⟨(range V h).1, (range V h).2.trans (le_of_eq (by simp [found]))⟩) (fun V h => by rw [rate_is]; exact ⟨(range V h).1, (range V h).2.trans (by norm_num)⟩)",
            f"    {counts} {fits}",
            f"    {uses} ends_are",
            f"#print axioms {name}Every",
        ]

    @property
    def after(self) -> list[str]:
        """The theorem about the rate for each such decoder, and those about exactly so many errors."""
        return [*self.for_every, *super().after]


__all__ = ["EveryDerivation"]
