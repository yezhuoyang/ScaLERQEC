"""Theorems about exactly `k` errors, from the same lines as the ends of ``ℙ[E]``.

If all errors have one kind and one probability `p`, all sets with `k` errors are equally likely. So the probability of the event, given that exactly `k` errors
happen, is the share of the sets for which it happens, and this number is the same for every `p`.
"""

from __future__ import annotations

from collections.abc import Sequence
from math import comb

from ..logicalq._noise_lean import text as quoted
from .alike import Alike
from .derived import Derivation, says


def _among(places: Sequence[int]) -> str:
    """``{0..7}``, or ``{1, 3}``, as Lean prints it."""
    first, last = places[0], places[-1]
    if first < last and [*places] == [*range(first, last + 1)]:
        return f"{{{first}..{last}}}"
    return f"{{{', '.join(map(str, places))}}}"


class GivenDerivation(Derivation):
    """A derivation with lines that also say for how many of the sets with exactly `k` errors the event happens."""

    @property
    def shared(self) -> dict[int, tuple[int, int]]:
        """For ``|T| = k``: how many of these sets the event happens for, at least and at most, for every decoder of a smallest set."""
        raise NotImplementedError

    @property
    def shared_by(self) -> tuple[str, str, tuple[int, ...]]:
        """The theorem of the library with its first arguments, the proofs that the errors are those of the circuit, and the lines that it uses."""
        raise NotImplementedError

    @property
    def one_kind(self) -> bool:
        """Whether all errors have one kind and the probability `p`, for all `p` up to some number below 1."""
        e, tree = self.of.errors, self.of.tree
        simple = len(tree.range) == 1 and str(tree.range[0]).startswith("0 ≤ ") and self.most < 1
        one = e.errors == e.parts == 1 and not e.shares and not isinstance(self.of, Alike)
        return one and not tree.on and simple

    @property
    def able(self) -> str:
        """What ``T`` is here, as Lean prints it: which places can have an error, and how likely it is."""
        p, n = self.of.parameter, self.of.errors.count
        places = self.of.kinds[1] if self.of.kinds else ()
        if len(set(places)) == n:
            return f"T ⊆ {_among(places)}, each qubit with probability {p}, independent"
        return f"T: {n} places, each with probability {p}, independent"

    def stated(self, k: int) -> list[str]:
        """The theorem about exactly `k` errors, as Lean prints it."""
        (a, b), m, tree = self.shared[k], comb(self.of.errors.count, k), self.of.tree
        head, bounds, known, _, *programs, _ = says(self)
        asks = f"ℙ[ {self.event} | |T| = {k} ]"
        p, answer, (got,) = self.of.parameter, tree.answer, tree.decoder.arguments
        return [
            head.replace(tree.name, f"{tree.name}Given{k}", 1),
            bounds.replace("0 ≤ ", "0 < ", 1),
            known,
            f"{{ {asks} = {a}/{m} }}" if a == b else f"{{ {a}/{m} ≤ {asks} ≤ {b}/{m} }}",
            f"  the value is the same for every such {p}",
            *programs,
            f"  T ≔ the places where {tree.noise} puts an error",
            f"{answer} ← D({got}), for {self.name} and every other decoder D with",
            f"  {answer} = L(C), where C is a smallest set of errors with ∂C = {got}",
        ]

    @property
    def after(self) -> list[str]:
        """The theorems about exactly so many errors."""
        if not self.shared:
            return []
        name, own, n = self.of.tree.name, self.name, self.of.errors.count
        rule, fits, used = self.shared_by
        *first, last = map(str, used)
        uses = " ".join(f"(fun V h => line{i} V (range V h).1 (range V h).2)" for i in used)
        lines = [
            "",
            f"/-- Each place has at most one kind of error, always with the rate {self.of.parameter}, and {n} places have one. -/",
            "theorem one_kind : assertion.noise.oneKind found.parameter (Placed.sites (placed assertion.resting (clean (unroll assertion.circuit)))) found.places.length = true := by decide +kernel",
            "-- What T is here",
            f"#guard assertion.placesGiven found.parameter = {quoted(self.able)}",
        ]
        for k, (a, b) in self.shared.items():
            this, m = f"{name}Given{k}", comb(n, k)
            text = ",\n  ".join(map(quoted, self.stated(k)))
            lines += [
                "",
                f"def given{k} : Given := {{ name := {quoted(this)}, errors := {k}, low := {a}, high := {b}, sets := {m} }}",
                f"#guard assertion.textGiven given{k} = [\n  {text}]",
                f"/-- **H-share**, for each decoder of a smallest set, from the lines {', '.join(first)} and {last} -/",
                f"theorem {this} : assertion.HoldsGiven given{k} :=",
                f"  {rule} given{k} checked Noise.Checked.fits {own}.program_sound {own}.program_sized (fun _ => rfl) rfl (by decide +kernel) (by decide) rfl",
                f"    {fits} (by decide +kernel) (by decide +kernel)",
                f"    {uses}",
                f"#print axioms {this}",
            ]
        return lines


__all__ = ["GivenDerivation"]
