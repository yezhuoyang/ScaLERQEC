"""Theorems about a decoder whose answer needs no more errors than the ones that happened: BP+OSD with one turn and a sweep.

:func:`~scalerqec.decoders.one_turn_sweep` does not promise a smallest set of errors for every syndrome. Its proof says: the answer is
``L(C)`` for errors ``C`` with the same syndrome, and ``|C| ≤ |T|`` if at most one error of ``T`` is outside of the basis that the
elimination finds. For at most three errors this is so in some graphs, **because the errors come first: more of their checks fire**.
:func:`ordered` finds out whether a graph is one of them, and the kernel of Lean looks at the same facts again. They are about the graph
alone. No syndrome is looked at, and nothing that the decoder computes.

If all smallest sets ``z`` that no check sees, but the event, have ``2·k`` errors, such a ``C`` is a smallest set for each ``T`` with at most
`k` errors. So both ends of ``ℙ[E]`` have the same first term.
"""

from __future__ import annotations

from functools import cached_property
from itertools import combinations
from math import comb

from ..decoder_language import WrittenProgram
from ..decoder_names import Graph
from ..language.expressions import Expression, Number
from .derived import _power, _times
from .fewest import FewestDerivation, Unseen, _sum, _unequal
from .runs import NoRule, OtherEnd

SWEEPS = (
    "{{ any s }} {} {{ c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s ∧ |T ∖ B| ≤ 1 → |C| ≤ |T| }}"
)
"""What ``DecoderProof/OneTurnSweep.lean`` proves about the decoder, for every graph. ``B`` is the basis that the elimination finds for ``s``."""


def ordered(graph: Graph) -> int:
    """For so many errors at most one is outside of the basis, for every syndrome: 3, 2, or 0 if the argument is not for this graph.

    Two errors: each flips at least three checks, and two of them share at most one. Three errors: no error flips two checks more than
    another. And if an error is not at a check, it does not meet three errors there of which two flip three checks.
    """
    ends = [frozenset(d) for d, *_ in graph.edges]
    near = [[e for e, d in enumerate(ends) if v in d] for v in range(graph.detectors)]
    if any(len(d) < 3 for d in ends) or any(len(a & b) > 1 for a, b in combinations(ends, 2)):
        return 0
    if max(map(len, ends)) > min(map(len, ends)) + 1:
        return 2
    for v, here in enumerate(near):
        for e in ends:
            met = [] if v in e else [a for a in here if ends[a] & e]
            if len(met) > 2 and sum(len(ends[a]) == 3 for a in met) > 1:
                return 2
    return 3


class FirstSets(Unseen):
    """The sets ``z`` with ``|z| ≤ 2·k``, if none of them has fewer than ``2·k`` errors."""

    @cached_property
    def sizes(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """The size with the number of its sets, and the next even one, which nobody looks for."""
        found, size = [*self.many.items()], 2 * self.most
        if [x for x, _ in found] != [size]:
            raise NoRule(
                f"the sets of at most {size} errors that no check sees, but the event, have the sizes "
                f"{', '.join(map(str, self.many)) or 'of no set'}: the rule is for sets of {size} errors only"
            )
        return found[0], (size + 2, 0)

    def lean(self, halves: bool) -> list[str]:
        """The search in Lean. It finds sets of one size only."""
        *lines, small = super().lean(halves)
        small = small.replace("counted.small ", f"counted.small (K := {self.most}) ")
        return [
            *("  sets₂ := []" if x.startswith("  sets₂") else x for x in lines),
            f"  ({small.strip()}).only",
        ]


class NoMoreDerivation(FewestDerivation):
    """A derivation that uses that the answer needs no more errors than the ones that happened."""

    facts, about = "NoMoreFact", "assertion found unseen"
    flow, whole = "(.of (.fact .flow))", "(.of (.fact {}))"
    of_flow = "H_flow_fewest (S := unseen) (V := V)"
    own, also = ("answers",), (SWEEPS.format("↦"),)
    imports = ("import LogicalQ.StepsNoMore",)
    shown = "unseen.textNoMore assertion found"

    @property
    def meanings(self) -> tuple[str, ...]:  # type: ignore[override]
        """What no answer means, and what ``B``, ``z`` and ``F`` are."""
        most = self.unseen.most
        return (
            "c = ⊥ if the decoder has no answer, and then E happens",
            "B ≔ the basis that the elimination finds for s: errors with more fired checks come first",
            f"z ranges over all sets of errors with ∂z = 0, L(z) ≠ 0 and |z| ≤ {2 * most}",
            f"F ranges over families of errors T with |T| = {most}, one ∂T, and another L(T) for each T ∈ F",
        )

    @cached_property
    def unseen(self) -> Unseen:
        """The sets of errors that no check sees."""
        e = self.of
        if e.tree.on:
            raise NoRule(f"noise on some of the qubits has no rule for what {self.name} promises")
        if e.errors.errors != 1 or e.errors.parts != 1:
            raise NoRule("the rule is for one error at each place")
        if not _unequal(e.event):
            raise NoRule("the event is not that one or another logical qubit has the other sign")
        most = min(ordered(self.decoder.graph), e.errors.count - 1)
        if not most:
            raise NoRule(
                f"{self.name} finds the errors if they come first in its order. The proof of this is for graphs where each error flips three "
                "checks or more, and two errors share at most one"
            )
        flips = tuple(x for (x,) in e.errors.flips)
        for k in range(1, most):  # a smaller k, if there are smaller sets
            if FirstSets(flips, e.errors.detectors, k).many:
                most = k
                break
        return FirstSets(flips, e.errors.detectors, most)

    def add(self, fact: str, text: str, rule: str) -> int:
        """A line. Those that stand in ``StepsFewest.lean`` are ``.of`` one of them."""
        theirs = (".answers", ".alike", "(.many", "(.low")
        rule = rule.replace("H_halves ", "H_halves (e := assertion) (V := V) ")
        return super().add(f"(.of {fact})" if fact.startswith(theirs) else fact, text, rule)

    @property
    def shared_by(self) -> tuple[str, str, tuple[int, ...]]:
        """From what the decoder promises, all small sets, and their halves."""
        at = {line.fact: i for i, line in enumerate(self.lines, 1)}
        used = [at.get(x, 0) for x in (".smallest", ".sets", "(.of .alike)")]
        return "assertion.holds_no_more found unseen", "fitting one_kind", (*used,)

    def _sets(self) -> int:
        """All small sets."""
        size, many = self.unseen.sizes[0]
        return self.add(
            ".sets",
            f"each z with ∂z = 0, L(z) ≠ 0 and |z| ≤ {size} is one of {many} sets of {size} errors",
            "H_search_first small (by decide +kernel)",
        )

    def _above(self, wanted: Expression, both: bool) -> int:
        """``ℙ[E] ≤ …``"""
        if both:
            raise OtherEnd(f"what {self.name} promises gives an upper end, and no exact rate")
        name, k, n = self.name, self.unseen.most, self.unseen.count
        sweeps = self.add(
            f"(.sweeps {name}.board)",
            SWEEPS.format(name),
            "H_decoder_sweeps rfl rfl sweeps",
        )
        first = self.add(
            f"(.first {name}.board)",
            f"∀ T, |T| ≤ {k}: |T ∖ B| ≤ 1, for the errors of T come first: more of their checks fire",
            "H_order rfl sparse thin (by decide)",
        )
        answers = self.add(
            ".answers",
            f"∀ T, |T| ≤ {k}: {{ s = ∂T }} {name} {{ c ≠ ⊥ }}",
            f"H_decoder_answers (S := unseen) (V := V) {name}.program_answers (fun _ _ => trivial)",
        )
        more = self.add(
            ".noMore",
            f"∀ T, |T| ≤ {k}: {{ s = ∂T }} {name} {{ ∃ C, ∂C = ∂T ∧ c = L(C) ∧ |C| ≤ |T| }}",
            f"H_no_more line{sweeps} line{first} line{answers}",
        )
        sets = self._sets()
        smallest = self.add(
            ".smallest",
            f"∀ T, |T| ≤ {k}: {{ s = ∂T }} {name} {{ ∃ C, ∂C = ∂T ∧ c = L(C) ∧ ∀ M, ∂M = ∂T → |C| ≤ |M| }}",
            f"H_smallest fitting line{more} line{sets}",
        )
        few = self.add(
            ".few",
            f"∀ T, |T| < {k}: {{ s = ∂T }} {name} {{ ¬E }}",
            f"H_few fitting (by decide +kernel) line1 line{smallest} line{sets}",
        )
        alike = self._groups_of_halves()
        of, text, value = self._first()
        just = self.add(
            f"(.just {self.rate(of)})",
            f"ℙ[ E ∧ |T| = {k} ] ≤ {text}",
            f"H_groups_just fitting (by decide +kernel) {self.small} line1 line{smallest} line{sets} line{alike} ({value})",
        )
        most = _times(Number(comb(n, k + 1)), _power(self.p, k + 1))
        r = self.rate(most)
        rest = self.add(
            f"(.many {r})",
            f"ℙ[ |T| > {k} ] ≤ C({n}, {k + 1})·{_power(self.p, k + 1)} = {most}",
            f"H_many fitting {self.small} ({self._chance(r, n, k + 1)})",
        )
        whole = _sum(of, most)
        last = self.rate(whole)
        line = self.add(
            self.whole.format(f"(.bound false .le {last})"),
            f"ℙ[E] ≤ {whole}",
            f"H_union_just line{few} line{sets} line{just} line{rest} (by unfold {self.rate(of)} {r} {last}; values)",
        )
        return self._weaker(whole, wanted, line, both, 1)

    @property
    def before(self) -> list[str]:
        """The facts about the graph, and what the decoder promises for it."""
        name = self.name
        return [
            *super().before,
            "open DecoderProof.IR.Named in",
            "/-- Each error flips at least three checks, and two errors share at most one. -/",
            f"theorem sparse : {name}.board.Sparse := Board.sparse_right (by decide +kernel)",
            "open DecoderProof.IR.Named in",
            "/-- An error that is not at a check does not meet three errors there of which two flip three checks. -/",
            f"theorem thin : {name}.board.Thin := Board.thin_right (by decide +kernel)",
            f"/-- {name} ⊨ {SWEEPS.format('↦')}, for the graph of this circuit. -/",
            f"theorem sweeps : ({name}.program : DecoderProof.IR.Tabled).promising.Sweeps {name}.board := by",
            f"  have sized := {name}.program_sized",
            f"  rw [{name}.program_tables] at sized ⊢",
            f"  exact DecoderProof.IR.Named.OneTurnSweep.sweeps {name}.same_source ({name}.source_sound _ _) sized",
            "",
        ]


def sweeps(decoder: WrittenProgram) -> bool:
    """Whether the proof of the decoder is the one in ``DecoderProof/OneTurnSweep.lean``."""
    return decoder.written.by_hand is not None and decoder.written.by_hand.lean == "OneTurnSweep"


__all__ = ["FirstSets", "NoMoreDerivation", "ordered", "sweeps"]
