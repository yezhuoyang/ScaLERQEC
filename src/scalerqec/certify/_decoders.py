"""The decoders with a proved program for which :mod:`.` finds both ends, and what the theorems need from them.

Nothing here needs numba, because the sum over all syndromes works without it.
"""

from __future__ import annotations

from dataclasses import dataclass

import stim

from ..certified import CertifiedMatching
from ._model import Edge, matching_graph
from ._strip import find_strip

_FITS = """/-- The decoder has the edges of the table, in another order. -/
theorem same_edges : board.graph.Perm run.graph := same_sorted {deep} (by decide +kernel)

/-- Which edge adds which detector to those that edges can flip one by one, plus one. -/
def forest : List Nat := {forest}

/-- `source` is the program of `blossom`, and what it asks of the graph holds. -/
theorem fits : Blossoms plan board {turns} source where
  good := inferInstance
  planned := planned
  pairs := program_pairs
  turning := ⟨_, same_turns, program_enough⟩
  sound := source_sound _ _
  sized := by have h := program_sized; rwa [program_tables] at h
  light := by decide +kernel
  every := reaches_every (n := {n}) same_edges (forest := forest) (by decide +kernel)
{few}
/-- The machine code and the memory in `Decoder.lean` are those of this program. -/
theorem same_program : blossom plan board {turns} source = program.decoder := by rw [program_tables]; rfl"""

FEW = """
/-- An edge has at most two detectors. -/
theorem two : ∀ g ∈ run.chains.edges, g.D.length ≤ 2 := by decide +kernel

/-- All edges together. -/
theorem total : rsum (List.range run.chains.count) run.chains.price ≤ {total} := by decide +kernel

/-- So 33 edges are hardly ever flipped. -/
theorem small : {total} ^ 33 ≤ factorial 33 * {rest} := by decide +kernel
"""


@dataclass(frozen=True)
class Ours:
    """What the theorems about one decoder with a proved program are made of.

    Attributes:
        name: The name of the decoder.
        graph: The graph on which it finds a lightest correction.
        answers: Its answers as a function in Lean.
        silent: Whether the event of its upper end contains ``c = ⊥``.
        rule: The theorem in Lean, for the errors.
        sums: The two theorems in Lean about the sum over all syndromes, without ``_lower`` and ``_upper``.
        given: What all of them need, after the table and what the decoder sees.
        few: Whether this holds only for at most 64 detectors that fire. Then the end is the one of the table and a
            little more, and only for the decoder that gets the detectors of the table.
        binders: What the theorem is about, and ``names`` are these names.
        before: What must stand before it. ``{few}`` is the place for `FEW`.
        decoder: The text of ``Decoder.lean``, which has its program for this circuit, or "".
    """

    name: str
    graph: list[Edge]
    answers: str
    silent: bool
    rule: str
    sums: str
    given: str
    before: str
    few: bool = False
    binders: str = ""
    names: str = ""
    says: str = ""
    decoder: str = ""


def _matching(model: stim.DetectorErrorModel) -> Ours:
    graph = matching_graph(model)
    checked = CertifiedMatching(model, edges=graph)
    sizes = f"{checked.num_detectors} {checked.longest}"
    return Ours(
        "matching",
        graph,
        f"matching G {sizes} propose",
        silent=False,
        rule="upper_end",
        sums="Syndromes.matching_sum",
        given="order ready rfl",
        before=f"theorem ready : Checker.ready run.graph {sizes} = true := by decide +kernel",
        binders="{G : Graph} (order : G.Perm run.graph) (propose : Nat → List Nat)",
        names=" order propose",
        says=" `propose` can be any program that suggests\ncorrections, and the order of the edges does not matter.",
    )


def blossom_graph(model: stim.DetectorErrorModel) -> list[Edge]:
    """The graph of ``blossom``. It has the edges of :func:`matching_graph` with other weights."""
    from ..decoders import blossom

    return [
        Edge(w, tuple(d), tuple(k for k in range(flips.bit_length()) if flips >> k & 1))
        for d, flips, w in blossom().graph(model).edges
    ]


def _blossom(model: stim.DetectorErrorModel) -> Ours:
    from ..decoders import blossom

    built = blossom().compile(unproved=True)(model)  # here its proof is checked
    graph, n, turns = blossom_graph(model), built.num_detectors, blossom().turns(built.graph)
    few = n > 64  # with at most 64 detectors it always has an answer
    return Ours(
        "blossom",
        graph,
        f"blossom plan board {turns} source",
        silent=True,
        rule="upper_end_few" if few else f"upper_end_always (n := {n})",
        sums="Syndromes.blossom_sum",
        given="same_edges fits rfl rfl "
        + ("two total small (by decide +kernel)" if few else "(by decide)"),
        before=_FITS.format(
            n=n,
            deep=len(graph).bit_length(),
            turns=turns,
            forest=find_strip(graph).forest,
            few="{few}" if few else "",
        ),
        few=few,
        decoder=built.proof.lean,
    )


OURS = {"matching": _matching, "blossom": _blossom}
"""The decoders with both ends, by their names."""
