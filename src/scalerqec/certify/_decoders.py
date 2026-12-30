"""The decoders with a proved program for which :mod:`.` finds both ends, and what the theorems need from them.

Nothing here needs numba, because the sum over all syndromes works without it.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from fractions import Fraction

import stim

from ..certified import CertifiedMatching
from ..decoder_language import MOST, longest
from ._model import Edge, matching_graph
from ._strip import find_strip

_FITS = """/-- The decoder has the edges of the table, in another order. -/
theorem same_edges : board.graph.Perm run.graph := same_sorted {deep} (by decide +kernel)

/-- `source` is the program of `blossom`, and what it asks of the graph holds. -/
theorem fits : Blossoms plan board {turns} source where
  good := inferInstance
  planned := planned
  pairs := program_pairs
  turning := ⟨_, same_turns, program_enough⟩
  sound := source_sound _ _
  sized := by have h := program_sized; rwa [program_tables] at h
{more}
/-- The machine code and the memory in `Decoder.lean` are those of this program. -/
theorem same_program : blossom plan board {turns} source = program.decoder := by rw [program_tables]; rfl"""

_ALL = """
/-- Which edge adds which detector to those that edges can flip one by one, plus one. -/
def forest : List Nat := {forest}

/-- Each syndrome is that of some light edges. -/
theorem reached : Reached board where
  light := by decide +kernel
  every := reaches_every (n := {n}) same_edges (forest := forest) (by decide +kernel)
"""

_LIGHT = """
/-- An edge has at most two detectors. -/
theorem two : ∀ g ∈ run.chains.edges, g.D.length ≤ 2 := by decide +kernel

/-- And it is light. -/
theorem light : ∀ g ∈ run.chains.edges, g.w ≤ {heaviest} := by decide +kernel
"""

FEW = """
/-- All edges together. -/
theorem total : rsum (List.range run.chains.count) run.chains.price ≤ {total} := by decide +kernel

/-- So {many} edges are hardly ever flipped. -/
theorem small : {total} ^ {many} ≤ factorial {many} * {rest} := by decide +kernel
"""
"""What stands below `_LIGHT`, once the prices of the edges are known."""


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
        few: After how many errors it has an answer, if not after all of them, or 0. Then the end is the one of the table and
            a little more, and only for the decoder that gets the detectors of the table.
        binders: What the theorem is about, and ``names`` are these names.
        before: What must stand before it. If there is a ``few``, `FEW` comes after it.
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
    few: int = 0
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


def named(most: int, scale: int) -> str:
    """The name of ``blossom(most=most, scale=scale)``: the call without spaces and without what is usual."""
    given = [f"most={most}"] * (most != 64) + [f"scale={scale}"] * (scale != 64)
    return "blossom" + f"({','.join(given)})" * bool(given)


def options(decoder: str) -> dict[str, int]:
    """What a `named` decoder has: how many detectors may fire, and the scale of its weights."""
    found = re.fullmatch(r"blossom(\(\w+=\d+(?:,\w+=\d+)?\))?(?: on one basis)?", decoder)
    if not found:
        raise ValueError(f"{decoder!r} is not blossom, and not blossom(most=256)")
    given = {k: int(n) for k, n in re.findall(r"(\w+)=(\d+)", found[1] or "")}
    if not {*given} <= {"most", "scale"}:
        raise ValueError(f"blossom has the options most and scale, and not those of {decoder!r}")
    return {"most": 64, "scale": 64} | given


def blossom_graph(model: stim.DetectorErrorModel, scale: int = 64) -> list[Edge]:
    """The graph of ``blossom``. It has the edges of :func:`matching_graph` with other weights."""
    from ..decoders import blossom

    return [
        Edge(w, tuple(d), tuple(k for k in range(flips.bit_length()) if flips >> k & 1))
        for d, flips, w in blossom(scale=scale).graph(model).edges
    ]


def _blossom(model: stim.DetectorErrorModel, most: int, scale: int) -> Ours:
    from ..decoders import blossom

    program = blossom(most=most, scale=scale)
    built = program.compile(unproved=True)(model)  # here its proof is checked
    graph, n, turns = blossom_graph(model, scale), built.num_detectors, program.turns(built.graph)
    weights, long, few = [e.weight for e in graph], longest(most), 0
    if n > most or sum(weights) >= long:  # else it always has an answer
        few = min(most // 2, (long - 1) // max(weights))
    return Ours(
        named(most, scale),
        graph,
        f"blossom plan board {turns} source",
        silent=True,
        rule=f"upper_end_few (k := {few})" if few else f"upper_end_always (n := {n})",
        sums="Syndromes.blossom_sum",
        given="same_edges fits rfl two light (by decide) (by decide) total small (by decide +kernel)"
        if few
        else "same_edges fits reached rfl rfl (by decide)",
        before=_FITS.format(
            deep=len(graph).bit_length(),
            turns=turns,
            more=_LIGHT.format(heaviest=max(weights))
            if few
            else _ALL.format(n=n, forest=find_strip(graph).forest),
        ),
        few=few,
        decoder=built.proof.lean,
    )


def proved_decoder(decoder: str, model: stim.DetectorErrorModel) -> Ours:
    """What the theorems are made of for a decoder with both ends: ``"matching"``, ``"blossom"`` or ``"blossom(most=256)"``."""
    return _matching(model) if decoder == "matching" else _blossom(model, **options(decoder))


def rare(total: Fraction, many: int) -> Fraction:
    """A bound for the probability that so many edges are flipped, if ``total`` is the sum of their prices."""
    bound = total**many / math.factorial(many)
    return Fraction(1, 10 ** (len(str(int(1 / bound))) - 1)) if bound < 1 else Fraction(1)


def helps(most: int, total: Fraction, end: Fraction) -> int | None:
    """The smallest larger limit of ``blossom`` for which the errors beyond it add at most 1 % to an end, or None."""
    return next((m for m in MOST if m > most and 100 * rare(total, m // 2 + 1) <= end), None)
