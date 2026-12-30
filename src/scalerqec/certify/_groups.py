"""The logical error rate where many corrections weigh the same: on a torus, or where the distance is even.

There a syndrome often has lightest corrections that flip different observables, and the promise of the
decoder does not say which one it takes. It says that it takes one of them, the same one for all errors
with this syndrome. So each syndrome is a group: the answer is right for one class of its errors, at
most for the likeliest one that the promise allows and at least for the least likely one. The kernel
adds up both over all syndromes, for any number of observables. The rule is H-groups.

On a closed surface each error flips an even number of detectors. Then one of them says nothing new, and
the tables are half as large without it. Lean checks this, too.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import stim

from . import _lean as lean
from . import _quantum as quantum
from ._decoders import blossom_graph
from ._model import (
    Edge,
    Program,
    Unsupported,
    circuit_text,
    denominator,
    error_model,
    read_circuit,
)
from ._syndromes import _FAR, _shorter

MOST = 19
"""So many bits are practical, for the observables and the detectors together: 4.5 gigabytes for Lean."""
_CLOSE = 1e-3  # the ends for Lean are wider by this part of the distance between them
_PROOF = """import LerProof.LoadGroups
import LerProof.Show

set_option Elab.async false
set_option maxRecDepth 100000

exact_groups run "circuit.stim" "groups.txt"
show_statement run "statement.txt"
"""
_CLAIM = """import Proof
import Decoder
import LerProof.SyndromesGroups
import LerProof.LoadQuantum
import LerProof.ShowBorn
open DecoderProof LerProof

set_option Elab.async false
set_option maxHeartbeats 0
set_option maxRecDepth 100000

{before}

{last}
"""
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

/-- All edges together are light. -/
theorem light : (board.graph.map Edge.w).sum < IR.Named.Limits.long := by decide +kernel

/-- The machine code and the memory in `Decoder.lean` are those of this program. -/
theorem same_program : blossom plan board {turns} source = program.decoder := by rw [program_tables]; rfl

/-- No fault flips a detector that is not in the graph. -/
theorem sees : run.circuit.Shows (run.circuit.withNoise run.setting.proper) (· &&& scope run.part) :=
  Syndromes.shows_part run.setting.proper (by decide +kernel)"""


@dataclass(frozen=True)
class Groups:
    """Both ends as whole numbers over ``unit``, and what Lean needs to find them."""

    low: int
    high: int
    unit: int
    counts: tuple[int, int]  # how many detectors and observables the circuit has
    detectors: list[int]  # in the order of time, as the tables have them
    spare: list[int]  # the detector of a closed surface that the tables do not have
    sizes: tuple[int, int, int, int, int, int]
    hints: list[list[int]]  # how to split a depolarized pair of qubits into three flips
    shared: float  # probability of the syndromes for which the promise allows several answers
    near: int = 0  # how much more than a lightest correction the one of the answer may weigh

    @property
    def lower(self) -> Fraction:
        """The lower end."""
        return Fraction(self.low, self.unit)

    @property
    def upper(self) -> Fraction:
        """The upper end."""
        return Fraction(self.high, self.unit)


def _tables(
    graph: list[Edge],
    bits: dict[int, int],
    shift: int,
    moves: list[list[tuple[float, int]]],
    n: int,
) -> tuple[np.ndarray, np.ndarray]:
    """For each value of the observables (the first bits) and of the detectors: its probability, and the
    lightest weight of a set of edges that flips it.
    """
    values = np.arange(1 << n)
    chance = np.zeros(len(values))
    chance[0] = 1
    for parts in moves:
        chance = (1 - sum(p for p, _ in parts)) * chance + sum(
            p * chance[values ^ e] for p, e in parts
        )
    weight = np.full(len(values), _FAR, np.int64)
    weight[0] = 0
    for edge in graph:
        e = sum(bits.get(d, 0) for d in edge.detectors) + sum(1 << o for o in edge.observables)
        weight = np.minimum(weight, weight[values ^ e] + edge.weight)
    return chance.reshape(-1, 1 << shift), weight.reshape(-1, 1 << shift)


def _order(graph: list[Edge], part: list[int], count: int, closed: bool) -> list[int]:
    """An order of the detectors for which the tables stay small for long: they grow with the last bit
    of each edge. The last detector of a closed surface has no bit.
    """

    def cost(order: list[int]) -> float:
        place = {d: count + j for j, d in enumerate(order[: len(order) - closed])}
        total = 0.0
        for e in graph:
            bits = [place[d] for d in e.detectors if d in place] + list(e.observables)
            total += (2 + len(bits)) * 2.0 ** max(bits)
        return total

    order, best = part[:], cost(part)
    better = True
    while better:
        better = False
        for a in range(len(order)):
            for b in range(a):
                order[a], order[b] = order[b], order[a]
                if (now := cost(order)) < best:
                    best, better = now, True
                else:
                    order[a], order[b] = order[b], order[a]
    return order


def search(graph: list[Edge], program: Program, den: int, near: int = 0) -> Groups:
    """The two ends, for a circuit whose probabilities have the denominator ``den`` and a decoder that
    always answers with a correction on this graph that weighs at most ``near`` more than a lightest one.

    Raises:
        Unsupported: if there are too many detectors, or if an edge is too heavy for the tables.
    """
    count = len(program.observables)
    part = sorted({d for e in graph for d in e.detectors})
    if not count or not part:
        raise Unsupported("the sum over all groups needs detectors and an observable")
    closed = all(len(e.detectors) == 2 for e in graph)
    if len(part) - closed + count > MOST:
        raise Unsupported(
            f"the sum is over all patterns of the detectors, and {len(part)} detectors and "
            f"{count} observables are too many ({MOST} at most)"
        )
    if any(e.weight >= _FAR for e in graph):
        raise Unsupported("the weights are too large for the exact sum")
    order = _order(graph, part, count, closed)
    spare, order = (order[-1:], order[:-1]) if closed else ([], order)
    bits = {d: 1 << count + j for j, d in enumerate(order)}
    names = [bits.get(d, 0) for d in range(len(program.detectors))] + [1 << o for o in range(count)]
    flips = _shorter(program, names, den, 64)
    moves = [
        [(math.ldexp(p, -flips.r), e) for e, p in shares.items()]
        for shares in [*({e: p} for e, p in flips.flips.items()), *flips.others]
    ]
    chance, weight = _tables(graph, bits, count, moves, len(order) + count)
    lightest = weight.min(1, keepdims=True)
    if lightest.max() >= _FAR:
        raise Unsupported("no correction has some of the syndromes")
    allowed = weight <= lightest + near
    whole = chance.sum(1)
    low = float((whole - np.where(allowed, chance, 0).max(1)).sum())
    high = float((whole - np.where(allowed, chance, 1).min(1)).sum())
    if low <= 0:
        raise Unsupported("a lightest correction never flips something else than the errors")
    unit = 10 ** (6 - math.floor(math.log10(low)))
    # what is lost by rounding: the loss of the shorter list, and one unit in the last place for each
    # entry and each operation
    wider = max(_CLOSE * (high - low), 1e-7 * low)
    small = wider / 10
    r = math.ceil(math.log2(flips.loss / small))
    flips = _shorter(program, names, den, r)
    s = math.ceil(math.log2(len(moves) * chance.size / small))
    return Groups(
        math.floor((low - wider) * unit),
        math.ceil((high + wider) * unit),
        unit,
        (len(program.detectors), count),
        order,
        spare,
        (len(order) + count, max(43, s + r + 2), s, r, 1, 1 << r),
        flips.hints,
        float(whole[allowed.sum(1) > 1].sum()),
        near,
    )


def groups_text(groups: Groups, graph: list[Edge]) -> str:
    """The file for the command ``exact_groups``. All numbers are hexadecimal."""
    rows = [
        [len(graph)],
        *([e.weight, sum(1 << o for o in e.observables), *e.detectors] for e in graph),
        groups.counts,
        groups.detectors,
        groups.spare,
        groups.sizes,
        [groups.low, groups.high, groups.unit, groups.near],
        [len(groups.hints)],
        *groups.hints,
    ]
    return "groups 1\n" + "".join(" ".join(f"{x:x}" for x in row) + "\n" for row in rows)


def _fits(graph: list[Edge], turns: int) -> str:
    """What must stand before the theorems: the promise of ``blossom`` holds for this circuit."""
    return _FITS.format(deep=len(graph).bit_length(), turns=turns)


def prove_groups(
    folder: Path,
    circuit: stim.Circuit,
    *,
    tell: Callable[[str], None] = lean.say,
    compare: Callable[[Fraction, Fraction], None] = lambda low, high: None,
) -> dict[tuple[str, str], lean.Proved]:
    """Have Lean check both ends for ``blossom`` from the sum over all groups. The keys of the answer are
    the sign and the name of the decoder. The event is that the answer differs in any observable, or
    that there is none.

    Args:
        folder: Where the files are written.
        circuit: A circuit whose faults flip at most two detectors each.
        tell: Gets a message before Lean starts.
        compare: Gets both ends before Lean starts.

    Raises:
        Unsupported: if the circuit has more than :data:`MOST` detectors and observables, for example.
        LeanError: if Lean is missing or refuses the proof, or if the theorem is about another
            circuit.
    """
    from ..decoders import blossom

    program, model = read_circuit(circuit), error_model(circuit)[0]
    graph = blossom_graph(model)
    groups = search(graph, program, denominator(circuit))
    if len(program.observables) == 1 and not groups.spare and groups.shared < 1e-3 * groups.lower:
        raise Unsupported(
            "the promise says for each syndrome what the answer is, so this is no better"
        )
    compare(groups.lower, groups.upper)
    lean.require()
    start = time.time()
    tell(
        f"the sum over all groups gives {float(groups.lower):.6g} to {float(groups.upper):.6g}, and now Lean checks it"
    )
    built = blossom().compile(unproved=True)(model)  # here its proof is checked
    turns, step = blossom().turns(built.graph), quantum.last_step(circuit)
    decoder, shows = (
        f"(blossom plan board {turns} source)",
        "(Circuit.shows_all run.setting.proper)",
    )
    text = [step.head]
    for end, bound in (
        ("lower", f".ge ({groups.low} / {groups.unit})"),
        ("upper", f".le ({groups.high} / {groups.unit})"),
    ):
        premise = f"Syndromes.blossom_groups_{end} same_edges fits light run.setting run.grouped sees (by decide +kernel)"
        text.append(step.theorem(end, premise, "", decoder, shows, bound))
        text.append(f'#print axioms {end}\nshow_born {end} "{end}.txt"\n')
    folder.mkdir(parents=True, exist_ok=True)
    files = {
        "circuit.stim": circuit_text(circuit),
        "groups.txt": groups_text(groups, graph),
        "Proof.lean": _PROOF,
        "Decoder.lean": built.proof.lean,
        "Claim.lean": _CLAIM.format(before=_fits(graph, turns), last="\n".join(text)),
    }
    for name, content in files.items():
        (folder / name).write_text(content, encoding="utf8", newline="\n")
    lean.compile_file(folder, "Proof")
    lean.compare(folder / "statement.txt", program, graph)
    lean.compile_file(folder, "Decoder")
    said = lean.compile_file(folder, "Claim")
    quantum.compare(folder, circuit)
    seconds = time.time() - start
    return {
        (sign, "blossom"): lean.proved(folder, end, said, seconds)
        for sign, end in (("≥", "lower"), ("≤", "upper"))
    }
