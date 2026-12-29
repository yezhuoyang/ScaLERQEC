"""The upper end of the logical error rate of ``matching``, from a table of chains.

:func:`prove_upper` looks for the table with :mod:`._fewest` and has Lean check it. The theorem is a
derivation in the logic of the library: the rule H-promise takes the triple that is proved about the
program of ``matching``, and H-sum and H-weaken bound how likely the errors are for which the promise is
not enough. The decoder is never run.
"""

from __future__ import annotations

import math
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import stim

from ..certified import CertifiedMatching
from . import _fewest as fewest
from . import _lean as lean
from . import _quantum as quantum
from ._model import Edge, circuit_text, error_model, matching_graph, read_circuit
from ._strip import edge_prices, find_strip

HEADER = "set_option Elab.async false\nset_option maxRecDepth 100000\n"
"""Lean's kernel needs this for large certificates: one theorem after the other, and long lists."""

NO_LIMIT = "set_option maxHeartbeats 0\n"
"""Reading a large circuit, or writing its statement, takes longer than Lean allows a command by
default.
"""

_IMPORTS = "import LerProof.LoadFewest\nimport LerProof.Show\n"
_COMMAND = 'circuit_certificate run "circuit.stim" "certificate.txt"'
_STATEMENT = 'show_statement run "statement.txt"\n'

_CLAIM = """import Proof
{imports}import LerProof.LoadQuantum
import LerProof.ShowBorn
open DecoderProof LerProof

set_option Elab.async false
set_option maxHeartbeats 0
set_option maxRecDepth 100000 -- for many rounds, the mask is a long number

{before}

/-- `T ← noise ; s := ∂T`: the circuit with its noise. -/
noncomputable abbrev noisy : Experiment := run.circuit.withNoise run.proper

/-- `T ← noise ; s := ∂T & mask`: the same, for a decoder that gets only the detectors in the mask. -/
noncomputable abbrev noisy_one_basis : Experiment := noisy.only {mask}

{theorems}
{last}
{ends}
"""

_ERRORS = """/-- {says} -/
theorem {name}{binders} :
    Derives ({answers}) {seen} {seen}.{event} {bound} :=
  {rule} run.chains {shows} {given}
"""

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

_FEW = """
/-- An edge has at most two detectors. -/
theorem two : ∀ g ∈ run.chains.edges, g.D.length ≤ 2 := by decide +kernel

/-- All edges together. -/
theorem total : rsum (List.range run.chains.count) run.chains.price ≤ {total} := by decide +kernel

/-- So 33 edges are hardly ever flipped. -/
theorem small : {total} ^ 33 ≤ factorial 33 * {rest} := by decide +kernel
"""


@dataclass(frozen=True)
class _Ours:
    """What the theorems about one decoder with a proved program are made of.

    Attributes:
        name: The name of the decoder.
        graph: The graph on which it finds a lightest correction.
        answers: Its answers as a function in Lean.
        silent: Whether the event of its upper end contains ``c = ⊥``.
        rule: The theorem in Lean, for the errors.
        given: What it needs, after the table of chains and what the decoder sees.
        few: Whether this holds only for at most 64 detectors that fire. Then the end is the one of the table and a
            little more, and only for the decoder that gets the detectors of the table.
        binders: What the theorem is about, and ``names`` are these names.
        before: What must stand before it. ``{few}`` is the place for `_FEW`.
        decoder: The text of ``Decoder.lean``, which has its program for this circuit, or "".
    """

    name: str
    graph: list[Edge]
    answers: str
    silent: bool
    rule: str
    given: str
    before: str
    few: bool = False
    binders: str = ""
    names: str = ""
    says: str = ""
    decoder: str = ""


def _matching(model: stim.DetectorErrorModel) -> _Ours:
    graph = matching_graph(model)
    checked = CertifiedMatching(model, edges=graph)
    sizes = f"{checked.num_detectors} {checked.longest}"
    return _Ours(
        "matching",
        graph,
        f"matching G {sizes} propose",
        silent=False,
        rule="upper_end",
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


def _blossom(model: stim.DetectorErrorModel) -> _Ours:
    from ..decoders import blossom

    built = blossom().compile(unproved=True)(model)  # here its proof is checked
    graph, n, turns = blossom_graph(model), built.num_detectors, blossom().turns(built.graph)
    few = n > 64  # with at most 64 detectors it always has an answer
    return _Ours(
        "blossom",
        graph,
        f"blossom plan board {turns} source",
        silent=True,
        rule="upper_end_few" if few else f"upper_end_always (n := {n})",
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
"""The decoders with an upper end, by their names."""

PART_MEGABYTES = int(os.environ.get("SCALERQEC_LEAN_PART", "500"))
"""Memory in megabytes for one Lean process that checks a part of a large certificate, beyond the
0.5 GB with which it starts and what it reads of the parts before it. More memory means fewer parts,
and so less time.
"""
PART_SECONDS = 300

_LISTED = 400
"""A table of so many megabytes is in the file for Lean, where each part reads what it needs. A smaller one is computed by Lean.
"""


def _write(folder: Path, name: str, text: str) -> None:
    (folder / name).write_text(text, encoding="utf8", newline="\n")


def _compile(folder: Path, megabytes: float) -> lean.Output:
    """Have Lean check the certificate in ``folder``, whose tables have about ``megabytes``.

    A small one is checked by the file ``Proof.lean`` alone. For a large one, a single process would
    need several times the size of the tables. The command is then given a limit for memory and time:
    it does as many of its steps as fit and says whether steps are left. So ``ProofPart1.lean``,
    ``ProofPart2.lean``, ... are compiled one after the other, each importing the one before, and
    ``Proof.lean`` imports the last one: there the command finds all steps done and proves the
    theorems.

    The circuit and the graph of the statement are defined once a part has come to the stretches of
    the circuit, so ``ProofStatement.lean`` writes them from that part: it need not read all the parts
    after it.
    """
    for old in [*folder.glob("ProofPart*"), *folder.glob("ProofStatement*")]:
        old.unlink()
    seconds, last, stated = 0.0, "", False
    # a single process needs about eight times the size of the tables
    if 8 * megabytes > PART_MEGABYTES:
        for k in range(1, 1000):
            before, last = last, f"import ProofPart{k}\n"
            limited = f"{_COMMAND} {PART_MEGABYTES} {PART_SECONDS}\n"
            _write(folder, f"ProofPart{k}.lean", f"{before}{_IMPORTS}{HEADER}{limited}")
            result = lean.compile_file(folder, f"ProofPart{k}")
            seconds += result.seconds
            said = [m for m in result.messages if m.startswith("certificate part: ")]
            if not said:
                raise lean.LeanError(
                    f"ProofPart{k}.lean does not say whether the certificate is complete"
                )
            if not stated and re.search(r"steps began at .*\bstretches \d", said[0]):
                text = f"{last}{_IMPORTS}{HEADER}{NO_LIMIT}{_STATEMENT}"
                _write(folder, "ProofStatement.lean", text)
                seconds += lean.compile_file(folder, "ProofStatement").seconds
                stated = True
            if said[0].startswith("certificate part: complete"):
                break
        else:
            # one more process would have to do all the rest at once, with several times the memory
            raise lean.LeanError(
                f"the certificate is not complete after 999 parts of {PART_MEGABYTES} megabytes; "
                "set SCALERQEC_LEAN_PART to a larger number, so that a part does more"
            )
    text = f"{last}{_IMPORTS}{HEADER}{_COMMAND}\n{'' if stated else _STATEMENT}"
    _write(folder, "Proof.lean", text)
    result = lean.compile_file(folder, "Proof")
    return lean.Output(result.messages, seconds + result.seconds)


def _rare(table: fewest.Fewest) -> tuple[Fraction, Fraction]:
    """The sum of the prices of all edges, rounded up, and how likely it is at most that 33 of them are flipped."""
    ones = sum(math.ceil(x * 2**table.price_bits) for x in table.price)
    total = Fraction(math.ceil(Fraction(1000 * ones, 2**table.price_bits)), 1000)
    rare = total**33 / math.factorial(33)
    return total, Fraction(1, 10 ** (len(str(int(1 / rare))) - 1))


def _claim(circuit: stim.Circuit, ours: _Ours, table: fewest.Fewest, end: tuple[int, int]) -> str:
    """The theorems about the errors and about the results, for all detectors and for those in the mask. ``end`` is the bound of
    the table.
    """
    mask, (top, ten) = sum(1 << d for d in table.strip.detectors), end
    before = ours.before
    if ours.few:
        total, rest = _rare(table)
        top += max(1, math.ceil(rest * ten))
        before = before.replace(
            "{few}", _FEW.format(total=f"({total} : Rat)", rest=f"({rest} : Rat)")
        )
    bound, step = f".le ({top} / {ten})", quantum.last_step(circuit)
    within = "(fun _ => rfl)" if ours.few else "(within_mask (by decide +kernel))"
    whole = "(Circuit.shows_all run.proper)", "(fun _ => rfl)"
    part = "(Circuit.shows_only run.proper _)", within
    ends = [
        ("upper", "noisy", ours.answers, *whole),
        ("upper_one_basis", "noisy_one_basis", f"fun d => {ours.answers} (d &&& {mask})", *part),
    ]
    theorems, last, checks = [], [step.head], []
    for name, seen, answers, shows, same in ends[ours.few :]:
        only = ", if it gets only the detectors in the mask" * (seen != "noisy")
        errors = name.replace("upper", "upper_errors")
        theorems.append(
            _ERRORS.format(
                says=f"The upper end for `{ours.name}`{only}, about the errors `T`.{ours.says}",
                name=errors,
                binders=ours.binders and " " + ours.binders,
                answers=ours.answers,
                seen=seen,
                event="noneOrOther" if ours.silent else "otherAnswer",
                bound=bound,
                rule=ours.rule,
                shows=f"{shows} {same}",
                given=ours.given,
            )
        )
        theorem = step.theorem(
            name,
            errors + ours.names,
            ours.binders,
            f"({answers})",
            shows,
            bound,
            silent=ours.silent,
        )
        last += [
            f"/-- The same{only}, about the results: their probability by Born's rule. -/",
            theorem,
        ]
        checks += [f"#print axioms {name}", f'show_born {name} "{name}.txt"']
    return _CLAIM.format(
        imports="import Decoder\n" * bool(ours.decoder),
        before=before,
        mask=mask,
        theorems="\n".join(theorems),
        last="\n".join(last),
        ends="\n".join(checks),
    )


def prove_upper(
    folder: Path,
    circuit: stim.Circuit,
    decoder: str = "matching",
    *,
    resolution: float | None = None,
    tell: Callable[[str], None] = lean.say,
) -> dict[str, lean.Proved]:
    """Have Lean check an upper end for ``matching`` or ``blossom``, and for the same decoder if it
    gets only the detectors on the side of the observable: ``"matching on one basis"``.

    Args:
        folder: Where the files are written.
        circuit: A circuit with one observable whose faults flip at most two detectors each.
        decoder: One of `OURS`.
        resolution: The number of steps for the weight of the heaviest edge. A larger one gives a
            lower bound.
        tell: Gets a message before Lean starts.

    Raises:
        Unsupported: if there is no such table for the circuit. The message says why.
        LeanError: if Lean is missing or refuses the proof, or if the theorem is about another
            circuit.
    """
    lean.require()  # before the search
    program, model = read_circuit(circuit), error_model(circuit)[0]
    ours = OURS[decoder](model)
    strip = find_strip(ours.graph)
    start = time.time()
    table = fewest.search(strip, edge_prices(strip, program), resolution)
    tell(
        f"an upper end of {table.bound:.4g} was found in {time.time() - start:.0f} s, and now Lean checks it"
    )
    folder.mkdir(parents=True, exist_ok=True)
    _write(folder, "circuit.stim", circuit_text(circuit))
    megabytes = fewest.tables_megabytes(table)
    _write(folder, "certificate.txt", fewest.certificate_text(table, listed=megabytes > _LISTED))
    result = _compile(folder, megabytes)
    for m in result.messages:
        if found := re.match(r"logical error rate at most (\d+)/(\d+)", m):
            end = int(found[1]), int(found[2])
            break
    else:
        raise lean.LeanError("Proof.lean does not say what it proves")
    lean.compare(folder / "statement.txt", program, ours.graph)
    seconds = result.seconds
    if ours.decoder:
        _write(folder, "Decoder.lean", ours.decoder)
        seconds += lean.compile_file(folder, "Decoder").seconds
    _write(folder, "Claim.lean", _claim(circuit, ours, table, end))
    said = lean.compile_file(folder, "Claim")
    quantum.compare(folder, circuit)
    seconds += said.seconds
    names = {"upper": decoder, "upper_one_basis": f"{decoder} on one basis"}
    return {
        name: lean.proved(folder, theorem, said, seconds)
        for theorem, name in list(names.items())[ours.few :]
    }
