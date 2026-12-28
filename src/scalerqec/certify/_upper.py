"""The upper end of the logical error rate of ``matching``, from a table of chains.

:func:`prove_upper` looks for the table with :mod:`._fewest` and has Lean check it. The theorem is a
derivation in the logic of the library: the rule H-promise takes the triple that is proved about the
program of ``matching``, and H-sum and H-weaken bound how likely the errors are for which the promise is
not enough. The decoder is never run.
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Callable
from pathlib import Path

import stim

from ..certified import CertifiedMatching
from . import _fewest as fewest
from . import _lean as lean
from . import _quantum as quantum
from ._model import circuit_text, error_model, matching_graph, read_circuit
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
import LerProof.LoadQuantum
import LerProof.ShowBorn
open DecoderProof LerProof

set_option Elab.async false
set_option maxHeartbeats 0
set_option maxRecDepth 100000 -- for many rounds, the mask is a long number

theorem ready : Checker.ready run.graph {n} {long} = true := by decide +kernel

/-- `T ← noise ; s := ∂T`: the circuit with its noise. -/
noncomputable abbrev noisy : Experiment := run.circuit.withNoise run.proper

/-- `T ← noise ; s := ∂T & mask`: the same, for a decoder that gets only the detectors in the mask. -/
noncomputable abbrev noisy_one_basis : Experiment := noisy.only {mask}

/-- The upper end for `matching`, about the errors `T`. `propose` can be any program that suggests
corrections, and the order of the edges does not matter. -/
theorem upper_errors {{G : Graph}} (order : G.Perm run.graph) (propose : Nat → List Nat) :
    Derives (matching G {n} {long} propose) noisy noisy.otherAnswer .le ({top} / {ten}) :=
  upper_end run.chains (Circuit.shows_all run.proper) (fun _ => rfl) order ready rfl

/-- The same, if it gets only the detectors in the mask. -/
theorem upper_errors_one_basis {{G : Graph}} (order : G.Perm run.graph) (propose : Nat → List Nat) :
    Derives (matching G {n} {long} propose) noisy_one_basis noisy_one_basis.otherAnswer .le ({top} / {ten}) :=
  upper_end run.chains (Circuit.shows_only run.proper _) (within_mask (by decide +kernel)) order ready rfl

{last}
#print axioms upper
#print axioms upper_one_basis
show_born upper "upper.txt"
show_born upper_one_basis "upper_one_basis.txt"
"""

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


def _last(circuit: stim.Circuit, sizes: str, mask: int, bound: str) -> str:
    """The theorems about the results, for all detectors and for those in the mask."""
    step = quantum.last_step(circuit)
    binders = "{G : Graph} (order : G.Perm run.graph) (propose : Nat → List Nat)"
    matching = f"matching G {sizes} propose"
    says = "The upper end for `matching`: the probability of the results by Born's rule."
    return "\n".join(
        [
            step.head,
            f"/-- {says} -/",
            step.theorem(
                "upper",
                "upper_errors order propose",
                binders,
                f"({matching})",
                "(Circuit.shows_all run.proper)",
                bound,
            ),
            "/-- The same, if it gets only the detectors in the mask. -/",
            step.theorem(
                "upper_one_basis",
                "upper_errors_one_basis order propose",
                binders,
                f"(fun d => {matching} (d &&& {mask}))",
                "(Circuit.shows_only run.proper _)",
                bound,
            ),
        ]
    )


def prove_upper(
    folder: Path,
    circuit: stim.Circuit,
    *,
    resolution: float | None = None,
    tell: Callable[[str], None] = lean.say,
) -> dict[str, lean.Proved]:
    """Have Lean check an upper end for ``matching``, and for ``matching`` that gets only the
    detectors on the side of the observable. The two have these names in the answer.

    Args:
        folder: Where the files are written.
        circuit: A circuit with one observable whose faults flip at most two detectors each.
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
    graph = matching_graph(model)
    strip = find_strip(graph)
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
            top, ten = found.groups()
            break
    else:
        raise lean.LeanError("Proof.lean does not say what it proves")
    lean.compare(folder / "statement.txt", program, graph)
    decoder = CertifiedMatching(model, edges=graph)
    mask = sum(1 << d for d in strip.detectors)
    names = {"n": decoder.num_detectors, "long": decoder.longest}
    last = _last(circuit, f"{names['n']} {names['long']}", mask, f".le ({top} / {ten})")
    _write(folder, "Claim.lean", _CLAIM.format(**names, mask=mask, top=top, ten=ten, last=last))
    said = lean.compile_file(folder, "Claim")
    quantum.compare(folder, circuit)
    seconds = result.seconds + said.seconds
    return {
        "matching": lean.proved(folder, "upper", said, seconds),
        "matching on one basis": lean.proved(folder, "upper_one_basis", said, seconds),
    }
