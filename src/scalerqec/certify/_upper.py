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
from fractions import Fraction
from pathlib import Path

import stim

from . import _fewest as fewest
from . import _lean as lean
from . import _quantum as quantum
from ._decoders import FEW, Ours, helps, options, proved_decoder, rare
from ._model import Unsupported, circuit_text, error_model, read_circuit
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
{imports}import LerProof.{module}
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


def _total(table: fewest.Fewest) -> Fraction:
    """The sum of the prices of all edges, rounded up."""
    ones = sum(math.ceil(x * 2**table.price_bits) for x in table.price)
    return Fraction(math.ceil(Fraction(1000 * ones, 2**table.price_bits)), 1000)


def _claim(circuit: stim.Circuit, ours: Ours, table: fewest.Fewest, end: tuple[int, int]) -> str:
    """The theorems about the errors and about the results, for all detectors and for those in the mask. ``end`` is the bound of
    the table.
    """
    mask, (top, ten) = sum(1 << d for d in table.strip.detectors), end
    before = ours.before
    if ours.few:
        total, many = _total(table), ours.few + 1
        rest = rare(total, many)
        top += max(1, math.ceil(rest * ten))
        before += FEW.format(total=f"({total} : Rat)", rest=f"({rest} : Rat)", many=many)
    bound, step = f".le ({top} / {ten})", quantum.last_step(circuit)
    within = "(fun _ => rfl)" if ours.few else "(within_mask (by decide +kernel))"
    whole = "(Circuit.shows_all run.proper)", "(fun _ => rfl)"
    part = "(Circuit.shows_only run.proper _)", within
    ends = [
        ("upper", "noisy", ours.answers, *whole),
        ("upper_one_basis", "noisy_one_basis", f"fun d => {ours.answers} (d &&& {mask})", *part),
    ]
    theorems, last, checks = [], [step.head], []
    for name, seen, answers, shows, same in ends[ours.few > 0 :]:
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
        module=step.module,
        before=before,
        mask=mask,
        theorems="\n".join(theorems),
        last="\n".join(last),
        ends="\n".join(checks),
    )


def _beyond(own: Ours, decoder: str, table: fewest.Fewest, tell: Callable[[str], None]) -> None:
    """How much the errors after which there may be no answer add to the end, if this is more than 1 %, and which limit is enough.

    Raises:
        Unsupported: if they add more than the table.
    """
    total, end = _total(table), Fraction(table.bound)
    more = rare(total, own.few + 1)
    if more <= end / 100:
        return
    enough = helps(options(decoder)["most"], total, end)
    said = (
        f"`{decoder}` has an answer after at most {own.few} errors, and c = ⊥ after more adds up to {float(more):.2g} to the "
        f"upper end of {table.bound:.2g}: "
        + (f"take blossom(most={enough})" if enough else "no larger limit is enough")
    )
    if more > end:
        raise Unsupported(said)
    tell(said)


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
        decoder: ``"matching"``, ``"blossom"``, or ``"blossom(most=256,scale=1024)"``.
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
    own = proved_decoder(decoder, model)
    strip = find_strip(own.graph)
    start = time.time()
    table = fewest.search(strip, edge_prices(strip, program), resolution)
    if own.few:
        _beyond(own, decoder, table, tell)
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
    lean.compare(folder / "statement.txt", program, own.graph)
    seconds = result.seconds
    if own.decoder:
        _write(folder, "Decoder.lean", own.decoder)
        seconds += lean.compile_file(folder, "Decoder").seconds
    _write(folder, "Claim.lean", _claim(circuit, own, table, end))
    said = lean.compile_file(folder, "Claim")
    quantum.compare(folder, circuit)
    seconds += said.seconds
    names = {"upper": decoder, "upper_one_basis": f"{decoder} on one basis"}
    return {
        name: lean.proved(folder, theorem, said, seconds, own.name)
        for theorem, name in list(names.items())[own.few > 0 :]
    }
