"""Statements that no certificate covers, for a person or an AI agent to prove.

A :class:`Task` fixes the statement: a noisy circuit, a decoder or a contract, and a bound on the
logical error rate. :meth:`Task.prepare` writes a folder with this statement in Lean and a
description of the job. Whoever works on it only has to supply ``Proof.lean``.

::

    task = Task(circuit, bound=Fraction(3, 1000))
    verdict = solve(task, "folder", command(["claude", "-p", "--allowedTools", "Bash,Read,Write,Edit"]))

Judging takes two steps. :meth:`Task.export` compiles the author's files and writes the proof as
plain text. :meth:`Task.judge` states the claim anew and has the kernel check every declaration in
this text; nothing else from the author reaches it, so no trick in the files can make a wrong proof
pass. :meth:`Task.verify` does both.

Lean runs code from the files that it compiles. So the first step can do anything that a program can
do, also to the installed library. If you do not trust the author, run this step in a sandbox, and
only take the text from there.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import stim

from . import exact, lean
from .decoders import compile_decoder, matchable
from .faults import visible_model
from .model import (
    Edge,
    Unsupported,
    circuit_text,
    error_graph,
    error_model,
    matching_graph,
    plain_model,
    read_circuit,
)

GOAL, THEOREM = "LerProof.Task.Goal", "LerProof.Task.goal"
_PREDICATE = "fun D =>"
_BUILT = {".lake", ".git", "__pycache__"}
Agent = Callable[[Path, str], None]
"""Works on a folder, given a message with instructions."""


@dataclass
class Verdict:
    """Whether a proof was accepted, and why not."""

    accepted: bool
    reason: str = ""
    axioms: list[str] = field(default_factory=list)
    second_kernel: str | None = None
    seconds: float = 0.0

    def __str__(self) -> str:
        if self.accepted:
            second = f"; second kernel: {self.second_kernel}" if self.second_kernel else ""
            return f"accepted, with the axioms {', '.join(self.axioms) or 'none'}{second}"
        return f"rejected: {self.reason}"


@dataclass
class Task:
    """The claim that a decoder has at most the logical error rate ``bound`` on a noisy circuit.

    Args:
        circuit: A noisy Stim circuit.
        bound: The upper bound to prove.
        decoder: ``"matching"`` for every decoder that answers with a correction of minimum weight
            on PyMatching's graph, or ``"most-likely"`` for the same on the graph of all symptoms
            (:func:`~scalerqec.certify.model.error_graph`), whose edges may have more than two
            detectors. Otherwise a decoder as for :func:`scalerqec.certify.certify`, or the text of
            a Lean predicate on ``D : Nat → Nat`` that starts with ``fun D =>`` and may mention
            ``task.circuit`` and ``task.graph``, the graph of all symptoms. The proof then also has
            to show that there is such a decoder.
        tolerance: How far from the minimum weight an answer may be.
        look: The detectors that the decoder sees, if it is given by a table. By default all of
            them.
        note: A remark for the author of the proof.
    """

    circuit: stim.Circuit
    bound: Fraction
    decoder: Any = "matching"
    tolerance: int = 0
    look: list[int] | None = None
    note: str = ""

    def __post_init__(self) -> None:
        self.bound = Fraction(self.bound)
        self.words = ""
        self.files = self._statement()

    @classmethod
    def load(cls, folder: str | Path) -> Task:
        """The task that :meth:`prepare` wrote to a folder.

        Raises :class:`LeanError` if one of its files says something else, for instance because
        somebody has changed it.
        """
        folder = Path(folder)
        settings = json.loads((folder / "task.json").read_text(encoding="utf8"))
        decoder = settings["decoder"]
        if decoder == "table":
            answers = exact.read_table((folder / "decoder.table").read_text(), settings["seen"])
            decoder = lambda _: lambda x: answers[x.astype(np.int64) @ (1 << np.arange(x.shape[1]))]
        circuit = stim.Circuit((folder / "circuit.stim").read_text(encoding="utf8"))
        task = cls(
            circuit, Fraction(settings["bound"]), decoder, settings["tolerance"], settings["look"]
        )
        for name, text in task.files.items():
            path = folder / name
            if not path.exists() or path.read_text(encoding="utf8") != text:
                raise lean.LeanError(f"{path} is missing or does not belong to this task")
        return task

    def __str__(self) -> str:
        """The claim in words."""
        c = self.circuit
        digest = hashlib.sha256(self.files["circuit.stim"].encode()).hexdigest()
        return (
            f"{self.words} has a logical error rate of at most {self.bound} for the circuit with {c.num_qubits} qubits, "
            f"{len(self.program.ops)} operations and the SHA-256 {digest[:16]}"
        )

    def _statement(self) -> dict[str, str]:
        program = read_circuit(self.circuit)
        if not program.observables:
            raise Unsupported("the circuit has no observable")
        kind = self.decoder if isinstance(self.decoder, str) else ""
        graph: list[Edge] | None = None
        remark = ""
        if kind == "most-likely" or kind.startswith(_PREDICATE):
            model = plain_model(self.circuit)
            graph = error_graph(model)
        else:
            model, remark = error_model(self.circuit)
            if kind == "matching":
                graph = matching_graph(model)
        files = {"circuit.stim": circuit_text(self.circuit)}
        lines = [
            "import LerProof.Task",
            "open DecoderProof LerProof",
            "",
            'stim_circuit task "circuit.stim"',
        ]
        if graph is not None:
            files["graph.txt"] = "".join(
                f"{e.weight} | {' '.join(map(str, e.detectors))} | {' '.join(map(str, e.observables))}\n"
                for e in graph
            )
            lines.append('matching_graph task "graph.txt"')
        rate = f"({self.bound.numerator} : Rat) / {self.bound.denominator}"
        if kind.startswith(_PREDICATE):
            self.words = f"Every decoder D that satisfies the specification {kind.removeprefix(_PREDICATE).strip()!r}"
            goal = f"(∃ D : Nat → Nat, ({kind}) D) ∧\n    ∀ D : Nat → Nat, ({kind}) D → task.circuit.ler D ≤ {rate}"
        elif kind in ("matching", "most-likely"):
            which = "PyMatching's graph" if kind == "matching" else "the graph of all symptoms"
            near = f", up to {self.tolerance} units," if self.tolerance else ""
            self.words = (
                f"Every decoder that answers with a correction of minimum weight{near} on {which}"
            )
            tolerance = f" {self.tolerance}" if self.tolerance else ""
            goal = (
                f"∀ D : Nat → Nat, MinWeight task.graph D{tolerance} → task.circuit.ler D ≤ {rate}"
            )
        else:
            detectors = len(program.detectors)
            look = sorted(self.look) if self.look is not None else list(range(detectors))
            if len(set(look)) != len(look) or not set(look) <= set(range(detectors)):
                raise ValueError("look must list different detectors of the circuit")
            if len(look) + len(program.observables) > exact.MOST_BITS + 5:
                raise Unsupported(f"a table for {len(look)} detectors is too large")
            syndromes = exact.every_syndrome(len(look))
            seen = model if len(look) == detectors else visible_model(model, look)
            answers = np.zeros((len(syndromes), len(program.observables)), dtype=np.uint8)
            good = (
                matchable(seen, syndromes)
                if kind == "pymatching"
                else exact.possible(program, look)
            )
            answers[good] = compile_decoder(self.decoder, seen)(syndromes[good])
            files["decoder.table"] = exact.table_text(answers)
            lines.append('decoder_tables task "decoder.table"')
            self.words = f"The decoder whose answers for the detectors {look} are the bits of the numbers in decoder.table"
            goal = f"task.circuit.ler (Exact.lookAll {look} task.tables) ≤ {rate}"
        lines += [
            'show_statement task "statement.txt"',
            "",
            f"/-- {self.words}. -/",
            f"def {GOAL} : Prop :=",
            f"  {goal}",
            "",
        ]
        files["Statement.lean"] = "\n".join(lines)
        self.program, self.graph, self.remark = program, graph, remark
        return files

    def prepare(self, folder: str | Path) -> Path:
        """Write the statement, a frame for the proof, and ``TASK.md`` with the instructions.
        Compile the statement.
        """
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self._state(folder)
        proof = folder / "Proof.lean"
        if not proof.exists():
            _write(
                proof,
                "import Statement\nopen DecoderProof LerProof\n\ntheorem LerProof.Task.goal : Task.Goal := by\n  sorry\n",
            )
        table = "decoder.table" in self.files
        settings = {
            "bound": str(self.bound),
            "decoder": "table" if table else self.decoder,
            "tolerance": self.tolerance,
        }
        if table:
            settings["seen"] = (
                len(self.look) if self.look is not None else len(self.program.detectors)
            )
        _write(folder / "task.json", json.dumps({**settings, "look": self.look}, indent=1) + "\n")
        remark = f"{self.remark[0].upper()}{self.remark[1:]}." if self.remark else ""
        _write(
            folder / "TASK.md",
            instructions(folder, "\n\n".join(filter(None, [self.note.strip(), remark]))),
        )
        return folder

    def _state(self, folder: Path) -> None:
        """Write the statement and compile it."""
        for name, text in self.files.items():
            _write(folder / name, text)
        lean.compile_file(folder, "Statement")
        wrong = lean.differences(folder / "statement.txt", self.program, self.graph)
        if wrong:
            raise lean.LeanError("Lean read another circuit: " + "; ".join(wrong[:3]))

    def export(
        self, folder: str | Path, text: str | Path, *, timeout: float = 1200, memory: int = 6000
    ) -> None:
        """Compile ``Proof.lean`` in a copy of the folder, together with ``Step1.lean``,
        ``Step2.lean``, ... that it may import, and write the proof as plain text. **This runs the
        code of its author.**
        """
        folder = Path(folder)
        if not (folder / "Proof.lean").exists():
            raise lean.LeanError("there is no file Proof.lean")
        steps = [p.stem for p in folder.glob("Step*.lean") if re.fullmatch(r"Step\d+", p.stem)]
        modules = [*sorted(steps, key=lambda name: int(name[4:])), "Proof"]
        with tempfile.TemporaryDirectory(prefix="export-") as name:
            work = Path(name) / "work"

            def skip(_: str, names: list[str]) -> list[str]:
                return [n for n in names if n in _BUILT or n.endswith((".olean", ".ilean"))]

            shutil.copytree(folder, work, ignore=skip)
            self._state(work)
            for module in modules:
                lean.compile_file(work, module, timeout=timeout, memory=memory)
            lean.write_proof(work, modules, THEOREM, Path(text), timeout=timeout, memory=memory)

    def judge(
        self,
        text: str | Path,
        *,
        second_kernel: bool = False,
        timeout: float = 1200,
        memory: int = 6000,
    ) -> Verdict:
        """Judge a proof that :meth:`export` has written. This does not run any code of its
        author.
        """
        start = time.time()
        if second_kernel:
            lean.second_kernel_tools()
        with tempfile.TemporaryDirectory(prefix="judge-") as name:
            folder = Path(name)
            self._state(folder)
            try:
                axioms = lean.judge(
                    folder, Path(text), THEOREM, "Statement", GOAL, timeout=timeout, memory=memory
                )
                report = lean.second_kernel(folder, "Judged", THEOREM) if second_kernel else None
            except lean.LeanError as e:
                return Verdict(False, str(e), seconds=time.time() - start)
        return Verdict(True, "", axioms, report, time.time() - start)

    def verify(
        self,
        folder: str | Path,
        *,
        second_kernel: bool = False,
        timeout: float = 1200,
        memory: int = 6000,
    ) -> Verdict:
        """Judge the proof in a folder: :meth:`export` and :meth:`judge`."""
        start = time.time()
        if second_kernel:
            lean.second_kernel_tools()
        with tempfile.TemporaryDirectory(prefix="proof-") as name:
            text = Path(name) / "proof.txt"
            before = _fingerprint(lean.compiled())
            try:
                self.export(folder, text, timeout=timeout, memory=memory)
            except lean.LeanError as e:
                return Verdict(False, str(e), seconds=time.time() - start)
            if _fingerprint(lean.compiled()) != before:
                return Verdict(
                    False,
                    "the compiled library changed while the proof was compiled",
                    seconds=time.time() - start,
                )
            verdict = self.judge(text, second_kernel=second_kernel, timeout=timeout, memory=memory)
        verdict.seconds = time.time() - start
        return verdict


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf8", newline="\n")


def _fingerprint(folder: Path) -> str:
    digest = hashlib.sha256()
    for p in sorted(folder.rglob("*.olean")):
        digest.update(p.relative_to(folder).as_posix().encode() + b"\0" + p.read_bytes())
    return digest.hexdigest()


def instructions(folder: Path, note: str = "") -> str:
    """The description of the job."""
    text = (lean.SOURCES / "TASK.md").read_text(encoding="utf8")
    places = {
        "@FOLDER@": folder.resolve().as_posix(),
        "@LIBRARY@": (lean.library() / "LerProof").as_posix(),
    }
    places["@PYTHON@"] = Path(sys.executable).as_posix()
    for a, b in places.items():
        text = text.replace(a, b)
    return text + (f"\n## Remarks on this instance\n\n{note.strip()}\n" if note.strip() else "")


def command(arguments: Sequence[str], timeout: float | None = None) -> Agent:
    """An agent that is a program: it starts in the folder and gets the message on its standard
    input.
    """

    def run(folder: Path, message: str) -> None:
        subprocess.run(
            list(arguments),
            cwd=folder,
            input=message,
            text=True,
            encoding="utf8",
            timeout=timeout,
            check=False,
        )

    return run


def solve(
    task: Task,
    folder: str | Path,
    agent: Agent,
    *,
    attempts: int = 3,
    second_kernel: bool = False,
    tell: Callable[[str], None] = lean.say,
) -> Verdict:
    """Let an agent work on a task until its proof is accepted. After a rejection it gets the
    reason.
    """
    folder = task.prepare(folder)
    message = "Read TASK.md in this directory and carry out the task."
    verdict = Verdict(False, "no attempt")
    for i in range(attempts):
        agent(folder, message)
        verdict = task.verify(folder, second_kernel=second_kernel)
        tell(f"attempt {i + 1}: {verdict}")
        if verdict.accepted:
            break
        message = f"Read TASK.md in this directory. Your last version of Proof.lean was rejected:\n\n{verdict.reason}\n\nPlease go on."
    return verdict
