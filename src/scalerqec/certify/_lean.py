"""Running Lean: compile a proof, read off what it says, and compare that with the circuit and the
decoder's graph.

A bound is the last line of a derivation. :func:`proved` reads it, with the steps before it, from
what Lean found in the proof that its kernel has checked.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from threading import Event

from ..language.build import build
from ..language.lean import AXIOMS, Library, itself, run_lean, tool
from ..specified import RULES as DECODER_RULES
from ._model import Edge, Program

SOURCES = Path(__file__).with_name("lean")
DECODERS = Path(__file__).parents[1] / "written" / "lean"
CORE = Path(__file__).parents[3] / "verified" / "core"
"""Circuits of quantum mechanics, in a checkout. A package has these files beside the rules of LogicalQ."""


class LeanError(RuntimeError):
    """Lean is missing, or it rejected a file."""


@dataclass
class Output:
    """What Lean said about one file."""

    messages: list[str]
    seconds: float


def _files() -> dict[str, bytes]:
    """The Lean project in the package: the files of this folder, the library for decoders, which is another folder of the
    package, and what is proved about circuits of quantum mechanics.
    """
    names = ["lean-toolchain", "lakefile.toml", "lake-manifest.json"]
    found = {n: SOURCES / n for n in names}
    for folder, library in ((SOURCES, "LerProof"), (DECODERS, "DecoderProof")):
        for p in (folder / f"{library}.lean", *(folder / library).glob("*.lean")):
            found[p.relative_to(folder).as_posix()] = p
    core = CORE if CORE.exists() else Path(__file__).parents[1] / "logicalq" / "lean"
    new = ["ScalerCore.FrameSampler"]
    while new:
        name = new.pop().replace(".", "/") + ".lean"
        if name not in found:
            found[name] = core / name
            new += re.findall(
                r"^import (ScalerCore\.\S+)", found[name].read_text("utf-8"), re.MULTILINE
            )
    texts = {n: p.read_bytes().replace(b"\r\n", b"\n") for n, p in sorted(found.items())}
    # here both libraries are in one folder
    lines = texts["lakefile.toml"].splitlines(keepends=True)
    texts["lakefile.toml"] = b"".join(x for x in lines if not x.startswith(b"srcDir"))
    return texts


RULES = Library(
    "LerProof",
    files=(
        "LoadFewest",
        "Blocks",
        "Shift",
        "Task",
        "LoadWays",
        "ShowDerivation",
        "LoadQuantum",
        "LoadWindows",
        "ShowBorn",
        "EveryCurve",
        "EveryShort",
        "EveryCertain",
        "EveryModelLeast",
        "ShowNumbers",
    ),
    records=Path(__file__).with_name("records.json"),
    project="src/scalerqec/certify/lean",
    sources=_files,
    memory=6000,
    others=tuple(f"{DECODER_RULES.name}/{f}" for f in DECODER_RULES.files),
)
"""The theorems about logical error rates, in Lean."""


def _version() -> str:
    return (SOURCES / "lean-toolchain").read_text().strip()


def _tool(name: str) -> str:
    if found := tool(name):
        return found
    raise LeanError(
        f"cannot find `{name}`. The proofs are checked by Lean 4: install elan from https://lean-lang.org/install "
        f"(it fetches the version {_version()} by itself)"
    )


def require() -> None:
    """Raise :class:`LeanError` if Lean is not installed."""
    _tool("lean")


def say(text: str) -> None:
    """Print a message. Symbols that the output cannot encode are replaced."""
    encoding = sys.stdout.encoding or "utf8"
    print(text.encode(encoding, "replace").decode(encoding))


def library(tell: Callable[[str], None] = say) -> Path:
    """The folder of the compiled Lean library. If it is not here, it is compiled now, after a
    message that says how long this takes: ``scalerqec lean --build rates`` does the same.

    Set ``SCALERQEC_LERPROOF`` to use a copy that has already been compiled.
    """
    if named := os.environ.get("SCALERQEC_LERPROOF"):
        return Path(named)
    if found := RULES.find():
        return found.project
    try:
        return build("rates", tell)
    except (ValueError, ChildProcessError) as e:
        raise LeanError(str(e)) from e


def fingerprint() -> str:
    """It changes with each file of the Lean library."""
    return os.environ.get("SCALERQEC_LERPROOF") or RULES.place.name


def rules_of(modules: Iterable[str]) -> str:
    """The SHA-256 of the library files that these modules are, and of all that they import. A
    proof stays valid as long as its rules are the same.
    """
    texts, seen, todo = RULES.texts, set(), sorted(modules)
    while todo:
        name = todo.pop().replace(".", "/") + ".lean"
        if name in seen or name not in texts:
            continue
        seen.add(name)
        todo += re.findall(r"^import (\S+)", texts[name].decode(), re.MULTILINE)
    whole = b"\0".join(n.encode() + b"\0" + texts[n] for n in sorted(seen))
    return hashlib.sha256(_version().encode() + b"\0" + whole).hexdigest()


def imports_of(folder: Path) -> list[str]:
    """The modules of the library that the Lean files in a folder import."""
    texts = (f.read_text(encoding="utf8") for f in folder.glob("*.lean"))
    pattern = re.compile(r"^import ((?:LerProof|DecoderProof)\.\S+)", re.MULTILINE)
    return sorted({m for t in texts for m in pattern.findall(t)})


def compiled() -> Path:
    """The folder with the compiled modules of the library."""
    return library() / ".lake" / "build" / "lib" / "lean"


def _environment(folder: Path) -> dict[str, str]:
    path = os.pathsep.join([str(compiled()), str(folder.resolve())])
    # by default the kernel refuses numbers with some hundred million bits, and large certificates
    # have such numbers; the memory of each process has a limit anyway
    return {
        "LEAN_NAT_MAX_SIZE": str(10**12),
        **os.environ,
        "LEAN_PATH": path,
        "ELAN_TOOLCHAIN": _version(),
    }


def compile_file(
    folder: Path,
    module: str,
    *,
    memory: int = 6000,
    timeout: float | None = None,
    stop: Event | None = None,
) -> Output:
    """Have Lean check ``folder/module.lean`` and store the compiled module next to it.

    Raises :class:`LeanError` if there is an error, or a ``sorry``, or if another thread sets
    ``stop``, which ends Lean.
    """
    environment = _environment(folder)
    command = [
        itself(_tool("lean"), _version()),
        "--json",
        "-M",
        str(memory),
        "--root=.",
        "-o",
        f"{module}.olean",
    ]
    start = time.time()
    try:
        r = run_lean([*command, f"{module}.lean"], folder, environment, timeout, stop)
    except subprocess.TimeoutExpired as e:
        raise LeanError(f"{module}.lean: no result within {timeout} seconds") from e
    messages, errors = [], []
    for line in r.stdout.splitlines():
        try:
            m = json.loads(line)
        except json.JSONDecodeError:
            errors.append(line)
            continue
        text = m["data"]
        messages.append(text)
        if m["severity"] == "error" or "declaration uses" in text and "sorry" in text:
            errors.append(f"line {m['pos']['line']}: {text}")
    if r.returncode and not errors:
        errors.append(
            f"Lean stopped with the exit code {r.returncode}, perhaps for lack of memory. {r.stderr.strip()}"
        )
    if errors:
        raise LeanError(f"{module}.lean was rejected:\n" + "\n".join(errors)[-3000:])
    return Output(messages, time.time() - start)


def axioms_of(messages: list[str], theorem: str) -> set[str]:
    """The axioms that ``#print axioms theorem`` listed."""
    for m in messages:
        if re.match(rf"'{re.escape(theorem)}' does not depend on any axioms", m):
            return set()
        found = re.match(rf"'{re.escape(theorem)}' depends on axioms: \[([^\]]*)\]", m)
        if found:
            return {a.strip() for a in found.group(1).split(",")}
    raise LeanError(f"no report about the axioms of {theorem}")


@dataclass(frozen=True)
class Step:
    """One line of a derivation, as Lean writes it.

    Attributes:
        rule: The rule of the logic, such as ``"H-twins"``. The first line has ``"program"``. A fact about
            the errors or about numbers is no rule, and has ``"kernel"``: Lean's kernel has checked it.
        formula: What is derived. ``T`` are the errors, ``s`` is what the decoder sees of them,
            ``L(T)`` what they flip of the logical value, and ``c`` is the answer, or ``⊥``.
        because: What the step rests on, besides the lines that it uses, or "".
        uses: The numbers of the lines that it uses. The first line has the number 0. It is None in records
            that do not say it.
    """

    rule: str
    formula: str
    because: str = ""
    uses: tuple[int, ...] | None = None

    @classmethod
    def read(cls, parts: Iterable[str]) -> Step:
        """A step from its texts. The last one has the numbers."""
        rule, formula, because, *uses = parts
        return cls(rule, formula, because, *(tuple(map(int, x.split())) for x in uses))

    def texts(self) -> list[str]:
        """The same texts again."""
        own = [self.rule, self.formula, self.because]
        return own if self.uses is None else [*own, " ".join(map(str, self.uses))]


@dataclass(frozen=True)
class Proved:
    """A bound whose derivation Lean has checked."""

    value: Fraction
    steps: tuple[Step, ...]
    seconds: float


def proved(folder: Path, theorem: str, said: Output, seconds: float, decoder: str = "") -> Proved:
    """The bound of ``theorem`` and its derivation, from the file that ``show_derivation`` has written
    in ``folder``. ``decoder`` is the name of `blossom` with its options: Lean prints it without them.

    Raises :class:`LeanError` if the proof uses other axioms than those of Lean's logic.
    """
    used = axioms_of(said.messages, theorem)
    if not used <= AXIOMS:
        raise LeanError(f"the proof uses other axioms: {sorted(used - AXIOMS)}")
    lines = (folder / f"{theorem}.txt").read_text(encoding="utf8").splitlines()
    steps = tuple(Step.read(line.split("\t")) for line in lines)
    if decoder.startswith("blossom("):
        steps = tuple(replace(s, formula=re.sub(r"\bblossom\b", decoder, s.formula)) for s in steps)
    end = re.search(r" [≤≥] (\d+)/(10\^)?(\d+)$", steps[-1].formula)
    if end is None:
        raise LeanError(f"the last line of the derivation has no bound: {steps[-1].formula}")
    under = 10 ** int(end[3]) if end[2] else int(end[3])
    return Proved(Fraction(int(end[1]), under), steps, round(seconds, 1))


def compare(statement: Path, program: Program, graph: list[Edge] | None = None) -> None:
    """Raise :class:`LeanError` if the theorems in a file are about another circuit, or about another
    matching graph. ``statement`` is what ``show_statement`` has written there.
    """
    wrong = differences(statement, program, graph)
    if wrong:
        raise LeanError("the theorem is about another circuit: " + "; ".join(wrong[:3]))
    own, stated = fingerprints(program, graph), stated_fingerprints(statement)
    if any(stated.get(k) != mark for k, mark in own.items()):
        raise LeanError(f"the fingerprints in the theorem are {stated} instead of {own}")


def differences(statement: Path, program: Program, graph: list[Edge] | None) -> list[str]:
    """Compare the circuit and the graph in a theorem, as printed by
    ``show_statement``, with Stim's and PyMatching's. What is ``None`` is not compared. Faults of
    probability zero are ignored.
    """
    lines = statement.read_text().splitlines()
    if not lines or not lines[0].startswith("den "):
        return ["the statement has no circuit"]
    den = int(lines[0][4:])

    def join(v) -> str:
        return " ".join(map(str, v))

    expected = []
    for op in program.ops:
        if op[0] == "noise":
            for f in op[1]:
                if (f.p * den).denominator != 1:
                    return [f"the denominator {den} does not fit the probability {f.p}"]
            faults = (f"{f.p * den} | {join(f.x)} | {join(f.z)} | {join(f.m)}" for f in op[1])
            expected.append("noise " + " ; ".join(faults))
        else:
            expected.append(join(op))
    expected += [f"detector {join(d)}" for d in program.detectors] + [
        f"observable {join(o)}" for o in program.observables
    ]
    n = len(expected)
    tidy = []
    for x in lines[1:]:
        if x.startswith("noise "):
            x = "noise " + " ; ".join(f for f in x[6:].split(" ; ") if not f.startswith("0 "))
        if x != "noise ":
            tidy.append(re.sub(r"\s+", " ", x).strip())
    wanted = [re.sub(r"\s+", " ", x).strip() for x in expected]
    out = [
        f"operation {i}: {a!r} instead of {b!r}"
        for i, (a, b) in enumerate(zip(tidy, wanted))
        if a != b
    ]
    if len(tidy) < n:
        out.append(f"only {len(tidy)} of {n} lines")
    elif len(tidy) > n and tidy[n].startswith(("detector", "observable")):
        out.append(f"one more line than the circuit has: {tidy[n]!r}")
    edges = sorted(x for x in tidy[n:] if x.startswith("edge "))
    if graph is not None:
        want = sorted(
            re.sub(
                r"\s+", " ", f"edge {e.weight} | {join(e.detectors)} | {join(e.observables)}"
            ).strip()
            for e in graph
        )
        if edges != want:
            out.append(f"the matching graph differs in {len(set(edges) ^ set(want))} edges")
    return out


def fingerprints(program: Program, graph: list[Edge] | None = None) -> dict[str, str]:
    """The SHA-256 of a circuit, and of a graph, as ``show_statement`` computes them from the
    definitions in a proof. ``LerProof/Show.lean`` describes the two texts.
    """

    def join(v) -> str:
        return " ".join(map(str, v))

    def digest(lines: list[str]) -> str:
        return hashlib.sha256("".join(x + "\n" for x in lines).encode()).hexdigest()

    lines = []
    for op in program.ops:
        if op[0] == "noise":
            faults = (
                f"{f.p.numerator}/{f.p.denominator} | {join(f.x)} | {join(f.z)} | {join(f.m)}"
                for f in op[1]
            )
            lines.append("noise " + " ; ".join(faults))
        else:
            lines.append(join(op))
    lines += [f"detector {join(d)}" for d in program.detectors]
    lines += [f"observable {join(o)}" for o in program.observables]
    out = {"circuit": digest(lines)}
    if graph is not None:
        edges = (f"edge {e.weight} | {join(e.detectors)} | {join(e.observables)}" for e in graph)
        out["graph"] = digest(sorted(edges))
    return out


def stated_fingerprints(statement: Path) -> dict[str, str]:
    """Those that Lean has computed, from the file that ``show_statement`` has written."""
    lines = (x.split() for x in statement.read_text().splitlines() if x.startswith("fingerprint "))
    return {what: mark for _, what, mark in lines}
