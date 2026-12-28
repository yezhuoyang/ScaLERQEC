"""Running Lean: compile a proof, read off what it says, and compare that with the circuit and the
decoder's graph.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from ..language.build import build
from ..language.lean import AXIOMS, Library, tool
from .model import Edge, Program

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
    names = ["lean-toolchain", "lakefile.toml", "lake-manifest.json", "RunJudge.lean"]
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
    found["Judge.lean"] = SOURCES / "Judge.lean"
    texts = {n: p.read_bytes().replace(b"\r\n", b"\n") for n, p in sorted(found.items())}
    # here both libraries are in one folder
    lines = texts["lakefile.toml"].splitlines(keepends=True)
    texts["lakefile.toml"] = b"".join(x for x in lines if not x.startswith(b"srcDir"))
    return texts


RULES = Library(
    "LerProof",
    files=(
        "LoadLocal",
        "LoadFewest",
        "OneBasis",
        "Answers",
        "LoadExact",
        "LoadDrawnCluster",
        "ToldCircuit",
        "Task",
        "Show",
        "LoadQuantum",
    ),
    records=Path(__file__).with_name("records.json"),
    project="src/scalerqec/certify/lean",
    sources=_files,
    memory=6000,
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
    return {"LEAN_NAT_MAX_SIZE": str(10**12), **os.environ, "LEAN_PATH": path}


def _toolchain() -> Path:
    command = [_tool("lean"), f"+{_version()}", "--print-prefix"]
    return Path(subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip())


def compile_file(
    folder: Path, module: str, *, memory: int = 6000, timeout: float | None = None
) -> Output:
    """Have Lean check ``folder/module.lean`` and store the compiled module next to it.

    Raises :class:`LeanError` if there is an error, or a ``sorry``.
    """
    environment = _environment(folder)
    command = [
        _tool("lean"),
        f"+{_version()}",
        "--json",
        "-M",
        str(memory),
        "--root=.",
        "-o",
        f"{module}.olean",
    ]
    start = time.time()
    try:
        r = subprocess.run(
            [*command, f"{module}.lean"],
            cwd=folder,
            env=environment,
            capture_output=True,
            text=True,
            encoding="utf8",
            timeout=timeout,
        )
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


def _run_judge(folder: Path, arguments: list[str], memory: int, timeout: float | None) -> str:
    """Run ``Judge.lean`` of the library in ``folder``. Returns what it prints."""
    script = library() / "RunJudge.lean"
    command = [_tool("lean"), f"+{_version()}", "-M", str(memory), "--run", str(script), *arguments]
    env = _environment(folder)
    try:
        r = subprocess.run(
            command,
            cwd=folder,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf8",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as e:
        raise LeanError(f"the judge has no result within {timeout} seconds") from e
    if r.returncode:
        message = (r.stdout + r.stderr).strip().removeprefix("uncaught exception: ")
        raise LeanError(message[-2000:] or f"the judge stopped with the code {r.returncode}")
    return r.stdout


def write_proof(
    folder: Path,
    modules: list[str],
    theorem: str,
    text: Path,
    *,
    memory: int = 6000,
    timeout: float | None = None,
) -> None:
    """Write ``theorem``, and everything it needs from the compiled ``modules`` in ``folder``, to a
    text file.
    """
    _run_judge(folder, ["write", str(text.resolve()), theorem, *modules], memory, timeout)


def judge(
    folder: Path,
    text: Path,
    theorem: str,
    stated: str,
    claim: str,
    *,
    memory: int = 6000,
    timeout: float | None = None,
) -> list[str]:
    """Check a proof that :func:`write_proof` has written. Nothing of its author is loaded or run.

    The kernel checks every declaration in the text. ``theorem`` has to state the proposition
    ``claim`` from the compiled module ``stated`` in ``folder``. The checked declarations are stored
    in the module ``Judged``, for a second kernel. Returns the axioms. Raises :class:`LeanError` if
    the proof is rejected.
    """
    said = _run_judge(
        folder,
        ["check", str(text.resolve()), theorem, stated, claim, "Judged.olean"],
        memory,
        timeout,
    )
    found = re.fullmatch(r"accepted: \d+ lines, axioms([^\n]*)\n", said)
    if not found:
        raise LeanError(f"the judge says {said[-500:]!r}")
    return sorted(found.group(1).split())


def differences(
    statement: Path, program: Program, graph: list[Edge] | None, look: list[int] | None = None
) -> list[str]:
    """Compare the circuit, the graph and the list of detectors in a theorem, as printed by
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
    if look is not None and f"look {join(look)}" not in tidy[n:]:
        out.append("the decoder sees other detectors")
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


Marks = list[tuple[tuple[int, ...], tuple[int, ...]]]
Operations = list[list[tuple[Fraction, int]]]


def read_operations(text: Path) -> tuple[Marks, Operations]:
    """The list of operations in the law of the draws, as printed by ``show_symptom_operations`` or
    ``show_part_operations``: the detectors and the observables of each mark, and for each noisy
    operation its faults, with the probability and the mark, or -1 if the fault flips none. Faults
    of probability zero are left out.
    """
    first, *lines = text.read_text(encoding="utf8").splitlines()
    unit = int(first.removeprefix("unit "))
    marks: Marks = []
    ops: Operations = []
    for line in lines:
        kind, _, rest = line.partition(" ")
        if kind == "mark" and not ops:
            detectors, observables = rest.split("|")
            marks.append((tuple(map(int, detectors.split())), tuple(map(int, observables.split()))))
        elif kind == "operation":
            pairs = [x.split() for x in rest.split(" ; ")] if rest.strip() else []
            op = [(Fraction(int(p), unit), -1 if i == "none" else int(i)) for p, i in pairs]
            if op := [(p, i) for p, i in op if p]:
                ops.append(op)
        else:
            raise LeanError(f"not a line of a list of operations: {line[:200]!r}")
    return marks, ops


def operation_differences(text: Path, marks: Marks, ops: Operations) -> list[str]:
    """Compare the list of operations in the law of the draws, as Lean has printed it, with the list
    that a program has drawn from: the same marks with the same numbers, and the same operations in
    the same order, each with the same faults in the same order, with equal probabilities and marks.
    Lean evaluates the list as a program; the kernel does not check it.
    """
    own_marks, own = read_operations(text)
    out = [
        f"mark {i}: {b} instead of {a}" for i, (a, b) in enumerate(zip(own_marks, marks)) if a != b
    ]
    if len(own_marks) != len(marks):
        out.append(f"{len(marks)} marks instead of {len(own_marks)}")

    def show(op: list[tuple[Fraction, int]]) -> str:
        return " ; ".join(f"{p} {'none' if i < 0 else i}" for p, i in op)

    out += [
        f"operation {k}: {show(b)!r} instead of {show(a)!r}"
        for k, (a, b) in enumerate(zip(own, ops))
        if a != b
    ]
    if len(own) != len(ops):
        out.append(f"{len(ops)} operations instead of {len(own)}")
    return out


def same_operations(ops: Operations, name: str) -> str:
    """The note about this comparison for a certificate."""
    return (
        f"the program drew from the operations in the theorems: its {len(ops)} operations with {sum(map(len, ops))} faults are "
        f"those of `{name}`, in the same order, with the same marks and with equal fractions as probabilities; for this "
        "comparison Lean evaluated the list as a program and printed it, so it was not checked by the kernel"
    )


def second_kernel_tools() -> tuple[str, str]:
    """The programs ``lean4export`` and ``nanoda``. Raises :class:`LeanError` if they are
    missing.
    """
    out = []
    for variable, name in (
        ("SCALERQEC_LEAN4EXPORT", "lean4export"),
        ("SCALERQEC_NANODA", "nanoda_bin"),
    ):
        found = shutil.which(os.environ.get(variable) or name)
        if not found:
            raise LeanError(
                f"a second kernel needs lean4export and nanoda: set {variable} to the program {name}"
            )
        out.append(found)
    return out[0], out[1]


def second_kernel(folder: Path, module: str, *theorems: str, timeout: float = 3600) -> str:
    """Check theorems and all they depend on with another implementation of Lean's logic, and return
    its report.

    Needs the programs ``lean4export`` and ``nanoda``: they must be on the path, or
    ``SCALERQEC_LEAN4EXPORT`` and ``SCALERQEC_NANODA`` must name them.
    """
    export, nanoda = second_kernel_tools()
    env = _environment(folder)
    env["PATH"] = str(_toolchain() / "bin") + os.pathsep + env.get("PATH", "")
    dump = folder / f"{module}.export"
    config = folder / f"{module}.nanoda.json"
    try:
        with dump.open("wb") as f:
            r = subprocess.run(
                [export, module, "--", *theorems],
                cwd=folder,
                env=env,
                stdout=f,
                stderr=subprocess.PIPE,
            )
        if r.returncode:
            raise LeanError(f"lean4export failed: {r.stderr.decode(errors='replace')[-1000:]}")
        settings = {
            "export_file_path": str(dump.resolve()),
            "use_stdin": False,
            "num_threads": 2,
            "stack_size_bytes": 1 << 30,
            "permitted_axioms": sorted(AXIOMS),
            "unpermitted_axiom_hard_error": True,
            "nat_extension": True,
            "string_extension": True,
            "pp_declars": list(theorems),
            "pp_to_stdout": True,
            "print_success_message": True,
        }
        config.write_text(json.dumps(settings))
        q = subprocess.run(
            [nanoda, str(config.resolve())],
            capture_output=True,
            text=True,
            encoding="utf8",
            timeout=timeout,
        )
        if q.returncode or "with no errors" not in q.stdout:
            raise LeanError(
                f"the second kernel rejected the proof: {(q.stdout + q.stderr)[-1000:]}"
            )
        return q.stdout.strip().splitlines()[-1]
    except subprocess.TimeoutExpired as e:
        raise LeanError(f"the second kernel has no result within {timeout} seconds") from e
    finally:
        dump.unlink(missing_ok=True)
        config.unlink(missing_ok=True)
