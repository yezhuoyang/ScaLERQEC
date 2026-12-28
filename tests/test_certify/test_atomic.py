"""Every command of the Lean library does all or nothing.

A command that reads a file adds many declarations before it knows whether the file is right. If it
fails, none of them may stay: otherwise a later theorem in the same Lean file could use a check that
was refused, or a theorem that Lean added with ``sorryAx`` after an error. The package would notice
(it looks at the exit code and at the axioms), a reader of Lean would not.

For each command there is a rejected input. In one Lean file, the declarations are listed before and
after the command (``listed``, a command of its own that reads the environment): the lists have to
be equal, a theorem that refers to what the command would have proved has to be refused, and then
the command with the right input has to work under the same name. A second file has a declaration in
the way of one of the last that the command adds, so that the command fails near its end. The right
commands also run in files where nothing was rejected.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import stim

from scalerqec.certify import (
    Task,
    ViterbiProgram,
    certificate,
    certify,
    cluster,
    codes,
    floor,
    lean,
    priced,
    runs,
)
from scalerqec.certify.ladder import climb
from scalerqec.certify.model import circuit_text

HELPER = """
open Lean Elab Command in
/-- All declarations of this file so far. -/
elab "listed" : command => do
  let names := (← getEnv).constants.foldStage2 (fun out n _ => out.push n.toString) #[]
  logInfo m!"LISTED\\n{"\\n".intercalate names.toList}"
"""


def run_lean(folder: Path, module: str, memory: int = 3000) -> tuple[int, list[dict]]:
    """Compile a file. The exit code and all messages, also if there are errors."""
    command = [
        lean._tool("lean"),
        f"+{lean._version()}",
        "--json",
        "-M",
        str(memory),
        "--root=.",
        "-o",
        f"{module}.olean",
    ]
    r = subprocess.run(
        [*command, f"{module}.lean"],
        cwd=folder,
        env=lean._environment(folder),
        capture_output=True,
        text=True,
        encoding="utf8",
    )
    return r.returncode, [
        json.loads(line) for line in r.stdout.splitlines() if line.startswith("{")
    ]


class Script:
    """A Lean file whose parts have names, so that the messages of each part can be found."""

    def __init__(self, imports: list[str]):
        self.lines = [f"import {m}" for m in imports] + HELPER.split("\n")
        self.parts: dict[str, tuple[int, int]] = {}
        self.messages: list[dict] = []
        self.code = 0

    def add(self, name: str, text: str) -> None:
        first = len(self.lines) + 1
        self.lines += text.strip("\n").split("\n")
        self.parts[name] = (first, len(self.lines))

    def run(self, folder: Path, module: str) -> None:
        (folder / f"{module}.lean").write_text("\n".join(self.lines) + "\n", encoding="utf8")
        self.code, self.messages = run_lean(folder, module)

    def said(self, name: str, severity: str | None = None) -> list[str]:
        first, last = self.parts[name]
        found = [m for m in self.messages if first <= m["pos"]["line"] <= last]
        return [m["data"] for m in found if severity is None or m["severity"] == severity]

    def errors(self, name: str) -> list[str]:
        return self.said(name, "error")

    def listed(self, name: str) -> set[str]:
        (text,) = self.said(name, "information")
        assert text.startswith("LISTED")
        return set(text.split("\n")[1:])


def refers(name: str, to: str) -> str:
    return f"theorem {name} : True := by\n  have _h := @{to}\n  trivial"


UNKNOWN = re.compile(r"[Uu]nknown (identifier|constant)")

# --------------------------------------------------------------------------------------------------
# Scenes: folders with right inputs, made by the package
# --------------------------------------------------------------------------------------------------


def surface(rounds: int, p: float = 1e-3, distance: int = 3) -> stim.Circuit:
    kinds = ("after_clifford_depolarization", "before_round_data_depolarization")
    kinds += ("before_measure_flip_probability", "after_reset_flip_probability")
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=distance, rounds=rounds, **dict.fromkeys(kinds, p)
    )


REPETITION = stim.Circuit.generated(
    "repetition_code:memory", distance=3, rounds=1, before_round_data_depolarization=0.01
)
CHECK = np.array(
    [[1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]], dtype=np.uint8
)
QUIET = {"tell": lambda text: None}


def always_zero(folder: Path) -> None:
    """A table like ``decoder.table`` for a decoder that never flips the observable: it does not
    answer with a lightest correction.
    """
    width = len((folder / "decoder.table").read_text(encoding="utf8").strip())
    (folder / "zero.table").write_text("0" * width + "\n", encoding="utf8")


def make_exact(folder: Path) -> None:
    certify(REPETITION, "pymatching", route="exact", directory=folder, **QUIET)
    always_zero(folder)
    other = folder / "word"
    certify(REPETITION, ViterbiProgram(), route="exact", directory=other, **QUIET)
    shutil.copyfile(other / "decoder.word", folder / "decoder.word")


def make_ladder(folder: Path) -> None:
    climb(REPETITION, {"matching": "pymatching"}, directory=folder, memory=1200)
    shutil.copyfile(folder / "matching.table", folder / "decoder.table")
    always_zero(folder)


def write_model(folder: Path) -> None:
    """``model.txt``: the certificate of the circuit as one for its detector error model, which the
    package does not write. The file has the mechanisms, first those of the edges of the part in the
    order of the edges, and for each of these edges the number of its mechanisms (the line after the
    masks).
    """
    scale = 2**40
    left: dict[str, str] = {}
    model = stim.Circuit.from_file(str(folder / "circuit.stim")).detector_error_model(
        decompose_errors=False
    )
    for error in model.flattened():
        if error.type == "error":
            targets = error.targets_copy()
            observables = sum(1 << t.val for t in targets if t.is_logical_observable_id())
            flips = [observables, *(t.val for t in targets if t.is_relative_detector_id())]
            left[" ".join(f"{x:x}" for x in flips)] = f"{int(error.args_copy()[0] * scale):x}"
    lines = (folder / "certificate.txt").read_text(encoding="utf8").split("\n")
    edges = [line.split(" ", 1)[1] for line in lines[4 : 4 + int(lines[3], 16)]]
    counts = 4 + len(edges) + 1 + int(lines[4 + len(edges)], 16) + 1
    assert lines[1:3] == ["1", "0"] and lines[counts] == ""
    lines[counts] = " ".join("1" if e in left else "0" for e in edges)
    mechanisms = [f"{left.pop(e)} {e}" for e in edges if e in left] + [
        f"{p} {e}" for e, p in left.items()
    ]
    lines[1:3] = [f"{scale:x}", f"{len(mechanisms):x}", *mechanisms]
    (folder / "model.txt").write_text("\n".join(lines), encoding="utf8")


def make_chain(folder: Path) -> None:
    out = certify(surface(1), route="chain", directory=folder, shots=0, seed=1, **QUIET)
    out.weaker(surface(1, 5e-4))
    out.stratified(shots=5000, seed=1, **QUIET)
    out.stratified(shots=5000, seed=1, visible=False, **QUIET)
    out.drawn(2000, "0.999", 1)
    (folder / "stronger.stim").write_text(circuit_text(surface(1, 2e-3)), encoding="utf8")
    write_model(folder)


def make_fewest(folder: Path) -> None:
    certify(surface(1), route="fewest", directory=folder, shots=0, seed=1, **QUIET)
    write_model(folder)


def make_fewest_parts(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(certificate, "PART_MEGABYTES", 20)
    options = dict(route="fewest", resolution=100, directory=folder, shots=0, seed=1)
    certify(surface(5, 2e-3, 5), **options, **QUIET)


def make_parts(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(certificate, "PART_MEGABYTES", 20)
    certify(surface(5, 2e-3, 5), route="chain", directory=folder, shots=0, seed=1, **QUIET)


def make_cluster(folder: Path) -> None:
    hamming = codes.capacity(CHECK, CHECK, np.ones((1, 7), dtype=np.uint8), 0.001)
    out = certify(hamming, "lightest", route="cluster", directory=folder, shots=0, seed=1, **QUIET)
    out.drawn(2000, "0.999", 1, memory=2000)


def make_priced(folder: Path) -> None:
    circuit = codes.capacity(CHECK, CHECK, np.ones((1, 7), dtype=np.uint8), 0.001)
    graph = cluster.cluster_graph(circuit)
    moves = cluster.symmetries(graph)
    forest = cluster.search(graph, moves, 4)
    den, ops = priced.denominator(circuit), priced.all_operators(graph, moves, forest)
    weights = priced.rounded_weights(graph, Fraction(2, 3))
    prices = priced.priced_bound(graph, forest, ops, den, len(ops) - 1)
    cover = priced.weighted_bound(graph, forest, ops, den, weights, 0)
    texts = {
        "circuit.stim": circuit_text(circuit),
        "certificate.txt": cluster.certificate_text(
            graph, moves, forest, cluster.bounds(graph, forest)
        ),
        "lists.txt": priced.lists_text(graph, ops, den, prices),
        "weights.txt": priced.lists_text(graph, ops, den, cover, weights),
    }
    for name, text in texts.items():
        (folder / name).write_text(text, encoding="utf8")


def make_halves(folder: Path) -> None:
    circuit = codes.capacity(
        *codes.bicycle("bb72"), 1e-3, noise="X_ERROR", place=codes.places("bb72")
    )
    certify(
        circuit,
        "lightest",
        route="cluster",
        classes=True,
        shots=0,
        states=200000,
        factors=(),
        directory=folder,
        **QUIET,
    )


def make_floor(folder: Path) -> None:
    circuit = surface(2)
    floor.prove(folder, circuit, runs.find_runs(circuit))


def make_sampled(folder: Path) -> None:
    certify(surface(2), route="sampled", directory=folder, shots=2000, seed=1, **QUIET)


def make_terms(folder: Path) -> None:
    (folder / "terms.txt").write_text("first List Nat 2 a b\nsecond Nat 1f\n", encoding="utf8")


def make_task(folder: Path) -> None:
    Task(REPETITION, Fraction(1, 10), "matching").prepare(folder)
    Task(REPETITION, Fraction(1, 10), "pymatching").prepare(folder / "table")
    shutil.copyfile(folder / "table" / "decoder.table", folder / "decoder.table")


MAKERS: dict[str, Callable] = {
    "exact": make_exact,
    "ladder": make_ladder,
    "chain": make_chain,
    "parts": make_parts,
    "fewest": make_fewest,
    "fewest parts": make_fewest_parts,
    "cluster": make_cluster,
    "halves": make_halves,
    "priced": make_priced,
    "sampled": make_sampled,
    "floor": make_floor,
    "task": make_task,
    "terms": make_terms,
}


@pytest.fixture(scope="module")
def scenes(library, tmp_path_factory):
    """Makes the folder of a scene when it is first asked for."""
    made: dict[str, Path] = {}
    patch = pytest.MonkeyPatch()

    def scene(name: str) -> Path:
        if name not in made:
            folder = tmp_path_factory.mktemp(name)
            MAKERS[name](folder, patch) if "parts" in name else MAKERS[name](folder)
            made[name] = folder
        return made[name]

    yield scene
    patch.undo()


def copy_of(scene: Path, folder: Path) -> Path:
    """The files of a scene, with its compiled modules, in a folder where Lean files can be
    added.
    """
    for path in scene.iterdir():
        if path.is_file():
            shutil.copyfile(path, folder / path.name)
    return folder


# --------------------------------------------------------------------------------------------------
# Rejected inputs
# --------------------------------------------------------------------------------------------------


def changed(source: str, change: Callable[[str], str]) -> Callable[[Path], str]:
    """A file that is another one with a change."""

    def text(folder: Path) -> str:
        before = (folder / source).read_text(encoding="utf8")
        after = change(before)
        assert after != before, source
        return after

    return text


def number(
    line: int, word: int, new: Callable[[int], int], digits: int = 1
) -> Callable[[str], str]:
    """Change one hexadecimal number of a file, given by its line and its place in the line (both
    may count from the end). It is written with at least so many digits.
    """

    def change(text: str) -> str:
        lines = text.split("\n")
        if lines[-1] == "":
            lines.pop()
        words = lines[line].split(" ")
        words[word] = f"{new(int(words[word], 16)):0{digits}x}"
        lines[line] = " ".join(words)
        return "\n".join(lines) + "\n"

    return change


def less_at_the_near_side(text: str) -> str:
    """In a certificate with the format ``chain 5``: the potential from which the bound is read. It is
    in the last row before the bounds for few faults, which have a row for each node.
    """
    lines = text.split("\n")
    skip = 3
    for _ in range(2):
        skip += 1 + int(lines[skip], 16)
    nodes = int(lines[skip + 3].split()[0], 16) + 2
    return number(-nodes - 2, 0, lambda x: x // 2, 6)(text)


def swap(old: str, new: str) -> Callable[[str], str]:
    return lambda text: text.replace(old, new, 1)


@dataclass
class Case:
    """A command, what has to be there before it, a rejected input, and a declaration that it adds
    at its end.
    """

    scene: str
    imports: list[str]
    before: list[str]
    good: str | Callable[[Path], str]
    """The command with a right input."""
    bad: str | Callable[[Path], str]
    result: str | None
    """A declaration that the right command adds at its end, if it adds any."""
    files: dict[str, Callable[[Path], str]] = field(default_factory=dict)
    """Files for the rejected input."""
    would: str | None = None
    """What the rejected command would have proved, if its name differs from ``result``."""


EXACT = ["LerProof.LoadExact", "LerProof.LoadWord", "LerProof.Show"]
LADDER = ["LerProof.LoadInterval", "LerProof.LoadWord", "LerProof.Show"]
E0 = 'exact_circuit run "circuit.stim" "layout.txt"'
TABLE = 'exact_table run decoder "decoder.table"'
ZERO = 'exact_table run zero "zero.table"'
W0 = 'word_decoder program "decoder.word" 1500'
CHAIN = 'circuit_certificate run "circuit.stim" "certificate.txt"'
PART = CHAIN + " 20 300"
CLUSTER = 'cluster_certificate run "circuit.stim" "certificate.txt"'
TABLES = 'cluster_tables c "certificate.txt"'
SEARCHES = 'cluster_searches c "certificate.txt" 0 1000'
BEGIN = 'cluster_halves_begin run "certificate.txt" "halves.txt"'
HALVES = ["LerProof.LoadHalves", "LerProof.Show"]
STRATA = 'stratified_certificate sample "Strata2.stim" from run "circuit.stim"'
HIDDEN = 'stratified_certificate full "Strata1.stim" from sample "Strata1visible.stim" from run "circuit.stim"'


def numbers_of(folder: Path, module: str, command: str) -> str:
    """What follows ``command`` in the file that the package has written."""
    text = (folder / f"{module}.lean").read_text(encoding="utf8")
    (line,) = [x for x in text.split("\n") if x.startswith(command)]
    return line[len(command) :].strip()


def after(command: str, module: str, change: Callable[[str], str]) -> Callable[[Path], str]:
    """A command with the numbers that the package has written, and the same with other numbers."""
    return lambda folder: f"{command} {change(numbers_of(folder, module, command))}"


def same(text: str) -> str:
    return text


def more_faults(text: str) -> str:
    """One more fault than the certificate corrects."""
    first, rest = text.split(" ", 1)
    return f"{int(first) + 1} {rest}"


CASES: dict[str, Case] = {
    # large values from a file: here the second line has a word too many
    "values": Case(
        "terms",
        ["LerProof.LoadTerms"],
        [],
        'values data "terms.txt"',
        'values data "bad.txt"',
        "data.second",
        {"bad.txt": changed("terms.txt", swap("1f", "1f 1"))},
    ),
    # Born's rule: here the last detector is random without noise
    "circuit_quantum": Case(
        "exact",
        ["LerProof.LoadQuantum"],
        [],
        'circuit_quantum run "circuit.stim"',
        'circuit_quantum run "bad.stim"',
        "run.quantum",
        {"bad.stim": changed("circuit.stim", lambda text: text + "\nH 0\nM 0\nDETECTOR rec[-1]\n")},
    ),
    "show_source": Case(
        "exact",
        ["LerProof.LoadQuantum"],
        ['circuit_quantum run "circuit.stim"'],
        'show_source run "source.txt"',
        'show_source nothing "source.txt"',
        None,
    ),
    # the exact route
    "exact_circuit": Case(
        "exact",
        EXACT,
        [],
        E0,
        'exact_circuit run "circuit.stim" "bad.txt"',
        "run.table",
        {"bad.txt": changed("layout.txt", number(-1, 0, lambda x: x + 2))},
    ),
    "exact_floor": Case(
        "exact",
        EXACT,
        [E0],
        "exact_floor run",
        "exact_floor other",
        "run.floor",
        would="other.floor",
    ),
    "exact_table": Case(
        "exact",
        EXACT,
        [E0],
        TABLE,
        'exact_table run decoder "bad.table"',
        "run.decoder.ler",
        {"bad.table": changed("decoder.table", lambda text: "1" + text)},
    ),
    "exact_matching": Case(
        "exact",
        EXACT,
        [E0],
        "exact_matching run 0",
        "exact_matching other 0",
        "run.matching0.reached",
        would="other.matching0.reached",
    ),
    "exact_contract": Case(
        "exact",
        EXACT,
        [E0, TABLE, ZERO, "exact_matching run 0"],
        "exact_contract run decoder 0",
        "exact_contract run zero 0",
        "run.decoder.contract",
        would="run.zero.contract",
    ),
    "word_decoder": Case(
        "exact",
        EXACT,
        [],
        W0,
        'word_decoder program "bad.word" 1500',
        "program.sound",
        {"bad.word": changed("decoder.word", swap("sel", "sell"))},
    ),
    "exact_program": Case(
        "exact",
        EXACT,
        [E0, W0],
        "exact_program run program",
        "exact_program run nothing",
        "run.program.ler",
        would="run.nothing.ler",
    ),
    "show_table": Case(
        "exact",
        EXACT,
        [E0, TABLE],
        'show_table run.decoder.table "read.table"',
        'show_table run.nothing "read.table"',
        None,
    ),
    "show_program": Case(
        "exact",
        EXACT,
        [W0],
        'show_program program "read.word"',
        'show_program nothing "read.word"',
        None,
    ),
    "show_statement": Case(
        "exact",
        EXACT,
        [E0],
        'show_statement run "statement.txt"',
        'show_statement run "no/such/folder.txt"',
        None,
    ),
    # the ladder
    "exact_tolerance": Case(
        "ladder",
        LADDER,
        [E0, TABLE, ZERO],
        "exact_tolerance run decoder 0",
        "exact_tolerance run zero 0",
        "run.decoder.tolerance",
        would="run.zero.tolerance",
    ),
    "exact_factor": Case(
        "ladder",
        LADDER,
        [E0, TABLE, ZERO],
        "exact_factor run decoder 1000 1000",
        "exact_factor run zero 1000 1000",
        "run.decoder.factor",
        would="run.zero.factor",
    ),
    "exact_interval": Case(
        "ladder",
        LADDER,
        [E0],
        "exact_interval run corrects 1",
        "exact_interval other corrects 1",
        "run.corrects1.interval",
        would="other.corrects1.interval",
    ),
    "exact_interval just": Case(
        "ladder",
        LADDER,
        [E0, TABLE],
        "exact_interval run just decoder",
        "exact_interval run just nothing",
        "run.decoder.interval",
        would="run.nothing.interval",
    ),
    # the chain route and what follows it the potential from which the bound is read becomes
    # smaller: the command fails at its very end, at the bound
    "circuit_certificate": Case(
        "chain",
        ["LerProof.LoadLocal"],
        [],
        CHAIN,
        'circuit_certificate run "circuit.stim" "bad.txt"',
        "run.corrects",
        {"bad.txt": changed("certificate.txt", number(-6, 0, lambda x: x // 2, 6))},
        would="run.bound",
    ),
    "chain_certificate": Case(
        "chain",
        ["LerProof.LoadLocal"],
        [],
        'chain_certificate run "model.txt"',
        'chain_certificate run "bad.txt"',
        "run.bound",
        {"bad.txt": changed("model.txt", number(3, 0, lambda x: 1000 * x))},
    ),
    "circuit_weaker": Case(
        "chain",
        ["Proof", "LerProof.LoadWeaker"],
        [],
        'circuit_weaker weaker "Weaker1.stim" run "circuit.stim"',
        'circuit_weaker weaker "stronger.stim" run "circuit.stim"',
        "weaker.below",
    ),
    "circuit_floor": Case(
        "floor",
        ["LerProof.LoadWindow"],
        [],
        'circuit_floor run "circuit.stim" "floor.txt"',
        'circuit_floor run "circuit.stim" "bad.txt"',
        "run.floor",
        {
            "bad.txt": changed(
                "floor.txt",
                lambda text: re.sub(
                    r"^bound (\d+)",
                    lambda found: f"bound {1000 * int(found[1])}",
                    text,
                    flags=re.MULTILINE,
                ),
            )
        },
    ),
    "drawn_certificate": Case(
        "chain",
        ["Proof", "LerProof.LoadDrawn"],
        [],
        'drawn_certificate draws from run "Drawn1.txt"',
        'drawn_certificate draws from run "bad.txt"',
        "draws.drawn",
        {"bad.txt": changed("Drawn1.txt", swap("confidence 0.999", "confidence 1.5"))},
    ),
    "show_part_operations": Case(
        "chain",
        ["Proof", "LerProof.ShowOperations"],
        [],
        'show_part_operations run.circuit run.part "shown.txt"',
        'show_part_operations run.circuit run.nothing "bad.txt"',
        None,
    ),
    "show_search": Case(
        "chain",
        ["Proof", "LerProof.ShowOperations"],
        [],
        'show_search run "shown.txt"',
        'show_search nothing "bad.txt"',
        None,
    ),
    "stratified_certificate": Case(
        "chain",
        ["Proof", "LerProof.LoadStrata"],
        [],
        after(STRATA, "Strata2Proof", same),
        after(STRATA, "Strata2Proof", more_faults),
        "sample.stratified",
    ),
    "stratified_certificate hidden": Case(
        "chain",
        ["Proof", "LerProof.LoadHidden"],
        [],
        after(HIDDEN, "Strata1Proof", same),
        after(HIDDEN, "Strata1Proof", more_faults),
        "full.stratified",
    ),
    "circuit_hidden": Case(
        "chain",
        ["LerProof.LoadHidden"],
        [],
        'circuit_hidden full "Strata1.stim" from sample "Strata1visible.stim"',
        'circuit_hidden full "Strata1visible.stim" from sample "Strata1.stim"',
        "full.same",
    ),
    "circuit_symptoms": Case(
        "chain",
        ["LerProof.LoadSymptoms"],
        [],
        'circuit_symptoms s "circuit.stim"',
        'circuit_symptoms s "circuit.stim" "certificate.txt"',
        "s.weaker",
    ),
    "circuit_certificate part": Case(
        "parts",
        ["LerProof.LoadLocal"],
        [],
        PART,
        'circuit_certificate run "circuit.stim" "bad.txt" 20 300',
        "run.stretch7",
        {"bad.txt": changed("certificate.txt", number(4, 0, lambda x: x + 1))},
    ),
    "circuit_certificate next part": Case(
        "parts",
        ["ProofPart2", "LerProof.LoadLocal"],
        [],
        PART,
        'circuit_certificate run "circuit.stim" "bad.txt" 20 300',
        "run.ones₁",
        {"bad.txt": changed("certificate.txt", number(-1, 0, lambda x: x // 2))},
    ),
    "circuit_certificate end": Case(
        "parts",
        ["ProofPart4", "LerProof.LoadLocal"],
        [],
        CHAIN,
        'circuit_certificate run "circuit.stim" "bad.txt"',
        "run.corrects",
        {"bad.txt": changed("certificate.txt", number(-8, 0, lambda x: x // 2, 6))},
        would="run.bound",
    ),
    # the same commands for a certificate with the chain with the fewest faults
    "circuit_certificate fewest": Case(
        "fewest",
        ["LerProof.LoadFewest"],
        [],
        CHAIN,
        'circuit_certificate run "circuit.stim" "bad.txt"',
        "run.corrects",
        {"bad.txt": changed("certificate.txt", less_at_the_near_side)},
        would="run.bound",
    ),
    "circuit_certificate fewest count": Case(
        "fewest",
        ["LerProof.LoadFewest"],
        [],
        CHAIN,
        'circuit_certificate run "circuit.stim" "bad.txt"',
        "run.corrects",
        {"bad.txt": changed("certificate.txt", number(-1, 0, lambda x: x + 1))},
        would="run.corrects",
    ),
    "chain_certificate fewest": Case(
        "fewest",
        ["LerProof.LoadFewest"],
        [],
        'chain_certificate run "model.txt"',
        'chain_certificate run "bad.txt"',
        "run.bound",
        {"bad.txt": changed("model.txt", number(3, 0, lambda x: 1000 * x))},
    ),
    "circuit_certificate fewest part": Case(
        "fewest parts",
        ["ProofPart3", "LerProof.LoadFewest"],
        [],
        PART,
        'circuit_certificate run "circuit.stim" "bad.txt" 20 300',
        "run.choices73",
        # one more fault than the rows of the 74 nodes have bounds for
        {"bad.txt": changed("certificate.txt", number(-75, 0, lambda x: x + 1))},
    ),
    # the cluster route
    "cluster_certificate": Case(
        "cluster",
        ["LerProof.LoadCluster"],
        [],
        CLUSTER,
        'cluster_certificate run "circuit.stim" "bad.txt"',
        "run.bound",
        {"bad.txt": changed("certificate.txt", number(-1, 3, lambda x: x - 1))},
    ),
    "cluster_tables": Case(
        "cluster",
        ["LerProof.LoadCluster"],
        [],
        TABLES,
        'cluster_tables c "bad.txt"',
        "c.pass.leveled0",
        {"bad.txt": changed("certificate.txt", swap("6 3 2 5", "3 6 2 5"))},
    ),
    "cluster_searches": Case(
        "cluster",
        ["LerProof.LoadCluster"],
        [TABLES],
        SEARCHES,
        'cluster_searches c "bad.txt" 0 1000',
        "c.pass.done2_2",
        {"bad.txt": changed("certificate.txt", number(-5, 1, lambda x: x + 1))},
    ),
    "cluster_claims": Case(
        "cluster",
        ["LerProof.LoadCluster"],
        [TABLES, SEARCHES],
        'cluster_claims c "circuit.stim" "certificate.txt"',
        'cluster_claims c "circuit.stim" "bad.txt"',
        "c.bound",
        {"bad.txt": changed("certificate.txt", number(-1, 3, lambda x: x - 1))},
    ),
    "drawn_cluster_certificate": Case(
        "cluster",
        ["Proof", "LerProof.LoadDrawnCluster"],
        [],
        'drawn_cluster_certificate draws from run "Drawn1.txt"',
        'drawn_cluster_certificate draws from run "bad.txt"',
        "draws.decoder_confidence",
        {"bad.txt": changed("Drawn1.txt", swap("price ", "price 1"))},
        would="draws.drawn",
    ),
    "show_symptom_operations": Case(
        "cluster",
        ["Proof", "LerProof.ShowOperations"],
        [],
        'show_symptom_operations run.circuit run.graph "shown.txt"',
        'show_symptom_operations run.circuit run.nothing "bad.txt"',
        None,
    ),
    "show_operators": Case(
        "cluster",
        ["Proof", "LerProof.ShowOperations"],
        [],
        'show_operators run 3 "shown.txt"',
        'show_operators nothing 3 "bad.txt"',
        None,
    ),
    "cluster_marks": Case(
        "halves",
        HALVES,
        [],
        'cluster_marks m "circuit.stim" "certificate.txt"',
        'cluster_marks m "circuit.stim" "bad.txt"',
        "m.pass.lengthOwn",
        {"bad.txt": changed("certificate.txt", number(1, 0, lambda x: x ^ 1))},
    ),
    "cluster_halves": Case(
        "halves",
        HALVES,
        [CLUSTER],
        'cluster_halves run "certificate.txt" "halves.txt" 100',
        'cluster_halves run "certificate.txt" "bad.txt" 100',
        "run.floor",
        {"bad.txt": changed("halves.txt", number(2, 0, lambda x: x + 1))},
    ),
    "cluster_ties": Case(
        "halves",
        HALVES,
        [CLUSTER],
        "cluster_ties run 8 89209 100000000000",
        "cluster_ties run 8 1 100000000000",
        "run.ties",
    ),
    "cluster_halves_begin": Case(
        "halves",
        HALVES,
        [CLUSTER],
        BEGIN,
        'cluster_halves_begin run "certificate.txt" "bad.txt"',
        "run.pass.win",
        {"bad.txt": changed("halves.txt", swap("\n0 ", "\n"))},
    ),
    "cluster_halves_part": Case(
        "halves",
        HALVES,
        [CLUSTER, BEGIN],
        'cluster_halves_part run "certificate.txt" "halves.txt" 0 2 100',
        'cluster_halves_part run "certificate.txt" "bad.txt" 0 2 100',
        "run.pass.part0.done",
        {"bad.txt": changed("halves.txt", number(4, -1, lambda x: x + 1))},
    ),
    "cluster_prices": Case(
        "priced",
        ["LerProof.LoadPriced"],
        [CLUSTER],
        'cluster_prices run "lists.txt"',
        'cluster_prices run "bad.txt"',
        "run.prices",
        {"bad.txt": changed("lists.txt", number(0, 2, lambda x: x // 2))},
    ),
    # more symptoms at once than an unlisted operator needs: every check of its own passes, and only
    # the last theorem fails
    "cluster_weights": Case(
        "priced",
        ["LerProof.LoadPriced"],
        [CLUSTER],
        'cluster_weights run "weights.txt"',
        'cluster_weights run "bad.txt"',
        "run.cover",
        {"bad.txt": changed("weights.txt", number(0, 1, lambda x: x + 5))},
    ),
    # samples
    "sampled_certificate": Case(
        "sampled",
        ["LerProof.LoadSampled"],
        [],
        'sampled_certificate run "circuit.stim" 2000 0 "0.001"',
        'sampled_certificate run "circuit.stim" 2000 0 "1.5"',
        "run.sampled",
    ),
    # tasks for agents
    "stim_circuit": Case(
        "task",
        ["LerProof.Task"],
        [],
        'stim_circuit task "circuit.stim"',
        'stim_circuit task "graph.txt"',
        "task.ops",
    ),
    "matching_graph": Case(
        "task",
        ["LerProof.Task"],
        [],
        'matching_graph task "graph.txt"',
        'matching_graph task "circuit.stim"',
        "task.graph",
    ),
    "decoder_tables": Case(
        "task",
        ["LerProof.Task"],
        [],
        'decoder_tables task "decoder.table"',
        'decoder_tables task "none.table"',
        "task.tables",
    ),
}


def text_of(command: str | Callable[[Path], str] | None, folder: Path) -> str | None:
    return command(folder) if callable(command) else command


def prepared(case: Case, scene: Path, folder: Path) -> tuple[str, str]:
    """Put the files of a case into the folder. The right and the rejected command."""
    copy_of(scene, folder)
    for name, text in case.files.items():
        (folder / name).write_text(text(folder), encoding="utf8")
    return text_of(case.good, folder), text_of(case.bad, folder)


def observe(case: Case, scene: Path, folder: Path) -> dict:
    """Run the rejected command and then the right one in one file. What Lean says, and which
    declarations there are.
    """
    good, bad = prepared(case, scene, folder)
    script = Script(case.imports)
    for i, command in enumerate(case.before):
        script.add(f"before{i}", command)
    script.add("list0", "listed")
    script.add("bad", bad)
    script.add("list1", "listed")
    would = case.would or case.result
    if would:
        script.add("refers", refers("refers_to_nothing", would))
    script.add("list2", "listed")
    script.add("good", good)
    script.add("list3", "listed")
    if case.result:
        script.add("uses", refers("uses_the_result", case.result))
    script.run(folder, "Rejected")
    start = script.listed("list0")
    return {
        "before": [e for i in range(len(case.before)) for e in script.errors(f"before{i}")],
        "rejected": script.errors("bad"),
        "left": sorted(script.listed("list1") - start),
        "lost": sorted(start - script.listed("list1")),
        "refers": script.errors("refers") if would else None,
        "code": script.code,
        "good": script.errors("good"),
        "new": sorted(script.listed("list3") - script.listed("list2")),
        "uses": script.errors("uses") if case.result else [],
    }


def blocked(case: Case, scene: Path, folder: Path) -> dict:
    """Run the right command where a declaration has the name of one that it adds late."""
    good, _ = prepared(case, scene, folder)
    script = Script(case.imports)
    for i, command in enumerate(case.before):
        script.add(f"before{i}", command)
    script.add("way", f"theorem {case.result} : True := trivial")
    script.add("list0", "listed")
    script.add("good", good)
    script.add("list1", "listed")
    script.run(folder, "Blocked")
    start, end = script.listed("list0"), script.listed("list1")
    return {
        "way": script.errors("way"),
        "rejected": script.errors("good"),
        "said": script.said("good", "information"),
        "left": sorted(end - start),
        "lost": sorted(start - end),
    }


@pytest.mark.parametrize("name", CASES)
def test_a_rejected_input_leaves_nothing(scenes, tmp_path, name):
    case = CASES[name]
    found = observe(case, scenes(case.scene), tmp_path)
    assert found["before"] == []
    assert found["rejected"] and found["code"] != 0
    assert found["left"] == [] and found["lost"] == []
    if found["refers"] is not None:
        assert any(UNKNOWN.search(e) for e in found["refers"])
    assert found["good"] == [] and found["uses"] == []
    if case.result:
        assert case.result in found["new"]


@pytest.mark.parametrize("name", [n for n, case in CASES.items() if case.result])
def test_a_failure_near_the_end_leaves_nothing(scenes, tmp_path, name):
    case = CASES[name]
    found = blocked(case, scenes(case.scene), tmp_path)
    assert found["way"] == []
    assert any("already been declared" in e for e in found["rejected"]), found["rejected"]
    if name.startswith("drawn"):  # the message with the limits comes after the last step
        assert found["said"] == []
    assert found["left"] == [] and found["lost"] == []


def alone(name: str) -> tuple:
    """Cases with the same key can run in one file."""
    case = CASES[name]
    clash = (
        "circuit_certificate",
        "chain_certificate",
        "cluster_halves",
        "cluster_ties",
        "cluster_halves_begin",
    )
    return (
        case.scene,
        *case.imports,
        name if name.startswith(clash) and name != "cluster_halves_part" else "",
    )


@pytest.mark.parametrize(
    "key",
    dict.fromkeys(map(alone, CASES)),
    ids=lambda key: "-".join(filter(None, (key[0], key[1], key[-1]))),
)
def test_right_inputs(scenes, tmp_path, key):
    """The right commands in files in which nothing was rejected."""
    cases = [case for name, case in CASES.items() if alone(name) == key]
    folder = copy_of(scenes(key[0]), tmp_path)
    script = Script(cases[0].imports)
    commands = dict.fromkeys(
        c for case in cases for c in [*case.before, text_of(case.good, folder)]
    )
    for i, command in enumerate(commands):
        script.add(f"right{i}", command)
    script.add("list", "listed")
    script.run(folder, "Right")
    assert [script.errors(f"right{i}") for i in range(len(commands))] == [[] for _ in commands]
    assert script.code == 0
    assert {case.result for case in cases if case.result} <= script.listed("list")


# --------------------------------------------------------------------------------------------------
# The wrapper, and that every command has it
# --------------------------------------------------------------------------------------------------

WRAPPER = """
open Lean Elab Command LerProof.Load

/-- Lean goes on after the error in the proof, and adds the theorem with `sorryAx`. -/
elab "reports_an_error" : command => atomically do
  elabCommand (← `(def wrong.number : Nat := 1))
  elabCommand (← `(theorem wrong.claim : wrong.number = 2 := by decide))

/-- The kernel stops for a reason that has nothing to do with the declaration. -/
elab "has_no_memory" : command => atomically do
  define `big.number (mkConst ``Nat) (mkRawNatLit 1)
  liftCoreM <| throwKernelException .excessiveMemory

/-- An error that the command itself drops or handles is none, and what it says and adds afterwards stays. -/
elab "handles_an_error" : command => atomically do
  try evaluate `right.no (mkConst ``Bool.false) catch _ => logWarning "handled"
  define `right.number (mkConst ``Nat) (mkRawNatLit 1)

elab "inside_another" : command => atomically do
  define `outer.number (mkConst ``Nat) (mkRawNatLit 1)
  elabCommand (← `(reports_an_error))
"""


def test_no_limit_of_time_in_follow_ups(scenes):
    """Files that use a certificate read the circuit again and write its statement. For a large
    circuit this takes longer than Lean allows a command by default.
    """
    folders = {
        "chain": ["Weaker1", "Strata1", "Strata2", "Drawn1"],
        "halves": [""],
        "cluster": ["Drawn1"],
    }
    for scene, names in folders.items():
        for name in names:
            text = (scenes(scene) / f"{name}Proof.lean").read_text(encoding="utf8")
            before, statement, _ = text.partition("show_statement")
            assert statement and certificate.NO_LIMIT in before
            if name.startswith("Drawn"):
                assert (
                    len(re.findall("^show_", text, re.MULTILINE))
                    == 3
                    == text.count(certificate.NO_LIMIT + "show_")
                )


def test_the_wrapper(library, tmp_path):
    script = Script(["LerProof.Load"])
    script.add("wrapper", WRAPPER)
    # an error before a command is not an error of the command
    script.add("earlier", "example : (1 : Nat) = 2 := by decide")
    script.add("list0", "listed")
    script.add("bad1", "reports_an_error")
    script.add("use1", "theorem two : (1 : Nat) = 2 := wrong.claim")
    script.add("bad2", "has_no_memory")
    script.add("use2", refers("use_of_big", "big.number"))
    script.add("bad3", "inside_another")
    script.add("use3", refers("use_of_outer", "outer.number"))
    script.add("list1", "listed")
    script.add("good", "handles_an_error")
    script.add("list2", "listed")
    script.run(tmp_path, "Wrapper")
    assert script.errors("wrapper") == [] and script.errors("earlier")
    assert any("decide" in e for e in script.errors("bad1")) and any(
        "decide" in e for e in script.errors("bad3")
    )
    assert any("memory" in e for e in script.errors("bad2"))
    for use in ("use1", "use2", "use3"):
        assert any(UNKNOWN.search(e) for e in script.errors(use)), use
    new = script.listed("list1") - script.listed("list0")
    assert not [n for n in new if n.startswith(("wrong", "big", "outer"))]
    assert script.errors("good") == [] and script.said("good", "warning") == ["handled"]
    assert script.listed("list2") - script.listed("list1") == {"right.number"}


def test_every_command_is_wrapped():
    """Each command of the library runs in ``atomically`` and has a case here."""
    sources = {
        path.name: path.read_text(encoding="utf8")
        for path in (lean.SOURCES / "LerProof").glob("*.lean")
    }
    commands: dict[str, list[bool]] = {}
    for text in sources.values():
        for found in re.finditer(
            r'^elab "(\w+) "?.*?: command => *(atomically\b)?', text, re.MULTILINE | re.DOTALL
        ):
            commands.setdefault(found[1], []).append(bool(found[2]))
        for found in re.finditer(r"^elab_rules : command\n((?:  \| .*\n)+)", text, re.MULTILINE):
            for rule in re.finditer(r"  \| `\((\w+) .*?=> *(atomically\b)?", found[1]):
                commands.setdefault(rule[1], []).append(bool(rule[2]))
    assert sum(map(len, commands.values())) == sum(
        len(re.findall(r"^\s*(?:@\[.*\] *)?elab(?:_rules)?\b", x, re.MULTILINE))
        for x in sources.values()
    )
    assert [name for name, wrapped in commands.items() if not all(wrapped)] == []
    assert set(commands) == {name.split(" ")[0] for name in CASES}
