"""Lean runs the machine code of a decoder for some shots, and the engine has to do the same.

A theorem about machine code says what ``Machine.run`` does with a certain memory. The decoder uses
the processor in the C++ engine instead. Here Lean itself runs the code for some syndromes, from the
definitions in the theorem: the processor, the program and the memory. For every shot the end of the
program, its answer, the number of instructions and a check sum of the memory at the start are
compared. This covers all that lies between the theorem and the answers of the engine.
"""

import json
import os
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from scalerqec import _engine
from scalerqec.certified import CertifiedCorrelated, CertifiedMatching, CompiledDecoder
from scalerqec.language.lean import Installation, tool

if TYPE_CHECKING:
    from scalerqec.searched import CertifiedHypergraph

MOST_WORDS = 2_000_000  # of all memories together, for which Lean needs about ten seconds
MOST_STEPS = 4_000_000  # instructions, for which Lean needs about ten seconds


class Refused(AssertionError):
    """Lean does not accept a text, or finds something else than the engine."""


def compiled(library: Installation, folder: Path, name: str, text: str) -> list[str]:
    """What Lean says about a text, which it must accept. Other texts can import it by its name."""
    write(folder, f"{name}.lean", text)
    places = library.project / ".lake/build/lib/lean", folder
    result = subprocess.run(
        [tool("lean") or "lean", "--json", "-j1", "-M6000", f"{name}.lean", "-o", f"{name}.olean"],
        cwd=folder,
        env={
            **os.environ,
            "LEAN_PATH": os.pathsep.join(map(str, places)),
            "ELAN_TOOLCHAIN": library.toolchain,
        },
        capture_output=True,
        encoding="utf-8",
    )
    messages = [json.loads(line) for line in result.stdout.splitlines()]
    if result.returncode:
        raise Refused("\n".join([*map(shown, messages), result.stderr]))
    return [message["data"] for message in messages]


def shown(message: dict) -> str:
    """A message of Lean with its place, as Lean prints it."""
    place = "{line}:{column}".format(**message["pos"])
    return f"{message['fileName']}:{place}: {message['severity']}: {message['data']}"


def write(folder: Path, name: str, text: str) -> None:
    """A file with the same bytes on every system, because Lean takes a line with its last byte."""
    (folder / name).write_text(text, encoding="utf-8", newline="\n")


def said(library: Installation, folder: Path, text: str) -> list:
    """What Lean prints for ``#eval`` commands, read as JSON."""
    return [json.loads(answer) for answer in compiled(library, folder, "Check", text)]


def check_sum(memory: np.ndarray) -> int:
    """``checkSum`` in ``Replay.lean``."""
    total = 0
    for word in memory.tolist():
        total = (total * 1000003 + word) % 2305843009213693951
    return total


def random_syndromes(edges, detectors, shots, rng, most=None) -> np.ndarray:
    """Syndromes that errors explain: each one from a few edges, chosen at random, at most ``most``.
    Returns packed bits. The edges are given by their detectors.
    """
    out = np.zeros((shots, detectors), dtype=bool)
    most = most or max(2, detectors // 10)
    for row in out:
        for e in rng.integers(len(edges), size=rng.integers(1, most + 1)):
            row[list(edges[e])] ^= True
    return np.packbits(out, axis=1, bitorder="little")


def graph_text(edges) -> str:
    """A graph as ``readGraph`` in ``Replay.lean`` reads it: weights, detectors and observables."""
    return "".join(
        f"{w} | {' '.join(map(str, d))} | {' '.join(map(str, o))}\n" for w, d, o in edges
    )


def number(det: np.ndarray) -> int:
    """A packed syndrome as Lean gets it."""
    return int.from_bytes(det.tobytes(), "little")


def line(memory: np.ndarray, end: str, registers, _, count: int) -> str:
    """What ``Processor.run`` in the engine has found, as ``shot`` in ``Replay.lean`` writes it."""
    answer = f"{registers[1]} {registers[24]} {count}" if end == "stopped" else "fault"
    return f"{answer} {check_sum(memory)}"


def compare(
    library, folder: Path, command: str, expected: list[str], module: str = ""
) -> list[str]:
    """Run a command of ``Replay.lean`` and compare the last lines of its answer with the engine.
    Returns the lines before them. The command can use a `module` in the folder.
    """
    imports = "import DecoderProof.Replay\n" + (f"import {module}\n" if module else "")
    compiled(library, folder, "Again", f"{imports}{command}\n")
    found = (folder / "Again.read").read_text(encoding="utf-8").splitlines()
    first, last = found[: -len(expected)], found[-len(expected) :]
    for shot, (theirs, ours) in enumerate(zip(last, expected, strict=True)):
        if theirs != ours:
            raise Refused(
                f"the processor in the C++ engine differs from the one in the theorem in shot {shot}: Lean "
                f"finds {theirs!r} and the engine {ours!r} (x1, x24, instructions, check sum of the memory)"
            )
    return first


def same_code(line_: str, code: np.ndarray) -> None:
    """The machine code from Lean is that of the engine."""
    if [int(w) for w in line_.split()] != code.tolist():
        raise Refused("the compiler in Lean makes other machine code for this program")


def files(*ends: str) -> str:
    """Their names, as a command of ``Replay.lean`` gets them."""
    return " ".join(f'"Again.{end}"' for end in ends)


def replay_matching(library, decoder: CertifiedMatching, folder: Path, seed: int, shots=100) -> int:
    """Compare the engine with Lean for certified matching, for at most so many syndromes. Returns for
    how many.
    """
    engine, n = decoder._engine, decoder.num_detectors
    size = len(engine.image(np.zeros((n + 7) // 8, np.uint8), np.zeros(0, np.uint32)))
    shots = min(shots, max(3, MOST_WORDS // size))
    det = random_syndromes(
        [e.detectors for e in decoder.edges], n, shots, np.random.default_rng(seed)
    )
    write(folder, "Again.graph", graph_text(decoder.edges))
    rows, expected = [], []
    for row, answer, judged, count in zip(det, *engine.decode(det, 1), strict=True):
        words = engine.propose(row)
        rows.append(f"{number(row)} {' '.join(map(str, words.tolist()))}\n")
        total = check_sum(engine.image(row, words))
        expected.append(f"{int(judged == 0)} {number(answer)} {count} {total}")
    write(folder, "Again.shots", "".join(rows))
    compare(library, folder, f"replay_matching {n} {files('graph', 'shots', 'read')}", expected)
    return shots


def replay_correlated(
    library, decoder: CertifiedCorrelated, folder: Path, seed: int, shots=20
) -> int:
    """The same for matching in two passes, and the machine code. For every fifth syndrome a word of the
    first proposal is wrong.
    """
    engine, n, rng = decoder._engine, decoder.num_detectors, np.random.default_rng(seed)
    nothing = np.zeros(0, np.uint32)
    size = len(engine.image(np.zeros((n + 7) // 8, np.uint8), nothing, nothing))
    shots = min(shots, max(3, MOST_WORDS // size))
    det = random_syndromes([e.detectors for e in decoder.edges], n, shots, rng)
    write(folder, "Again.graph", graph_text(decoder.edges))
    write(folder, "Again.rules", "".join(f"{a} {b} {w}\n" for a, b, w in decoder.rules))
    processor, rows, expected = _engine.Processor(decoder.code), [], []
    for shot, row in enumerate(det):
        first, second = engine.propose(row)
        if shot % 5 == 4 and len(first):
            first = first.copy()
            first[rng.integers(len(first))] += 1
        words = " ".join(map(str, [len(first), *first.tolist(), *second.tolist()]))
        rows.append(f"{number(row)} {words}\n")
        memory = engine.image(row, first, second)
        expected.append(line(memory, *processor.run(memory)))
    write(folder, "Again.shots", "".join(rows))
    command = f"replay_correlated {n} {decoder.longest} {files('graph', 'rules', 'shots', 'read')}"
    (code,) = compare(library, folder, command, expected)
    same_code(code, decoder.code)
    return shots


def replay_searched(
    library, decoder: "CertifiedHypergraph", folder: Path, seed: int, shots=100
) -> int:
    """The same for the search. For every tenth syndrome a word of the proposal is wrong."""
    graph, rng = decoder.graph, np.random.default_rng(seed)
    n = graph.detectors
    write(folder, "Again.graph", graph_text(graph.edges))
    rows: list[str] = []
    expected: list[str] = []
    words = steps = 0
    # an exact search for many errors would take too long
    det = random_syndromes([d for _, d, _ in graph.edges], n, shots, rng, 4)
    for shot, row in enumerate(np.unpackbits(det, axis=1, count=n, bitorder="little")):
        proposal = decoder.propose(row[None])[0]
        if shot % 10 == 9:
            proposal[rng.integers(len(proposal))] += 1
        memory = decoder._start(row, proposal)
        result = decoder._processor.run(memory)
        words, steps = words + len(memory), steps + result[3]
        if rows and (words > MOST_WORDS or steps > MOST_STEPS):
            break
        rows.append(f"{number(det[shot])} {' '.join(map(str, proposal.tolist()))}\n")
        expected.append(line(memory, *result))
    write(folder, "Again.shots", "".join(rows))
    command = f"replay_searched {n} {graph.scale} {files('graph', 'shots', 'read')}"
    (code,) = compare(library, folder, command, expected)
    same_code(code, decoder.code)
    return len(rows)


def replay_tabled(
    library, decoder: CompiledDecoder, det: np.ndarray, folder: Path, module: str
) -> int:
    """The same for a program with tables, for some packed syndromes. The `module` in the folder defines
    it as ``program : IR.Tabled``.
    """
    answers, verdict, steps = decoder._run(det, 1)
    shots = max(1, int(np.searchsorted(np.cumsum(steps), MOST_STEPS, side="right")))
    write(folder, "Again.shots", "".join(f"{number(x)}\n" for x in det[:shots]))
    expected = [
        f"{int(judged == 0)} {number(answer)} {count} {check_sum(np.array(decoder._memory(row)))}"
        for row, answer, judged, count in zip(det[:shots], answers, verdict, steps)
    ]
    command = f"#eval DecoderProof.Load.replayTabled program {files('shots', 'read')}"
    (code,) = compare(library, folder, command, expected, module)
    same_code(code, decoder.code)
    return shots
