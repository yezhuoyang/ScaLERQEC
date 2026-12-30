"""Asks Lean about both ends of the logical error rates in docs/certify.md, and writes the answers into the package, for
people who do not have Lean.

    python verified/rates/records.py            all, some hours; what is recorded with the present rules is left out
    python verified/rates/records.py SD6-d5     those whose name begins so, or SD6-d5/upper for one end
    python verified/rates/records.py --tables   only the tables in the documentation, from the records
    python verified/rates/records.py --tables README.md   the same in another page
    python verified/rates/records.py --output trial.json SD6-d3   a trial: it goes on from a copy of the records in this file, and
                                                           the package and the pages stay as they are

A table is written between `<!-- rates: SD6 -->`, or another name, and `<!-- end -->`. With `<!-- rates: all -->` each row says
all of its case, and `<!-- rates: all SD6 SI1000-d3 -->` takes only the cases whose names begin so. `<!-- rates: SD6 short -->`
has only both ends of one event. `<!-- rates: measured -->` compares the ends with rates that another method has found, with samples or, for small
codes, with every pattern of the detectors: they are no bounds, so they have a table of their own. `--measure` finds what of
this is missing, and writes the hash of the text of each circuit, for which alone the names of a record are.

Each end is the last line of a derivation, and its steps are recorded, too. This needs `scalerqec lean --build rates`, and up to 5 GB
of memory. If it is stopped, it goes on where it was; the proofs are
kept in the folder SCALERQEC_RATES. A test tells when this has to run again.
"""

import json
import os
import re
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import date
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN, Context
from fractions import Fraction
from pathlib import Path

import numpy as np
import stim

from scalerqec import SD6NoiseModel, SI1000NoiseModel, codes, logical_error_rate
from scalerqec.certified import CertifiedMatching
from scalerqec.certify import _lean as lean
from scalerqec.certify import _rates as rates
from scalerqec.certify._model import error_model
from scalerqec.certify._strip import strip_detectors
from scalerqec.certify._upper import prove_upper
from scalerqec.certify._walks import best_walks, find_walks, prove_walks
from scalerqec.language.lean import builds
from scalerqec.logical import Program

FOLDER = Path(os.environ.get("SCALERQEC_RATES") or builds().parent / "rates")  # for the proofs
PAGES = [Path(__file__).parents[2] / "docs" / f"certify{x}.md" for x in ("", "_reference")]
MEMORY = 4800  # megabytes for Lean


def memory(
    noise: type[SD6NoiseModel] | type[SI1000NoiseModel], p: float, d: int, basis: str = "Z"
) -> stim.Circuit:
    """d rounds of the rotated surface code, the same as `memory(SurfaceRound(d), d)` in LogicalQ."""
    return noise(p).apply(codes.surface_code(d).memory(d, basis=basis, common_readout=True))


def surgery(p: float, d: int) -> stim.Circuit:
    """Two blocks in |00>, one round, Z⊗Z measured by lattice surgery with d rounds, one round, and
    all data qubits measured in Z. Its three observables are the outcome of the surgery and the
    values of Z for the two blocks. Without errors each one is 0.
    """
    program, code = Program(common_readout=True), codes.surface_code(d)
    a, b = program.block(code, "0", "a"), program.block(code, "0", "b")
    program.idle(1)
    program.surgery("ZZ", a, b, rounds=d)
    program.idle(1)
    program.measure(a, "Z")
    program.measure(b, "Z")
    circuit = rates.one_observable(program.circuit(), 0)
    for i, block in enumerate((2, 1), 1):  # Z is the first qubit of each row, a before b
        chosen = [stim.target_rec(-block * d * d + d * row) for row in range(d)]
        circuit.append("OBSERVABLE_INCLUDE", chosen, i)
    return SD6NoiseModel(p).apply(circuit)


DECODERS = {
    "upper": (rates.PROGRAM, rates.GIVEN),
    "blossom": rates.BLOSSOM[::-1],  # for a large circuit only the first one
    "strip": (rates.BASIS,),
    "every": (rates.EVERY,),
}
"""What each proof is about."""
QUESTIONS = ("ZZ", "a", "b")  # the observables of the surgery

ONE, TWO = "`q : Surface({d})`, qubit 0 of 1", "`a, b : Surface({d})`"
MEMORY_Z = (ONE, "Z̄(q)", "\\|0̄⟩", "{d}")
JOINED = ("\\|0̄⟩ ⊗ \\|0̄⟩", "1, then {d} joined, then 1", "`SD6(1/1000)`")
CASES = {
    "SD6": (*MEMORY_Z, "`SD6(1/1000)`", "c = ⊥ ∨ (⊕ i ∈ Z̄, m[i]) ⊕ c ≠ 0"),
    "SD6-X": (ONE, "X̄(q)", "\\|+̄⟩", "{d}", "`SD6(1/1000)`", "c = ⊥ ∨ (⊕ i ∈ X̄, m[i]) ⊕ c ≠ 0"),
    "SD6-1e-4": (*MEMORY_Z, "`SD6(1/10000)`", "c = ⊥ ∨ (⊕ i ∈ Z̄, m[i]) ⊕ c ≠ 0"),
    "SI1000": (*MEMORY_Z, "`SI1000(1/1000)`", "c = ⊥ ∨ (⊕ i ∈ Z̄, m[i]) ⊕ c ≠ 0"),
    "stim": (*MEMORY_Z, "`stim.Circuit.generated`, 1/1000", "c = ⊥ ∨ (⊕ i ∈ Z̄, m[i]) ⊕ c ≠ 0"),
    "surgery-ZZ": (
        f"{TWO}, qubit 0 of 1 in each",
        "Z̄(a) ⊗ Z̄(b)",
        *JOINED,
        "c = ⊥ ∨ (⊕ k ∈ J, r[k]) ⊕ c ≠ 0",
    ),
    "surgery-a": (
        f"{TWO}, qubit 0 of 1 in a",
        "Z̄(a)",
        *JOINED,
        "c = ⊥ ∨ (⊕ i ∈ Z̄(a), m[i]) ⊕ c ≠ 0",
    ),
    "surgery-b": (
        f"{TWO}, qubit 0 of 1 in b",
        "Z̄(b)",
        *JOINED,
        "c = ⊥ ∨ (⊕ i ∈ Z̄(b), m[i]) ⊕ c ≠ 0",
    ),
}
"""For each kind of circuits: the blocks and the logical qubit, the operator, the input, the rounds, the noise, and the event
for the answer c of the decoder. m[i] is the last result of the data qubit i, measured in the basis of the operator; r[k] is
the result of the check k, and J are the checks of the first joined round whose product is the operator."""


def about(name: str) -> dict[str, str]:
    """The names for a circuit of :func:`circuits`: they stand above its derivations."""
    kind, d = name.rsplit("-d", 1)
    block, operator, state, _, noise, _ = CASES[kind]
    code = f"rotated surface code with distance {d}"
    if kind.startswith("surgery"):
        circuit = (
            f"two blocks a and b of the {code}: 1 round, then {d} rounds with Z̄(a) ⊗ Z̄(b) measured by lattice surgery, "
            "then 1 round, and all data qubits measured in Z"
        )
    else:
        basis = operator[0]
        circuit = f"one block q of the {code}: {d} rounds, and all data qubits measured in {basis}"
    return {
        "circuit": circuit,
        "block": block.split("`")[1].format(d=d),
        "input": state.replace("\\|", "|"),
        "noise": noise.replace("`", ""),
        "operator": operator,
        "basis": f"{operator[0]} checks",
    }


def generated(p: float, d: int) -> stim.Circuit:
    """Stim's own circuit with the four kinds of noise that it knows."""
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=d,
        rounds=d,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )


def circuits() -> dict[str, stim.Circuit]:
    out = {}
    for d in (3, 5, 7, 9, 13, 17, 21):
        out[f"SD6-d{d}"] = memory(SD6NoiseModel, 1e-3, d)
        if d <= 17:
            out[f"SD6-1e-4-d{d}"] = memory(SD6NoiseModel, 1e-4, d)
        if d <= 9:
            out[f"SI1000-d{d}"] = memory(SI1000NoiseModel, 1e-3, d)
            out[f"stim-d{d}"] = generated(1e-3, d)
            out[f"SD6-X-d{d}"] = memory(SD6NoiseModel, 1e-3, d, "X")
        if d <= 7:
            for i, question in enumerate(QUESTIONS):
                out[f"surgery-{question}-d{d}"] = rates.one_observable(surgery(1e-3, d), i)
    return out


def upper(name: str, circuit: stim.Circuit, what: str) -> dict[str, lean.Proved]:
    """The upper end for `matching`, which is called ``upper``, or for `blossom`."""
    return prove_upper(FOLDER / name / what, circuit, "matching" if what == "upper" else what)


@contextmanager
def clock(folder: Path) -> Iterator[list[float]]:
    """How long the proof in this folder took, with the runs that were stopped."""
    file, start, out = folder / "seconds.txt", time.time(), [0.0]
    before = float(file.read_text()) if file.exists() else 0.0
    try:
        yield out
    except BaseException:
        folder.mkdir(parents=True, exist_ok=True)
        file.write_text(str(before + time.time() - start))
        raise
    out[0] = before + time.time() - start
    file.unlink(missing_ok=True)


def lower(name: str, circuit: stim.Circuit, every: bool, d: int) -> dict[str, lean.Proved]:
    loss = 1e-6 if d < 7 else 1e-7
    folder = FOLDER / name / ("every" if every else "strip")
    if every:
        walks = find_walks(circuit, every=True, shared=True, loss=loss)
    else:
        walks = best_walks(circuit, loss=loss)
    with clock(folder) as spent:
        found = prove_walks(folder, circuit, walks, memory=MEMORY)
    return {rates.EVERY if every else rates.BASIS: replace(found, seconds=spent[0])}


def jobs() -> list[tuple[int, str, str]]:
    """What is asked, the short ones first."""
    out = []
    for name in circuits():
        d = int(name.rpartition("-d")[2])
        out.append((d, name, "upper"))
        if d <= (
            5 if name.startswith("surgery") else 7
        ):  # a surgery with d = 7 needs too much memory
            out.append((2 * d, name, "blossom"))
        if d <= 5 or name == "SD6-d7":  # the others with d = 7 need 25 minutes each, too
            out.append((2 * d + 1, name, "strip"))
        if d <= 3:  # with d = 5 it needs more memory than a small computer has
            out.append((2 * d + 2, name, "every"))
    return sorted(out, key=lambda x: x[0])


def no_answer(circuit: stim.Circuit) -> tuple[int, int]:
    """How often the program of `matching` has no answer, and of how many: all patterns of the detectors of one basis, if there
    are at most 16 of them, and otherwise a million shots."""
    model = error_model(circuit)[0]
    keep = strip_detectors(circuit)
    if len(keep) <= 16:
        shots = np.zeros((2 ** len(keep), circuit.num_detectors), dtype=np.uint8)
        shots[:, keep] = np.arange(len(shots))[:, None] >> np.arange(len(keep)) & 1
    else:
        shots = circuit.compile_detector_sampler(seed=3).sample(1_000_000)
    _, verdicts, _ = CertifiedMatching(model)._run(np.packbits(shots, axis=1, bitorder="little"), 4)
    return int(np.count_nonzero(verdicts)), len(shots)


def measure(name: str, circuit: stim.Circuit) -> None:
    """Another method for the same number. It is no part of a proof, and only for the tables."""
    data = json.loads(rates.RECORDS.read_text(encoding="utf8"))
    for entry in data["circuits"].values():
        if entry["name"] != name:
            continue
        entry["text"] = rates.text_of(circuit)
        if "measured" not in entry:
            found = logical_error_rate(
                circuit, decoder="pymatching", seconds=240, rel_err=0.02, workers=4, seed=11
            )
            places = 10 if found.low == found.high else 4  # samples do not say more
            value, low, high = (
                float(f"{x:.{places}g}") for x in (found.ler, found.low, found.high)
            )
            entry["measured"] = {"value": value, "low": low, "high": high}
        if "none" not in entry["measured"]:
            entry["measured"]["none"], entry["measured"]["of"] = no_answer(circuit)
    text = json.dumps(data, indent=1, ensure_ascii=False)
    rates.RECORDS.write_text(text + "\n", encoding="utf8", newline="\n")


LOWER, UPPER = "L ≤ ℙ[E], any decoder", "ℙ[E] ≤ U, `blossom`"
"""The two ends are about one event E, which contains c = ⊥."""
OTHER = "ℙ[c ≠ ⊥ ∧ E] ≤ U, `matching`"
MISSING = "not proved"


def table(kind: str) -> str:
    """The records of one kind of circuits, as a table: a row for the decoders that read one basis, and one for those that read all
    detectors, if there is an end for them alone."""
    head = f"| d | c reads | {LOWER} | {UPPER} | U / L | {OTHER} | Lean, for `blossom` |"
    asked = {"ZZ": "outcome of the surgery", "a": "Z̄ of a", "b": "Z̄ of b"}
    rows = {}
    for c in json.loads(rates.RECORDS.read_text(encoding="utf8"))["circuits"].values():
        found = re.fullmatch(rf"{re.escape(kind)}(-ZZ|-a|-b)?-d(\d+)", c["name"])
        ends = {e["decoders"]: e for e in c["ends"]}
        if not found or rates.GIVEN not in ends:
            continue
        question, d = (found[1] or "")[1:], int(found[2])
        whole, part = rates.BLOSSOM
        reads = {
            c["about"]["basis"]: (rates.BASIS, part, rates.GIVEN),
            "all checks": (rates.EVERY, whole, rates.PROGRAM),
        }
        for k, (what, names) in enumerate(reads.items()):
            lower, upper, other = (ends.get(x) for x in names)
            if k and not (lower or upper):
                continue
            cells = [str(d), what, *_ends(lower, upper)]
            cells.append(rates.digits(Fraction(other["value"]), "≤") if other else MISSING)
            spent = upper["seconds"] if upper else None
            cells.append("" if spent is None else _time(spent))
            if question:
                cells = [asked[question], *cells]
            rows[[*asked, ""].index(question), d, k] = f"| {' | '.join(cells)} |"
    if any(q < len(asked) for q, _, _ in rows):
        head = "| question " + head
    line = "|---" * (head.count("|") - 1) + "|"
    return "\n".join([head, line, *(rows[x] for x in sorted(rows))])


def _time(seconds: float) -> str:
    return f"{seconds:.0f} s" if seconds < 100 else f"{round(seconds / 60)} min"


def _ends(lower: dict | None, upper: dict | None) -> list[str]:
    """Both ends of one event, rounded so that they stay true, and how far they are apart."""
    low, high = (Fraction(e["value"]) if e else None for e in (lower, upper))
    return [
        rates.digits(low, "≥") if low else MISSING,
        rates.digits(high, "≤") if high else MISSING,
        f"{float(high / low):.2f}" if low and high else "",
    ]


def short(kind: str) -> str:
    """Only the distance, both ends for the decoders that read one basis, and how far they are apart."""
    lines = [["d", "L ≤ ℙ[E]", "ℙ[E] ≤ U", "U / L"], ["---"] * 4]
    rows = {}
    for c in json.loads(rates.RECORDS.read_text(encoding="utf8"))["circuits"].values():
        name, d = c["name"].rsplit("-d", 1)
        ends = {e["decoders"]: e for e in c["ends"]}
        if name == kind and rates.BASIS in ends:
            rows[int(d)] = [d, *_ends(ends[rates.BASIS], ends.get(rates.BLOSSOM[1]))]
    return "\n".join(
        f"| {' | '.join(line)} |" for line in [*lines, *(rows[d] for d in sorted(rows))]
    )


def full_table(names: list[str]) -> str:
    """A table in which each row says all of its case, for the cases with both ends whose names begin so."""
    heads = ("block, logical qubit", "operator", "input", "rounds", "noise", "E, the event for c")
    ends_ = ("L ≤ ℙ[E]", "ℙ[E] ≤ U", "U / L", "L if c reads all checks")
    rows = {}
    for c in json.loads(rates.RECORDS.read_text(encoding="utf8"))["circuits"].values():
        kind, d = c["name"].rsplit("-d", 1)
        ends = {e["decoders"]: e for e in c["ends"]}
        lower, upper, every = (ends.get(x) for x in (rates.BASIS, rates.BLOSSOM[1], rates.EVERY))
        if not lower or names and not c["name"].startswith(tuple(names)):
            continue
        rows[list(CASES).index(kind), int(d)] = [
            *(cell.format(d=d) for cell in CASES[kind]),
            *_ends(lower, upper),
            _ends(every, None)[0],
        ]
    lines = [[*heads, *ends_], ["---"] * 10, *(rows[k] for k in sorted(rows))]
    return "\n".join(f"| {' | '.join(line)} |" for line in lines)


def measured_table() -> str:
    """The rates of PyMatching by another method, next to the proved ends for the same circuits, and how often the program of
    `matching` had no answer."""
    turns = {"value": ROUND_HALF_EVEN, "low": ROUND_FLOOR, "high": ROUND_CEILING}
    rows = {}
    for c in json.loads(rates.RECORDS.read_text(encoding="utf8"))["circuits"].values():
        kind, d = c["name"].rsplit("-d", 1)
        ends = {e["decoders"]: Fraction(e["value"]) for e in c["ends"]}
        lower, upper = ends.get(rates.BASIS), ends.get(rates.GIVEN)
        if "measured" not in c or not upper:
            continue
        m = c["measured"]
        s = {k: f"{Context(3, v).create_decimal(repr(m[k])):.2e}" for k, v in turns.items()}
        # with few detectors, all patterns were decoded, and nothing is left to chance
        exact = m["low"] == m["high"]
        how = f"every one of the {m['of']:,} patterns" if exact else f"{s['low']} to {s['high']}"
        case = CASES[kind]
        rows[list(CASES).index(kind), int(d)] = [
            *(case[k].format(d=d) for k in (0, 1, 3, 4)),
            f"*{s['value']}*",
            f"*{how}*",
            f"*{m['none']:,} of {m['of']:,}*",
            f"{rates.digits(lower, '≥') + ' to' if lower else 'at most'} {rates.digits(upper, '≤')}",
        ]
    heads = ["block, logical qubit", "operator", "rounds", "noise"]
    heads += ["*measured*", "*95 % interval, or all decoded*", "*c = ⊥*", "proved ends"]
    lines = [heads, ["---"] * 8, *(rows[k] for k in sorted(rows))]
    return "\n".join(f"| {' | '.join(line)} |" for line in lines)


def tables(pages: list[Path]) -> None:
    """Writes the tables into these pages, between comments with the names of the cases."""
    for page in pages:
        text = page.read_text(encoding="utf-8")
        for kind in re.findall(r"<!-- rates: (.+?) -->", text):
            start, (first, *names) = f"<!-- rates: {kind} -->", kind.split()
            if first == "measured":
                found = measured_table()
            elif first == "all":
                found = full_table(names)
            else:
                found = short(first) if names == ["short"] else table(first)
            pattern = re.compile(re.escape(start) + r".*?<!-- end -->", re.DOTALL)
            text = pattern.sub(lambda _: f"{start}\n{found}\n<!-- end -->", text)
        page.write_text(text, encoding="utf-8", newline="\n")


def main() -> None:
    trial = sys.argv[1:2] == ["--output"]
    if trial:
        file = Path(sys.argv[2])
        if not file.exists():
            file.write_bytes(rates.RECORDS.read_bytes())
        rates.RECORDS = file
        del sys.argv[1:3]
    if sys.argv[1:2] == ["--tables"]:
        return tables([Path(page) for page in sys.argv[2:]] or PAGES)
    all_ = circuits()
    if sys.argv[1:] == ["--measure"]:
        for entry in rates._records.__wrapped__().values():
            measure(entry["name"], all_[entry["name"]])
        return tables(PAGES)
    lean.library()  # with a message, if it has to be built
    known, wanted = rates._records.__wrapped__(), tuple(sys.argv[1:])
    done = {
        (c["name"], e["decoders"])
        for c in known.values()
        for e in c["ends"]
        if e["rules"] == lean.rules_of(e["imports"]) and e["steps"][-1][0] == "H-born"
    }
    for _, name, what in jobs():
        if any((name, x) in done for x in DECODERS[what]) or (
            wanted and not f"{name}/{what}".startswith(wanted)
        ):
            continue
        d = int(name.rpartition("-d")[2])
        circuit = all_[name]
        above = what in ("upper", "blossom")
        ends = upper(name, circuit, what) if above else lower(name, circuit, what == "every", d)
        imports = lean.imports_of(FOLDER / name / what)
        sign = "≤" if above else "≥"
        for decoders, found in ends.items():
            rates.record(
                circuit,
                name,
                sign,
                decoders,
                found,
                about=about(name),
                imports=imports,
                day=str(date.today()),
            )
        said = (f"{k} {sign} {float(v.value):.6g} in {v.seconds:.0f} s" for k, v in ends.items())
        print(time.strftime("%H:%M"), name, *said, sep="; ", flush=True)
        measure(name, circuit)
    if not trial:
        tables(PAGES)


if __name__ == "__main__":
    main()
