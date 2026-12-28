"""Asks Lean about both ends of the logical error rates in docs/certify.md, and writes the answers into the package, for
people who do not have Lean.

    python verified/rates/records.py            all, some hours; what is recorded with the present rules is left out
    python verified/rates/records.py SD6-d5     those whose name begins so, or SD6-d5/upper for one end
    python verified/rates/records.py --tables   only the tables in the documentation, from the records

It needs `scalerqec lean --build rates`, and up to 5 GB of memory. If it is stopped, it goes on where it was; the proofs are
kept in the folder SCALERQEC_RATES. A test tells when this has to run again.
"""

import json
import os
import re
import sys
import time
from datetime import date
from fractions import Fraction
from pathlib import Path

import stim

from scalerqec import SD6NoiseModel, SI1000NoiseModel, codes, logical_error_rate
from scalerqec.certify import Unsupported, certify, floor, lean, rates
from scalerqec.certify.walks import best_walks, find_walks, prove_walks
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


THEOREMS = {
    "upper": ("program_bound",),
    "strip": ("walks_strip_bound", "floor_strip_bound"),
    "every": ("walks_every_bound", "floor_bound"),
}
QUESTIONS = ("ZZ", "a", "b")  # the observables of the surgery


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


def upper(name: str, circuit: stim.Circuit) -> list[tuple[str, Fraction, str, str, float]]:
    found = certify(circuit, "matching", route="fewest", shots=0, directory=FOLDER / name / "upper")
    spent = sum(found.seconds.get(k, 0) for k in ("proof", "claim"))
    return [
        ("≤", c.upper, rates.THEOREMS[c.theorem], c.theorem, spent)
        for c in found.claims
        if c.theorem in rates.THEOREMS and c.upper is not None
    ]


def lower(
    name: str, circuit: stim.Circuit, every: bool, d: int
) -> list[tuple[str, Fraction, str, str, float]]:
    loss = 1e-6 if d < 7 else 1e-7
    folder = FOLDER / name / ("every" if every else "strip")
    try:
        if every:
            walks = find_walks(circuit, every=True, shared=True, loss=loss)
        else:
            walks = best_walks(circuit, loss=loss)
    except Unsupported:  # no part of the graph has the form of a surface code
        theorem, start = "floor_bound" if every else "floor_strip_bound", time.time()
        value = floor.prove(folder, circuit, keep=None if every else floor.strip_detectors(circuit))
    else:
        theorem, start = walks.theorem, time.time()
        value = prove_walks(folder, circuit, walks, memory=MEMORY)
    return [("≥", value, rates.THEOREMS[theorem], theorem, time.time() - start)]


def jobs() -> list[tuple[int, str, str]]:
    """What is asked, the short ones first."""
    out = []
    for name in circuits():
        d = int(name.rpartition("-d")[2])
        out.append((d, name, "upper"))
        if d <= (5 if name.startswith("surgery") else 7):
            out.append((2 * d + 1, name, "strip"))
        if d <= 3:
            out.append((2 * d + 2, name, "every"))
    return sorted(out, key=lambda x: x[0])


def sample(name: str, circuit: stim.Circuit) -> None:
    """Another method for the same number. It is no part of a proof, and only for the tables."""
    data = json.loads(rates.RECORDS.read_text(encoding="utf8"))
    for entry in data["circuits"].values():
        if entry["name"] == name and "sampled" not in entry:
            found = logical_error_rate(
                circuit, decoder="pymatching", seconds=240, rel_err=0.02, workers=4, seed=11
            )
            value, low, high = (float(f"{x:.4g}") for x in (found.ler, found.low, found.high))
            entry["sampled"] = {"value": value, "low": low, "high": high}
    text = json.dumps(data, indent=1, ensure_ascii=False)
    rates.RECORDS.write_text(text + "\n", encoding="utf8", newline="\n")


def table(kind: str) -> str:
    """The records of one kind of circuits, as a table."""
    head = "| d | L, any decoder that reads one basis | L, any decoder | *sampled* | U, `matching` | U / L | Lean, for U |"
    asked = {"ZZ": "outcome of the surgery", "a": "Z̄ of a", "b": "Z̄ of b"}
    rows = {}
    for c in json.loads(rates.RECORDS.read_text(encoding="utf8"))["circuits"].values():
        found = re.fullmatch(rf"{re.escape(kind)}(-ZZ|-a|-b)?-d(\d+)", c["name"])
        ends = {e["theorem"]: e for e in c["ends"]}
        if not found or "program_bound" not in ends:
            continue
        question, d = (found[1] or "")[1:], int(found[2])
        strip = ends.get("walks_strip_bound") or ends.get("floor_strip_bound")
        every = ends.get("walks_every_bound") or ends.get("floor_bound")
        lower = [rates.digits(Fraction(e["value"]), "≥") if e else "" for e in (strip, every)]
        sampled = f"*{c['sampled']['value']:.2e}*".replace("e-0", "e-") if "sampled" in c else ""
        upper, spent = ends["program_bound"]["value"], ends["program_bound"]["seconds"]
        ratio = f"{float(Fraction(upper) / Fraction(strip['value'])):.2f}" if strip else ""
        time_ = f"{spent} s" if spent < 100 else f"{round(spent / 60)} min"
        cells = [str(d), *lower, sampled, rates.digits(Fraction(upper), "≤"), ratio, time_]
        if question:
            cells = [asked[question], *cells]
        rows[[*asked, ""].index(question), d] = f"| {' | '.join(cells)} |"
    if any(q < len(asked) for q, _ in rows):
        head = "| question " + head
    line = "|---" * (head.count("|") - 1) + "|"
    return "\n".join([head, line, *(rows[x] for x in sorted(rows))])


def tables() -> None:
    """Writes the tables into the documentation, between comments with the names of the noise."""
    for page in PAGES:
        text = page.read_text(encoding="utf-8")
        for kind in re.findall(r"<!-- rates: (\S+) -->", text):
            start = f"<!-- rates: {kind} -->"
            pattern = re.compile(re.escape(start) + r".*?<!-- end -->", re.DOTALL)
            text = pattern.sub(lambda _: f"{start}\n{table(kind)}\n<!-- end -->", text)
        page.write_text(text, encoding="utf-8", newline="\n")


def main() -> None:
    if sys.argv[1:] == ["--tables"]:
        return tables()
    lean.library()  # with a message, if it has to be built
    known, wanted = rates._records.__wrapped__(), tuple(sys.argv[1:])
    all_ = circuits()
    done = {
        (c["name"], e["theorem"])
        for c in known.values()
        for e in c["ends"]
        if e["rules"] == lean.rules_of(e["imports"])
    }
    for _, name, what in jobs():
        if any((name, x) in done for x in THEOREMS[what]) or (
            wanted and not f"{name}/{what}".startswith(wanted)
        ):
            continue
        d = int(name.rpartition("-d")[2])
        circuit = all_[name]
        ends = upper(name, circuit) if what == "upper" else lower(name, circuit, what == "every", d)
        imports = lean.imports_of(FOLDER / name / what)
        for sign, value, decoders, proved, seconds in ends:
            rates.record(
                circuit,
                name,
                sign,
                value,
                decoders,
                theorem=proved,
                imports=imports,
                seconds=seconds,
                day=str(date.today()),
            )
        print(
            time.strftime("%H:%M"),
            name,
            what,
            *(f"{e[3]} {float(e[1]):.6g}" for e in ends),
            f"{ends[0][4]:.0f} s",
            flush=True,
        )
        sample(name, circuit)
    tables()


if __name__ == "__main__":
    main()
