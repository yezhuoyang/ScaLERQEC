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
from scalerqec.certify import certify, lean, rates
from scalerqec.certify.walks import best_walks, find_walks, prove_walks
from scalerqec.language.lean import builds

FOLDER = Path(os.environ.get("SCALERQEC_RATES") or builds().parent / "rates")  # for the proofs
PAGES = [Path(__file__).parents[2] / "docs" / f"certify{x}.md" for x in ("", "_reference")]
MEMORY = 4800  # megabytes for Lean


def memory(noise: type[SD6NoiseModel] | type[SI1000NoiseModel], p: float, d: int) -> stim.Circuit:
    """d rounds of the rotated surface code, the same as `memory(SurfaceRound(d), d)` in LogicalQ."""
    return noise(p).apply(codes.surface_code(d).memory(d, common_readout=True))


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
    if every:
        walks = find_walks(circuit, every=True, shared=True, loss=loss)
    else:
        walks = best_walks(circuit, loss=loss)
    theorem = walks.theorem
    start = time.time()
    value = prove_walks(
        FOLDER / name / ("every" if every else "strip"), circuit, walks, memory=MEMORY
    )
    return [("≥", value, rates.THEOREMS[theorem], theorem, time.time() - start)]


def jobs() -> list[tuple[int, str, str]]:
    """What is asked, the short ones first."""
    out = []
    for name in circuits():
        d = int(name.rpartition("-d")[2])
        out.append((d, name, "upper"))
        if d <= 7:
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


def table(noise: str) -> str:
    """The records for one kind of noise, as a table."""
    head = "| d | any decoder that reads one basis: ℙ ≥ | any decoder: ℙ ≥ | *sampled* | `matching`: ℙ ≤ | U / L | Lean, upper end |"
    rows = {}
    for c in json.loads(rates.RECORDS.read_text(encoding="utf8"))["circuits"].values():
        name, _, d = c["name"].rpartition("-d")
        ends = {e["theorem"]: e for e in c["ends"]}
        if name != noise or "program_bound" not in ends:
            continue
        lower = [
            rates.digits(Fraction(ends[t]["value"]), "≥") if t in ends else ""
            for t in ("walks_strip_bound", "walks_every_bound")
        ]
        sampled = f"*{c['sampled']['value']:.2e}*".replace("e-0", "e-") if "sampled" in c else ""
        upper, spent = ends["program_bound"]["value"], ends["program_bound"]["seconds"]
        cells = [d, *lower, sampled, rates.digits(Fraction(upper), "≤")]
        strip = ends.get("walks_strip_bound")
        cells.append(f"{float(Fraction(upper) / Fraction(strip['value'])):.2f}" if strip else "")
        cells.append(f"{spent} s" if spent < 100 else f"{round(spent / 60)} min")
        rows[int(d)] = f"| {' | '.join(cells)} |"
    return "\n".join([head, "|---" * 7 + "|", *(rows[d] for d in sorted(rows))])


def tables() -> None:
    """Writes the tables into the documentation, between comments with the names of the noise."""
    for page in PAGES:
        text = page.read_text(encoding="utf-8")
        for noise in re.findall(r"<!-- rates: (\S+) -->", text):
            start = f"<!-- rates: {noise} -->"
            pattern = re.compile(re.escape(start) + r".*?<!-- end -->", re.DOTALL)
            text = pattern.sub(lambda _: f"{start}\n{table(noise)}\n<!-- end -->", text)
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
        theorem = {
            "upper": "program_bound",
            "strip": "walks_strip_bound",
            "every": "walks_every_bound",
        }[what]
        if (name, theorem) in done or (wanted and not f"{name}/{what}".startswith(wanted)):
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
