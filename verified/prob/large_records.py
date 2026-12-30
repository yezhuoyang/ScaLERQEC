"""Asks Lean about the theorems of `scalerqec.claims` that are too large for records.py, and writes the answers into the package, for people who do not have Lean.

    python verified/prob/large_records.py                 after `lake build LogicalQ`; about 90 minutes and up to 5 GB for all of them
    python verified/prob/large_records.py --compiled ...  with rules that are compiled in these folders

A theorem that has a record for the rules of today is not checked again. The proofs are not kept: this script makes them again at any time.
"""

import argparse
import json
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

from scalerqec.claims import memory_curve, memory_rate
from scalerqec.claims.schemes.found import LARGE, RECORDS
from scalerqec.claims.schemes.parts import check, divided, forget, kept, lean_of, place_of
from scalerqec.language.lean import Installation, fingerprint, folder
from scalerqec.logicalq.noises import SD6, SI1000
from scalerqec.logicalq.rounds import SurfaceRound, memory_program

ROOT = Path(__file__).resolve().parents[2]
SAID = {
    "memory_curve": memory_curve,
    "memory_rate": memory_rate,
    "Memory": memory_program(SurfaceRound),
    "SD6": SD6,
    "SI1000": SI1000,
}
THEOREMS = [
    "memory_curve(3)",
    'memory_curve(3, weights="balanced")',
    "memory_curve(5)",
    "memory_curve(7)",
    "memory_curve(9)",
    "memory_curve(11)",
    'memory_curve(3, weights="near")',
    'memory_curve(5, weights="near")',
    'memory_rate(Memory(3, 5), SD6, up_to="1/500", at=["1/1000", "1/10000"])',
    'memory_rate(Memory(3, 3), SI1000, up_to="1/200", at=["1/1000", "1/10000"])',
]
"""What people write in Python to get them."""


def answer(of: Any, project: Installation, compiled: str, place: Path) -> int:
    """Lean checks this theorem, in parts if it is large. How many seconds it took."""
    text, name, fine = str(of.proof.lean), of.name, of.by.small_parts
    why = check(
        text,
        name,
        place,
        lean_of(project, compiled),
        lambda x: project.rules(x) + compiled,
        1,
        fine,
    )
    if why:
        raise SystemExit(f"{name}: {why}")
    parts = [kept(place_of(place, name, part)) for part in divided(text, name, fine)]
    forget(text, name, place, fine)
    return round(sum(x.get("seconds", 0) for x in parts))


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    parser.add_argument("--compiled", default="", help="folders with the compiled rules")
    parser.add_argument("--place", type=Path, default=folder() / "parts", help="for the parts")
    given = parser.parse_args()
    project = Installation(ROOT / LARGE.project, replace(LARGE, more=()))
    old = json.loads(RECORDS.read_text(encoding="utf-8")) if RECORDS.exists() else {}
    if old.get("lean") != project.version:
        old = {}
    proved, seconds, names, new = {}, {}, {}, False
    for said in THEOREMS:
        of: Any = eval(said, SAID)
        text = str(of.proof.record_text)
        key, rules = fingerprint(text), project.rules(text)
        if old.get("proved", {}).get(key) == rules:
            seconds[key] = old["seconds"][key]
        else:
            seconds[key], new = answer(of, project, given.compiled, given.place), True
        proved[key], names[said] = rules, key
        print(f"{said}: {seconds[key]} s", flush=True)
        day = str(date.today()) if new else old["day"]
        whole = {"lean": project.version, "day": day, "proved": dict(sorted(proved.items()))}
        whole |= {"seconds": dict(sorted(seconds.items())), "names": names}
        RECORDS.write_text(json.dumps(whole, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
