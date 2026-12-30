"""Does the script of a paper still build the circuits that were counted?

A result is a number, and its circuit is built again by the script whenever somebody opens the page of the paper. A change in the
script or in ScaLERQEC could make another circuit of it, and the number would still stand there. So every line in results/ has a
fingerprint of its circuit, and a test builds the circuits again and compares.

    python reproductions/circuits.py                       # how many results of each paper have a fingerprint
    python reproductions/circuits.py 2204.13834            # build the circuits of a paper again and compare
    python reproductions/circuits.py 2204.13834 --store    # give one to the results that have none

`run.py` stores the fingerprint of every new result. If a circuit is changed on purpose, count again: `run.py --again`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from collections import Counter
from collections.abc import Iterator
from datetime import date
from functools import lru_cache, partial
from pathlib import Path
from typing import Any

import numpy as np
import stim
from pymatching import Matching
from scipy.sparse import issparse

sys.path.insert(0, str(Path(__file__).parent))

from compare import Item, Study, call, decoder_of, script_of

T_GATES = re.compile(r"\bT(?=_DAG\b|\b)")
Counted = stim.Circuit | stim.DetectorErrorModel | str
KEYS = "qubits", "detectors", "observables", "errors", "hash"


def errors_of(model: stim.DetectorErrorModel) -> dict[tuple[str, ...], float]:
    """The probability of every error, by the detectors and logical observables that it flips.

    Two errors that flip the same are one, and errors that flip nothing are left out.
    """
    found: dict[tuple[str, ...], float] = {}
    for error in model.flattened():
        if error.type != "error":
            continue
        flips: set[str] = set()
        for target in error.targets_copy():
            if not target.is_separator():
                flips ^= {str(target)}
        key, p = tuple(sorted(flips)), error.args_copy()[0]
        before = found.get(key, 0.0)
        found[key] = before + p - 2 * before * p
    return {key: p for key, p in found.items() if key and p}


def fingerprint(experiment: Counted) -> dict[str, Any]:
    """The number of qubits, detectors, observables and errors, and a hash of all errors.

    The hash has the detectors and observables that every error flips, and its probability. The logarithms of the probabilities are
    rounded to a millionth, so it does not depend on the last digits, which are not the same on all computers.

    A text is a circuit with T gates. Stim does not know them and cannot find its errors. So the hash is that of the text, and the
    number of errors is that of the places where one can happen.
    """
    if isinstance(experiment, str):
        lines = [line.split("#")[0].strip() for line in experiment.splitlines()]
        circuit = stim.Circuit(T_GATES.sub("S", "\n".join(lines)))
        return {
            "qubits": circuit.num_qubits,
            "detectors": circuit.num_detectors,
            "observables": circuit.num_observables,
            "errors": sum(
                len(op.target_groups())
                for op in circuit.flattened()
                if stim.gate_data(op.name).is_noisy_gate
            ),
            "hash": hashlib.sha256("\n".join(filter(None, lines)).encode()).hexdigest()[:16],
        }
    if isinstance(experiment, stim.Circuit):
        model = _model(experiment)
        qubits = {"qubits": experiment.num_qubits}
    else:
        model, qubits = experiment, {}
    errors = errors_of(model)
    lines = (f"{round(1e6 * math.log(p))} {' '.join(key)}" for key, p in sorted(errors.items()))
    return {
        **qubits,
        "detectors": model.num_detectors,
        "observables": model.num_observables,
        "errors": len(errors),
        "hash": hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16],
    }


def _model(circuit: stim.Circuit) -> stim.DetectorErrorModel:
    try:
        return circuit.detector_error_model()
    except ValueError:  # erasures and other errors that exclude each other
        return circuit.detector_error_model(approximate_disjoint_errors=True)


def circuits_of(item: Item, known: dict[str, Any]) -> list[Counted]:
    """The noisy circuits of a point. There are none if the script finds its number without one, or with a dynamic program."""
    if item.build is not None:
        made = item.circuit(known)
    elif item.counted is not None:
        made = call(item.counted, **known)
    else:
        return []
    some = list(made) if isinstance(made, (list, tuple)) else [made]
    some = [x.circuit() if hasattr(x, "circuit") else x for x in some]
    return [x for x in some if isinstance(x, Counted)]


def fingerprints(item: Item, known: dict[str, Any]) -> dict[str, Any]:
    """The fingerprint of every circuit of a point, and that of its decoder if the script has one of its own."""
    some = circuits_of(item, known)
    found: dict[str, Any] = {"circuits": [fingerprint(x) for x in some]} if some else {}
    if len(some) == 1 and (seen := numbers_in(own_decoder(item, known, some[0]))):
        found["decoder"] = seen
    return found


def own_decoder(item: Item, known: dict[str, Any], circuit: Counted) -> Any:
    """The decoder of a point, if its class is in a script, or if the script gives a matching its own errors. Otherwise None."""
    of = decoder_of(item, known)
    made = of.func if isinstance(of, partial) else of
    if isinstance(made, type):
        if not _of_a_script(made):
            return None
        return of(_model(circuit) if isinstance(circuit, stim.Circuit) else circuit)
    return of if isinstance(of, Matching) or _of_a_script(type(of)) else None


def _of_a_script(kind: type) -> bool:
    return kind.__module__ in {script_of(paper).stem for paper in _papers()}


@lru_cache(maxsize=1)
def _papers() -> tuple[str, ...]:
    from run import studies

    return tuple(studies())


def numbers_in(decoder: Any) -> dict[str, Any] | None:
    """How many numbers a decoder has that are not whole, and a hash of them and of its settings.

    These are the probabilities of the errors that it expects, or their logarithms, wherever it keeps them. Their order does not
    matter. So this sees a decoder that expects other errors than when it was counted. It does not see another algorithm. There is
    nothing to see if it has no such numbers, as a table of all syndromes.
    """
    numbers, settings, had = list[float](), list[str](), set[int]()

    def look(name: str, x: Any) -> None:
        if isinstance(x, (bool, int, str)):
            settings.append(f"{name}={x}")
        elif id(x) in had:
            return
        elif isinstance(x, float):
            numbers.append(x)
        elif isinstance(x, np.ndarray):
            numbers.extend(x.ravel().tolist() if x.dtype.kind == "f" else [])
        elif issparse(x):
            look(name, x.data)
        elif isinstance(x, Matching):
            numbers.extend(edge["weight"] for *_, edge in x.edges())
        elif isinstance(x, (list, tuple, dict)):
            for one in x.values() if isinstance(x, dict) else x:
                if not isinstance(one, (bool, int, str)):
                    look(name, one)
        elif type(x).__module__.startswith("ldpc"):
            numbers.extend(x.error_channel)
            for own in (
                "max_iter",
                "bp_method",
                "ms_scaling_factor",
                "schedule",
                "osd_order",
                "lsd_order",
            ):
                settings.append(f"{own}={getattr(x, own, None)}")
        elif _of_a_script(type(x)) or type(x).__module__.startswith("scalerqec"):
            had.add(id(x))
            for own, value in getattr(x, "__dict__", {}).items():
                look(own, value)

    look("", decoder)
    if not numbers:
        return None
    text = [f"{x:.6g}" for x in numbers]
    whole = "\n".join([*sorted(settings), *sorted(text)])
    return {"numbers": len(numbers), "hash": hashlib.sha256(whole.encode()).hexdigest()[:16]}


def differs(stored: dict[str, Any], today: dict[str, Any]) -> str:
    """What is not the same, or nothing. Both are from `fingerprints`, and what is not stored is not compared."""
    old, new = stored["circuits"], today.get("circuits", [])
    if len(old) != len(new):
        return f"{len(old)} circuits were counted, and today there are {len(new)}"
    found = [
        f"{key} {a.get(key)} when it was counted, {b.get(key)} today"
        for a, b in zip(old, new)
        for key in KEYS
        if a.get(key) != b.get(key)
    ]
    if "decoder" in stored and stored["decoder"] != today.get("decoder"):
        found.append(
            f"the decoder expected other errors when it was counted: {stored['decoder']}, today {today.get('decoder')}"
        )
    return "; ".join(found)


def store(study: Study, item: Item, *, seconds: float = math.inf) -> int:
    """Give a fingerprint to the results that have none, and say with the date that this was not when they were counted.

    Do this only if the script still builds what was counted.
    """
    from run import lines, results_of

    file, new, end = results_of(study), {}, time.perf_counter() + seconds
    for line in lines(study, item):
        if "circuits" in line or time.perf_counter() > end:
            continue
        if found := fingerprints(item, line["labels"]):
            new[json.dumps(line)] = {**line, **found, "later": f"{date.today()}"}
    if new:
        old = file.read_text(encoding="utf-8").splitlines()
        text = "".join(
            json.dumps(new.get(json.dumps(json.loads(x)), json.loads(x))) + "\n" for x in old
        )
        file.write_text(text, encoding="utf-8", newline="\n")
    return len(new)


def compared(
    study: Study, item: Item, most: float = math.inf, each: float = math.inf
) -> Iterator[tuple[dict[str, Any], str]]:
    """The labels of every result with a fingerprint, and what is different today.

    `most` errors: no larger circuits. `each`: not more circuits than that with the same size, which differ in their rates.
    """
    from run import lines

    seen = Counter[Any]()
    for line in lines(study, item):
        have = line.get("circuits")
        if have and sum(x["errors"] for x in have) <= most:
            size = json.dumps([{**x, "hash": ""} for x in have], sort_keys=True)
            seen[size] += 1
            if seen[size] > each:
                continue
            yield line["labels"], differs(line, fingerprints(item, line["labels"]))


def main() -> None:
    from run import lines, load, studies

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("papers", nargs="*")
    parser.add_argument("--store", action="store_true", help="for the results that have none")
    options = parser.parse_args()
    wrong = 0
    for paper in options.papers or studies():
        study = load(paper)
        for item in study.items:
            if options.store:
                store(study, item)
            all_ = lines(study, item)
            print(
                f"{paper}, {item.name}: {sum('circuits' in x for x in all_)} of {len(all_)} have a fingerprint",
                flush=True,
            )
            if options.papers and not options.store:
                for known, what in compared(study, item):
                    wrong += bool(what)
                    print(
                        f"  {' '.join(f'{k}={x}' for k, x in known.items())}: {what or 'the same circuit'}",
                        flush=True,
                    )
    sys.exit(wrong > 0)


if __name__ == "__main__":
    main()
