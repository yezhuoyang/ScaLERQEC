"""What programs and AI agents can ask for: functions that take plain values and return dictionaries
ready for JSON.

The command line (`scalerqec.cli`) and the MCP server (`scalerqec.mcp`) only pass their arguments on
to this module. In Python, the functions of the package itself are the better choice:
`logical_error_rate`, `diagnose`, `threshold`.

::

    from scalerqec import tasks

    tasks.ler("surface_code(5)", rounds=5, noise="SD6", p=0.001)
    tasks.compare([{"source": "surface_code(5)"}, {"decoder": "bposd"}], rounds=5, noise="SD6", p=0.001)

**What an experiment is.** These arguments are the same everywhere:

* source: the path of a .stim or .dem file, the text of a circuit, or a code, a circuit or a logical
  program as an expression (see `scalerqec.expressions`). A circuit can decide with IF and WHILE on
  its own results (see docs/dynamic.md): `ler`, `diagnose` and `compare` take it.
* rounds, basis, common_readout: for a source that is a code. common_readout measures all ancillas
  together, in a time step in which no other qubit has a gate. Noise in which the readout takes
  long, such as SI1000, needs it.
* noise, p: a noise model and its strength, instead of the noise in the circuit.
* decoder: "pymatching", "correlated", "correlated_by_basis", "bposd", "separate_xz", "certified",
  "matching", "matching on one basis", "blossom" or "blossom on one basis". By default the one that
  suits the circuit.
* postselect: numbers or tags of detectors that discard a shot when they fire ("detectors" means
  all), and names of observables, such as "L2", that discard it when they are wrong.

Every result has a "format" with a number, which changes when a field gets another meaning. New
fields can come at any time. "text" is the same in words, for people. Wrong input is a ValueError or
an OSError whose message says what to do. docs/agents.md describes the fields.
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import time
import warnings
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import combinations
from pathlib import Path
from threading import Thread
from typing import TYPE_CHECKING, Any

import numpy as np
import stim
from scipy.special import ndtr, ndtri

from . import _engine
from . import diagnosis as _diagnosis
from .auto import Answer, logical_error_rate
from .codes import CheckMatrices, css_memory, css_stability
from .comparison import Comparison, other_decoders
from .comparison import compare as _explained
from .curves import Curves, per_round
from .curves import sweep as _sweep
from .decoding import SeparateXZ
from .diagnosis import Change, Diagnosis, Report, _reweighted, _short
from .equivalence import Verdict, protects, same_experiment
from .expressions import (
    MODELS,
    NOISE,
    CompleteError,
    functions,
    is_expression,
    methods,
    read,
    read_circuit,
    read_noise,
    signature,
)
from .inputs import _duration, _program, _read, experiment
from .logical import Program, cost
from .missing import missing_detectors
from .pages import Shown
from .places import Places, used_qubits
from .postselection import listed
from .QEC import SD6NoiseModel, distance_bounds
from .rare.cross_check import _distance, _side
from .rare.failures import Sample
from .rare.strata import TooLittleTime
from .sampling import circuit_text, for_stim
from .thresholds import Threshold
from .thresholds import threshold as _threshold

if TYPE_CHECKING:
    from .feedback.program import Dynamic

DECODERS = {
    "pymatching": "minimum-weight matching, the default if every error flips at most two detectors",
    "correlated": "matching in two passes, which uses that Y errors are seen by both kinds of "
    "checks: better and slower",
    "correlated_by_basis": "the same, but every part of an error is seen by one kind of checks: "
    "often better. It does not give the same numbers as sinter",
    "bposd": "belief propagation and ordered statistics, the default for color codes and quantum "
    "LDPC codes",
    "separate_xz": "BP+OSD on X checks and Z checks apart, as in many papers on quantum LDPC codes",
    "certified": "a proved program checks that every answer has minimum weight: 2 to 10 times slower "
    "than pymatching. For quantum LDPC codes an exact search, only for few qubits and little noise",
    "matching": "only the matching of certified: error_rate has proved ends for it",
    "matching on one basis": "the same program, which gets only the detectors that are connected with "
    "an observable: it has the closest proved ends",
    "blossom": "one proved program that finds the matching itself, slower than matching: error_rate has "
    "proved ends for it, both for one event",
    "blossom on one basis": "the same program, which gets only the detectors that are connected with an "
    "observable: it has the closest proved ends",
}
PER = ("auto", "shot", "round", "observable")
OF_CODES = ("rounds", "basis", "common_readout")  # settings that a complete circuit cannot have
SETTINGS = ("source", *OF_CODES, "noise", "p", "decoder", "postselect")  # of a variant
# how often a comparison may claim a difference that does not exist, however many variants it has
LEVEL = 0.05
ROUGH = 0.3  # a relative error above this is too large to decide anything
ALL = "noise"  # the name for all kinds of noise in a what-if
SHOWN = 5  # rows of every table in a summary
WIDEST = 100  # qubits of a code whose matrices are shown
LONG = 6000  # characters of a circuit that are given back as text
SEARCHED = 10_000  # measurements of a circuit in which missing detectors are looked for, in seconds
SECTIONS = {
    "budget": "the kinds of noise",
    "steps": "the time steps of a round, those that matter most first",
    "rounds": "the rounds in their order",
    "qubits": "the qubits, those that matter most first",
    "couplers": "pairs of qubits with noise that hits both together, which is that of their gates, "
    "those that matter most first",
    "blocks": "groups of qubits: the blocks and surgeries of a logical program",
    "checks": "the ancillas, those that matter most first, with their data qubits in the order of "
    "the gates: a fault on the ancilla in between spreads to all that come later",
    "patterns": "the kinds of failures with examples: which faults together, and which detectors "
    "they fire",
    "cells": "pairs of a qubit and a round, with their part of the faults in the cores",
    "detectors": "how often every detector fires in all shots and in failing shots, those with "
    "the largest difference first",
    "observables": "in which part of the failures the decoder is wrong about every observable",
    "sizes": "how many faults the failures need",
    "smallest": "the faults of the smallest logical error that no detector notices",
    "selection": "how the post-selection follows every kind of noise",
    "lines": "for a program with IF and WHILE: its lines, those that matter most first",
    "decisions": "for such a program: what it asks, and how often all shots and failing shots get "
    "a yes",
    "ways": "for such a program: the answers on the paths that failing shots take most often",
    "ends": "for such a program: how failing shots end",
    "mistakes": "for a program that asks a decoder: where the decoder was wrong in failing shots",
}


@dataclass
class _Case:
    """An experiment as `logical_error_rate` wants it, and what is known about it."""

    circuit: stim.Circuit | stim.DetectorErrorModel | str | Dynamic
    options: dict[str, Any]  # noise, decoder and post-selection
    facts: dict[str, Any]
    code: CheckMatrices | None = None
    blocks: Mapping[str, list[int]] | None = None
    decides: bool = False  # it is a program with IF or WHILE

    @property
    def rounds(self) -> int | None:
        return self.facts["rounds"]

    @property
    def can_fail(self) -> int:
        """The number of observables that do not discard the shot when they are wrong."""
        return _can_fail(self.facts["observables"], self.options["postselect"])

    def noisy(self) -> stim.Circuit | stim.DetectorErrorModel | str:
        """The circuit with its noise model on it."""
        return (
            self.circuit
            if self.options["noise"] is None
            else self.options["noise"].apply(self.circuit.without_noise())
        )


def _load(
    source: str,
    rounds: int | None = None,
    basis: str | None = None,
    noise: str | None = None,
    p: float | None = None,
    decoder: str | None = None,
    postselect: Iterable[int | str] | None = (),
    common_readout: bool = False,
    needs_noise: bool = True,
    programs: bool = False,
) -> _Case:
    """Reads the arguments that say what the experiment is. `programs`: it may decide with IF."""
    if not isinstance(source, str) or not source.strip():
        raise ValueError(
            "say what to simulate: the path of a .stim or .dem file, the text of a circuit, or a "
            "code such as surface_code(5)"
        )
    if p is not None and noise is None:
        raise ValueError(
            "p needs a noise model: give noise SD6, the usual circuit-level noise, or "
            f"{', '.join([*NOISE][1:])}. SID is what p=... means in Python, which is less noise"
        )
    chosen = _decoder(decoder)
    here, name = os.path.isfile(source), source.strip()
    code = blocks = program = None
    if (here and source.endswith(".py")) or (not here and is_expression(source)):
        circuit, rounds, what = read_circuit(
            Path(source).read_text(encoding="utf-8") if here else source,
            rounds,
            basis,
            common_readout,
        )
        code = what if isinstance(what, CheckMatrices) else None
        if isinstance(what, Program):
            blocks, postselect = what.parts, what.selected(circuit, listed(postselect))
    else:
        if not here and "\n" not in name and name.lower().endswith((".stim", ".dem", ".py")):
            raise FileNotFoundError(f"there is no file {os.path.abspath(name)}")
        if (program := _program(source, {})) is not None and not programs:
            raise ValueError(
                "this circuit decides with IF or WHILE, so it is a program with many circuits: ask "
                "for its logical error rate, compare it, or diagnose it"
            )
        circuit = _read(source) if program is None else program
        if rounds is not None or basis is not None or common_readout:
            raise CompleteError(
                "rounds, basis and common_readout are for a code, such as surface_code(5): a "
                "circuit is complete already"
            )
    model = None
    if noise is not None:
        if program is None and not isinstance(circuit, stim.Circuit):
            raise ValueError(
                "a noise model needs a circuit that Stim can read: an error model, or a circuit "
                "with leakage or T gates, must bring its noise"
            )
        if p is None and ("(" not in noise or re.search(r"\bp\b", noise)):
            raise ValueError(f"the noise {noise} needs a strength, such as p = 0.001")
        model = read_noise(noise, p)
    elif needs_noise and isinstance(circuit, stim.Circuit) and circuit == circuit.without_noise():
        raise ValueError(
            "the circuit has no noise: give a noise model and its strength, such as noise SD6 (the "
            "usual circuit-level noise) or SI1000 (superconducting qubits), and p = 0.001"
        )
    shown = os.path.abspath(source) if here else "a circuit as text"
    if not here and is_expression(name):
        shown = " ".join(name.split()) if len(name) < 200 else "a program"
    detectors: int | None
    observables: int | None
    if program is not None:
        from .feedback.text import used_qubits as count

        # the others are not the same on every path
        qubits, detectors, observables = count(circuit_text(source)), None, None
    elif isinstance(circuit, str):  # Stim cannot read it
        info = _engine.circuit_info(circuit)
        qubits, detectors, observables = (
            info[name] for name in ("qubits", "detectors", "observables")
        )
        with suppress(ValueError):  # with leakage, it can have numbers that nothing uses
            qubits = used_qubits(stim.Circuit(for_stim(circuit)))
    else:
        qubits = 0 if isinstance(circuit, stim.DetectorErrorModel) else used_qubits(circuit)
        detectors, observables = circuit.num_detectors, circuit.num_observables
    facts = {
        "source": shown,
        "rounds": rounds,
        "common_readout": common_readout if code is not None else None,
        "qubits": qubits,
        "detectors": detectors,
        "observables": observables,
    }
    options = {"noise": model, "decoder": chosen, "postselect": listed(postselect)}
    return _Case(circuit, options, facts, code, blocks, program is not None)


def _told(answer: Answer, case: _Case) -> dict[str, Any]:
    """A logical error rate with everything that says how far to trust it."""
    chosen = [x if isinstance(x, (int, str)) else str(x) for x in answer.postselect]
    said = {
        "ler": _short(answer.ler),
        "low": _short(answer.low),
        "high": _short(answer.high),
        "rel_err": _short(answer.rel_err),
        "trust": _trust(answer),
        "event": answer.event,
        **(
            {
                "per_round": _short(_scaled(answer.ler, case, "round")),
                "per_round_per_observable": _short(_scaled(answer.ler, case, "observable")),
            }
            if case.rounds
            else {}
        ),
        "kept": _short(answer.kept) if chosen else None,
        "method": answer.method,
        "reason": answer.reason,
        "checks": [{"passed": c.passed, "text": str(c)} for c in answer.checks],
        "warnings": [*answer.warnings],
        "experiment": {
            **case.facts,
            "noise": answer.noise,
            "decoder": answer.decoder,
            "decoder_reason": answer.decoder_reason,
            "postselect": _some(chosen),
        },
    }
    if case.decides:
        found = answer.details["program"]
        said["program"] = {
            name: {key: _short(x) for key, x in found[name].items()} for name in ("counts", "ends")
        }
    return said


def _trust(answer: Answer) -> str:
    if not all(c.passed for c in answer.checks):
        return "check failed"
    if answer.ler == 0 and answer.high > 0:
        return "upper limit only"  # the word in the JSON answers since 1.2: the rate is probably below `high`
    return "good" if answer.ler == 0 or answer.rel_err <= ROUGH else "rough"


def _some(chosen: Sequence[int | str]) -> list[int | str]:
    """A long list as its beginning and a word about the rest."""
    return [*chosen] if len(chosen) <= 12 else [*chosen[:10], f"and {len(chosen) - 10} more"]


def _scaled(ler: float, case: _Case, per: str) -> float:
    """A logical error rate per shot as one per round, or per round and observable."""
    if per == "shot":
        return ler
    rounds = case.rounds or 1
    if per == "round":
        return per_round(ler, rounds, case.can_fail)
    # each of them is wrong with a rate of its own
    return per_round(float(-np.expm1(np.log1p(-min(ler, 1 - 1e-16)) / case.can_fail)), rounds)


def _can_fail(observables: int, postselect: Iterable[Any]) -> int:
    return max(1, observables - sum(f"L{k}" in postselect for k in range(observables)))


def ler(
    source: str,
    *,
    rounds: int | None = None,
    basis: str | None = None,
    noise: str | None = None,
    p: float | None = None,
    decoder: str | None = None,
    postselect: Iterable[int | str] = (),
    common_readout: bool = False,
    seconds: float = 60.0,
    rel_err: float | None = 0.05,
    scales: Sequence[float] = (1.0,),
    method: str = "auto",
    below: float | None = None,
    workers: int = 1,
    seed: int = 0,
) -> dict[str, Any]:
    """The logical error rate, by the method that suits the circuit, with a check by a second
    method.

    Args:
        seconds, rel_err: It stops at this relative standard error, or after this time.
        scales: Factors for all noise. The first one is for the main result, the others are in
            "scales".
        method: "auto", or the name of a method of `scalerqec.rare`.
        below: A limit to test: "below" in the result says whether the whole 95 % interval is below
            it.
    """
    if below is not None and not 0 < below < 1:
        raise ValueError(f"below must be a logical error rate between 0 and 1, not {below!r}")
    case = _load(
        source, rounds, basis, noise, p, decoder, postselect, common_readout, programs=True
    )
    answer = logical_error_rate(
        case.circuit,
        **case.options,
        seconds=seconds,
        rel_err=rel_err,
        scales=scales,
        method=method,
        workers=workers,
        seed=seed,
    )
    result, text = {"format": "scalerqec ler 1", **_told(answer, case)}, str(answer)
    if case.rounds:
        text += f"\n  per round: {result['per_round']:.3g}" + (
            f", and per observable {result['per_round_per_observable']:.3g}"
            if case.can_fail > 1
            else ""
        )
    result["scales"] = (
        [
            {"scale": s, **{name: _short(getattr(at, name)) for name in ("ler", "low", "high")}}
            for s in scales
            for at in [answer.at(s)]
        ]
        if len(scales) > 1
        else []
    )
    text += "".join(
        f"\n  at {at['scale']:g} times the noise: {at['ler']:.3g} [{at['low']:.2g}, "
        f"{at['high']:.2g}]"
        for at in result["scales"][1:]
    )
    if below is not None:
        holds = True if answer.high < below else False if answer.low > below else None
        said = {
            True: f"yes, measured below {below:g} (95 %)",
            False: f"no, measured above {below:g} (95 %)",
            None: f"not decided whether it is below {below:g}: give more seconds",
        }[holds]
        result["below"] = {"limit": below, "holds": holds}
        text += f"\n  {said}"
    return {**result, "seconds": _short(answer.seconds), "seed": seed, "text": text}


def diagnose(
    source: str,
    *,
    rounds: int | None = None,
    basis: str | None = None,
    noise: str | None = None,
    p: float | None = None,
    decoder: str | None = None,
    postselect: Iterable[int | str] = (),
    common_readout: bool = False,
    seconds: float = 60.0,
    workers: int = 1,
    seed: int = 0,
    save: str | None = None,
    page: str | None = None,
) -> dict[str, Any]:
    """Why a circuit fails, as a summary of a few kB: findings in words, the error budget, and the
    most frequent kinds of failures.

    Args:
        seconds: For everything together: the logical error rate, a sample of failing shots, and
            their cores.
        save: A .json file for all details. `report` reads it, also for questions of the kind "what
            if there were half as much of this noise".
        page: An .html file for an interactive page for people.
    """
    for name, kind in ((save, ".json"), (page, ".html")):
        if name is not None:
            _writable(name, kind)
    case = _load(
        source, rounds, basis, noise, p, decoder, postselect, common_readout, programs=True
    )
    found, warned = _diagnosed(case, seconds, workers, seed)
    full = _full(found, warned)
    files = _files(found, full, save, page)
    result = _summary(full, files.get("report"))
    result["experiment"] = {**case.facts, **result["experiment"]}
    more = [f"* {finding}" for finding in result["findings"][len(found.findings) :]]
    return {
        **result,
        "trust": _trust(found.answer),
        **files,
        "seed": seed,
        "text": "\n".join(
            [str(found), *more, *(f"{name}: {path}" for name, path in files.items())]
        ),
    }


def _diagnosed(case: _Case, seconds: float, workers: int, seed: int) -> tuple[Report, list[str]]:
    """A diagnosis, and the warnings on the way."""
    with warnings.catch_warnings(record=True) as heard:
        warnings.simplefilter("always", UserWarning)
        found = _diagnosis.diagnose(
            case.circuit,
            **case.options,
            blocks=case.blocks,
            seconds=seconds,
            workers=workers,
            seed=seed,
        )
    return found, _said_by(heard)


def _said_by(heard: Iterable[warnings.WarningMessage]) -> list[str]:
    """The texts of warnings, each once."""
    texts = (str(w.message) for w in heard if issubclass(w.category, UserWarning))
    return [*dict.fromkeys(texts)]


def _full(
    found: Report, warned: Iterable[str], full: dict[str, Any] | None = None
) -> dict[str, Any]:
    """All details of a diagnosis, with the warnings and the order of the gates of every ancilla."""
    full = full or found.to_dict()
    full["ler"]["warnings"] = [*dict.fromkeys([*full["ler"]["warnings"], *warned])]
    if isinstance(found, Diagnosis):
        full["checks"] = _checks(found.places, full["qubits"])
    return full


def _files(
    found: Shown, full: Mapping[str, Any], save: str | None, page: str | None
) -> dict[str, str]:
    """Writes the details and the page of a result, and returns the paths."""
    if save is not None:
        Path(save).write_text(
            json.dumps(full, separators=(",", ":"), allow_nan=False), encoding="utf-8"
        )
    if page is not None:
        found.save(page)
    return {
        name: os.path.abspath(path)
        for name, path in (("report", save), ("page", page))
        if path is not None
    }


def _orders(places: Places) -> dict[int, dict[int, list[int]]]:
    """The order in which every ancilla meets its data qubits, for every round."""
    met: dict[int, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    tick = 0
    for op in places.circuit:
        tick += op.name == "TICK"
        gate = stim.gate_data(op.name)
        if gate.is_two_qubit_gate and gate.is_unitary:
            for pair in op.target_groups():
                for a, b in (pair, pair[::-1]):
                    if a.is_qubit_target and b.is_qubit_target and "check" in places.roles[a.value]:
                        met[a.value][int(places.rounds[tick])].append(b.value)
    return met


def _checks(places: Places, qubits: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The order in which every ancilla meets its data qubits, in the second round if there is one."""
    known = {row["id"]: row for row in qubits}
    rows = []
    for q, rounds in _orders(places).items():
        order = rounds[sorted(rounds)[min(1, len(rounds) - 1)]]
        own = known[q]
        rows.append(
            {
                "id": q,
                **{name: own[name] for name in ("role", "x", "y")},
                "order": order,
                "at": [[known[b]["x"], known[b]["y"]] for b in order],
                **{name: own[name] for name in ("power", "error", "share")},
            }
        )
    return rows


def _writable(name: str, kind: str) -> None:
    """Refuses a file that could not be written, before the work begins."""
    path = Path(name).absolute()
    if path.suffix.lower() != kind:
        raise ValueError(f"the name of this file must end in {kind}: {name}")
    if not path.parent.is_dir():
        raise FileNotFoundError(f"there is no folder {path.parent}")


def _summary(full: Mapping[str, Any], file: str | None) -> dict[str, Any]:
    """The most important parts of a diagnosis, in a few kB."""
    patterns = [{**row, "examples": row["examples"][:1]} for row in _rows(full, "patterns")[:SHOWN]]
    tables = {
        name: _rows(full, name)[:SHOWN]
        for name in ("steps", "qubits", "blocks", "lines", "decisions", "ways")
        if full.get(name)
    }
    tables |= {name: full[name] for name in ("ends", "mistakes") if full.get(name)}
    wrong = full.get("observables", [])
    more = {name: len(_rows(full, name)) for name in SECTIONS if full.get(name)}
    return {
        "format": "scalerqec diagnosis summary 1",
        **{
            "ler" if name == "value" else name: _short(x) if isinstance(x, float) else x
            for name, x in full["ler"].items()
        },
        "experiment": full["experiment"],
        "sample": full["sample"],
        "findings": full["findings"],
        "power": full["power"],
        "budget": _rows(full, "budget"),
        "sizes": full["sizes"],
        "patterns": patterns,
        **tables,
        **({"observables": wrong} if 1 < len(wrong) <= 12 else {}),
        **({"selection": full["selection"]} if full["selection"] else {}),
        "sections": more,
        "report": file,
    }


def _rows(full: Mapping[str, Any], section: str) -> list[dict[str, Any]]:
    """A section of a diagnosis as rows, the most important ones first."""
    rows = full.get(section, [])  # `Diagnosis.save` in Python writes no "checks"
    if section == "budget":
        return [
            {
                **{k: v for k, v in row.items() if k != "if"},
                "factor_if_halved": row["if"]["halved"]["factor"],
                "factor_if_doubled": row["if"]["doubled"]["factor"],
            }
            for row in rows
        ]
    if section in ("steps", "qubits", "couplers", "blocks", "checks", "lines"):
        return sorted(rows, key=lambda row: -(row["power"] or 0))
    if section == "patterns":
        return [
            {
                **row,
                "examples": [
                    {
                        **x,
                        "faults": [f["text"] for f in x["faults"]],
                        "lines": [f["line"] for f in x["faults"]],
                        "detectors": _some(x["detectors"]),
                    }
                    for x in row["examples"]
                ],
            }
            for row in rows
        ]
    if section == "smallest":
        return rows["faults"] if rows else []
    if section == "cells":
        return [
            {"qubit": q, "round": t, "in_cores": x}
            for q, t, x in sorted(rows, key=lambda row: -(row[2] or 0))
        ]
    if section == "detectors":
        return sorted(rows, key=lambda row: (row["rate"] or 0) - (row["in_failures"] or 0))
    if section == "observables":
        return sorted(
            ({"observable": f"L{k}", "wrong": x} for k, x in enumerate(rows)),
            key=lambda row: -(row["wrong"] or 0),
        )
    return (
        rows if isinstance(rows, list) else [{"name": name, "value": x} for name, x in rows.items()]
    )


def report(
    file: str,
    *,
    section: str | None = None,
    design: str | None = None,
    limit: int = 10,
    first: int = 0,
    what_if: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Details of a diagnosis or a comparison that was saved, without any new sampling.

    Args:
        section: A name from SECTIONS. None: the summary again.
        design: One of the designs of a comparison, by its name.
        limit, first: So many rows, from this one on.
        what_if: Factors for kinds of noise, such as {"CX": 0.5, "idle": 0}, or {"noise": 0.5} for
            all of it: the logical error rate if they had other strengths, with the same decoder.
            For a comparison: that of every design.
    """
    full, path = _opened(file), os.path.abspath(file)
    if full["format"].startswith("scalerqec comparison"):
        designs = {row["name"]: row for row in full["designs"]}
        if design is None:
            return _of_all(full, path, section, what_if)
        if design not in designs:
            raise ValueError(
                f"there is no design {design!r} in this comparison: there are {', '.join(designs)}"
            )
        full = designs[design]["diagnosis"]
    elif design is not None:
        raise ValueError("this file has only one design: leave the name out")
    if what_if is not None:
        change = _changed(full, what_if)
        return {
            "format": "scalerqec what if 1",
            "what_if": dict(what_if),
            **_row(change),
            "report": path,
            "text": _said(change),
        }
    if section is None:
        result = _summary(full, path)
        return {**result, "text": _lines(result)}
    if section not in SECTIONS:
        raise ValueError(f"unknown section {section!r}: there are {', '.join(SECTIONS)}")
    rows = _rows(full, section)
    shown = rows[first : first + limit]
    return {
        "format": "scalerqec report 1",
        "section": section,
        "about": SECTIONS[section],
        "total": len(rows),
        "first": first,
        "rows": shown,
        "report": path,
        "text": "\n".join(
            [
                f"{section}: {SECTIONS[section]}, {len(shown)} of {len(rows)}",
                *(json.dumps(row) for row in shown),
            ]
        ),
    }


def _opened(file: str) -> dict[str, Any]:
    """What `diagnose` or `compare` has saved."""
    try:
        full = json.loads(Path(file).read_text(encoding="utf-8"))
        if full["format"] in (
            "scalerqec diagnosis 1",
            "scalerqec comparison 1",
            "scalerqec program diagnosis 1",
        ):
            return full
    except (ValueError, KeyError, TypeError):
        pass
    raise ValueError(
        f"{file} is no saved diagnosis or comparison: diagnose and compare write one if they get "
        "the name of a .json file to save it in"
    )


def _of_all(
    full: Mapping[str, Any], path: str, section: str | None, what_if: Mapping[str, float] | None
) -> dict[str, Any]:
    """The summary of a comparison, or all of its designs with other noise."""
    names = [row["name"] for row in full["designs"]]
    if section is not None:
        raise ValueError(f"say which design: {', '.join(names)}")
    if what_if is None:
        rows = [_design(row) for row in full["designs"]]
        text = [
            *(f"* {finding}" for finding in full["findings"]),
            "",
            *(
                f"{row['name']}: {row['ler']:.3g} [{row['low']:.2g}, {row['high']:.2g}], power "
                f"{row['power']:.3g}, {_shares(row['shares'])}"
                for row in rows
            ),
        ]
        return {
            "format": "scalerqec comparison summary 1",
            "findings": full["findings"],
            "changes": full["changes"],
            "kinds": full["kinds"],
            "designs": rows,
            "report": path,
            "text": "\n".join(text),
        }
    if unknown := [name for name in what_if if name not in (*full["kinds"], ALL)]:
        raise ValueError(
            f"no design has noise with the name {unknown[0]!r}: the kinds are "
            f"{', '.join(full['kinds'])}, and {ALL} for all of it"
        )
    found = {}
    for row in full["designs"]:
        own = {*row["diagnosis"]["reweight"]["kinds"], ALL}
        change, now = (
            _changed(row["diagnosis"], {name: x for name, x in what_if.items() if name in own}),
            row["ler"][0],
        )
        about = row["diagnosis"]["experiment"]
        many = _can_fail(about["observables"], about["postselect"])
        found[row["name"]] = change.part(
            partial(per_round, rounds=row["per"], observables=many), now
        )
    return {
        "format": "scalerqec what if 1",
        "what_if": dict(what_if),
        "designs": [{"name": name, **_row(change)} for name, change in found.items()],
        "report": path,
        "text": "\n".join(f"{name}: {_said(change)}" for name, change in found.items()),
    }


def _design(row: Mapping[str, Any]) -> dict[str, Any]:
    """A design of a comparison in a few numbers."""
    own = row["diagnosis"]
    return {
        "name": row["name"],
        **dict(zip(("ler", "low", "high"), row["ler"])),
        "power": own["power"]["value"],
        "shares": {part["name"]: part["share"] for part in own["budget"]},
    }


def _shares(shares: Mapping[str, float]) -> str:
    return ", ".join(f"{name} {100 * (x or 0):.0f} %" for name, x in [*shares.items()][:3])


def _row(change: Change) -> dict[str, Any]:
    return {
        **{
            key: _short(x)
            for key, x in (
                ("ler", change.ler),
                ("low", change.low),
                ("high", change.high),
                ("rel_err", change.rel_err),
                ("factor", change.factor),
                ("factor_rel_err", change.error),
                ("kept", change.kept),
            )
        },
        "reliable": change.reliable,
    }


def _said(change: Change) -> str:
    kept = "" if change.kept is None else f", keeps {100 * change.kept:.3g} % of the shots"
    doubt = (
        ""
        if change.reliable
        else ". This is not reliable, because the sample tells too little about such noise: run it with this noise"
    )
    return (
        f"{change.ler:.3g} [{change.low:.2g}, {change.high:.2g}]: {change.factor:.3g} times as much as "
        f"now, +- {100 * change.error:.2g} %{kept}{doubt}"
    )


def _changed(full: Mapping[str, Any], noise: Mapping[str, float]) -> Change:
    """`Diagnosis.what_if`, from a saved file."""
    data, before = full["reweight"], full["ler"]
    kinds = data["kinds"]
    if unknown := [name for name in noise if name not in (*kinds, ALL)]:
        raise ValueError(
            f"there is no noise with the name {unknown[0]!r}: the kinds are {', '.join(kinds)}, "
            f"and {ALL} for all of it"
        )
    if not all(isinstance(a, (int, float)) and 0 <= a < np.inf for a in noise.values()):
        raise ValueError("the factors for the noise must be numbers that are not negative")
    if full["format"].startswith("scalerqec program"):  # every shot has passed other faults
        from .feedback.diagnosis import ProgramDiagnosis

        return ProgramDiagnosis.from_dict(full).what_if(
            {name: noise.get(name, noise.get(ALL, 1.0)) for name in kinds}
        )
    factor = np.array(data["mixtures"]) @ np.array(
        [float(noise.get(name, noise.get(ALL, 1.0))) for name in kinds]
    )
    with np.errstate(divide="ignore"):
        logs = np.log(factor)
    less = float(np.array(data["rates"]) @ (factor - 1))

    def weight(part: Mapping[str, Any]) -> tuple[float, float]:
        counts = np.array([len(shot) for shot in part["faults"]])
        return _reweighted(
            Sample(
                np.concatenate(part["faults"]).astype(int),
                counts,
                None,
                np.full(len(counts), 1 / len(counts)),
                np.array(part["family"]),
                "",
            ),
            logs,
        )

    ratio, error = weight(data["failing"])
    kept = before["kept"]
    if data["kept"] is None:
        ratio *= np.exp(-less)
    else:
        stays, more = weight(data["kept"])
        kept = min(1.0, kept * stays * np.exp(-less))
        ratio, error = ratio / stays, float(np.hypot(error, more))
    now = before["value"], before["low"], before["high"]
    return Change.of(now, float(ratio), error, None if kept is None else float(kept))


def _lines(result: Mapping[str, Any]) -> str:
    """The summary of a saved diagnosis in words."""
    lines = [
        f"logical error rate {result['ler']:.3g} [{result['low']:.2g}, {result['high']:.2g}]",
        *(f"* {finding}" for finding in result["findings"]),
        "",
        "noise: share, and the factor if it is halved",
    ]
    lines += [
        f"  {row['name']}: {100 * (row['share'] or 0):.0f} %, {row['factor_if_halved']:.3g}"
        for row in result["budget"]
    ]
    return "\n".join(
        [
            *lines,
            "",
            "sections: " + ", ".join(f"{name} ({n})" for name, n in result["sections"].items()),
        ]
    )


@dataclass
class _Variant:
    name: str
    case: _Case
    answer: Answer
    seen: Answer = field(init=False)  # with the rates that are compared: per shot, or per round


def compare(
    variants: Sequence[Mapping[str, Any]],
    *,
    seconds: float = 60.0,
    rel_err: float | None = 0.03,
    per: str = "auto",
    why: bool = False,
    save: str | None = None,
    page: str | None = None,
    workers: int = 1,
    seed: int = 0,
    **common: Any,
) -> dict[str, Any]:
    """Which of several circuits, noise models or decoders is better, and whether the difference is
    more than chance.

    Args:
        variants: What each of them has of its own: source, rounds, basis, common_readout, noise, p,
            decoder, postselect, and a "name". The rest comes from `common`, and the source, if it
            is nowhere, from the first variant.
        seconds: For all together. Each variant gets the same part.
        per: "shot", "round", or "observable" for a rate per round and observable. "auto": per shot
            if all variants have equal rounds and observables, else per round and observable if the
            rounds are known.
        why: Diagnose all of them, too: which noise makes the difference, and at which strength of
            the noise the order changes.
        save, page: A .json file for all details, which `report` reads, and an .html file for
            people. Both need `why`, and switch it on.

    Every variant has random numbers of its own. The differences are judged on the logarithmic
    scale, and the limit is lower the more pairs there are, so that a claim is wrong in at most 5 %
    of such comparisons.
    """
    if per not in PER:
        raise ValueError(f"per must be one of {', '.join(PER)}, not {per!r}")
    for name, kind in ((save, ".json"), (page, ".html")):
        if name is not None:
            _writable(name, kind)
            why = True
    if not 2 <= len(variants) <= 20:
        raise ValueError(f"a comparison needs 2 to 20 variants, not {len(variants)}")
    settings = [{**common, **{key: x for key, x in v.items() if x is not None}} for v in variants]
    names = _names(variants, settings)
    for own in settings:
        own.pop("name", None)
        own["source"] = own.get("source") or settings[0].get("source")
        if unknown := own.keys() - {*SETTINGS}:
            raise ValueError(
                f"unknown setting {min(unknown)!r} of a variant: there are {', '.join(SETTINGS)} "
                "and name"
            )
    cases, complete = [], []
    # all of them are read before the first one runs
    for name, own, v in zip(names, settings, variants):
        with _blaming(name):
            try:
                cases.append(_load(**own, programs=True))
            except CompleteError:  # the rounds for all variants are for those that are codes
                if any(v.get(key) for key in OF_CODES):
                    raise
                rest = {key: x for key, x in own.items() if key not in OF_CODES}
                cases.append(_load(**rest, programs=True))
                if own.get("common_readout"):
                    complete.append(name)
    if why and any(c.decides for c in cases):
        raise ValueError(
            "why it is so can only be compared for circuits without IF and WHILE: diagnose each "
            "of the programs"
        )
    if per == "auto":
        alike = len({(c.rounds, c.facts["observables"]) for c in cases}) == 1
        per = "shot" if alike or not all(c.rounds for c in cases) else "observable"
    if per != "shot" and not all(c.rounds for c in cases):
        raise ValueError(
            "a rate per round needs variants that are given as a code with a number of rounds"
        )
    found, designs, warned, each = [], {}, {}, seconds / len(cases)
    for number, (name, case) in enumerate(zip(names, cases)):
        with _blaming(name):
            if why:
                designs[name], warned[name] = _diagnosed(case, each, workers, seed + number)
                answer = designs[name].answer
            else:
                answer = logical_error_rate(
                    case.circuit,
                    **case.options,
                    seconds=each,
                    rel_err=rel_err,
                    workers=workers,
                    seed=seed + number,
                )
        found.append(_Variant(name, case, answer))
    for one in found:
        ler, low, high = (
            _scaled(x, one.case, per) for x in (one.answer.ler, one.answer.low, one.answer.high)
        )
        one.seen = replace(one.answer, ler=ler, low=low, high=high)
    more = (
        [
            f"common_readout is for codes: {' and '.join(complete)} stay"
            f"{'s' * (len(complete) == 1)} as written."
        ]
        if complete
        else []
    )
    if not why:  # else it is among the reasons
        more += other_decoders({v.name: v.answer for v in found})
    result = _judged(found, per, seed, more)
    if not why:
        return result
    parts = {
        c: {
            "shot": 1,
            "round": v.case.rounds or 1,
            "observable": (v.case.rounds or 1) * v.case.can_fail,
        }[per]
        for c, v in zip(names, found)
    }
    return {**result, **_reasons(_explained(designs, per=parts), warned, save, page, result)}


def _reasons(
    whole: Comparison,
    warned: Mapping[str, list[str]],
    save: str | None,
    page: str | None,
    judged: Mapping[str, Any],
) -> dict[str, Any]:
    """What the diagnoses of all variants say about their differences.

    The verdict stays as it is, because its test allows for the number of variants.
    """
    full = whole.to_dict()
    full["findings"][0], full["clear"] = judged["verdict"], judged["significant"]
    for row in full["designs"]:
        _full(whole.designs[row["name"]], warned[row["name"]], row["diagnosis"])
    said, rows = [*whole.findings[1:]], [_design(row) for row in full["designs"]]
    files = _files(whole, full, save, page)
    lines = [
        judged["text"],
        *(f"* {x}" for x in said),
        *(f"{row['name']}: power {row['power']:.3g}, {_shares(row['shares'])}" for row in rows),
        *(f"{name}: {path}" for name, path in files.items()),
    ]
    return {
        "reasons": said,
        "changes": full["changes"],
        "budgets": [{key: row[key] for key in ("name", "power", "shares")} for row in rows],
        **files,
        "text": "\n".join(lines),
    }


@contextmanager
def _blaming(name: str) -> Iterator[None]:
    """Says which variant an error is about."""
    try:
        yield
    except (ValueError, TypeError, OSError) as error:
        raise ValueError(f"{name}: {error}") from None


def _names(
    variants: Sequence[Mapping[str, Any]], settings: Sequence[Mapping[str, Any]]
) -> list[str]:
    """A name for every variant: its own, or what makes it different."""
    names: list[str] = []
    for own, whole in zip(variants, settings):
        source = own.get("source") or (whole.get("source") if not names else None)
        parts = [
            *([_title(source)] if source else []),
            *(
                f"{key}={x}"
                for key, x in own.items()
                if key not in ("name", "source") and x is not None
            ),
        ]
        name = str(own.get("name") or ", ".join(parts) or "the same again")
        names.append(name if name not in names else f"{name} ({len(names) + 1})")
    return names


def _title(source: Any) -> str:
    text = str(source).strip()
    return (
        Path(text).name
        if os.path.isfile(text)
        else " ".join(text.split())
        if len(text) <= 60 and "\n" not in text
        else "circuit"
    )


def _judged(
    found: Sequence[_Variant], per: str, seed: int, more: Sequence[str] = ()
) -> dict[str, Any]:
    """The verdict on variants whose rates are known."""
    pairs: list[dict[str, Any]] = []
    limit = float(ndtri(1 - LEVEL / 2 / (len(found) * (len(found) - 1) / 2)))
    # of two without a failure, the one with the smaller `high` is first
    order = sorted(found, key=lambda v: (v.seen.ler, v.seen.high))
    for a, b in combinations(order, 2):
        z, known = -_distance(a.seen, b.seen), a.seen.ler > 0
        error = [
            float(np.hypot(_side(a.seen, -s), _side(b.seen, s))) if known else np.inf
            for s in (-1, 1)
        ]
        ratio = b.seen.ler / a.seen.ler if known else np.inf
        pairs.append(
            {
                "better": a.name,
                "worse": b.name,
                "factor": _short(ratio),
                "low": _short(ratio * np.exp(-limit * error[0])) if known else None,
                "high": _short(ratio * np.exp(limit * error[1])) if known else None,
                "p_value": float(f"{2 * ndtr(-abs(z)):.2g}"),
                "significant": bool(abs(z) > limit),
            }
        )
    # Not only those that are worse than the first one: about this one, little may be known.
    worse: dict[str, str] = {}
    for pair in pairs:
        if pair["significant"]:
            worse.setdefault(pair["worse"], pair["better"])
    best, left = order[0], [v.name for v in order if v.name not in worse]
    # the pairs with the best one come first
    closest = next(p for p in pairs if p["worse"] in left[1:] or len(left) == 1)
    what = {"shot": "", "round": " per round", "observable": " per round and observable"}[per]
    by = (
        f"{closest['factor']:.3g} times"
        + (
            f" (95 % interval {closest['low']:.3g} to {closest['high']:.3g})"
            if closest["low"]
            else ""
        )
        if closest["factor"]
        else "clearly"
    )
    if len(left) == 1:
        verdict = (
            f"{best.name} is better: its logical error rate{what} is {by} lower than that of "
            f"{closest['worse']}"
        )
        verdict += ", and all others are worse, too." if len(found) > 2 else "."
    else:
        verdict = (
            f"The measurements do not tell {' and '.join(left) if len(left) < 3 else ', '.join(left)} "
            "apart."
        )
        verdict += (
            f" The estimates of {best.name} and {closest['worse']} differ by a factor of "
            f"{closest['factor']:.3g}, which can be chance."
            if closest["factor"]
            else " No failure was seen in some of them."
        )
        for better in dict.fromkeys(worse.values()):
            names = [name for name, other in worse.items() if other == better]
            verdict += (
                f" {', '.join(names)} {'is' if len(names) == 1 else 'are'} worse than {better}."
            )
        verdict += _longer(closest, order, limit)
    notes = [*_notes(found, per), *more]
    rows = []
    for v in found:
        said = _told(v.answer, v.case)
        rows.append(
            {
                "name": v.name,
                "compared": _short(v.seen.ler),
                **{key: x for key, x in said.items() if key not in ("reason", "checks")},
                "checks_passed": all(c.passed for c in v.answer.checks),
                "seconds": _short(v.answer.seconds),
            }
        )
    width = max(len(v.name) for v in found)
    text = [f"{'':{width}}  {'LER' + what:>10}  95 % interval"]
    warned: dict[str, list[str]] = defaultdict(list)
    for v in found:
        for warning in v.answer.warnings:
            warned[warning].append(v.name)
    text += [
        f"{v.name:{width}}  {v.seen.ler:10.3g}  {v.seen.low:.3g} to {v.seen.high:.3g}"
        + (
            f", keeps {100 * (v.answer.kept or 0):.3g} % of the shots"
            if v.answer.postselect
            else ""
        )
        for v in found
    ]
    return {
        "format": "scalerqec compare 1",
        "best": best.name if len(left) == 1 else None,
        "significant": len(left) == 1,
        "candidates": left,
        "verdict": verdict,
        "per": per,
        "variants": rows,
        "pairs": pairs,
        "notes": notes,
        "seed": seed,
        "text": "\n".join(
            [
                *text,
                verdict,
                *(f"note: {note}" for note in notes),
                *(f"warning for {', '.join(who)}: {warning}" for warning, who in warned.items()),
            ]
        ),
    }


def _longer(pair: Mapping[str, Any], order: Sequence[_Variant], limit: float) -> str:
    """How much time would decide it, if the difference is as large as it seems."""
    z = float(ndtri(1 - pair["p_value"] / 2)) if pair["p_value"] > 0 else np.inf
    spent = sum(v.answer.seconds for v in order)
    if z < 0.5:
        return (
            " If there is a difference, it is too small for this kind of test. Take the simpler "
            "variant, or the cheaper one."
        )
    return (
        f" If it is real, about {_duration(1.5 * spent * (limit / z) ** 2)} for all together would "
        "show it (with a smaller rel_err)."
    )


def _notes(found: Sequence[_Variant], per: str) -> list[str]:
    """What makes the numbers hard to compare, although each of them is right."""
    notes = []
    if failed := [v.name for v in found if _trust(v.answer) == "check failed"]:
        notes.append(
            f"A check of {', '.join(failed)} failed, so do not build on this comparison before you "
            "know why."
        )
    if rough := [v.name for v in found if _trust(v.answer) in ("rough", "upper limit only")]:
        notes.append(f"Little is known about {', '.join(rough)}: give more seconds.")
    different = [
        what
        for what in ("rounds", "observables", "qubits")
        if len({v.case.facts[what] for v in found}) > 1
    ]
    if (
        per == "shot"
        and "observables" in different
        or None in {v.case.rounds for v in found}
        and len({v.case.facts["detectors"] for v in found}) > 1
    ):
        notes.append(
            "The circuits have different numbers of detectors or observables. If this comes from "
            "other rounds or codes, a rate per shot does not compare them fairly."
        )
    if "qubits" in different:
        notes.append(
            "They need different numbers of qubits: "
            + ", ".join(f"{v.name}: {_needed(v.case)}" for v in found)
            + "."
        )
    if any(v.answer.postselect for v in found):
        notes.append(
            "Post-selection discards shots, which costs time: look at the share that is kept, too."
        )
    seen: dict[tuple, str] = {}
    for v in found:
        if v.case.decides:
            continue
        key = str(v.case.noisy()), str(v.case.options["decoder"]), v.case.options["postselect"]
        if key in seen:
            notes.append(
                f"{seen[key]} and {v.name} are the same circuit with the same noise and decoder."
            )
        seen.setdefault(key, v.name)
    return notes


def _needed(case: _Case) -> str:
    """The number of qubits, and how many of them are in use at the same time if some wait for others
    to be free.
    """
    qubits = case.facts["qubits"]
    if isinstance(case.circuit, stim.Circuit) and (once := cost(case.circuit).qubits) < qubits:
        return f"{qubits} ({once} at the same time)"
    return str(qubits)


class _TimeIsUpError(Exception):
    pass


class _Family:
    """Circuits as a function of the size d and of the strength p of the noise, from texts."""

    def __init__(
        self,
        text: str,
        noise: str | None,
        rounds: str,
        basis: str | None,
        common_readout: bool = False,
    ) -> None:
        # after this time it refuses to make more circuits
        self.text, self.noise, self.basis, self.end = text, noise, basis, np.inf
        self._rounds, self.common = str(rounds), common_readout
        self.counted: dict[int, int | None] = {}

    def rounds(self, d: int) -> int:
        """How many rounds a circuit has that was made."""
        return self.counted[d]

    def _number(self, d: int) -> int:
        found = read(self._rounds, d=d)
        if not isinstance(found, int):
            raise ValueError(
                f"rounds must be a whole number for every d, not {found!r} for d = {d}"
            )
        return found

    def __call__(self, d: int, p: float) -> stim.Circuit | Program:
        if time.perf_counter() > self.end:
            raise _TimeIsUpError
        what = read(self.text, d=d, p=p)
        if isinstance(what, CheckMatrices):
            circuit, self.counted[d] = (
                what.memory(self._number(d), self.basis or "Z", common_readout=self.common),
                self._number(d),
            )
        else:
            circuit, self.counted[d], what = read_circuit(
                self.text, None, self.basis, self.common, d=d, p=p
            )
        if self.noise is None and circuit == circuit.without_noise():
            raise ValueError("the family has no noise: give a noise model, such as noise SD6")
        # what discards a shot is not in the circuit of a program
        return what if isinstance(what, Program) else circuit

    @property
    def model(self) -> Callable[[float], Any] | None:
        """The noise as a function of p, or None if the circuits contain it."""
        return None if self.noise is None else lambda p: read_noise(str(self.noise), p)

    def tried(self, sizes: Sequence[int], ps: Sequence[float], per: str) -> str:
        """Refuses a family that cannot work, before the long part begins, and returns the unit:
        "round" or "shot".
        """
        if len(sizes) > 1 and not re.search(r"\bd\b", self.text):
            raise ValueError(
                "all sizes give the same code: write the size as d, as in surface_code(d)"
            )
        for d in sizes:
            self(d, max(ps, default=0.01))
        known = None not in self.counted.values()
        if per == "round" and not known:
            raise ValueError(
                "a rate per round needs a family of codes, such as surface_code(d), and rounds "
                "such as d"
            )
        return "round" if per == "round" or per == "auto" and known else "shot"


def _curves(
    found: Curves, save: str | None, page: str | None, seed: int, more: Mapping[str, Any], text: str
) -> dict[str, Any]:
    """Curves as a dictionary, with their page."""
    if page is not None:
        found.save(page)
    data = found.to_dict()
    for point in data["points"]:
        del point["origin"]  # it is for the check of the file only
    return {
        **_rounded(data),
        **more,
        "file": save and os.path.abspath(save),
        "page": page and os.path.abspath(page),
        "seed": seed,
        "text": "\n".join([str(found), text]).strip(),
    }


def _rounded(x: Any) -> Any:
    """All numbers with four digits."""
    if isinstance(x, Mapping):
        return {key: _rounded(value) for key, value in x.items()}
    return (
        [*map(_rounded, x)]
        if isinstance(x, (list, tuple))
        else _short(x)
        if isinstance(x, float)
        else x
    )


def _whole(sizes: Sequence[float]) -> list[float]:
    return [int(d) if float(d).is_integer() else d for d in sizes]


def threshold(
    family: str,
    *,
    sizes: Sequence[int],
    ps: Sequence[float],
    noise: str | None = None,
    rounds: str = "d",
    basis: str | None = None,
    common_readout: bool = False,
    decoder: str | None = None,
    per: str = "shot",
    shots: int = 20_000,
    seconds: float | None = None,
    save: str | None = None,
    page: str | None = None,
    workers: int = 1,
    seed: int = 0,
) -> dict[str, Any]:
    """The noise below which larger codes are better.

    Args:
        family: An expression with the size d, and with p if the noise is in it, such as
            "surface_code(d)" or "toric_code(d).code_capacity(f'X_ERROR({p})', basis='Z')".
        sizes, ps: Two limits for p start a search, three or more values are measured as they are.
        noise: A noise model for the strength p, if the family does not contain the noise.
        rounds: An expression with d, for a family of codes.
        basis, common_readout: For a family of codes, as for `ler`.
        per: "shot" or "round".
        seconds: After this time it stops with what it has.
        save: A .json file that keeps the points. The same call again goes on where the first one
            ended.
        page: An .html file with the curves for people.
    """
    family_, sizes = (
        _planned(
            family,
            noise,
            rounds,
            basis,
            common_readout,
            decoder,
            per,
            ("shot", "round"),
            save,
            page,
        ),
        _whole(sizes),
    )
    unit = family_.tried(sizes, ps, per)
    if seconds is not None:
        family_.end = time.perf_counter() + seconds
    with tempfile.TemporaryDirectory() as folder:
        file = Path(save or Path(folder) / "points.json").absolute()
        try:
            found = _threshold(
                family_,
                sizes,
                ps,
                noise=family_.model,
                decoder=_decoder(decoder),
                shots=shots,
                rounds=family_.rounds if unit == "round" else None,
                file=file,
                workers=workers,
                seed=seed,
            )
            finished = True
        except _TimeIsUpError:
            finished, found = (
                False,
                Threshold.load(file)
                if file.exists()
                else Threshold((), reason="the time was over before the first point of the fit"),
            )
    rest = (
        ""
        if finished
        else "The time was over before the end"
        + (
            ": the same call goes on where this one ended."
            if save
            else ": give more seconds, fewer shots, or a file for the points."
        )
    )
    return _curves(found, save, page, seed, {"finished": finished}, rest)


def sweep(
    family: str,
    *,
    sizes: Sequence[int],
    ps: Sequence[float],
    noise: str | None = None,
    rounds: str = "d",
    basis: str | None = None,
    common_readout: bool = False,
    decoder: str | None = None,
    per: str = "auto",
    target: float | None = None,
    seconds: float = 120.0,
    rel_err: float | None = 0.1,
    save: str | None = None,
    page: str | None = None,
    workers: int = 1,
    seed: int = 0,
) -> dict[str, Any]:
    """The logical error rates of a family of codes for all sizes and strengths of the noise, far
    below the threshold, too, and which size a target needs.

    Args:
        family, noise, rounds, basis, common_readout, save, page: As for `threshold`.
        ps: The strengths of the noise.
        per: "round", "shot", or "auto": per round if the rounds are known.
        target: A logical error rate: "needed" says which size reaches it at every strength of the
            noise.
        seconds: For all points together, which get equal parts.
    """
    if target is not None and not 0 < target < 1:
        raise ValueError(f"the target must be a logical error rate between 0 and 1, not {target!r}")
    family_, sizes = (
        _planned(
            family,
            noise,
            rounds,
            basis,
            common_readout,
            decoder,
            per,
            ("auto", "shot", "round"),
            save,
            page,
        ),
        _whole(sizes),
    )
    unit = family_.tried(sizes, ps, per)
    old = Curves.load(save).points if save is not None and Path(save).exists() else ()
    done = {(x.size, x.p) for x in old}
    left = sum((float(d), float(p)) not in done for d in sizes for p in ps)
    each = seconds / max(1, left)
    found = _sweep(
        family_,
        sizes,
        ps,
        noise=family_.model,
        target=target,
        decoder=_decoder(decoder),
        rel_err=rel_err,
        seconds=each,
        rounds=family_.rounds if unit == "round" else None,
        file=save,
        workers=workers,
        seed=seed,
    )
    needed, said = [], []
    for p in found.ps if target is not None else ():
        try:
            size = found.needed(target, p)
            needed.append(
                {
                    "p": p,
                    "size": size.size,
                    "exact": _short(size.exact),
                    "error": _short(size.error),
                    "extrapolated": size.extrapolated,
                    "reason": None,
                }
            )
        except ValueError as error:
            size = f"unknown, because {error}"
            needed.append(
                {
                    "p": p,
                    "size": None,
                    "exact": None,
                    "error": None,
                    "extrapolated": None,
                    "reason": str(error),
                }
            )
        said.append(f"for {target:g} per {unit} at p = {p:g}: {size}")
    return _curves(found, save, page, seed, {"needed": needed}, "\n".join(said))


def _planned(
    family: str,
    noise: str | None,
    rounds: str,
    basis: str | None,
    common_readout: bool,
    decoder: str | None,
    per: str,
    units: Sequence[str],
    save: str | None,
    page: str | None,
) -> _Family:
    """Reads the arguments that `threshold` and `sweep` share."""
    if per not in units:
        raise ValueError(f"per must be one of {', '.join(units)}, not {per!r}")
    for name, kind in ((save, ".json"), (page, ".html")):
        if name is not None:
            _writable(name, kind)
    _decoder(decoder)
    return _Family(family, noise, rounds, basis, common_readout)


def _decoder(name: str | None) -> Any:
    """What `logical_error_rate` takes for the name of a decoder."""
    if name is not None and name not in DECODERS:
        raise ValueError(f"unknown decoder {name!r}: there are {', '.join(DECODERS)}")
    return SeparateXZ if name == "separate_xz" else name


def check(
    source: str,
    *,
    rounds: int | None = None,
    basis: str | None = None,
    noise: str | None = None,
    p: float | None = None,
    decoder: str | None = None,
    postselect: Iterable[int | str] = (),
    common_readout: bool = False,
    code: str | None = None,
    same_as: str | None = None,
    distance: bool = True,
) -> dict[str, Any]:
    """Whether a circuit is the experiment that was meant, before time goes into its logical error
    rate.

    Args:
        code: A code as an expression: does the circuit measure its checks? The data qubits must
            have the numbers 0, 1, ...
        same_as: Another circuit: do both have the same faults with the same effects?
        distance: Whether to look for the smallest number of faults that make a logical error. For
            quantum LDPC codes this can take half a minute.
    """
    case = _load(
        source, rounds, basis, noise, p, decoder, postselect, common_readout, needs_noise=False
    )
    problems: list[str] = []
    notes: list[str] = []
    result: dict[str, Any] = {
        "format": "scalerqec check 1",
        "ok": True,
        "problems": problems,
        "notes": notes,
        "circuit": {**case.facts},
        "noise": None,
        "decoder": None,
        "distance": None,
    }
    circuit, random = case.circuit, ""
    if not case.facts["observables"]:
        problems.append(
            "There is no logical observable, so nothing can fail: say with OBSERVABLE_INCLUDE "
            "which measurements give the logical outcome."
        )
    if not case.facts["detectors"]:
        problems.append("There are no detectors, so no error can be corrected.")
    if isinstance(circuit, stim.Circuit):
        ideal = circuit.without_noise()
        gates: Counter[str] = Counter()
        for op in ideal.flattened():
            gates[op.name] += len(op.target_groups())
        silent = {"DETECTOR", "OBSERVABLE_INCLUDE", "QUBIT_COORDS", "SHIFT_COORDS", "TICK"}
        result["circuit"] |= {
            "measurements": ideal.num_measurements,
            "time_steps": ideal.num_ticks,
            "operations": {name: n for name, n in gates.items() if name not in silent},
        }
        if random := _random(ideal):
            problems.append(random)
        elif case.options["noise"] is None and circuit == ideal:
            notes.append(
                "The circuit has no noise. What is said about noise and distance is for SD6 noise "
                "with p = 0.001."
            )
            case.options["noise"] = SD6NoiseModel(0.001)
    works = not problems
    if code is not None:
        if not isinstance(circuit, stim.Circuit):
            raise ValueError("a code can only be compared with a circuit that Stim can read")
        wanted = read(code)
        if not isinstance(wanted, CheckMatrices):
            raise ValueError(f"{code!r} is no code with X checks and Z checks")
        verdict = (
            Verdict(False, "some of its detectors or observables are random")
            if random
            else protects(circuit, wanted)
        )
        result["code"] = {"right": bool(verdict), "reason": verdict.reason}
        if not verdict and not random:
            end = "" if verdict.reason.endswith("?") else "."
            problems.append(f"The circuit is no memory of {code}: {verdict.reason}{end}")
        case.code = (case.code or wanted) if verdict else None
    if works:
        _look(case, result, distance)
    if same_as is not None:
        other = _load(same_as, needs_noise=False)
        if (
            isinstance(other.circuit, stim.Circuit)
            and other.circuit == other.circuit.without_noise()
        ):
            other.options["noise"] = case.options["noise"]
        match = same_experiment(case.noisy(), other.noisy())
        result["same_as"] = {"same": bool(match), "reason": match.reason}
        if match.reason.startswith("not decided"):
            problems.append(f"Is it the same experiment as {_title(same_as)}? {match.reason}.")
        elif not match:
            problems.append(
                f"It is not the same experiment as {_title(same_as)}: "
                f"{match.reason.removeprefix('different: ')}."
            )
    result["ok"] = not problems
    return {**result, "text": _checked(result)}


def _random(ideal: stim.Circuit) -> str:
    """A sentence about detectors and observables that are random without noise, or nothing."""
    try:
        ideal.detector_error_model()
    except ValueError as error:
        reason = str(error)
        found = (
            reason.partition("anti-commuted with these detectors/observables:\n")[2]
            .split("\n\n")[0]
            .split()
        )
        where = reason.partition("on:\n")[2].split("\n\n")[0].split("\n")[0].strip()
        what = (
            " "
            f"({', '.join(found[:6])}{' and others' if len(found) > 6 else ''}{f'; seen at {where}' if where else ''})"
            if found
            else ""
        )
        return (
            f"Without any noise, some detectors or observables are random{what}: they compare "
            "measurements whose sum is not certain."
        )
    return ""


def _look(case: _Case, result: dict[str, Any], distance: bool) -> None:
    """The noise, the decoder and the distance of a circuit that is right so far."""
    problems, notes = result["problems"], result["notes"]
    with warnings.catch_warnings(record=True) as heard:
        warnings.simplefilter("always", UserWarning)
        try:
            noisy = case.noisy()
            e = experiment(case.circuit, **case.options)
        except ValueError as error:
            problems.append(f"It cannot be simulated: {str(error).rstrip('.')}.")
            return
    try:
        result["decoder"] = {
            "name": e.decoder.name,
            "reason": e.decoder.reason,
            "warnings": [*e.decoder.warnings],
        }
        notes += [
            *e.decoder.warnings,
            *_said_by(heard),
        ]
        if e.cancels:
            places = Places(e)
            rates = np.bincount(places.kind, places.rate, len(places.kinds))
            result["noise"] = {
                "faults_per_shot": _short(float(rates.sum())),
                "kinds": {name: _short(x) for name, x in zip(places.kinds, rates.tolist())},
            }
            happens = (
                {name for step in places.steps for name in step.split(" and ") if name != "idle"}
                if isinstance(noisy, stim.Circuit)
                else set()
            )
            both = (
                {"readout", "reset"}
                if " ".join(places.steps).find("readout and reset") >= 0
                else set()
            )
            if (
                tags := any(op.tag and op.tag != "ideal" for op in noisy.flattened())
                if isinstance(noisy, stim.Circuit)
                else False
            ):
                notes.append("The kinds of noise have the names of their tags.")
            if not tags and (
                perfect := sorted((happens | both) - {*places.kinds, "readout and reset"})
            ):
                notes.append(f"No noise was found for {', '.join(perfect)}: is that what you want?")
            if (
                not tags
                and isinstance(noisy, stim.Circuit)
                and not any(name.startswith("idle") for name in places.kinds)
            ):
                notes.append("Idle qubits have no noise.")
            quiet = int(
                (
                    np.bincount(places.flips.indices, minlength=places.flips.shape[1])[
                        : len(places.unseen)
                    ]
                    + (places.unseen > 0)
                    == 0
                ).sum()
            )
            if quiet:
                notes.append(f"{quiet} detectors never fire, because no fault flips them.")
        else:
            notes.append(
                "The circuit has leakage or gates such as T. Its logical error rate can be found, "
                "but it has no diagnosis and no distance here."
            )
    finally:
        e.close()
    found = None
    if distance and e.cancels:
        model = stim.Circuit(e.text)
        try:
            found = distance_bounds(model)
        except ValueError as error:
            notes.append(f"No distance: {error}")
    if isinstance(noisy, stim.Circuit) and (lines := _forgotten(noisy)):
        result["missing_detectors"] = lines
        text, worse = _forgot(lines, noisy, found)
        (problems if worse else notes).append(text)
    if found is None:
        return
    result["distance"] = {"circuit": [*found]}
    smallest: list[stim.ExplainedError] = []
    with suppress(ValueError):  # matching cannot see all errors of this circuit
        smallest = model.shortest_graphlike_error(canonicalize_circuit_errors=True)
    if smallest and len(smallest) == found[1]:
        result["smallest_error"] = [_where(error) for error in smallest]
        if spreading := _hooks(smallest, places):
            result["hooks"] = spreading
    if found[1] == 1:
        problems.append(
            "One fault alone makes a logical error that no detector sees. The distance is 1."
        )
    if case.code is None:
        return
    own = case.code.distance_bounds()
    result["distance"]["code"] = [*own]
    if found[1] is not None and found[1] < own[0]:
        more = "" if own[1] == own[0] else " or more"
        few = "1 fault" if found[1] == 1 else f"{found[1]} faults"
        text = (
            f"The code has the distance {own[0]}{more}, but {few} in the circuit can make a "
            "logical error."
        )
        if hooks := result.get("hooks"):
            names = [str(hook["ancilla"]) for hook in hooks]
            text += (
                f" There, {_faults_on(names)} to two data qubits or more, see hooks. Give "
                f"{'these ancillas' if len(names) > 1 else 'this ancilla'}, and those like "
                f"{'them' if len(names) > 1 else 'it'}, another order of the gates: the last data "
                "qubits must not lie along the logical operator. The guide `design` shows how."
            )
        elif "missing_detectors" not in result:
            text += (
                " Often the reason is a fault on an ancilla that spreads to several data qubits. "
                "Then another order of the gates helps: the section checks of a diagnosis shows it "
                "for every ancilla."
            )
        notes.append(text)
    if case.rounds is not None and case.rounds < own[0]:
        notes.append(
            f"{case.rounds} rounds are fewer than the distance {own[0]}: the errors of the "
            "measurements are tested less than they would be in a long computation."
        )


def _forgotten(noisy: stim.Circuit) -> list[str]:
    """Detectors that the circuit does not declare although faults could flip them, as lines for its
    end.

    A sum of more outcomes than any detector has does not count if detectors look at all of them: it
    is a product of many checks, as on a torus, or a logical operator.
    """
    if not 0 < noisy.num_detectors or noisy.num_measurements > SEARCHED:
        return []
    longest, seen, done = 0, set(), 0
    for op in noisy.flattened():
        if op.name == "DETECTOR":
            longest = max(longest, len(op.targets_copy()))
            seen |= {done + t.value - noisy.num_measurements for t in op.targets_copy()}
        done += op.num_measurements
    lines = [
        "DETECTOR " + " ".join(f"rec[{r}]" for r in records)
        for records in missing_detectors(noisy)
        if len(records) <= longest or not seen.issuperset(records)
    ]
    if not lines:
        return []
    model = (noisy + stim.Circuit("\n".join(lines))).detector_error_model(
        approximate_disjoint_errors=True
    )
    flipped = {
        t.val
        for op in model.flattened()
        if op.type == "error"
        for t in op.targets_copy()
        if t.is_relative_detector_id()
    }
    return [line for i, line in enumerate(lines, noisy.num_detectors) if i in flipped]


def _forgot(
    lines: Sequence[str], noisy: stim.Circuit, found: tuple[int, int | None] | None
) -> tuple[str, bool]:
    """A sentence about missing detectors, and whether fewer faults make a logical error without
    them.
    """
    many = len(lines) > 1
    them = "them" if many else "it"
    text = (
        f"{len(lines)} sum{'s' * many} of outcomes {'are' if many else 'is'} certain without "
        f"noise, but no detector compares {them}: missing_detectors has "
        f"{'the lines' if many else 'a line'} for the end of the circuit."
    )
    if found is None or found[1] is None:
        return text, False
    try:
        whole = distance_bounds(noisy + stim.Circuit("\n".join(lines)))[1]
    except ValueError:  # then nothing is a logical error
        whole = None
    if whole is not None and whole <= found[1]:
        return f"{text} The distance is the same with {them}, so this can be on purpose.", False
    return (
        f"{text} With {them}, the smallest logical error that was found has "
        f"{whole or 'more'} faults instead of {found[1]}."
    ), True


def _faults_on(names: Sequence[str]) -> str:
    if len(names) == 1:
        return f"the fault on the ancilla {names[0]} spreads"
    return f"the faults on the ancillas {', '.join(names[:-1])} and {names[-1]} spread"


def _hooks(errors: Sequence[stim.ExplainedError], places: Places) -> list[dict[str, Any]]:
    """The faults on ancillas that hit several data qubits in the end, because of the gates that
    come after them.
    """
    orders, found = _orders(places), {}
    for error in errors:
        place = error.circuit_error_locations[0]
        fault = {t.gate_target.value: t.gate_target.pauli_type for t in place.flipped_pauli_product}
        for q in fault:
            if q not in orders or q in found:
                continue
            reached = _carried(places, q, fault, place.tick_offset)
            if len(reached) > 1:
                order = orders[q][int(places.rounds[place.tick_offset])]
                found[q] = {"ancilla": q, "order": order, "spreads_to": reached}
    return [*found.values()]


def _carried(places: Places, ancilla: int, fault: Mapping[int, str], start: int) -> list[int]:
    """The data qubits that a fault in this time step has hit when the ancilla is measured."""
    pauli, tick = stim.PauliString(places.number), 0
    for q, letter in fault.items():
        pauli[q] = letter
    for op in places.circuit:
        tick += op.name == "TICK"
        gate = stim.gate_data(op.name)
        if tick <= start:
            continue
        if gate.is_unitary:
            pauli = pauli.after(op)
        elif (gate.produces_measurements or gate.is_reset) and any(
            t.value == ancilla for t in op.targets_copy() if not t.is_combiner
        ):
            break
    return [q for q in pauli.pauli_indices() if places.roles[q] == "data"]


def _where(error: stim.ExplainedError) -> str:
    """One of the faults of a logical error in words."""
    place = error.circuit_error_locations[0]
    qubits = [t.gate_target.value for t in place.instruction_targets.targets_in_range]
    what = (
        "*".join(
            f"{t.gate_target.pauli_type}{t.gate_target.value}" for t in place.flipped_pauli_product
        )
        or "a wrong outcome"
    )
    return (
        f"{what}, from {place.instruction_targets.gate} on {', '.join(map(str, qubits))} in time "
        f"step {place.tick_offset}"
    )


def _checked(result: Mapping[str, Any]) -> str:
    """The result of `check` in words."""
    about, noise, decoder, distance = (
        result["circuit"],
        result["noise"],
        result["decoder"],
        result["distance"],
    )
    lines = ["ok" if result["ok"] else "NOT ok", *(f"  problem: {x}" for x in result["problems"])]
    lines.append(
        f"  {about['qubits']} qubits, {about['detectors']} detectors, {about['observables']} "
        "observables" + (f", {about['time_steps']} time steps" if "time_steps" in about else "")
    )
    if noise:
        lines.append(
            f"  {noise['faults_per_shot']:.3g} faults per shot that this decoder can see: "
            + ", ".join(f"{name} {x:.3g}" for name, x in noise["kinds"].items() if x)
        )
    if decoder:
        lines.append(
            f"  decoder: {decoder['name']}"
            + (f" ({decoder['reason']})" if decoder["reason"] else "")
        )
    for name, bounds in (distance or {}).items():
        low, high = bounds
        lines.append(
            f"  distance of the {name}: "
            + (
                f"{low}"
                if low == high
                else f"at least {low}" + (f" and at most {high}" if high else "")
            )
        )
    if missing := result.get("missing_detectors"):
        lines.append("  missing detectors:")
        lines += [f"    {line}" for line in missing[:12]]
        lines += [f"    and {len(missing) - 12} more (see --json)"] * (len(missing) > 12)
    if "smallest_error" in result:
        lines.append("  the smallest logical error: " + "; ".join(result["smallest_error"]))
    for hook in result.get("hooks", []):
        lines.append(
            f"    there, the fault on the ancilla {hook['ancilla']} spreads to the data qubits "
            f"{', '.join(map(str, hook['spreads_to']))}: the order of its gates is "
            f"{', '.join(map(str, hook['order']))}"
        )
    lines += [f"  {result[name]['reason']}" for name in ("code", "same_as") if name in result]
    return "\n".join([*lines, *(f"  note: {note}" for note in result["notes"])])


def circuit(
    source: str,
    *,
    rounds: int | None = None,
    basis: str | None = None,
    noise: str | None = None,
    p: float | None = None,
    common_readout: bool = False,
    save: str | None = None,
) -> dict[str, Any]:
    """The circuit of a code or a program as text for Stim, with noise if a model is given, to look
    at it or to change it. `save` is a .stim file for it.
    """
    if save is not None:
        _writable(save, ".stim")
    case = _load(source, rounds, basis, noise, p, common_readout=common_readout, needs_noise=False)
    if isinstance(case.circuit, stim.DetectorErrorModel):
        raise ValueError("this is an error model, which has no circuit")
    text = circuit_text(case.noisy()) + "\n"
    if save is not None:
        Path(save).write_text(text, encoding="utf-8")
    short = text if len(text) <= LONG else None
    return {
        "format": "scalerqec circuit 1",
        **case.facts,
        "file": os.path.abspath(save) if save else None,
        "circuit": short,
        "text": text if save is None else f"wrote {os.path.abspath(save)}",
    }


def _proved(source: str) -> Any:
    """A decoder, noise model, code or program of the library by its name, such as Blossom, SI1000 or SurfaceRound(3), or None."""
    from . import decoders
    from .logicalq import library, noises, rounds  # noqa: F401  rounds adds the rounds to the library

    if (hit := re.fullmatch(r"\s*(\w+)\s*(?:\(([\d\s,]*)\))?\s*", source)) is None:
        return None
    name, numbers = hit[1], [int(x) for x in (hit[2] or "").split(",") if x.strip()]
    if name in library.LIBRARY:
        what = library.LIBRARY[name]
        return what(*numbers) if numbers else what
    if numbers:
        return None
    if name in noises.__all__:
        return getattr(noises, name)
    return next((d for d in decoders.ours() if d.name == name), None)


def diagram(
    source: str,
    *,
    rounds: int | None = None,
    basis: str | None = None,
    common_readout: bool = False,
    noise: str | None = None,
    p: float | None = None,
    decoder: str | None = None,
    page: str | None = None,
    drawing: str | None = None,
) -> dict[str, Any]:
    """The picture of a code, a circuit, or something that is proved, for the people you work with.

    Args:
        source: What the other tasks take, or the name of a decoder, noise model, code or program that is proved, such as Blossom, SI1000, Surface(5) or
            SurfaceRound(3). A code without rounds and noise is drawn itself, with its logical operators.
        rounds: The rounds of an experiment with a code or a program.
        noise: The noise model, such as SD6, with the strength `p`.
        decoder: Who answers when a click makes an error, such as bposd. Otherwise it is PyMatching.
        page: An .html file for the page, where parts answer the mouse and a click makes an error.
        drawing: An .svg file for the drawing alone.
    """
    from .diagrams import diagram as drawn
    from .logicalq._program import Program as Proved

    for name, kind in (page, ".html"), (drawing, ".svg"):
        if name is not None:
            _writable(name, kind)
    of = _proved(source) if isinstance(source, str) else None
    plain = rounds is None and basis is None and noise is None and not common_readout
    if isinstance(of, Proved) and not plain:
        if noise is None or p is None:
            raise ValueError("an experiment with a program needs a noise model and its strength p")
        kinds = () if basis is None else (basis,)
        picture = drawn(of.memory(rounds or 1, *kinds), noise=read_noise(noise, p))
    elif of is not None:
        if not plain:
            raise ValueError(f"{source} is drawn alone, without rounds and noise")
        picture = drawn(of)
    elif plain and is_expression(source) and not isinstance(what := read(source), Program):
        picture = drawn(what)
    else:
        case = _load(
            source,
            rounds,
            basis,
            noise,
            p,
            decoder,
            common_readout=common_readout,
            needs_noise=False,
            programs=True,
        )
        if case.decides:
            picture = drawn(case.circuit, noise=case.options["noise"])
        else:
            picture = drawn(case.noisy(), decoder=case.options["decoder"])
    files = {}
    for key, name in ("page", page), ("drawing", drawing):
        if name is not None:
            files[key] = str(picture.save(name).absolute())
    parts = [{"title": x.title, "notes": [*x.notes]} for x in picture.parts if not x.folded]
    lines = [f"{picture.title}" + f": {picture.status}" * bool(picture.status)]
    for x in parts:
        lines += [f"  {x['title']}", *(f"    {note}" for note in x["notes"])]
    lines += [f"wrote {name}" for name in files.values()]
    return {
        "format": "scalerqec diagram 1",
        "title": picture.title,
        "status": picture.status,
        "parts": parts,
        **files,
        "text": "\n".join(lines),
    }


def codes(code: str | None = None, *, matrices: bool = False) -> dict[str, Any]:
    """What a source can be: all functions with their arguments, the noise models and the decoders.

    Args:
        code: Only this code: its numbers and its distance.
        matrices: Also its check matrices and its schedule, as lists for ``CheckMatrices(hx, hz,
            schedule)``.
    """
    if code is not None:
        found = read(code)
        if not isinstance(found, CheckMatrices):
            n, k = getattr(found, "n", None), getattr(found, "k", None)
            if n is None:
                raise ValueError(f"{code!r} is no code")
            return {"format": "scalerqec code 1", "code": code, "n": n, "k": k, "text": repr(found)}
        if matrices and found.n > WIDEST:
            raise ValueError(
                f"the matrices of a code with {found.n} qubits are too large to show, more than "
                f"{WIDEST}: use Python"
            )
        low, high = found.distance_bounds() if found.k else (None, None)
        about = {
            "x_checks": len(found.hx),
            "z_checks": len(found.hz),
            "largest_check": int(max(h.astype(bool).sum(axis=1).max(initial=0) for h in found[:2])),
            "steps_with_gates": None
            if found.schedule is None
            else int(max(s.max(initial=0) for s in found.schedule)),
        }
        parts = (
            {
                "hx": found.hx.tolist(),
                "hz": found.hz.tolist(),
                "schedule": None
                if found.schedule is None
                else [s.tolist() for s in found.schedule],
            }
            if matrices
            else {}
        )
        known = (
            ""
            if low is None
            else f", distance {low}"
            if low == high
            else f", distance {low} to {high}"
            if high
            else f", distance at least {low}"
        )
        return {
            "format": "scalerqec code 1",
            "code": code,
            "n": found.n,
            "k": found.k,
            "distance": [low, high],
            **about,
            **parts,
            "text": "\n".join(
                [
                    f"{found!r}{known}",
                    *(f"{name} = {json.dumps(rows)}" for name, rows in parts.items()),
                ]
            ),
        }
    rows = [
        {"call": f"{name}{signature(what)}", "about": _about(what)}
        for name, what in functions().items()
        if name != "Program"
    ]
    of_codes = [
        ("memory", css_memory),
        ("stability", css_stability),
        ("phenomenological", CheckMatrices.phenomenological),
        ("code_capacity", CheckMatrices.code_capacity),
    ]
    circuits = [
        {
            "call": f"code.{name}{signature(what)}".replace("hx, hz, ", "")
            .replace("self, ", "")
            .replace("*, ", "")
            .replace(", positions=None", ""),
            "about": _about(what),
        }
        for name, what in of_codes
    ]
    steps = [
        {
            "call": f"p.{name}{signature(getattr(Program, name)).replace('(self, ', '(').replace('(self)', '()')}",
            "about": _about(getattr(Program, name)),
        }
        for name in methods(Program)
    ]
    models = [
        {"call": f"{name}{signature(model)}".replace("*, ", ""), "about": _about(model)}
        for name, model in MODELS.items()
        if name in NOISE or model not in NOISE.values()
    ]
    text = [
        "codes and circuits",
        *(f"  {row['call']}: {row['about']}" for row in rows),
        "",
        "circuits of a code, as in surface_code(5).memory(5, basis='X')",
        *(f"  {row['call']}: {row['about']}" for row in circuits),
    ]
    text += [
        "",
        "logical programs, which begin with p = Program()",
        *(f"  {row['call']}: {row['about']}" for row in steps),
    ]
    text += [
        "",
        "noise",
        *(f"  {row['call']}: {row['about']}" for row in models),
        "",
        "decoders",
        *(f"  {name}: {about}" for name, about in DECODERS.items()),
    ]
    return {
        "format": "scalerqec codes 1",
        "codes": rows,
        "circuits": circuits,
        "program": steps,
        "noise": models,
        "decoders": DECODERS,
        "text": "\n".join(text),
    }


def proved(
    what: str = "", *, kind: str | None = None, name: str | None = None, most: int = 8
) -> dict[str, Any]:
    """What is proved already: decoders, codes, programs, error rates, theorems about papers and rules.

    Args:
        what: Words to look for. Without them, all entries of this kind.
        kind: One of the kinds in `scalerqec.proved`.
        name: The name of one entry, for its whole statement.
        most: At most so many different lines, if there are words.
    """
    from . import proved as catalogue

    if name is not None:
        try:
            entry = catalogue.of(name)
        except KeyError as error:
            raise ValueError(error.args[0]) from None
        return {"format": "scalerqec proved 1", "entry": entry.to_dict(), "text": str(entry)}
    found = catalogue.find(what, kind=kind, most=most)
    shown = str(found.text).replace(
        "print(proved.of(name)) shows the statement.",
        'With the name, as in name="Blossom", there is the whole statement.',
    )
    return {
        "format": "scalerqec proved 1",
        "entries": [
            {key: value for key, value in x.to_dict().items() if key != "says"} for x in found
        ],
        "unknown": [*found.unknown],
        "text": shown,
    }


def _about(what: Any) -> str:
    """The first sentence of a docstring."""
    first = " ".join((what.__doc__ or "").split("\n\n")[0].replace("::", "").split())
    return (
        first.replace(":func:", "")
        .replace(":class:", "")
        .replace("~scalerqec.QEC.", "")
        .split(". ")[0]
        .rstrip(".")
    )


TASKS: dict[str, Callable[..., dict[str, Any]]] = {
    "ler": ler,
    "diagnose": diagnose,
    "report": report,
    "compare": compare,
    "sweep": sweep,
    "threshold": threshold,
    "check": check,
    "circuit": circuit,
    "diagram": diagram,
    "codes": codes,
    "proved": proved,
}


def attempt(task: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
    """The result of a task, or {"error": what to do, "too_little_time": whether more seconds would
    help} if the input is wrong.

    Python warnings are not printed. Those that the result does not contain anyway are added to its
    "warnings".
    """
    try:
        with warnings.catch_warnings(record=True) as heard:
            warnings.simplefilter("always", UserWarning)
            result = TASKS[task](**arguments)
        known = json.dumps(result)
        if new := [text for text in _said_by(heard) if json.dumps(text)[1:-1] not in known]:
            result["warnings"] = [*result.get("warnings", []), *new]
            result["text"] += "".join(f"\nwarning: {text}" for text in new)
        return result
    except (ValueError, TypeError, OSError, MemoryError) as error:
        said = (
            " ".join(str(error).split())
            or "there is not enough memory: use a smaller code or fewer rounds"
        )
        return {
            "error": said,
            "too_little_time": isinstance(error, TooLittleTime)
            or re.search(r"give (it )?more (time|seconds)", said) is not None,
        }


def _answer() -> None:
    """A run of the MCP server: the question is a line of JSON on the standard input, and the answer
    goes to the standard output.
    """
    question = json.loads(sys.stdin.readline())
    if question.get("watch"):
        # the server holds the other end as long as it lives, also if it is killed
        end = os.dup(0)
        os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
        Thread(target=lambda: os.read(end, 1) or os._exit(1), daemon=True).start()
    print(json.dumps(attempt(question["task"], question["arguments"])))


if __name__ == "__main__":
    _answer()
