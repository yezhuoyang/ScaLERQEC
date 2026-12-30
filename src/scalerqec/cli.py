"""The command line: ``scalerqec COMMAND ...`` or ``python -m scalerqec COMMAND ...``.

::

    scalerqec ler "surface_code(5)" --rounds 5 --noise SD6 --p 0.001
    scalerqec diagnose my.stim --save my.json --html my.html
    scalerqec report my.json --section steps
    scalerqec compare old.stim new.stim

Every command is one function of `scalerqec.tasks`. With ``--json`` it prints the result of this
function, and errors as {"error": "..."}.

Exit codes: 0 done. 1 the answer is no: `check` found a problem, or the measured 95 % interval is
not below the number after `--below`. 2 the input is wrong. 3 there was too little time for a
result, or for all points of a threshold.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NoReturn

OK, NO, WRONG, TIME = 0, 1, 2, 3
SKILL = Path(__file__).parent / "skills" / "scalerqec"
# what a variant of `compare` can have of its own
SETTINGS = (
    "source",
    "name",
    "rounds",
    "basis",
    "common_readout",
    "noise",
    "p",
    "decoder",
    "postselect",
)
# These are the names in `tasks` and `rare.cross_check`, which take two seconds to import. A test
# compares them.
SECTIONS = (
    "budget",
    "steps",
    "rounds",
    "qubits",
    "couplers",
    "blocks",
    "checks",
    "patterns",
    "cells",
    "detectors",
    "observables",
    "sizes",
    "smallest",
    "selection",
    "lines",
    "decisions",
    "ways",
    "ends",
    "mistakes",
)
METHODS = (
    "exact",
    "monte_carlo",
    "ladder",
    "min_weight",
    "splitting",
    "importance",
    "stratified",
    "sectors",
    "ansatz",
)

SOURCE = (
    "a .stim or .dem file, - for a circuit from the standard input, or a code such as "
    "surface_code(5) (see: scalerqec codes). ler, diagnose and compare also take a circuit that "
    "decides with IF and WHILE (see: scalerqec skill dynamic)"
)
EPILOG = """examples:
  scalerqec ler "surface_code(5)" --rounds 5 --noise SD6 --p 0.001
  scalerqec check my.stim --code "surface_code(3)"
  scalerqec diagnose my.stim --save my.json --html my.html
  scalerqec report my.json --section steps
  scalerqec compare old.stim new.stim
  scalerqec compare "surface_code(5)" "decoder=correlated" --rounds 5 --noise SD6 --p 0.001 --why
  scalerqec sweep "surface_code(d)" --sizes 3,5,7 --p 0.0005,0.001 --noise SD6 --target 1e-12
  scalerqec threshold "surface_code(d)" --sizes 3,5,7 --p 0.001,0.01 --noise SI1000 --common-readout

exit codes: 0 done, 1 the answer is no (check, ler --below), 2 wrong input, 3 too little time for a result"""


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise ValueError(f"{message}. See: {self.prog} --help")


def main(arguments: Sequence[str] | None = None) -> int:
    """Runs one command and returns the exit code."""
    arguments = sys.argv[1:] if arguments is None else [*arguments]
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")  # a pipe on Windows has another one
    try:
        options = vars(_parser().parse_args(arguments))
        command, as_json = options.pop("command"), options.pop("json", False)
        if command == "serve":
            return _serve(**options)
        if command == "skill":
            return _skill(**options)
        result = _lean(**options) if command == "lean" else _run(command, options)
    except (ValueError, OSError) as error:
        result = {"error": " ".join(str(error).split()), "too_little_time": False}
    if "error" in result:
        print(
            json.dumps(result) if "--json" in arguments else f"scalerqec: {result['error']}",
            file=sys.stderr,
        )
        return TIME if result["too_little_time"] else WRONG
    text = result.pop("text")
    print(
        "{"
        + ",\n ".join(f"{json.dumps(key)}: {json.dumps(value)}" for key, value in result.items())
        + "}"
        if as_json
        else text
    )
    if result.get("finished") is False:
        return TIME
    return (
        NO
        if result.get("ok") is False or not (result.get("below") or {"holds": True})["holds"]
        else OK
    )


def _run(command: str, options: dict[str, Any]) -> dict[str, Any]:
    from .tasks import attempt

    if options.get("source") == "-":
        options["source"] = sys.stdin.read()
    if command == "compare":
        options["variants"] = [_variant(text) for text in options["variants"]]
    return attempt(command, options)


def _variant(text: str) -> dict[str, Any]:
    """A variant such as "my.stim; decoder=bposd; name=with OSD"."""
    parts, found = re.split(rf";\s*(?=(?:{'|'.join(SETTINGS)})\s*=)", text.strip()), {}
    for part in parts:
        key, equal, value = part.partition("=")
        # only the first part can be like this
        if not equal or key.strip() not in SETTINGS or value.strip().startswith("Program("):
            found["source"] = part.strip().rstrip(";")
            continue
        convert = {
            "rounds": _whole,
            "common_readout": _truth,
            "p": _number,
            "postselect": _selection,
        }.get(key.strip(), str.strip)
        try:
            found[key.strip()] = convert(value)
        except argparse.ArgumentTypeError as error:
            raise ValueError(f"{key.strip()} in the variant {text!r}: {error}") from None
    return found


# What the texts on the command line mean


def _whole(text: str) -> int:
    try:
        return int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is no whole number") from None


def _truth(text: str) -> bool:
    if text.strip().lower() not in ("true", "false"):
        raise argparse.ArgumentTypeError(f"{text!r} is neither true nor false")
    return text.strip().lower() == "true"


def _number(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is no number") from None


def _numbers(text: str) -> list[float]:
    return [_number(part) for part in text.split(",")]


def _wholes(text: str) -> list[int]:
    return [_whole(part) for part in text.split(",")]


def _selection(text: str) -> list[int | str]:
    """Such as 0,3,8-15,L2 or flag."""
    found: list[int | str] = []
    for part in text.replace(" ", "").split(","):
        if ends := re.fullmatch(r"(\d+)-(\d+)", part):
            if int(ends[1]) > int(ends[2]):
                raise argparse.ArgumentTypeError(
                    f"{part!r} is an empty range: write {ends[2]}-{ends[1]}"
                )
            found += range(int(ends[1]), int(ends[2]) + 1)
        elif re.fullmatch(r"\d+|[A-Za-z_]\w*", part):
            found.append(int(part) if part.isdigit() else part)
        else:
            raise argparse.ArgumentTypeError(
                f"{part!r} is neither a detector, such as 5 or 0-7, nor a tag of detectors, such "
                "as flag, nor an observable, such as L0"
            )
    return found


def _factors(text: str) -> dict[str, float]:
    """Such as "CX=0.5,idle=0"."""
    found = {}
    for part in text.split(","):
        name, equal, value = part.rpartition("=")
        if not equal:
            raise argparse.ArgumentTypeError(f"{part!r} is not like CX=0.5")
        found[name.strip()] = _number(value)
    return found


def version() -> str:
    """The version of the package, or "unknown" for a copy that is not installed."""
    import scalerqec

    if found := getattr(scalerqec, "__version__", None):
        return str(found)
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as installed

    try:
        return installed("scalerqec")
    except PackageNotFoundError:
        return "unknown"


class _Version(argparse.Action):
    """Prints the version, which is only looked up if somebody asks for it."""

    def __call__(self, parser: argparse.ArgumentParser, *_: Any) -> NoReturn:
        print(f"scalerqec {version()}")
        parser.exit()


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="scalerqec",
        description="Logical error rates of quantum error-correcting circuits, also very small ones, and why they fail.",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version", action=_Version, nargs=0, default=argparse.SUPPRESS, help="print the version"
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def command(name: str, about: str, more: str = "") -> argparse.ArgumentParser:
        made = commands.add_parser(
            name, help=about, description=f"{about[0].upper()}{about[1:]}. {more}".strip()
        )
        if name not in ("serve", "skill"):
            made.add_argument(
                "--json",
                action="store_true",
                help='print the result as JSON, and errors as {"error": ...}',
            )
        return made

    def common_readout(to: argparse.ArgumentParser) -> None:
        to.add_argument(
            "--common-readout",
            action="store_true",
            help="for a code: measure all ancillas together, while no other qubit has a gate. Take it for SI1000 and other noise in which waiting for a readout costs much",
        )

    def experiment(to: argparse.ArgumentParser, source: bool = True, decoder: bool = True) -> None:
        if source:
            to.add_argument("source", metavar="SOURCE", help=SOURCE)
        to.add_argument(
            "--rounds",
            type=_whole,
            help="for a code: how often its checks are measured, usually as often as its distance",
        )
        to.add_argument(
            "--basis",
            choices=("X", "Z", "XZ"),
            help="for a code: which logical operators are tested (default Z)",
        )
        common_readout(to)
        to.add_argument(
            "--noise",
            help='SD6 (the usual circuit-level noise), SI1000 (superconducting), EM3 (parity measurements), SID, or a model such as "NoiseModel(p, p_idle=0)". '
            "It replaces the noise in the circuit",
        )
        to.add_argument("--p", type=_number, help="the strength of this noise, such as 0.001")
        if decoder:
            to.add_argument(
                "--decoder",
                help="pymatching, correlated, correlated_by_basis, bposd, separate_xz, certified, "
                'matching or blossom, each also with " on one basis" (default: what suits the circuit)',
            )
            to.add_argument(
                "--postselect",
                type=_selection,
                help="what discards a shot: detectors that fire and observables that are wrong, such as 0-7,L1, a tag of detectors, such as flag, or detectors for all of them",
            )

    def files(to: argparse.ArgumentParser, details: str) -> None:
        to.add_argument("--save", metavar="FILE.json", help=details)
        to.add_argument(
            "--html", dest="page", metavar="FILE.html", help="write an interactive page for people"
        )

    def effort(to: argparse.ArgumentParser, seconds: float | None) -> None:
        to.add_argument(
            "--seconds",
            type=_number,
            default=seconds,
            help=f"time limit (default {seconds:g})" if seconds else "time limit",
        )
        to.add_argument("--workers", type=_whole, default=1, help="number of processes (default 1)")
        to.add_argument(
            "--seed", type=_whole, default=0, help="starts the random numbers (default 0)"
        )

    to = command("ler", "the logical error rate, with an error bar and a check by a second method")
    experiment(to)
    effort(to, 60)
    to.add_argument(
        "--rel-err",
        type=_number,
        default=0.05,
        help="stop at this relative standard error (default 0.05)",
    )
    to.add_argument(
        "--scales",
        type=_numbers,
        default=[1.0],
        help="factors for all noise, such as 1,0.5,0.1: the same run gives all of them",
    )
    to.add_argument(
        "--method",
        default="auto",
        help=f"auto (default), or one of {', '.join(METHODS)}",
    )
    to.add_argument(
        "--below",
        type=_number,
        help="a number for tests: exit code 0 only if the measured 95 %% interval is below it",
    )

    to = command(
        "diagnose",
        "why it fails: which noise, qubits, steps and patterns of faults",
        "Prints a summary; --save keeps all details for: scalerqec report",
    )
    experiment(to)
    effort(to, 60)
    files(to, "keep all details in this file")

    to = command(
        "report",
        "details of a saved diagnosis or comparison, and what would happen with other noise",
        "Nothing is sampled again.",
    )
    to.add_argument(
        "file", metavar="FILE.json", help="what diagnose --save or compare --save has written"
    )
    to.add_argument("--design", metavar="NAME", help="one of the variants of a comparison")
    to.add_argument(
        "--section",
        help=f"one of its tables: {', '.join(SECTIONS)}",
    )
    to.add_argument("--limit", type=_whole, default=10, help="so many rows (default 10)")
    to.add_argument("--first", type=_whole, default=0, help="begin with this row")
    to.add_argument(
        "--what-if",
        type=_factors,
        metavar="CX=0.5,idle=0",
        help="the logical error rate if these kinds of noise were so many times as strong; noise=0.5 is all of it",
    )

    to = command(
        "compare",
        "which variant is better, and whether the difference is more than chance",
        'A variant is a source, settings such as "decoder=bposd", or both: "my.stim; '
        'decoder=bposd; name=OSD". The options below hold for all variants.',
    )
    to.add_argument(
        "variants",
        nargs="+",
        metavar="VARIANT",
        help="a source as for the other commands, or key=value; key=value. Without a source it takes that of the first variant",
    )
    experiment(to, source=False)
    effort(to, 60)
    to.add_argument(
        "--rel-err",
        type=_number,
        default=0.03,
        help="stop a variant at this relative standard error (default 0.03)",
    )
    to.add_argument(
        "--per",
        default="auto",
        choices=("auto", "shot", "round", "observable"),
        help="which rates are compared (default: per shot if the variants have equal rounds and observables)",
    )
    to.add_argument(
        "--why",
        action="store_true",
        help="diagnose all of them: which noise makes the difference, and at which noise the order changes. Takes longer",
    )
    files(
        to,
        "keep the diagnoses of all variants in this file, for: scalerqec report (switches --why "
        "on)",
    )

    def family(to: argparse.ArgumentParser, ps: str) -> None:
        to.add_argument(
            "family",
            metavar="FAMILY",
            help='an expression with the size d, such as "surface_code(d)", and with p if it has noise of its own',
        )
        to.add_argument("--sizes", type=_wholes, required=True, help="such as 3,5,7")
        to.add_argument("--p", dest="ps", type=_numbers, required=True, help=ps)
        to.add_argument("--noise", help="as for ler, with the strength p")
        to.add_argument("--rounds", default="d", help="an expression with d (default d)")
        to.add_argument("--basis", choices=("X", "Z", "XZ"), help="as for ler")
        common_readout(to)
        to.add_argument("--decoder", help="as for ler")
        files(
            to,
            "keep the points: the same command goes on where it ended. One file for one family, "
            "noise and decoder",
        )

    to = command("sweep", "how a family of codes scales, and which size a target needs")
    family(to, "strengths of the noise, such as 0.0005,0.001")
    to.add_argument(
        "--target", type=_number, help="a logical error rate, such as 1e-12: which size reaches it?"
    )
    to.add_argument(
        "--per",
        default="auto",
        choices=("auto", "round", "shot"),
        help="which rates (default: per round if the rounds are known)",
    )
    to.add_argument(
        "--rel-err",
        type=_number,
        default=0.1,
        help="stop a point at this relative standard error (default 0.1)",
    )
    effort(to, 120)

    to = command("threshold", "the noise below which larger codes are better")
    family(to, "two limits for a search, such as 0.001,0.02, or a list of all values")
    to.add_argument(
        "--per",
        default="shot",
        choices=("shot", "round"),
        help="which rates are compared (default shot)",
    )
    to.add_argument("--shots", type=_whole, default=20_000, help="for every point (default 20000)")
    effort(to, None)

    to = command(
        "check",
        "is this circuit what it is meant to be: detectors, noise, decoder, distance",
        "Exit code 1 if there is a problem.",
    )
    experiment(to)
    to.add_argument(
        "--code", help="a code such as surface_code(3): does the circuit measure its checks?"
    )
    to.add_argument(
        "--same-as", metavar="SOURCE", help="another noisy circuit: do both have the same faults?"
    )
    to.add_argument(
        "--no-distance",
        dest="distance",
        action="store_false",
        help="do not look for the distance, which can take half a minute",
    )

    to = command("circuit", "write the circuit of a code, with noise if a model is given")
    experiment(to, decoder=False)
    to.add_argument("--save", metavar="FILE.stim", help="write it into this file")

    to = command(
        "diagram",
        "draw a code, a circuit with its noise, or something that is proved, such as Blossom or SurfaceRound(3)",
        "On the page, parts answer the mouse, and a click makes an error.",
    )
    experiment(to, decoder=False)
    to.add_argument("--decoder", help="who answers after a click, as for ler")
    to.add_argument("--html", dest="page", metavar="FILE.html", help="write the page there")
    to.add_argument(
        "--svg", dest="drawing", metavar="FILE.svg", help="write the drawing alone there"
    )

    to = command(
        "codes",
        "all codes, logical operations, noise models and decoders, or the numbers of one code",
    )
    to.add_argument("code", nargs="?", help="a code such as \"bicycle_code('[[72,12,6]]')\"")

    to.add_argument(
        "--matrices",
        action="store_true",
        help="also its check matrices and the time steps of its gates, for CheckMatrices(hx, hz, schedule)",
    )

    to = command(
        "proved",
        "what is proved already: decoders, codes, programs, error rates, theorems about papers, rules",
        "Look here before you write a decoder or a proof of your own.",
    )
    to.add_argument("what", nargs="?", default="", help='words, such as "union find"')
    to.add_argument(
        "--kind",
        choices=("decoder", "code", "program", "rate", "curve", "paper", "rule"),
        help="only these",
    )
    to.add_argument("--name", help="the whole statement of this entry, such as Blossom")
    to.add_argument("--most", type=_whole, default=8, help="at most so many lines (default 8)")

    to = command(
        "serve",
        "the MCP server for AI agents, on the standard input and output",
        'It needs Python 3.11 or newer and: pip install "scalerqec[mcp]"',
    )
    to.add_argument(
        "--folder",
        type=Path,
        help="where reports and circuits are written (default: a folder for temporary files)",
    )
    to.add_argument(
        "--wait",
        type=_number,
        default=45.0,
        help="after so many seconds a tool returns, and the run goes on (default 45)",
    )

    to = command(
        "skill", "the guide for AI agents: print it, or copy it to where an agent finds it"
    )
    to.add_argument("topic", nargs="?", help="print this part: " + ", ".join(topics()))
    to.add_argument(
        "--install",
        type=Path,
        metavar="DIR",
        help="copy it into this folder, such as .claude/skills",
    )

    to = command(
        "lean",
        "whether Lean can check proofs here, and what it needs for this",
        "Nothing is downloaded or compiled without --build.",
    )
    to.add_argument(
        "--check",
        nargs="+",
        type=Path,
        metavar="FILE.lean",
        help="what Lean says about these files, with the rules that they import",
    )
    to.add_argument(
        "--stay",
        nargs="?",
        type=_number,
        const=10.0,
        metavar="MINUTES",
        help="keep a Lean with loaded rules for all programs of this user, until nobody has asked it for so many minutes (default 10). "
        "It takes 1 to 3 GB of memory, and saves each proof 10 to 20 seconds",
    )
    to.add_argument("--leave", action="store_true", help="end the one that stays")
    to.add_argument(
        "--build",
        metavar="RULES",
        help="compile these rules once, such as decoders. It says first what it downloads and how much room it takes",
    )
    return parser


def topics() -> dict[str, Path]:
    """The parts of the guide for AI agents, and their files."""
    return {
        "start": SKILL / "SKILL.md",
        **{file.stem: file for file in sorted((SKILL / "references").glob("*.md"))},
    }


def guide(topic: str = "start") -> str:
    """A part of the guide for AI agents."""
    if topic not in topics():
        raise ValueError(f"unknown topic {topic!r}: there are {', '.join(topics())}")
    return topics()[topic].read_text(encoding="utf-8")


def _skill(topic: str | None, install: Path | None) -> int:
    if install is None:
        print(guide(topic or "start"))
        return OK
    target = install.absolute() / SKILL.name
    shutil.copytree(SKILL, target, dirs_exist_ok=True)
    print(f"wrote {target}")
    return OK


def _lean(
    build: str | None, check: list[Path] | None, stay: float | None, leave: bool
) -> dict[str, Any]:
    from .language import build as rules
    from .language import stay as common

    if check:
        return rules.check(check)
    if leave:
        return {"text": "it has ended" if common.leave() else "there was none"}
    if stay is not None:
        print("Lean stays. 'scalerqec lean --leave' ends it", file=sys.stderr)
        common.serve(60 * stay)
        return {"text": "nobody has asked it any more"}
    if build:
        rules.build(build, lambda line: print(line, file=sys.stderr))
    found = rules.report()
    return {"text": rules.shown(found), **found}


def _serve(folder: Path | None, wait: float) -> int:
    try:
        from .mcp import serve
    except ImportError as error:
        raise ValueError(f"{missing('the MCP server', 'mcp')} ({error})") from None
    serve(folder, wait)
    return OK


def missing(who: str, extra: str) -> str:
    """What `who` needs if the package mcp is not there. On Python 3.10, pip leaves it out without a word."""
    major, minor, *_ = sys.version_info
    if (major, minor) < (3, 11):
        return f"this is Python {major}.{minor}, and {who} needs 3.11 or newer"
    return f'{who} needs version 2 of the package mcp: pip install "scalerqec[{extra}]"'
