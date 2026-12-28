"""Command line: ``python -m scalerqec.certify prove circuit.stim``."""

from __future__ import annotations

import argparse
import io
import sys
from fractions import Fraction
from pathlib import Path

import stim

from . import lean
from .agent import Task
from .certificate import Certificate, ContractBroken
from .decoders import NAMES
from .measured import Contradiction
from .model import Unsupported
from .programs import BpOsdProgram, RelayBpProgram, ViterbiProgram
from .routes import certify, fingerprints

_PROGRAMS = {
    "bposd-program": BpOsdProgram,
    "relay-bp-program": RelayBpProgram,
    "viterbi-program": ViterbiProgram,
}


def _folder(text: str) -> Path:
    folder = Path(text)
    if not folder.is_dir():
        raise argparse.ArgumentTypeError(f"{text} is not a directory")
    return folder


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scalerqec.certify", description="Machine-checked logical error rates."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    prove = commands.add_parser(
        "prove", help="prove a bound on the logical error rate of a decoder"
    )
    prove.add_argument("circuit", type=Path, help="a noisy Stim circuit")
    prove.add_argument(
        "--decoder",
        choices=[*NAMES, "lightest", *_PROGRAMS],
        help="by default PyMatching, and BP+OSD with the guard for quantum LDPC codes; the programs have a proved running time",
    )
    prove.add_argument(
        "--route",
        default="auto",
        choices=["auto", "exact", "chain", "fewest", "cluster", "strata", "sampled"],
    )
    prove.add_argument(
        "--tolerance", type=int, default=0, help="allowed excess over the minimum weight"
    )
    prove.add_argument(
        "--guard", action="store_true", help="replace answers outside the contract by better ones"
    )
    prove.add_argument(
        "--resolution",
        type=float,
        help="chain route: more steps for the weights give a better bound",
    )
    prove.add_argument(
        "--states",
        type=int,
        default=20_000,
        help="cluster route: a larger search gives a better bound",
    )
    prove.add_argument(
        "--confidence", default="0.999", help="strata and sampled route: how sure the limit is"
    )
    prove.add_argument("--shots", type=int, help="how often to run the decoder")
    prove.add_argument("--seed", type=int)
    prove.add_argument(
        "--weights-from",
        type=Path,
        metavar="CIRCUIT",
        help="make the decoder for the noise of this circuit",
    )
    prove.add_argument("--directory", type=Path, help="where to put the proof")
    prove.add_argument(
        "--second-kernel",
        action="store_true",
        help="also check the proof with an independent kernel",
    )

    weaker = commands.add_parser(
        "weaker", help="carry a proved bound over to the same circuit with weaker noise"
    )
    weaker.add_argument("directory", type=_folder, help="the directory of the proved bound")
    weaker.add_argument(
        "circuit",
        type=Path,
        help="the same operations; no fault may be more likely than in the first circuit",
    )
    weaker.add_argument("--second-kernel", action="store_true")

    strata = commands.add_parser(
        "strata",
        help="sample a decoder only where a proved bound leaves the possibility of failures",
    )
    strata.add_argument("directory", type=_folder, help="the directory of the proved bound")
    strata.add_argument(
        "circuit",
        type=Path,
        nargs="?",
        help="the same operations with weaker or stronger noise; by default the first circuit",
    )
    strata.add_argument(
        "--decoder",
        choices=[*NAMES, "lightest"],
        help="by default PyMatching, and BP+OSD for quantum LDPC codes",
    )
    strata.add_argument("--shots", type=int, default=100_000, help="how often to run the decoder")
    strata.add_argument("--confidence", default="0.999", help="how sure the limit is")
    strata.add_argument(
        "--guard",
        action=argparse.BooleanOptionalAction,
        help="replace answers outside the contract by better ones; by default only for quantum LDPC codes",
    )
    strata.add_argument("--seed", type=int)
    strata.add_argument("--second-kernel", action="store_true")

    draw = commands.add_parser(
        "draw",
        help="find limits from both sides, from draws of a proved bound of the chain or the cluster route",
    )
    draw.add_argument("directory", type=_folder, help="the directory of the proved bound")
    draw.add_argument("--draws", type=int, default=10_000, help="more draws give closer limits")
    draw.add_argument("--confidence", default="0.999", help="how sure the limits are")
    draw.add_argument("--seed", type=int)
    draw.add_argument(
        "--circuit", type=Path, help="find the rate of this circuit, the same one with weaker noise"
    )
    draw.add_argument(
        "--decoder",
        help="count the accepted draws on which this decoder is wrong, for limits of its own",
    )
    draw.add_argument(
        "--specification",
        choices=["least", "first", "none"],
        default="least",
        help="cluster route: the decoder with the fewest symptoms that gets close limits",
    )
    draw.add_argument("--second-kernel", action="store_true")

    check = commands.add_parser(
        "check",
        help="measure the logical error rate by sampling, and compare it with the proved ends",
    )
    check.add_argument("directory", type=_folder, help="the directory of the proved bound")
    check.add_argument(
        "--decoder", choices=[*NAMES, "lightest"], help="by default the one of the certificate"
    )
    check.add_argument(
        "--guard",
        action=argparse.BooleanOptionalAction,
        help="replace answers outside the contract by better ones; by default only for quantum LDPC codes",
    )
    check.add_argument("--seconds", type=float, default=60, help="the time for all methods")
    check.add_argument("--seed", type=int, default=0)
    check.add_argument("--workers", type=int, default=1, help="how many processes")

    task = commands.add_parser("task", help="write a claim for a person or an AI agent to prove")
    task.add_argument("circuit", type=Path)
    task.add_argument("--bound", type=Fraction, required=True, help="for instance 3/1000 or 0.003")
    task.add_argument(
        "--decoder",
        default="matching",
        help="matching, most-likely, pymatching, or a Lean predicate 'fun D => ...'",
    )
    task.add_argument("--tolerance", type=int, default=0)
    task.add_argument("--directory", type=Path, required=True)

    build = commands.add_parser(
        "compile", help="compile one file of a proof and print Lean's messages"
    )
    build.add_argument("directory", type=_folder)
    build.add_argument("module")
    build.add_argument("--timeout", type=float, default=600)

    marks = commands.add_parser(
        "fingerprint",
        help="print the SHA-256 of a circuit and of its graphs, to compare with those in a certificate",
    )
    marks.add_argument("circuit", type=Path)

    export = commands.add_parser(
        "export", help="compile a proof, which runs its author's code, and write it as plain text"
    )
    export.add_argument("directory", type=_folder)
    export.add_argument("text", type=Path, help="the file to write")

    verify = commands.add_parser(
        "verify", help="judge the proof in a directory that `task` has written"
    )
    verify.add_argument("directory", type=_folder)
    verify.add_argument(
        "--claim",
        type=_folder,
        metavar="DIRECTORY",
        help="your own copy of the task, if the author had the other",
    )
    verify.add_argument(
        "--text",
        type=Path,
        help="judge this output of `export`, and run nothing from the directory",
    )
    verify.add_argument("--second-kernel", action="store_true")
    return parser


def main(arguments: list[str] | None = None) -> int:
    """Run one command. Returns the exit code."""
    args = _parser().parse_args(arguments)
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf8")  # the messages of Lean are full of symbols
    try:
        if args.command == "prove":
            decoder = _PROGRAMS[args.decoder]() if args.decoder in _PROGRAMS else args.decoder
            options = "route tolerance guard resolution states confidence shots seed directory second_kernel"
            keys = {k: getattr(args, k) for k in options.split()}
            if args.weights_from:
                keys["weights_from"] = stim.Circuit.from_file(args.weights_from)
            print(certify(stim.Circuit.from_file(args.circuit), decoder, **keys))
        elif args.command == "weaker":
            other = stim.Circuit.from_file(args.circuit)
            print(Certificate.load(args.directory).weaker(other, second_kernel=args.second_kernel))
        elif args.command == "strata":
            keys = {
                k: getattr(args, k)
                for k in ["decoder", "shots", "confidence", "guard", "seed", "second_kernel"]
            }
            other = stim.Circuit.from_file(args.circuit) if args.circuit else None
            print(Certificate.load(args.directory).stratified(other, **keys))
        elif args.command == "draw":
            keys = {
                "circuit": stim.Circuit.from_file(args.circuit) if args.circuit else None,
                "decoder": args.decoder,
            }
            base = Certificate.load(args.directory)
            if base.route == "cluster":
                keys["specification"] = None if args.specification == "none" else args.specification
            print(
                base.drawn(
                    args.draws, args.confidence, args.seed, **keys, second_kernel=args.second_kernel
                )
            )
        elif args.command == "check":
            keys = {k: getattr(args, k) for k in ["guard", "seconds", "seed", "workers"]}
            print(Certificate.load(args.directory).cross_check(args.decoder, **keys))
        elif args.command == "task":
            made = Task(
                stim.Circuit.from_file(args.circuit), args.bound, args.decoder, args.tolerance
            )
            print(f"wrote {made.prepare(args.directory)}: see TASK.md there")
        elif args.command == "compile":
            result = lean.compile_file(args.directory, args.module, timeout=args.timeout)
            print(
                "\n".join(
                    [*result.messages, f"{args.module}.lean compiles, {result.seconds:.0f} s"]
                )
            )
        elif args.command == "fingerprint":
            for what, mark in fingerprints(stim.Circuit.from_file(args.circuit)).items():
                print(f"{what}: {mark}")
        elif args.command == "export":
            Task.load(args.directory).export(args.directory, args.text)
            print(f"wrote {args.text}")
        else:
            claim = Task.load(args.claim or args.directory)
            print(f"claim: {claim}")
            if args.text:
                verdict = claim.judge(args.text, second_kernel=args.second_kernel)
            else:
                verdict = claim.verify(args.directory, second_kernel=args.second_kernel)
            print(verdict)
            return 0 if verdict.accepted else 1
    except Contradiction as e:
        print(e, file=sys.stderr)
        return 1
    except (Unsupported, ContractBroken, lean.LeanError) as e:
        print(f"{type(e).__name__}: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
