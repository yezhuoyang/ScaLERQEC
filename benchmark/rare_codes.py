"""The same logical error rate by several methods, for codes that people use: the tables "Codes of
realistic size" in docs/rare_events.md.

usage: python benchmark/rare_codes.py CASE [CASE ...] [--seconds 60] [--methods ladder,min_weight]
       [--scales 1,0.1] [--seed 0] [--workers 1] a case is surface:D:P (rotated surface code from
       Stim's generator, memory Z, D rounds, uniform noise) or a cell "CODE, NOISE, P" of scale.py,
       for example "[[72,12,6]], SI1000, 0.001". `python benchmark/scale.py --list` shows them all.
       The seconds are for all methods together.
"""

from __future__ import annotations

import argparse

import stim
from scale import cell_experiment

from scalerqec.auto import experiment
from scalerqec.rare import Estimate, Experiment, cross_check
from scalerqec.rare.cross_check import Report

METHODS = ["ladder", "min_weight", "splitting", "stratified", "importance", "monte_carlo"]


def open_case(case: str, workers: int) -> Experiment:
    if not case.startswith("surface:"):
        return cell_experiment(case, workers)
    distance, p = int(case.split(":")[1]), float(case.split(":")[2])
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=distance,
        rounds=distance,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )
    return experiment(circuit, workers=workers)


def rows(case: str, report: Report) -> tuple[list[str], list[str]]:
    """Lines of the two tables: the results, and how many seconds every method would need for a
    standard error of 5 %.
    """

    def at(name: str, scale: float) -> Estimate | None:
        try:
            result = report.estimates[name].at(scale)
        except (KeyError, ValueError):  # no result, or none at this scale
            return None
        return result if 0 < result.rel_err < 1 else None

    values, seconds = [], []
    for scale in report.scales:
        found = [at(name, scale) for name in METHODS]
        begin = f"| {case}" + (f", {scale:g} of the noise" if scale != 1 else "") + " | "
        values.append(
            begin
            + " | ".join(f"{e.ler:.3e} ± {100 * e.rel_err:.1f} %" if e else "" for e in found)
            + " |"
        )
        needed = [
            report.estimates[name].seconds * (e.rel_err / 0.05) ** 2 if e else 0
            for name, e in zip(METHODS, found)
        ]
        seconds.append(
            begin
            + " | ".join(
                ""
                if not x
                else "< 0.1"
                if x < 0.1
                else f"{x:.2g}"
                if x < 100
                else f"{round(x, -1):,.0f}"
                for x in needed
            )
            + " |"
        )
    return values, seconds


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("cases", nargs="+", metavar="CASE")
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--methods", type=lambda names: names.split(","))
    parser.add_argument(
        "--scales", type=lambda scales: [float(s) for s in scales.split(",")], default=[1.0]
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    values, seconds = [], []
    for case in args.cases:
        with open_case(case, args.workers) as e:
            print(
                f"== {case}: {e.model.num_detectors} detectors, {len(e.rates)} faults that "
                f"matter, {e.total_rate:.3g} of them per shot, {e.decoder.name}",
                flush=True,
            )
            report = cross_check(e, args.methods, args.seconds, args.seed, scales=args.scales)
        print(report, flush=True)
        for table, more in zip((values, seconds), rows(case, report)):
            table += more
    head = "| Circuit | " + " | ".join(METHODS) + " |\n|" + "---|" * (len(METHODS) + 1)
    print(f"\nLER and its standard error\n\n{head}", *values, sep="\n")
    print(f"\nSeconds for a standard error of 5 %\n\n{head}", *seconds, sep="\n")
