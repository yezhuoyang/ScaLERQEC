"""Are the numbers of `LinearNoiseModel` right, do its intervals hold, and what do they cost?

    python -m benchmark.general_noise_validation --quick          every part in small, 20 seconds
    python -m benchmark.general_noise_validation PART [PART ...]  between 10 seconds (families, circuits) and 7 minutes (stored)
    python -m benchmark.general_noise_validation larger --only "color|SI1000"      only the rows with these words

    families   seven kinds of Pauli noise on seven small codes, against exact answers
    circuits   SD6, SI1000 and EM3 on complete circuits, against exact answers
    larger     circuits for which there is no exact answer, against Stim's sampler with the same decoder
    rare       small rates, against the ladder of scalerqec.rare with the same decoder
    stored     the circuits in stimprograms with a decoder that corrects nothing, against exact answers
    seeds      many runs with different seeds: how often do the intervals contain the exact answer?
    profiles   the same for `sample_profile`, with its standard errors and its `reliable`
    cost       decoder calls and seconds for an error of 10 %, against plain Monte Carlo

The exact answers come from Pauli algebra and from Stim's error model
(benchmark/general_noise_oracles.py), never from the code that is tested. Of the other references
only the ladder shares a part with it: what every fault flips. The tables are explained in
docs/general_noise_validation.md.
"""

import argparse
import functools
import math
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pymatching
import stim

from benchmark.general_noise_oracles import (
    FAMILIES,
    SPECS,
    LookupDecoder,
    circuit_at,
    exact_joint,
    output_distribution,
)
from benchmark.large_code_cases import circuit_noise, make_circuit
from scalerqec import EM3NoiseModel, SD6NoiseModel, SI1000NoiseModel
from scalerqec.decoding import Decoder, bposd
from scalerqec.QEC import ShorCode, steaneCode
from scalerqec.rare import Experiment
from scalerqec.rare.ladder import ladder
from scalerqec.Stratified import LinearNoiseModel

generated = stim.Circuit.generated
only = ""  # a regular expression: the rows that are wanted


# Circuits without noise


def stabilizer_code(make, rounds):
    code = make()
    code.scheme, code.rounds = "Standard", rounds
    code.construct_circuit()
    return code.stimcirc


def repetition_by_pairs(distance, rounds):
    """A repetition code whose checks are measured as pairs: EM3 has no two-qubit gates."""
    lines = ["R " + " ".join(map(str, range(distance)))]
    for r in range(rounds + 1):
        order = [*range(0, distance - 1, 2), *range(1, distance - 1, 2)]
        if r < rounds:
            for first in 0, 1:
                lines += [
                    "TICK",
                    "MZZ " + " ".join(f"{q} {q + 1}" for q in range(first, distance - 1, 2)),
                ]
            now = [[k + 1 - distance] for k in range(distance - 1)]
        else:  # the same parities, from the data qubits
            lines += ["TICK", "M " + " ".join(map(str, range(distance)))]
            now = [[q - distance, q + 1 - distance] for q in order]
        # measurements since the checks were measured before
        size = distance - 1 if r < rounds else distance
        for k, records in enumerate(now):
            lines.append(
                "DETECTOR "
                + " ".join(f"rec[{i}]" for i in records + [k + 1 - distance - size] * (r > 0))
            )
    return stim.Circuit("\n".join([*lines, "OBSERVABLE_INCLUDE(0) rec[-1]"]))


def bacon_shor_by_pairs(rounds):
    """The [[9,1,3]] Bacon-Shor code on a 3 x 3 grid.

    XX of vertical and ZZ of horizontal neighbours are measured; the product of three results is a
    stabilizer.
    """
    lines = ["R 0 1 2 3 4 5 6 7 8"]
    for r in range(rounds):
        for pairs in "MXX 0 3 1 4 2 5", "MXX 3 6 4 7 5 8", "MZZ 0 1 3 4 6 7", "MZZ 1 2 4 5 7 8":
            lines += ["TICK", pairs]
        for first in range(0, 12, 3):
            if r or first >= 6:  # in the first round the X stabilizers are random
                records = [
                    i - 12 * before
                    for before in range(1, 2 + (r > 0))
                    for i in range(first, first + 3)
                ]
                lines.append("DETECTOR " + " ".join(f"rec[{i}]" for i in records))
    lines += ["TICK", "M 0 1 2 3 4 5 6 7 8"]
    for c in 0, 1:
        records = [3 * row + column - 9 for row in range(3) for column in (c, c + 1)] + [
            6 + 3 * c + i - 21 for i in range(3)
        ]
        lines.append("DETECTOR " + " ".join(f"rec[{i}]" for i in records))
    return stim.Circuit("\n".join([*lines, "OBSERVABLE_INCLUDE(0) rec[-9] rec[-6] rec[-3]"]))


SMALL = {  # at most 17 detectors and observables
    "repetition code, d = 5, 2 rounds": generated("repetition_code:memory", distance=5, rounds=2),
    "surface code, d = 3, 2 rounds": generated(
        "surface_code:rotated_memory_z", distance=3, rounds=2
    ),
    "color code, d = 3, 3 rounds": generated("color_code:memory_xyz", distance=3, rounds=3),
    "Steane code, 2 rounds": stabilizer_code(steaneCode, 2),
    "Shor code, 1 round": stabilizer_code(ShorCode, 1),
}
BY_PAIRS = {
    "repetition code, d = 5, 3 rounds": repetition_by_pairs(5, 3),
    "[[9,1,3]] Bacon-Shor code, 3 rounds": bacon_shor_by_pairs(3),
}


# References


def matching(circuit):
    return pymatching.Matching.from_detector_error_model(
        circuit.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True)
    )


def small_decoder(name, circuit):
    """Matching, or, for codes that matching cannot decode, the more likely logical outcome for
    every syndrome.
    """
    return (
        matching(circuit)
        if name.startswith(("repetition", "surface"))
        else LookupDecoder(output_distribution(circuit)[None])
    )


def exact_rate(circuit, decoder):
    """The logical error rate of a small circuit: decode every syndrome once, and add up the
    probabilities of all errors.
    """
    n, k = circuit.num_detectors, circuit.num_observables
    syndromes = np.arange(1 << n)
    predicted = np.asarray(
        decoder.decode_batch((syndromes[:, None] >> np.arange(n) & 1).astype(bool))
    )
    wrong = np.ones((1 << k, 1 << n), bool)
    wrong[predicted.astype(int) @ (1 << np.arange(k)), syndromes] = False
    return float(output_distribution(circuit)[wrong.ravel()].sum())


def monte_carlo(circuit, decoder, shots, seed):
    """Failures in this many shots of Stim, and the CPU time."""
    sampler, failures, start = circuit.compile_detector_sampler(seed=seed), 0, time.process_time()
    for first in range(0, shots, 50_000):
        failures += int(
            decoder.failures(
                *sampler.sample(
                    min(50_000, shots - first), separate_observables=True, bit_packed=True
                )
            ).sum()
        )
    return failures, time.process_time() - start


# Tables


def table(*names):
    print("\n| " + " | ".join(names) + " |\n|" + "---|" * len(names), flush=True)


def row(*cells):
    print("| " + " | ".join(map(str, cells)) + " |", flush=True)


def wanted(*names):
    return re.search(only, ", ".join(map(str, names)))


def difference(estimate, truth):
    """(estimate - exact) / exact and its standard error, if it has one: rates that needed no
    samples have none.
    """
    percent = 100 / truth
    return (
        f"{percent * (estimate.ler - truth):+.2g}"
        + (f" ± {percent * estimate.standard_error:.2g}" if estimate.standard_error > 0 else "")
        + " %"
    )


def deviations(estimates, truth):
    """z = (estimate - exact) / (standard error), for the rates that needed samples."""
    return [
        (e.ler - t) / e.standard_error for e, t in zip(estimates, truth) if e.standard_error > 0
    ]


def spread(runs):
    """Mean and standard deviation of z, which should be 0 and 1.

    Every run gives a list of them, from the same samples.
    """
    runs = [z for z in runs if z]
    if len(runs) < 2:
        return "-", "-"
    means = [np.mean(z) for z in runs]
    return (
        f"{np.mean(means):+.2f} ± {np.std(means, ddof=1) / math.sqrt(len(means)):.2f}",
        f"{np.std(np.concatenate(runs), ddof=1):.2f}",
    )


def inside(estimates, truth):
    # When all histories have been judged, the interval is as narrow as rounding errors, those of
    # the exact rate included.
    return [e.lower * (1 - 1e-9) <= t <= e.upper * (1 + 1e-9) for e, t in zip(estimates, truth)]


def label(noise):
    return noise if isinstance(noise, str) else noise.__name__.removesuffix("NoiseModel")


def families(quick):
    codes = (
        ["five_qubit", "repetition_5"]
        if quick
        else [*SPECS, "repetition_3", "repetition_5", "repetition_7"]
    )
    reference, everywhere, high = 0.05, [1e-4, 1e-3, 0.01, 0.05, 0.15], [0.01, 0.05, 0.15]
    table(
        "noise",
        "exact rate inside the interval",
        "rates for which all histories were judged",
        "their largest relative error",
        "rates with a standard error",
    )
    z = []
    for family in filter(wanted, FAMILIES):
        errors, contained, sampled = [], [], 0
        for name in codes:
            exact = {p: exact_joint(name, family, p) for p in everywhere}
            decoder = LookupDecoder(exact[reference])
            truth = {p: float(decoder.failure_mass(joint).sum()) for p, joint in exact.items()}
            model = LinearNoiseModel(circuit_at(name, family, reference), reference)
            for ps, options in (
                (everywhere, {"exact_budget": 100_000}),
                (high, {"exact_budget": 100, "max_shots": 20_000}),
            ):
                run = model.sample_until_accuracy(decoder, ps, max_seconds=None, seed=1, **options)
                true = [truth[p] for p in ps]
                errors += [
                    abs(e.ler / t - 1) for e, t in zip(run.estimates, true) if e.standard_error == 0
                ]
                z.append(deviations(run.estimates, true))
                sampled += len(z[-1])
                contained += inside(run.estimates, true)
        row(
            family,
            f"{sum(contained)} of {len(contained)}",
            len(errors),
            f"{max(errors, default=0):.0e}",
            sampled,
        )
    print(f"\nrates with a standard error: mean of z {', deviation '.join(spread(z))}")


def circuits(quick):
    ps, reference = [1e-4, 1e-3, 0.01], 0.01
    table(
        "circuit",
        "noise",
        *(f"exact rate at p = {p:g}, difference of the estimate" for p in ps),
        "random shots",
        "exact rate inside the interval",
    )
    z = []
    cases = [
        (name, ideal, noise)
        for name, ideal in SMALL.items()
        for noise in (SD6NoiseModel, SI1000NoiseModel)
    ]
    cases += [(name, ideal, EM3NoiseModel) for name, ideal in BY_PAIRS.items()]
    for name, ideal, noise in cases[:1] + cases[-1:] if quick else cases:
        if not wanted(name, label(noise)):
            continue
        raw = small_decoder(name, noise(reference).apply(ideal))
        truth = [exact_rate(noise(p).apply(ideal), raw) for p in ps]
        # its probabilities are not proportional to p: one model for every p
        if noise is EM3NoiseModel:
            runs = [
                LinearNoiseModel(noise(p).apply(ideal), p).sample_until_accuracy(
                    raw, [p], max_seconds=None, seed=2
                )
                for p in ps
            ]
        else:
            runs = [
                LinearNoiseModel(noise(reference).apply(ideal), reference).sample_until_accuracy(
                    raw, ps, max_seconds=None, seed=2
                )
            ]
        estimates = [e for run in runs for e in run.estimates]
        z += [
            deviations(run.estimates, truth if len(runs) == 1 else [t])
            for run, t in zip(runs, truth)
        ]
        cells = [f"{t:.4e}, {difference(e, t)}" for t, e in zip(truth, estimates)]
        row(
            name,
            label(noise),
            *cells,
            f"{sum(run.shots for run in runs):,}",
            f"{sum(inside(estimates, truth))} of {len(ps)}",
        )
    print(f"\nrates with a standard error: mean of z {', deviation '.join(spread(z))}")


def larger(quick):
    repetition, surface, color, pairs, product = (
        "repetition code",
        "surface code",
        "color code",
        "repetition code by pairs",
        "[[58,16,3]] hypergraph product code",
    )
    tasks = {
        repetition: "repetition_code:memory",
        surface: "surface_code:rotated_memory_z",
        color: "color_code:memory_xyz",
    }
    channels = {
        "biased pairs": "biased_pauli",
        "E / ELSE": "correlated_else",
        "mixed depolarizing": "nonuniform_depolarizing",
    }
    osd = functools.partial(bposd, max_bp_iters=20, osd_method="osd0", osd_order=0)
    cases = [  # distance = rounds; p; shots of Stim, and at most as many here
        (repetition, 9, SI1000NoiseModel, None, 0.02, 100_000),
        (pairs, 7, EM3NoiseModel, None, 0.03, 100_000),
        (surface, 5, SD6NoiseModel, None, 0.003, 300_000),
        (surface, 5, SD6NoiseModel, None, 0.01, 200_000),
        (surface, 5, "biased pairs", None, 0.005, 200_000),
        (surface, 5, "E / ELSE", None, 0.005, 200_000),
        (surface, 7, SI1000NoiseModel, None, 0.005, 100_000),
        (surface, 9, SI1000NoiseModel, None, 0.005, 100_000),
        (color, 5, SD6NoiseModel, osd, 0.005, 6_000),
        (product, 3, "mixed depolarizing", osd, 0.01, 20_000),
    ]
    table(
        "circuit",
        "noise",
        "p",
        "Stim's rate",
        "difference of the estimate",
        "z",
        "shots, each",
        "all histories judged up to this number of faults",
    )
    z = []
    for name, d, noise, decode, p, shots in cases[:2] if quick else cases:
        if not wanted(f"{name}, d = {d}", label(noise), p):
            continue
        shots = shots // 10 if quick else shots
        if name is product:  # noise on the data qubits, perfect measurements
            circuit = make_circuit({"family": "hgp", "n": 58, "noise": channels[noise]}, p)
        else:
            ideal = (
                repetition_by_pairs(d, d)
                if name is pairs
                else generated(tasks[name], distance=d, rounds=d)
            )
            circuit = (
                circuit_noise(ideal, p, channels[noise])
                if noise in channels
                else noise(p).apply(ideal)
            )
        decoder = Decoder(circuit, decode)
        run = LinearNoiseModel(circuit, p).sample_until_accuracy(
            decoder,
            [p],
            relative_error=1e-3,
            max_shots=shots,
            max_seconds=None,
            exact_budget=20_000,
            seed=3,
        )
        rate = monte_carlo(circuit, decoder, shots, seed=4)[0] / shots
        e, error = run.estimates[0], math.sqrt(rate * (1 - rate) / shots)
        z.append([(e.ler - rate) / math.hypot(error, e.standard_error)])
        row(
            name if name is product else f"{name}, d = {d}",
            label(noise),
            f"{p:g}",
            f"{rate:.3e} ± {100 * error / rate:.2g} %",
            difference(e, rate),
            f"{z[-1][0]:+.2f}",
            f"{shots:,}",
            run.exact_faults,
        )
    print(f"\nmean of z {', deviation '.join(spread(z))}")


def rare(quick):
    """The ladder draws lists of errors by a Markov chain and compares neighbouring numbers of
    errors. With the program that is tested it shares only what every fault flips, and the decoder.
    """
    table(
        "surface code",
        "p",
        "rate by the ladder",
        "difference of the estimate",
        "z",
        "random shots",
        "all histories judged up to this number of faults",
    )
    for d, noise, ps, shots, precision in [
        (5, SD6NoiseModel, [1e-4, 3e-4], 3_000_000, 0.01),
        (5, SI1000NoiseModel, [1e-4, 3e-4], 3_000_000, 0.01),
        (7, SI1000NoiseModel, [1e-3], 3_000_000, 0.02),
    ]:
        d, shots, precision = (3, 10_000, 0.05) if quick else (d, shots, precision)
        if not wanted(f"d = {d}", label(noise)):
            continue
        ideal = generated("surface_code:rotated_memory_z", distance=d, rounds=d)
        circuits = [noise(p).apply(ideal) for p in ps]
        decoder = Decoder(circuits[0])
        run = LinearNoiseModel(circuits[0], ps[0]).sample_until_accuracy(
            decoder, ps, relative_error=1e-3, max_shots=shots, max_seconds=None, seed=6
        )
        for circuit, e in zip(circuits, run.estimates):
            other = ladder(Experiment(circuit, decoder), rel_err=precision, seed=7)
            z = (e.ler - other.ler) / math.hypot(other.std_err, e.standard_error)
            rate = f"{other.ler:.3e} ± {100 * other.std_err / other.ler:.2g} %"
            row(
                f"d = {d}, {label(noise)}",
                f"{e.p:g}",
                rate,
                difference(e, other.ler),
                f"{z:+.2f}",
                f"{run.shots:,}",
                run.exact_faults,
            )
        if quick:
            return


def stored(quick):
    """Without corrections the observable is wrong if an odd number of the errors that flip it
    happen. Stim's error model lists them, with their probabilities. (Each file has one observable.)
    """
    folder, ps, most = (
        Path(__file__).parents[1] / "stimprograms",
        [1e-4, 1e-3],
        1_500 if quick else 100_000,
    )
    # any noise will do here
    warnings.filterwarnings("ignore", ".*several operations between two TICKs")
    table(
        "circuits",
        "number",
        "noise locations",
        "exact rate inside the interval",
        "mean of z",
        "deviation of z",
        "largest relative error",
    )
    for family in ("repetition", "surface", "square", "hexagon", "color", "toric", "ldpc"):
        sizes, held, z, errors = [], [], [], []
        for file in (
            sorted((folder / family).iterdir(), key=lambda file: file.stat().st_size)
            if wanted(family)
            else []
        ):
            circuits = [
                SI1000NoiseModel(p).apply(stim.Circuit.from_file(str(file)).without_noise())
                for p in ps
            ]
            model = LinearNoiseModel(circuits[-1], ps[-1], compile_responses=False)
            if len(model._factors) > most:
                break
            truth = []
            for circuit in circuits:
                faults = [
                    e for e in circuit.detector_error_model().flattened() if e.type == "error"
                ]
                flips = [
                    e.args_copy()[0]
                    for e in faults
                    if e.targets_copy()[-1].is_logical_observable_id()
                ]
                truth.append(-math.expm1(np.log1p(-2 * np.array(flips)).sum()) / 2)
            nothing = np.zeros(model.num_observables, bool)
            run = model.sample_until_accuracy(
                lambda detectors: np.tile(nothing, (len(detectors), 1)),
                ps,
                max_seconds=None,
                seed=8,
            )
            sizes.append(len(model._factors))
            held += inside(run.estimates, truth)
            z.append(deviations(run.estimates, truth))
            errors += [abs(e.ler / t - 1) for e, t in zip(run.estimates, truth)]
        if sizes:
            row(
                family,
                len(sizes),
                f"{sizes[0]:,} to {sizes[-1]:,}",
                f"{sum(held)} of {len(held)}",
                *spread(z),
                f"{100 * max(errors):.1f} %",
            )


def cases_with_answers(quick, number=3):
    """For the parts with many seeds: name, model, decoder, calls of the decoder that suffice for
    all single faults but not for all pairs, probabilities (so many), exact rates.
    """
    for name, family in [
        ("five_qubit", "correlated_else"),
        ("steane", "heralded_pauli"),
        ("surface", "nonuniform_single"),
    ]:
        decoder, ps = (
            LookupDecoder(exact_joint(name, family, 0.05)),
            np.geomspace(0.05, 0.3, number),
        )
        truth = [float(decoder.failure_mass(exact_joint(name, family, p)).sum()) for p in ps]
        yield (
            f"{name}, {family}",
            LinearNoiseModel(circuit_at(name, family, 0.05), 0.05),
            decoder,
            100,
            ps,
            truth,
        )
        if quick:
            return
    for name, noise in [
        ("surface code, d = 3, 2 rounds", SI1000NoiseModel),
        ("color code, d = 3, 3 rounds", SD6NoiseModel),
        ("Steane code, 2 rounds", SI1000NoiseModel),
    ]:
        circuit, ps = noise(0.01).apply(SMALL[name]), np.geomspace(1e-3, 0.01, number)
        raw = small_decoder(name, circuit)
        yield (
            f"{name}, {label(noise)}",
            LinearNoiseModel(circuit, 0.01),
            raw,
            2000,
            ps,
            [exact_rate(noise(p).apply(SMALL[name]), raw) for p in ps],
        )


def seeds(quick, count=50):
    count = 4 if quick else count
    ends = [  # confidence, relative error, number of p, limits, how the runs end
        (0.99, 0.2, 3, {}, "accuracy of 20 %"),
        (0.5, 0.2, 3, {}, "accuracy of 20 %"),
        (0.5, 0.2, 30, {}, "accuracy of 20 %"),
        (0.5, 1e-3, 3, {"max_shots": 1000}, "1,000 shots"),
        (0.5, 1e-3, 3, {"max_shots": 100_000, "max_seconds": 0.05}, "0.05 s"),
    ]
    table(
        "confidence",
        "values of p",
        "end",
        "runs",
        "all intervals hold",
        "accuracy reached",
        "of these: error above the target",
        "mean of z",
        "deviation of z",
        "shots (median)",
    )
    for confidence, relative_error, number, limits, end in ends:
        if not wanted(f"{100 * confidence:g} %", f"{number} p", end):
            continue
        held, wrong, met, z, shots = 0, 0, 0, [], []
        for _, model, decoder, budget, ps, truth in cases_with_answers(quick, number):
            for seed in range(count):
                run = model.sample_until_accuracy(
                    decoder,
                    ps,
                    relative_error=relative_error,
                    confidence=confidence,
                    exact_budget=budget,
                    seed=seed,
                    **limits,
                )
                held += all(inside(run.estimates, truth))
                met += run.converged
                wrong += run.converged and any(
                    abs(e.ler - t) > relative_error * t for e, t in zip(run.estimates, truth)
                )
                z.append(deviations(run.estimates, truth))
                shots.append(run.shots)
        row(
            f"{100 * confidence:g} %",
            number,
            end,
            len(shots),
            held,
            met,
            wrong,
            *spread(z),
            f"{int(np.median(shots)):,}",
        )


def profiles(quick, count=100):
    count = 10 if quick else count
    table(
        "circuit",
        "p / reference",
        "exact rate",
        "reliable",
        "of these: mean of z",
        "deviation of z",
        "within 1.96 standard errors",
        "95 % bounds hold",
        "exact / estimate of the others, largest",
    )
    for name, model, decoder, budget, ps, truth in cases_with_answers(quick):
        if not wanted(name):
            continue
        runs = [
            model.sample_profile(
                decoder, shots_per_weight=1000, max_weight=15, exact_budget=budget, seed=seed
            )
            for seed in range(count)
        ]
        for p, t in zip(ps, truth):
            estimates = [run.evaluate(p) for run in runs]
            good, others = (
                [e for e in estimates if e.reliable],
                [t / e.ler if e.ler else math.inf for e in estimates if not e.reliable],
            )
            z, held = (
                [deviations([e], [t]) for e in good],
                [b.lower <= t <= b.upper for b in (run.confidence_bounds(p) for run in runs)],
            )
            row(
                name,
                f"{p / model.reference_p:.3g}",
                f"{t:.3e}",
                f"{len(good)} of {count}",
                *spread(z),
                f"{np.mean(np.abs(z) < 1.96):.2f}" if z else "-",
                f"{np.mean(held):.2f}",
                f"{max(others):.2f}" if others else "-",
            )


def cost(quick):
    """The price of an error of 10 % with 99 % confidence, for one p or for many in one run.

    Monte Carlo: a normal interval for every p, with the right numbers of shots known beforehand.
    The decoder is made for the smallest p.
    """
    table(
        "surface code, SI1000",
        "p",
        "logical error rate",
        "all histories judged up to this number of faults",
        "random shots",
        "decoder calls",
        "CPU seconds",
        "Monte Carlo: shots",
        "CPU seconds",
    )
    every = [0.01], [1e-3], [1e-4], [1e-5]
    grids = [
        (3, [*every, np.geomspace(1e-4, 0.01, 21)], 5_000_000),
        (5, [*every, np.geomspace(1e-3, 0.01, 11)], 5_000_000),
        (7, every[:2], 1_000_000),
    ]
    for d, runs, limit in [(3, every[:2], 100_000)] if quick else grids:
        ideal = generated("surface_code:rotated_memory_z", distance=d, rounds=d)
        for ps in runs:
            name = (
                f"{ps[0]:g}" if len(ps) == 1 else f"{len(ps)} values from {ps[0]:g} to {ps[-1]:g}"
            )
            if not wanted(f"d = {d}", name):
                continue
            circuit = SI1000NoiseModel(ps[0]).apply(ideal)
            decoder = Decoder(circuit)
            start = time.process_time()
            run = LinearNoiseModel(circuit, ps[0]).sample_until_accuracy(
                decoder,
                ps,
                relative_error=0.2 if quick else 0.1,
                max_shots=limit,
                max_seconds=None,
                seed=5,
            )
            seconds, calls, e = time.process_time() - start, decoder.decoded, run.estimates[0]
            shots, spent = 0.0, 0.0
            for estimate in run.estimates:
                need = (2.576 / run.relative_error) ** 2 * (1 - estimate.ler) / estimate.ler
                noisy, tried, used = SI1000NoiseModel(estimate.p).apply(ideal), 0, 0.0
                while used < (0.05 if quick else 1.0) / len(ps):  # long enough for the clock
                    tried, used = (
                        tried + 50_000,
                        used + monte_carlo(noisy, decoder, 50_000, tried)[1],
                    )
                shots, spent = shots + need, spent + need * used / tried
            rate = (
                f"{e.ler:.3e} [{e.lower:.3e}, {e.upper:.3e}]"
                if len(ps) == 1
                else f"{run.estimates[0].ler:.2e} to {run.estimates[-1].ler:.2e}"
            )
            row(
                f"d = {d}",
                name,
                rate + ("" if run.converged else f", {run.status}"),
                run.exact_faults,
                f"{run.shots:,}",
                f"{calls:,}",
                f"{seconds:.1f}",
                f"{shots:.1e}",
                f"{spent:.1e}",
            )


PARTS = {f.__name__: f for f in (families, circuits, larger, rare, stored, seeds, profiles, cost)}


def main(arguments=None):
    global only
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("parts", nargs="*", metavar="PART")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--only", metavar="REGEX", default="")
    args = parser.parse_args(arguments)
    only = args.only
    if set(args.parts) - set(PARTS) or not (args.parts or args.quick):
        parser.error(f"name a part ({', '.join(PARTS)}), or use --quick")
    for name in args.parts or PARTS:
        start = time.process_time()
        print(f"\n## {name}")
        PARTS[name](args.quick)
        print(f"\n{time.process_time() - start:.0f} s of CPU time")


if __name__ == "__main__":
    main()
