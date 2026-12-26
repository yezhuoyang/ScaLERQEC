"""Gate-dependent noise: p/5 after one-qubit gates, p after two-qubit gates, 5p for measurements.

    python -m examples.gate_scaled_noise --output myresults                         a circuit with three qubits
    python -m examples.gate_scaled_noise --output myresults --surface-distance 3    a surface code of this package

One run gives the logical error rate at four values of p, to 20 % at 99 % confidence. The folder
gets the numbers (results.json, counts.csv), a plot (ler_vs_p.png), the circuit, and the polynomial
if the accuracy was reached. docs/gate_scaled_noise_example.md explains the example.
"""

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import stim

from scalerqec import NoiseModel, SurfaceCode
from scalerqec.decoding import Decoder
from scalerqec.Stratified import LinearNoiseModel

P_REF = 0.01
PS = [0.002, 0.005, 0.01, 0.02]


def memory_circuit(p):
    """Encodes a 0 in three qubits and reads them out.

    It shows how to write the noise by hand; it does not protect against phase errors. The two CX
    have separate lines, because the noise of the first acts before the second.
    """
    return stim.Circuit(f"""
        R 0 1 2
        S 0
        DEPOLARIZE1({p / 5}) 0
        CX 0 1
        DEPOLARIZE2({p}) 0 1
        CX 0 2
        DEPOLARIZE2({p}) 0 2
        M({5 * p}) 0 1 2
        DETECTOR rec[-3] rec[-2]
        DETECTOR rec[-2] rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-3]
    """)


def surface_model(p_ref=P_REF, *, distance=3, rounds=3):
    """A surface code with the same noise.

    Here a wrong readout is an X before the measurement, a fault of Pauli weight 1; the M(5p) of
    `memory_circuit` has weight 0. The logical error rate does not depend on that.
    """
    code = SurfaceCode(distance=distance, rounds=rounds)
    code.scheme = "Standard"
    code.noisemodel = NoiseModel(p_ref, p_1q=p_ref / 5, p_2q=p_ref, p_meas=5 * p_ref, p_reset=0)
    return LinearNoiseModel.from_stabcode(code)


def run(output, *, max_seconds=60, max_shots=2_000_000, surface_distance=None):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"{output} is not empty: choose another folder.")
    if surface_distance is None:
        name, model = "three qubits", LinearNoiseModel(memory_circuit(P_REF), reference_p=P_REF)
    else:
        name, model = (
            f"surface code, d = {surface_distance}",
            surface_model(distance=surface_distance, rounds=surface_distance),
        )
    # one for all p, made for the smallest: the other way round it is worse
    decoder = Decoder(model.circuit_at(PS[0]))
    result = model.sample_until_accuracy(
        decoder,
        PS,
        relative_error=0.2,
        confidence=0.99,
        max_shots=max_shots,
        max_seconds=max_seconds,
        seed=260924,
    )

    output.mkdir(parents=True, exist_ok=True)
    numbers = {
        "circuit": name,
        "reference_p": P_REF,
        "noise": {"one-qubit gates": "p/5", "two-qubit gates": "p", "measurements": "5p"},
    }
    numbers |= {
        key: getattr(result, key)
        for key in (
            "status",
            "reason",
            "confidence",
            "relative_error",
            "shots",
            "exact_faults",
            "exact_histories",
            "seconds",
        )
    }
    # JSON has no nan
    numbers["estimates"] = [
        {key: None if x != x else x for key, x in asdict(e).items()} for e in result.estimates
    ]
    (output / "results.json").write_text(json.dumps(numbers, indent=2), encoding="utf-8")
    with (output / "counts.csv").open("w", newline="") as file:
        csv.writer(file).writerows([("K", "W", "shots", "failures"), *result.joint_counts])
    model.circuit.to_file(output / "circuit_at_reference.stim")
    if result.converged:
        result.to_polynomial().save(output / "ler_polynomial.npz")

    p, ler, lower, upper = np.array([[e.p, e.ler, e.lower, e.upper] for e in result.estimates]).T
    fig, ax = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
    if result.shots:
        ax.vlines(p, lower, upper, color="#257de0", linewidth=2, label="99 % intervals")
    ax.plot(
        p,
        ler,
        "o",
        markersize=5,
        color="#257de0",
        label="estimates" if result.shots else "exact: every history was judged",
    )
    dense = np.geomspace(p[0], p[-1], 100)
    ax.plot(
        dense,
        [e.ler for e in result.curve(dense)],
        color="#257de0",
        linewidth=1,
        alpha=0.6,
        label="the same run at other p",
    )
    ax.set(
        xscale="log",
        yscale="log" if (lower > 0).all() else "linear",
        xlabel="p",
        ylabel="logical error rate",
        title=f"{name}: gates p/5 and p, measurements 5p",
    )
    ax.set_xticks(p, [f"{x:g}" for x in p])
    ax.set_xticks([], minor=True)
    ax.grid(color="#e7e7e7")
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    fig.savefig(output / "ler_vs_p.png", dpi=160)
    plt.close(fig)

    print(f"{name}: {result.status}, {result.shots:,} random shots, {result.seconds:.1f} s")
    for e in result.estimates:
        print(f"p = {e.p:<6g} {e.ler:.3e}  [{e.lower:.3e}, {e.upper:.3e}]")
    return model, decoder, result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--output", type=Path, default=Path("myresults_gate_scaled_noise"))
    parser.add_argument("--surface-distance", type=int)
    parser.add_argument("--max-seconds", type=float, default=60)
    parser.add_argument("--max-shots", type=int, default=2_000_000)
    args = parser.parse_args()
    run(
        args.output,
        max_seconds=args.max_seconds,
        max_shots=args.max_shots,
        surface_distance=args.surface_distance,
    )
