"""The Steane code with one of the four extraction schemes: logical error rates at three p from one
run.

    python -m examples.qstabir_noise --scheme Flag --output myresults_flag [--mc-shots 50000]

One-qubit gates fail with probability p/5, two-qubit gates with p, measurements with 5p. The decoder
is BP+OSD, because matching cannot use flags. With --mc-shots the same rates are measured with Stim
as well. docs/qstabir_noise_and_schemes.md explains the schemes.
"""

import argparse
import contextlib
import json
import math
from dataclasses import asdict
from pathlib import Path

from scalerqec.decoding import Decoder
from scalerqec.QEC import NoiseModel, StabCode
from scalerqec.Stratified import LinearNoiseModel

P_REF = 0.01
PS = [0.002, 0.005, 0.01]


def make_noise(p):
    return NoiseModel(p, p_1q=p / 5, p_2q=p, p_meas=5 * p, p_reset=0)


def define_code(scheme="Standard", rounds=2):
    code = StabCode(n=7, k=1, d=3)
    for check in ["IIIXXXX", "IXXIIXX", "XIXIXIX", "IIIZZZZ", "IZZIIZZ", "ZIZIZIZ"]:
        code.add_stab(check)
    code.set_logical_Z(0, "ZZZZZZZ")
    code.rounds, code.scheme = rounds, scheme
    return code


def run(scheme, output, *, max_shots=500_000, max_seconds=60, mc_shots=0):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"{output} is not empty: choose another folder.")
    code = define_code(scheme)
    code.noisemodel = make_noise(P_REF)
    model = LinearNoiseModel.from_stabcode(code)
    decoder = Decoder(model.circuit_at(PS[0]), "bposd")  # one for all p, made for the smallest
    result = model.sample_until_accuracy(
        decoder,
        PS,
        relative_error=0.25,
        confidence=0.99,
        max_shots=max_shots,
        max_seconds=max_seconds,
        seed=260927,
    )
    print(f"{scheme}: {result.status}, {result.shots:,} random shots, {result.seconds:.1f} s")

    rows = []
    for e in result.estimates:
        rows.append({key: None if x != x else x for key, x in asdict(e).items()})  # JSON has no nan
        text = f"p = {e.p:<6g} {e.ler:.3e}  [{e.lower:.3e}, {e.upper:.3e}]"
        if mc_shots:
            code.noisemodel = make_noise(e.p)
            code.construct_circuit()
            sampler = code.stimcirc.compile_detector_sampler(seed=1)
            rate = decoder.failures(
                *sampler.sample(mc_shots, separate_observables=True, bit_packed=True)
            ).mean()
            error = math.sqrt(rate * (1 - rate) / mc_shots)
            rows[-1]["stim"] = {"shots": mc_shots, "ler": rate, "standard_error": error}
            text += f"  Stim: {rate:.3e} +- {error:.1e}"
        print(text)

    output.mkdir(parents=True, exist_ok=True)
    numbers = {
        "code": "[[7,1,3]] Steane, two rounds, Z memory",
        "scheme": scheme,
        "reference_p": P_REF,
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
    (output / "results.json").write_text(
        json.dumps(numbers | {"estimates": rows}, indent=2), encoding="utf-8"
    )
    model.circuit.to_file(output / "circuit_at_reference.stim")
    with (
        (output / "memory.qstabir").open("w", encoding="utf-8") as file,
        contextlib.redirect_stdout(file),
    ):
        code.show_IR()
    if result.converged:
        result.to_polynomial().save(output / "ler_polynomial.npz")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--scheme", choices=["Standard", "Flag", "Shor", "Knill"], default="Standard"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-shots", type=int, default=500_000)
    parser.add_argument("--max-seconds", type=float, default=60)
    parser.add_argument("--mc-shots", type=int, default=0)
    args = parser.parse_args()
    run(
        args.scheme,
        args.output,
        max_shots=args.max_shots,
        max_seconds=args.max_seconds,
        mc_shots=args.mc_shots,
    )
