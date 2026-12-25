"""Replay native fixed-weight SID samples on large circuits in independent Stim.

    python -m benchmark.native_large_fault_audit [DIRECTORY]

About two minutes for 64 samples with up to 13 faults among 109,296 locations.
The fault vectors and the result go to DIRECTORY, by default to
experiment_results/native_fault_audit, which is not in git. The files in
experiment_results/large_code_validation/native belong to the first version of
the native sampler, which split a CZ into CX and H with more fault locations.

The native backend has one logical output. QLDPC examples explicitly project
onto one logical observable at a time; these are not block-LER tests.
"""

import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import stim

from benchmark.fault_replay_oracle import ReplayOracle
from benchmark.large_code_cases import P0, ROOT, cases, make_circuit
from scalerqec import qepg
from scalerqec.Clifford.stimparser import rewrite_stim_code


def single_observable(circuit, index):
    result = stim.Circuit()
    found = False
    for op in circuit.without_noise().flattened():
        if op.name == "OBSERVABLE_INCLUDE":
            if int(op.gate_args_copy()[0]) == index:
                found = True
                result.append("OBSERVABLE_INCLUDE", op.targets_copy(), 0)
        else:
            result.append(op)
    if not found:
        raise ValueError(f"Circuit does not define logical observable {index}")
    return result


def sid_oracle(program):
    """Independent implementation of native's documented SID site convention: one
    site before every qubit operand of every unitary gate and measurement."""
    noisy = stim.Circuit()
    for op in stim.Circuit(program):
        gate = stim.gate_data(op.name)
        if gate.is_unitary or gate.produces_measurements:
            for group in op.target_groups():  # one line can use a qubit twice
                noisy.append("DEPOLARIZE1", [t.value for t in group], P0)
                noisy.append(op.name, group)
        else:
            noisy.append(op)
    return ReplayOracle(noisy, P0)


def run(spec, index, output):
    started = perf_counter()
    circuit = make_circuit(spec, P0)
    program = rewrite_stim_code(str(single_observable(circuit, index)))
    oracle = sid_oracle(program)
    row = {
        "spec": spec,
        "original_observables": circuit.num_observables,
        "logical_projection": index,
        "noise": "uniform single-qubit depolarization before each gate and measurement",
        "program_sha256": hashlib.sha256(program.encode()).hexdigest(),
        "noise_locations": len(oracle.events),
        "detectors": circuit.num_detectors,
        "extension": qepg.__file__,
        "samples": [],
    }
    for weight in [0, 1, 2, 13]:
        vectors, actual = qepg.return_samples_with_noise_vector(program, weight, 4)
        for faults, bits in zip(vectors, actual):
            assert len(faults) == weight
            assert len({site for site, _ in faults}) == weight
            history = np.zeros(len(oracle.events), dtype=np.int64)
            for site, pauli in faults:
                assert 0 <= site < len(history) and 1 <= pauli <= 3
                history[site] = pauli
            expected = oracle.bits(history)
            np.testing.assert_array_equal(bits, expected)
            row["samples"].append(
                {
                    "weight": weight,
                    "faults": [[int(j), int(a)] for j, a in faults],
                    "packed_bits_sha256": hashlib.sha256(
                        np.packbits(expected).tobytes()
                    ).hexdigest(),
                }
            )
    row["status"] = "passed"
    row["histories_replayed"] = len(row["samples"])
    row["seconds"] = perf_counter() - started
    output.write_text(json.dumps(row, indent=2, allow_nan=False), encoding="utf-8")
    print(spec["name"], index, row["status"], row["seconds"], flush=True)


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "experiment_results" / "native_fault_audit"
    out.mkdir(parents=True, exist_ok=True)
    specs = {s["name"]: s for s in cases()}
    selected = [
        ("surface_13_x_nonuniform_depolarizing", 0),
        ("surface_13_z_nonuniform_depolarizing", 0),
        ("bicycle_72_z_nonuniform_depolarizing", 11),
        ("bicycle_144_z_nonuniform_depolarizing", 11),
    ]
    for name, index in selected:
        run(specs[name], index, out / f"{name}_logical{index}.json")


if __name__ == "__main__":
    main()
