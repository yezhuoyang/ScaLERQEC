"""Check what the C++ fault compiler makes of one circuit.

usage: python certify.py CIRCUIT.stim [-o CERTIFICATE]

First what every fault flips. This writes a certificate: the circuit, translated line by line from
what Stim's own parser makes of it, together with all sets of outputs that the C++ compiler has
found (`_engine.sensitivities`). Then it runs `lake exe check` on it. If that accepts, Lean has
proved (theorem `check_sound` in verified/core/ScalerCore/Certificate.lean) that every set is what
the fault really flips. The format is described in verified/core/ScalerCore/CertificateParse.lean.

Then the fault table, from which the samplers draw. fault_table.py calculates it again from the
proved sets and from the probabilities in the circuit, and compares.

At last the samplers. pattern.py evaluates the functions of the random words that the theorems in
verified/prob are about, and compares two chunks of shots bit for bit.
"""

import argparse
import itertools
import pathlib
import subprocess
import sys
import tempfile

import fault_table
import stim

from scalerqec.inputs import TAGGED
from scalerqec.sampling import clifford_circuit

NO_THEOREM = "The theorems are about Clifford circuits only"
CORE = pathlib.Path(__file__).resolve().parents[1] / "core"

NOTHING_HAPPENS = {"TICK", "QUBIT_COORDS", "SHIFT_COORDS", "I_ERROR", "II_ERROR"}
NOISE = {
    "X_ERROR",
    "Y_ERROR",
    "Z_ERROR",
    "DEPOLARIZE1",
    "DEPOLARIZE2",
    "PAULI_CHANNEL_1",
    "PAULI_CHANNEL_2",
    "E",
    "ELSE_CORRELATED_ERROR",
    "HERALDED_ERASE",
    "HERALDED_PAULI_CHANNEL_1",
}
# basis, and whether the qubits are measured (one by one) and reset
SINGLE = {
    "M": ("Z", True, False),
    "MX": ("X", True, False),
    "MY": ("Y", True, False),
    "R": ("Z", False, True),
    "RX": ("X", False, True),
    "RY": ("Y", False, True),
    "MR": ("Z", True, True),
    "MRX": ("X", True, True),
    "MRY": ("Y", True, True),
}
PAIRS = {"MXX": "X", "MYY": "Y", "MZZ": "Z"}
# the Pauli operator that a classical bit controls, for each side of the gate that may be a bit
CONTROLLED = {"CX": "X.", "CY": "Y.", "CZ": "ZZ", "XCZ": ".X", "YCZ": ".Y"}


def product(factors):
    """Multiply Pauli factors [(basis, qubit, inverted), ...]; returns the sign and one factor per
    qubit, as words.
    """
    p = stim.PauliString("*".join(f"{basis}{q}" for basis, q, _ in factors))
    sign = p.sign * (-1) ** sum(inverted for _, _, inverted in factors)
    return sign, ["_XYZ"[p[q]] + str(q) for q in p.pauli_indices()]


def pauli_factors(group):
    return [
        (t.pauli_type, t.value, t.is_inverted_result_target)
        for t in group
        if not t.is_measurement_record_target
    ]


def translate(circuit):
    """The circuit as certificate lines.

    Yields (line, instruction); a claim that is still to be filled in is ("site", atom, qubit) or
    ("result",) instead of a line. A circuit with T gates is refused with a ValueError.
    """
    atom = 0
    for inst in clifford_circuit(circuit, "certify.py", NO_THEOREM).flattened():
        name, groups = inst.name, inst.target_groups()
        if name in NOTHING_HAPPENS:
            continue
        if name == "DETECTOR":
            yield " ".join(["DETECTOR"] + [str(-t.value) for g in groups for t in g]), inst
            continue
        if name == "OBSERVABLE_INCLUDE":
            targets = [t for g in groups for t in g]
            records = [str(-t.value) for t in targets if t.is_measurement_record_target]
            yield (
                " ".join(
                    ["OBSERVABLE", str(int(inst.gate_args_copy()[0]))]
                    + records
                    + product(pauli_factors(targets))[1]
                ),
                inst,
            )
            continue
        if name in ("E", "ELSE_CORRELATED_ERROR"):
            groups = [[t for g in groups for t in g]]  # the whole instruction is one place
        for group in groups:
            q = [t.value for t in group]
            if name in NOISE:
                for qubit in q:
                    yield ("site", atom, qubit), inst
                atom += 1
                if name.startswith("HERALDED"):
                    yield "PAD 0", inst
                    yield ("result",), inst
            elif name in SINGLE:
                basis, measured, reset = SINGLE[name]
                if measured:
                    yield (
                        f"M {'- ' if group[0].is_inverted_result_target else ''}{basis}{q[0]}",
                        inst,
                    )
                    yield ("result",), inst
                if reset:
                    yield f"R {basis}{q[0]}", inst
            elif name in PAIRS or name == "MPP":
                factors = (
                    [(PAIRS[name], t.value, t.is_inverted_result_target) for t in group]
                    if name in PAIRS
                    else pauli_factors(group)
                )
                sign, p = product(factors)
                yield " ".join(["M"] + (["-"] if sign == -1 else []) + p), inst
                yield ("result",), inst
            elif name == "MPAD":
                yield f"PAD {q[0]}", inst
                yield ("result",), inst
            elif name in ("SPP", "SPP_DAG"):
                sign, p = product(pauli_factors(group))  # exp(-i pi/4 (-P)) is SPP_DAG of P
                yield " ".join(["SPP" if (name == "SPP") == (sign == 1) else "SPP_DAG"] + p), inst
            elif name in CONTROLLED and not all(t.is_qubit_target for t in group):
                a, b = group
                if (
                    a.is_sweep_bit_target
                    or b.is_sweep_bit_target
                    or (a.is_measurement_record_target and b.is_measurement_record_target)
                ):
                    continue  # sweep bits are 0, and a bit controlled by a bit changes nothing
                bit, target, side = (a, b, 0) if a.is_measurement_record_target else (b, a, 1)
                yield f"IF {-bit.value} {CONTROLLED[name][side]}{target.value}", inst
            elif stim.gate_data(name).is_unitary:
                yield " ".join([name] + [str(x) for x in q]), inst
            else:
                raise ValueError(f"certify.py does not know the instruction {inst}")


def certificate(circuit, claims):
    """The certificate as a list of lines, and the instruction behind each line. `claims` is what
    `_engine.sensitivities` returned for the circuit."""

    def sets(name):
        start, bits = claims[name + "_start"].tolist(), claims[name + "_bits"].tolist()
        return [" ".join(map(str, bits[a:b])) for a, b in itertools.pairwise(start)]

    x, z, results, coins = sets("x"), sets("z"), sets("rec"), sets("coin")
    places = list(zip(claims["atom"].tolist(), claims["qubit"].tolist()))
    lines, origin, n_sites, n_results = [], [], 0, 0
    for line, inst in translate(circuit):
        if line == ("result",):
            if n_results == len(results):
                raise ValueError("the compiler reports fewer measurement results than Stim")
            line = f"result : {results[n_results]}"
            n_results += 1
        elif not isinstance(line, str):
            if n_sites == len(places) or places[n_sites] != line[1:]:
                raise ValueError(
                    f"the compiler has other noise locations than Stim, from number {n_sites} on: "
                    f"{inst}"
                )
            line = f"site {line[2]} : {x[n_sites]} : {z[n_sites]}"
            n_sites += 1
        lines.append(" ".join(line.split()))
        origin.append(inst)
    if (n_sites, n_results) != (len(places), len(results)):
        raise ValueError(
            "the compiler reports more noise locations or measurement results than Stim"
        )
    lines += [f"coin : {c}" for c in coins]
    origin += ["the coins"] * len(coins)
    return lines, origin


def checker():
    """The path of the checker, built if necessary."""
    exe = CORE / ".lake" / "build" / "bin" / ("check.exe" if sys.platform == "win32" else "check")
    subprocess.run(["lake", "build", "check"], cwd=CORE, check=True, stdout=subprocess.DEVNULL)
    return exe


def run_checker(exe, lines, path=None):
    """Returns (accepted, message)."""
    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(path or pathlib.Path(folder) / "certificate.txt")
        path.write_text("".join(line + "\n" for line in lines), encoding="ascii", newline="\n")
        del lines  # the checker needs the memory
        p = subprocess.run([exe, str(path)], capture_output=True, text=True)
    return p.returncode == 0 and p.stdout.startswith("ok"), (p.stdout + p.stderr).strip()


def compare_shots(table):
    """Returns (whether the samplers give the shots that the theorems are about, message)."""
    sys.path.insert(0, str(CORE.parent / "prob"))
    import pattern

    sampler = pattern._engine.Sampler(table)
    if len(table.rate) * sampler.layout.words > 1e8:  # pattern.py keeps every column as a whole row
        return True, "not compared, because the circuit is too large for a program in plain Python"
    try:
        pattern.check(table)
        pattern.check_events(table)
    except AssertionError:
        return False, "wrong: the samplers do not give the shots that the theorems are about"
    return (
        True,
        f"ok: two chunks of {sampler.chunk_shots} shots are, bit for bit, those that the theorems "
        "are about",
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("circuit", help="a circuit in Stim's language")
    parser.add_argument("-o", metavar="FILE", help="keep the certificate in this file")
    args = parser.parse_args()
    from scalerqec import _engine

    text = pathlib.Path(args.circuit).read_text(encoding="utf-8")
    try:
        circuit = clifford_circuit(text, "certify.py", NO_THEOREM)
    except ValueError as reason:
        sys.exit(f"not checked: {reason}")
    if tagged := TAGGED.search(text):
        print(f"{tagged[1]} has no effect here, as in Stim: its tag means nothing to this package")
    claims = _engine.sensitivities(text)
    ok, message = run_checker(checker(), certificate(circuit, claims)[0], args.o)
    if ok:
        found = len(claims["atom"]), len(claims["rec_start"]) - 1, len(claims["coin_start"]) - 1
        message += " ({} noise locations, {} measurement results, {} gauge sets)".format(*found)
    print("what faults flip:", message)
    if message.startswith("refused, line"):
        print(
            "that line comes from:",
            certificate(circuit, claims)[1][int(message.split()[2].rstrip(":")) - 1],
        )
    if ok:
        table = _engine.compile_circuit(text)
        try:
            ok, message = fault_table.compare(circuit, claims, table)
        except ValueError as reason:
            ok, message = False, f"not checked: {reason}"
        print("fault table:", message)
    if ok:
        ok, message = compare_shots(table)
        print("samplers:", message)
    if ok and circuit == circuit.without_noise():
        print(
            "This circuit has no noise, so this says little. Add the noise first, for example with "
            "scalerqec.SI1000NoiseModel(0.001).apply(circuit)."
        )
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
