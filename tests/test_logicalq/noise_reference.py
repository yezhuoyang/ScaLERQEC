"""A second, slow way to put noise into a circuit: without loops, one qubit after the other."""

import stim

RESETS = {"R": "X", "RX": "Z", "RY": "X"}
MEASURES = {"M": "X", "MX": "Z", "MY": "X"}
BOTH = {"MR": "X", "MRX": "Z", "MRY": "X"}
JOINT = ("MPP", "MXX", "MYY", "MZZ")


def noisy(circuit, *, one=0, two=0, reset=0, measure=0, joint=0, idle=0, wait=0):
    """For every qubit the list of what happens to it, and the notes of the circuit."""
    flat = list(circuit.flattened())
    spoken = ("DETECTOR", "OBSERVABLE_INCLUDE", "SHIFT_COORDS", "QUBIT_COORDS", "MPAD")
    seen = {q: [] for q in range(circuit.num_qubits)}
    used, step, notes = set(), [], []

    def put(name, p, *qubits):
        for q in qubits if p else ():
            seen[q].append((name, float(p), qubits))

    for op in flat:
        if op.name not in (*spoken, "TICK") and "ideal" not in op.tag:
            used |= {q for group in groups(op) for q in group}
    for op in flat:
        if op.name in spoken:
            notes.append(str(op))
            continue
        if op.name == "TICK":
            busy = {q for _, group, _ in step for q in group}
            real = [(name, group) for name, group, ideal in step if not ideal]
            if real or not step:
                for q in sorted(used - busy):
                    put("DEPOLARIZE1", idle, q)
                reads = {q for n, g in real if n in (*RESETS, *MEASURES, *BOTH, *JOINT) for q in g}
                for q in sorted(used - reads) if reads else ():
                    put("DEPOLARIZE1", wait, q)
            step = []
            for own in seen.values():
                own.append("TICK")
            continue
        for group in groups(op):
            n, ideal = op.name, "ideal" in op.tag
            step.append((n, group, ideal))
            p = 0 if ideal else 1
            put(
                f"{(MEASURES | BOTH).get(n)}_ERROR",
                p * measure * (n in {**MEASURES, **BOTH}),
                *group,
            )
            wrong = p * joint if n in JOINT else 0
            for q in group:
                seen[q].append((n, float(wrong), group))
            put(f"{(RESETS | BOTH).get(n)}_ERROR", p * reset * (n in {**RESETS, **BOTH}), *group)
            if n not in (*RESETS, *MEASURES, *BOTH, *JOINT):
                size = len(group)
                put(f"DEPOLARIZE{size}", p * (one, two)[size - 1], *group)
    return seen, notes


def groups(op):
    """The qubits of every target group. A gate that a result controls has none."""
    for group in op.target_groups():
        if not any(t.is_measurement_record_target or t.is_sweep_bit_target for t in group):
            yield tuple(t.value for t in group)


def read(circuit):
    """The same lists for a circuit that has its noise."""
    seen, notes = {q: [] for q in range(circuit.num_qubits)}, []
    for op in circuit.flattened():
        if op.name in ("DETECTOR", "OBSERVABLE_INCLUDE", "SHIFT_COORDS", "QUBIT_COORDS", "MPAD"):
            notes.append(str(op))
        elif op.name == "TICK":
            for own in seen.values():
                own.append("TICK")
        else:
            args = op.gate_args_copy() or [0.0]
            for group in groups(op):
                for q in group:
                    seen[q].append((op.name, args[0], group))
    return seen, notes


def random_circuit(rng, joint=True, qubits=6, depth=14, inside=False):
    """Operations of all kinds, with loops, feedback, tags and notes."""
    data, lines, results = stim.gate_data(), [], 0
    one = [n for n, g in data.items() if g.is_unitary and g.is_single_qubit_gate]
    two = [n for n, g in data.items() if g.is_unitary and g.is_two_qubit_gate]
    kinds = ["TICK"] * 4 + ["one", "two", "reset", "measure", "both", "note"]
    kinds += [] if inside else ["loop", "loop", "back"]
    kinds += ["pair", "product"] * joint
    for _ in range(depth):
        order = rng.sample(range(qubits), qubits)
        some = order[: rng.randint(1, qubits)]
        kind, tag = rng.choice(kinds), rng.choice(["", "", "", "[ideal]", "[mine]"])
        if kind == "TICK":
            lines.append("TICK")
        elif kind == "loop":
            body = random_circuit(rng, joint, qubits, 6, True)
            lines.append(f"REPEAT {rng.randint(1, 4)} {{\n{body}\n}}")
        elif kind == "note":
            lines.append("SHIFT_COORDS(0, 1)\nQUBIT_COORDS(1, 2) 3")
        elif kind == "back":
            lines.append("CX rec[-1] 1\nCZ sweep[2] 0" if results else "CZ sweep[2] 0")
        elif kind == "product":
            paulis = "*".join(f"{rng.choice('XYZ')}{q}" for q in some)
            lines.append(f"MPP{tag} {paulis} {rng.choice('XYZ')}{order[0]}")
            results += 1
        else:
            names = {"one": one, "two": two, "reset": RESETS, "measure": MEASURES, "both": BOTH}
            name = rng.choice([*names.get(kind, ("MXX", "MYY", "MZZ"))])
            if kind in ("two", "pair"):
                some = order[: 2 * rng.randint(1, qubits // 2)]
            lines.append(f"{name}{tag} {' '.join(map(str, some))}")
            results += kind in ("measure", "both", "pair")
    text = "\n".join(lines)
    return text if inside else stim.Circuit(text)
