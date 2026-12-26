"""same_experiment: whether two error models are the same up to the numbers of the detectors.
protects: whether a circuit measures the checks of a code.
"""

import numpy as np
import pytest
import stim

from scalerqec import SD6NoiseModel, SI1000NoiseModel, codes, protects, same_experiment


def shuffled(circuit, seed):
    """The same circuit with other numbers for the detectors, as its error model."""
    model = circuit.detector_error_model()
    new = np.random.default_rng(seed).permutation(model.num_detectors)
    lines = []
    for op in model.flattened():
        if op.type == "error":
            targets = [
                f"D{new[t.val]}" if t.is_relative_detector_id() else str(t)
                for t in op.targets_copy()
            ]
            lines.append(f"error({op.args_copy()[0]:.17g}) {' '.join(targets)}")
    np.random.default_rng(seed + 1).shuffle(lines)
    return stim.DetectorErrorModel("\n".join(lines)), new


@pytest.mark.parametrize(
    "name",
    [
        "surface_code:rotated_memory_x",
        "surface_code:unrotated_memory_z",
        "color_code:memory_xyz",
        "repetition_code:memory",
    ],
)
def test_renumbered_detectors(name):
    circuit = stim.Circuit.generated(
        name,
        distance=3,
        rounds=3,
        after_clifford_depolarization=0.01,
        before_measure_flip_probability=0.02,
    )
    for seed in range(5):
        model, new = shuffled(circuit, seed)
        match = same_experiment(circuit, model)
        assert match and str(match).startswith("the same experiment")
        # a symmetry of the circuit may exchange detectors: then the models still agree
        for a, b in match.detectors.items():
            assert sum(a in e for e in _faults(circuit)) == sum(b in e for e in _faults(model)), new


def _faults(source):
    model = source if isinstance(source, stim.DetectorErrorModel) else source.detector_error_model()
    return [
        {t.val for t in e.targets_copy() if t.is_relative_detector_id()}
        for e in model.flattened()
        if e.type == "error"
    ]


def test_a_symmetric_model():
    """On a torus all detectors look alike, so partners have to be tried."""
    circuit = codes.toric_code(3).code_capacity("X_ERROR(0.1)", "Z")
    assert same_experiment(circuit, shuffled(circuit, 1)[0])
    other = codes.toric_code(3, 4).code_capacity("X_ERROR(0.1)", "Z")
    assert not same_experiment(circuit, other)


def test_differences_are_found():
    model = SD6NoiseModel(0.001)
    code = codes.surface_code(3)
    circuit = model.apply(code.memory(3))
    assert same_experiment(code.memory(3), code.memory(3), noise=model)
    assert "mechanisms on" in str(same_experiment(circuit, model.apply(code.memory(4))))
    assert "with probability" in str(
        same_experiment(circuit, SD6NoiseModel(0.0011).apply(code.memory(3)))
    )
    assert same_experiment(circuit, SD6NoiseModel(0.0011).apply(code.memory(3)), tolerance=0.2)
    assert not same_experiment(
        circuit, SI1000NoiseModel(0.001).apply(code.memory(3, common_readout=True))
    )


def test_the_same_sizes_but_other_connections():
    """A ring of six edges and two rings of three. No colour tells them apart."""
    ring = "\n".join(f"error(0.1) D{i} D{(i + 1) % 6}" for i in range(6))
    triangles = "\n".join(
        f"error(0.1) D{3 * t + i} D{3 * t + (i + 1) % 3}" for t in range(2) for i in range(3)
    )
    found = same_experiment(stim.DetectorErrorModel(ring), stim.DetectorErrorModel(triangles))
    assert not found and "connected in another way" in str(found)
    path = "error(0.1) D0\nerror(0.1) D0 D1\nerror(0.1) D1 D2\nerror(0.1) D3"
    star = "error(0.1) D0\nerror(0.1) D0 D1\nerror(0.1) D0 D2\nerror(0.1) D3"
    assert "connected in another way" in str(
        same_experiment(stim.DetectorErrorModel(path), stim.DetectorErrorModel(star))
    )


def with_observables(circuit, change):
    """The circuit with other observables: change gets the outcomes of each of them, as a list of
    sets.
    """
    lines, old = [], []
    for op in circuit.flattened():
        if op.name == "OBSERVABLE_INCLUDE":
            old.append({t.value for t in op.targets_copy()})
        else:
            lines.append(str(op))
    lines += [
        f"OBSERVABLE_INCLUDE({i}) {' '.join(f'rec[{r}]' for r in sorted(x))}"
        for i, x in enumerate(change(old))
    ]
    return stim.Circuit("\n".join(lines))


@pytest.mark.parametrize("name", ["surface", "toric", "[[18,4,4]]"])
def test_other_logical_operators(name):
    """An observable times a check, another order and products of observables are the same
    experiment. Fewer observables are not.
    """
    code = {
        "surface": codes.surface_code(3),
        "toric": codes.toric_code(3),
        "[[18,4,4]]": codes.bicycle_code(3, 3, "1 + x + y", "1 + x^2 + y^2"),
    }[name]
    circuit, noise = code.memory(2, "Z"), SD6NoiseModel(0.001)
    check = {int(q) - code.n for q in code.hz[1].nonzero()[0]}
    a = noise.apply(circuit)
    moved = noise.apply(with_observables(circuit, lambda x: [x[0] ^ check, *x[1:]]))
    match = same_experiment(a, moved)
    assert match and "up to products with each other and with detectors" in str(match)
    if code.k > 1:
        products = noise.apply(
            with_observables(circuit, lambda x: [x[1], x[0] ^ x[1] ^ check, *x[:1:-1]])
        )
        assert same_experiment(a, products) and same_experiment(products, a)
        assert same_experiment(products, products).reason.endswith("agree")
        for wrong in (lambda x: [x[0], x[0], *x[2:]], lambda x: [x[0] ^ check, check, *x[2:]]):
            assert not same_experiment(a, noise.apply(with_observables(circuit, wrong)))
            assert not same_experiment(noise.apply(with_observables(circuit, wrong)), a)


def test_other_logical_operators_of_small_models():
    def same(a, b):
        a, b = (
            stim.DetectorErrorModel("\n".join(f"error(0.1) {x}" for x in m.split(", ")))
            for m in (a, b)
        )
        assert bool(same_experiment(a, b)) == bool(same_experiment(b, a))
        return bool(same_experiment(a, b))

    assert same("D0 L0, D0 D1, D1", "D0, D0 D1 L0, D1")  # L0 becomes L0 + D0
    # here, no sum of faults changes the observable alone
    assert not same("D0 L0, D0 D1, D1", "D0 L0, D0 D1 L0, D1")
    assert same("D0 L0, D0, D0 D1", "D0, D0 L0, D0 D1 L0")  # two faults have the same detectors
    assert not same("D0 L0, D0, D1 L0, D1", "D0 L0, D0, D1 L1, D1")
    assert same("D0 L0, D0, D1 L0, D1, D0 D1", "D0 L0, D0, D1 L0, D1, D0 D1 L0")
    assert not same(
        "D0 L0, D0, D1 L1, D1, D0 D1 L0 L1, D0 D1", "D0 L0, D0, D1 L1, D1, D0 D1 L0, D0 D1"
    )
    assert same("L0, D0", "L1, D0 L1") and not same("L0, D0", "D0 L0, D1")
    many = [", ".join(f"L{i}" for i in range(k, 7 + k)) for k in (0, 1)]
    assert same(*many)
    assert "not decided" in str(
        same_experiment(
            *(
                stim.DetectorErrorModel(m)
                for m in (
                    "\n".join(f"error(0.1) L{i}" for i in range(8)),
                    "\n".join(f"error(0.1) L{i}" for i in range(7)) + "\nerror(0.1) L0 L1",
                )
            )
        )
    )


def test_equal_effects_are_one_mechanism():
    a = stim.DetectorErrorModel("error(0.1) D0 L0\nerror(0.2) D0 L0\nerror(0) D5\nerror(0.3) D1 D1")
    b = stim.DetectorErrorModel("error(0.26) D3 L0")
    assert same_experiment(a, b).detectors == {0: 3}
    assert not same_experiment(a, stim.DetectorErrorModel("error(0.25) D3 L0"))
    # the observable is always equal to the detector
    assert "products" in str(same_experiment(a, stim.DetectorErrorModel("error(0.26) D3")))


# ------------------------------------------------------------------ protects

FAMILIES = {
    "surface": codes.surface_code(3),
    "planar": codes.planar_code(3),
    "toric": codes.toric_code(4),
    "color": codes.color_code(5),
    "bicycle": codes.bicycle_code("[[72,12,6]]"),
    "mitten": codes.mitten_code("[[150,30,10]]"),
    "quasi-cyclic": codes.quasi_cyclic_code("[[544,80,12]]"),
    "hypergraph product": codes.hypergraph_product([[1, 1, 0], [0, 1, 1]], [[1, 1, 0], [0, 1, 1]]),
    "without a schedule": codes.CheckMatrices(codes.toric_code(3).hx, codes.toric_code(3).hz),
}


@pytest.mark.parametrize("name", FAMILIES)
def test_the_circuits_of_all_families_measure_their_code(name):
    code = FAMILIES[name]
    x, z = (f"all {len(h)} {kind} checks" for kind, h in (("X", code.hx), ("Z", code.hz)))
    for options, seen in (
        (dict(basis="Z"), f"{x} and {z}"),
        (dict(basis="X", common_readout=True), f"{x} and {z}"),
        (dict(basis="Z", detectors="Z"), z),
    ):
        verdict = protects(code.memory(3, **options), code)
        operators = f"{code.k} logical {options['basis']} operator{'s' * (code.k > 1)}"
        assert (
            verdict
            and str(verdict)
            == f"right: the detectors watch {seen}, and the observables {operators}"
        )


def test_other_circuits_for_the_same_code():
    code = FAMILIES["toric"]
    assert protects(codes.with_cz(code.memory(3)), code)
    assert protects(codes.with_cz(code.memory(3, "X", common_readout="two steps")), code)
    # with noise, and with a REPEAT block
    assert protects(SD6NoiseModel(0.001).apply(code.memory(12)), code)
    assert "as in a stability experiment" in str(protects(code.stability(3), code))
    assert protects(codes.stability_patch(4).stability(3), codes.stability_patch(4))


@pytest.mark.parametrize("basis", "xz")
@pytest.mark.parametrize(
    "name, make", [("rotated", codes.surface_code), ("unrotated", codes.planar_code)]
)
def test_the_circuits_of_stim(name, make, basis):
    """Written by others, with their own numbers of the qubits, which the coordinates connect with
    ours.
    """
    circuit = stim.Circuit.generated(f"surface_code:{name}_memory_{basis}", distance=3, rounds=4)
    code = make(3)
    last = [op for op in circuit.flattened() if op.name in ("M", "MX")][-1]
    places = circuit.get_final_qubit_coordinates()
    data = [t.value for t in last.targets_copy()]
    # Our unrotated code has first the qubits at even places. The lattice of Stim may be ours or its
    # mirror image.
    half = (lambda q: places[q][0] % 2) if name == "unrotated" else (lambda q: 0)
    columns = [sorted(data, key=lambda q: (half(q), places[q][::s])) for s in (1, -1)]
    assert len(data) == code.n
    assert sum(map(bool, (protects(circuit, code, qubits) for qubits in columns))) == 1


def test_every_wrong_gate_is_noticed():
    """Leave out one gate of a round after the other, or move it to a wrong qubit."""
    code = codes.surface_code(3)
    lines = str(code.memory(2)).splitlines()
    tried = 0
    for i, line in enumerate(lines):
        name, *targets = line.split()
        if name != "CX":
            continue
        for k in range(0, len(targets), 2):
            without = (
                lines[:i] + [" ".join([name, *targets[:k], *targets[k + 2 :]])] + lines[i + 1 :]
            )
            assert not protects(stim.Circuit("\n".join(without)), code), (line, k)
            tried += 1
    assert tried == 48  # 24 gates in each of 2 rounds


@pytest.mark.parametrize("basis", ["X", "Z"])
@pytest.mark.parametrize(
    "code",
    [codes.surface_code(3), codes.toric_code(3), codes.bicycle_code("[[72,12,6]]")],
    ids=["surface", "toric", "[[72,12,6]]"],
)
def test_an_observable_times_a_check_is_no_new_one(code, basis):
    """The last measurement reads the data qubits in their order.

    So the first observable times a check is again a sum of outcomes.
    """
    circuit = code.memory(2, basis)
    first = next(x for x in circuit.flattened() if x.name == "OBSERVABLE_INCLUDE")
    for check in (code.hx if basis == "X" else code.hz)[::5]:
        records = {t.value for t in first.targets_copy()} ^ {
            int(q) - code.n for q in check.nonzero()[0]
        }
        twice = circuit.copy()
        twice.append(
            "OBSERVABLE_INCLUDE",
            [stim.target_rec(r) for r in sorted(records)],
            circuit.num_observables,
        )
        twice.detector_error_model()  # not random
        verdict = protects(twice, code)
        assert (
            not verdict and "watches no logical operator, or a product of others" in verdict.reason
        )


def test_what_protects_says():
    code = codes.surface_code(3)
    circuit = code.memory(3)
    text = str(circuit.flattened())
    assert (
        str(protects(stim.Circuit("R 0\nTICK\nM 0"), code))
        == "wrong: the circuit has no observable"
    )
    for line, name in ("OBSERVABLE_INCLUDE(1)", "observable L1"), ("DETECTOR", "detector D24"):
        assert str(protects(stim.Circuit(f"{text}\n{line} rec[-1]"), code)) == (
            f"wrong: {name} is random even without noise, so nothing can be learned from it: it "
            "must be a parity of measurements that has a fixed value"
        )
    assert "is no product of checks" in str(
        protects(circuit, codes.CheckMatrices(np.roll(code.hx, 1, 1), np.roll(code.hz, 1, 1)))
    )
    assert "is no product of checks" in str(
        protects(circuit, codes.CheckMatrices(code.hx[1:], code.hz))
    )
    more = codes.CheckMatrices(code.hx, code.hz)
    # Z check 0 has no detectors
    fewer = "\n".join(
        x for x in text.splitlines() if not x.startswith("DETECTOR(0, ") or ", 0)" in x
    )
    assert "at no TICK the detectors watch all Z checks" in str(protects(stim.Circuit(fewer), more))
    twice = text + "\n" + text.splitlines()[-1].replace("INCLUDE(0)", "INCLUDE(1)")
    assert "observable 1 watches no logical operator, or a product of others" in str(
        protects(stim.Circuit(twice), code)
    )
    empty = "\n".join(x for x in text.splitlines() if not x.startswith("DETECTOR"))
    assert not protects(stim.Circuit(empty), code)
    with pytest.raises(ValueError, match="this code has 9 data qubits, not 3"):
        protects(circuit, code, [0, 1, 2])


def test_two_circuits_without_noise_are_no_experiments():
    """Two empty error models are equal, whatever the circuits are."""
    a, b = codes.surface_code(3).memory(3), codes.color_code(3).memory(3)
    for first, second, which in ((a, b, "first"), (SD6NoiseModel(0.001).apply(a), b, "second")):
        with pytest.raises(ValueError, match=f"the {which} circuit has no noise"):
            same_experiment(first, second)
    assert not same_experiment(a, b, noise=SD6NoiseModel(0.001))
    for tolerance in (-0.1, 1, "a"):
        with pytest.raises(ValueError, match="tolerance"):
            same_experiment(a, a, noise=SD6NoiseModel(0.001), tolerance=tolerance)


def test_a_chain_of_near_probabilities_is_not_one_probability():
    """Every probability is within 1 % of the next one, but the first is half of the last one."""
    p = 0.001 * 1.009 ** np.arange(79)

    def model(rates):
        return stim.DetectorErrorModel(
            "\n".join(f"error({x:.17g}) D{i} L0" for i, x in enumerate(rates))
        )

    other = p.copy()
    other[[0, -1]] = p[[-1, 0]]
    # the numbers of detectors do not matter, so an exchange of whole detectors is the same
    assert same_experiment(model(p), model(other), tolerance=0.01)
    # but with a second fault on each detector it matters which rates come together
    pairs = [
        stim.DetectorErrorModel(
            "\n".join(
                f"error({x:.17g}) D{i} L0\nerror({y:.17g}) D{i}"
                for i, (x, y) in enumerate(zip(rates, p))
            )
        )
        for rates in (p, other)
    ]
    assert same_experiment(pairs[0], pairs[0], tolerance=0.01)
    assert not same_experiment(*pairs, tolerance=0.01)


def test_a_missing_detector_is_noticed():
    """Without a detector at the end, half of all errors in the last round stay unseen, and an
    observable says what it is even so.
    """
    code = codes.surface_code(3)
    lines = str(code.memory(3).flattened()).splitlines()
    places = [i for i, line in enumerate(lines) if line.startswith("DETECTOR")]
    refused = []
    for i in places:
        verdict = protects(stim.Circuit("\n".join(lines[:i] + lines[i + 1 :])), code)
        if not verdict:
            assert "is a DETECTOR missing?" in verdict.reason
            refused.append(lines[i])
    # all Z checks. The X checks say nothing about the observable Z
    kind = [line[: line.index(")")].split(", ")[2] for line in refused]
    assert len(refused) == sum(", 1)" in lines[i] for i in places) and {*kind} == {"1"}
    # and all detectors of the last measurement at once
    last = places[-4:]
    fewer = "\n".join(line for i, line in enumerate(lines) if i not in last)
    assert "is a DETECTOR missing?" in protects(stim.Circuit(fewer), code).reason


def test_other_qubits_do_not_disturb():
    """A qubit that is no data qubit is tested alone, before the experiment begins."""
    code = codes.surface_code(3)
    more = stim.Circuit("RX 40\nTICK\nMX 40\nDETECTOR rec[-1]\nTICK") + code.memory(3)
    assert protects(more, code)


def test_fewer_observables_than_logical_qubits():
    code = codes.bicycle_code("[[72,12,6]]")
    lines = [
        line
        for line in str(code.memory(2).flattened()).splitlines()
        if "OBSERVABLE" not in line or "INCLUDE(0)" in line
    ]
    assert "1 of 12 logical Z operators" in str(protects(stim.Circuit("\n".join(lines)), code))


def test_a_memory_of_logical_y():
    """The Steane code, whose checks are all measured at once, in an eigenstate of logical Y."""
    code = codes.color_code(3)
    checks = " ".join(
        "*".join(f"{letter}{q}" for q in np.flatnonzero(row)) for row in code.hx for letter in "XZ"
    )
    y = "*".join(f"Y{q}" for q in range(7))
    detectors = [
        "\n".join(f"DETECTOR rec[-{i}] rec[-{i + back}]" for i in range(first, first + 6))
        for first, back in ((1, 7), (2, 6))
    ]
    circuit = (
        f"R 0 1 2 3 4 5 6\nMPP {checks} {y}\nTICK\nMPP {checks}\n{detectors[0]}\nTICK\n"
        f"MPP {checks} {y}\n{detectors[1]}\nOBSERVABLE_INCLUDE(0) rec[-1] rec[-14]"
    )
    assert "1 logical Y operator" in str(protects(circuit, code))
    # the same as text in a file, and with X in place of Y
    assert "1 logical X operator" in str(protects(circuit.replace(y, y.replace("Y", "X")), code))


@pytest.mark.parametrize("scheme", ["flag", "shor", "superdense", "steane"])
def test_the_schemes_measure_their_code(scheme):
    code = codes.color_code(3)
    assert protects(code.memory(3, scheme=scheme), code)
    # teleportation moves the state to other qubits in every round
    assert not protects(code.memory(3, scheme="knill"), code)


def test_what_is_no_code():
    with pytest.raises(TypeError, match="protects compares a circuit with a code"):
        protects(codes.surface_code(3).memory(3), "surface")
    with pytest.raises(ValueError, match="qubits are the numbers of the data qubits"):
        protects(codes.surface_code(3).memory(3), codes.surface_code(3), "abcdefghi")
