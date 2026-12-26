"""Ways to measure the checks of any CSS code (schemes.py, QEC/gadgets.py), in memory and stability
experiments and in programs.
"""

import functools
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
import stim

from scalerqec import Program, SD6NoiseModel, SIDNoiseModel, codes, same_experiment
from scalerqec.logical import cost
from scalerqec.QEC import circuit_distance, gadgets, ldpc
from scalerqec.QEC.ldpc import CheckMatrices
from scalerqec.QEC.noisemodel import CustomNoiseModel
from scalerqec.QEC.small import steaneCode
from scalerqec.QEC.surface import SurfaceCode
from scalerqec.schemes import Gadgets, OnBlocks, flag, knill, named, shor, steane, superdense

from .outcomes import (
    BLOCKS,
    DEPENDENT,
    FOUR,
    SCHEMES,
    cat_by_measurements,
    collides,
    lost,
    pairs_only,
    random_code,
    rank,
    sums,
    twice,
    with_cz,
)

SD6 = SD6NoiseModel(0.001)
SURFACE, COLOR = codes.surface_code(3), codes.color_code(3)


# ------------------------------------------------------------------------------------------------
# single gadgets


def pauli(letters, size):
    return stim.PauliString(letters + "_" * (size - len(letters)))


@pytest.mark.parametrize("weight", range(1, 9))
@pytest.mark.parametrize(
    "name, kinds", [(name, kind) for name in SCHEMES for kind in "XZ"] + [("superdense", "XZ")]
)
def test_a_gadget_measures_its_check(name, kinds, weight):
    """Stim's test of flows, which are given here, and with signs: a gadget does what the
    description that was found says, and nothing else.
    """
    if weight % 2 and kinds == "XZ":
        pytest.skip("X and Z checks have an even number of common qubits")
    gadget = named(SCHEMES.get(name, name)).gadget(kinds, weight)
    size = weight + gadget.ancillas
    circuit = stim.Circuit(
        "\n".join(f"{gate} {' '.join(map(str, qubits))}" for gate, qubits in gadget.steps)
    )
    flows = [
        stim.Flow(input=pauli(kind * weight, size), measurements=outcomes)
        for kind, outcomes in zip(kinds, gadget.reads)
    ]
    flows += [stim.Flow(measurements=outcomes) for outcomes in gadget.flags]
    for letter, other in ("XZ", "ZX"):
        width = 2 if other in kinds else 1
        for q in range(weight + 1 - width):
            clashing = [
                i
                for i, x in gadget.frames
                if sum(
                    (x >> 2 * p & 3) not in (0, " XZY".index(letter)) for p in range(q, q + width)
                )
                % 2
            ]
            operator = pauli("_" * q + letter * width, size)
            flows.append(stim.Flow(input=operator, output=operator, measurements=clashing))
    assert circuit.num_qubits == size and all(
        circuit.has_flow(flow, unsigned=True) for flow in flows
    )
    # There is no other certain sum but the value of a Z check: data qubits that nobody has prepared
    # are in the state 0.
    assert circuit.count_determined_measurements() == len(gadget.flags) + ("Z" in kinds)
    assert rank([sum(1 << i for i in outcomes) for outcomes in gadget.flags]) == len(gadget.flags)


def test_the_size_of_the_gadgets():
    def size(scheme, weight):
        gadget = named(scheme).gadget("X", weight)
        return gadget.ancillas, len(gadget.flags)

    assert [size("flag", w) for w in (3, 4, 6, 8)] == [(1, 0), (2, 1), (2, 1), (2, 1)]
    assert [size(flag(9), w) for w in (4, 5, 6, 8)] == [(2, 1), (3, 2), (3, 2), (4, 3)]
    assert [size("shor", w) for w in (1, 2, 3, 4, 6)] == [(1, 0), (2, 0), (3, 0), (5, 1), (7, 1)]
    assert [size(shor(5), w) for w in (4, 6)] == [(6, 2), (9, 3)]
    assert superdense().gadget("XZ", 6).ancillas == 2 and superdense().gadget("XZ", 6).flags == ()


def spread(gadget, weight, faults):
    """The most errors on the data, up to the check itself, that so many faults can make without a
    flag. A fault is any Pauli operator on the qubits of an operation, after it, or a wrong outcome.
    """
    size, effects = weight + gadget.ancillas, set()
    for i, (name, qubits) in enumerate(gadget.steps):
        rest = stim.Circuit(
            "\n".join(
                f"{gate} {' '.join(map(str, where))}" for gate, where in gadget.steps[i + 1 :]
            )
            + f"\nI {size - 1}"
        )
        measured = sum(gate[0] == "M" for gate, _ in gadget.steps[: i + 1])
        for letters in np.ndindex(*[4] * len(qubits)):
            error = stim.PauliString(size)
            for q, letter in zip(qubits, letters):
                error[q] = letter
            # The error at the end, and the outcomes that it flips
            simulator = stim.FlipSimulator(
                batch_size=1, disable_stabilizer_randomization=True, num_qubits=size
            )
            for q in range(size):
                simulator.set_pauli_flip(error[q], qubit_index=q, instance_index=0)
            simulator.do(rest)
            flips = {
                measured + j
                for j in np.flatnonzero(simulator.get_measurement_flips(instance_index=0))
            }
            for wrong in ([], [measured - 1]) if name[0] == "M" else ([],):
                outcomes = flips ^ set(wrong)
                flags = tuple(len(outcomes & {*flag}) % 2 for flag in gadget.flags)
                effects.add(
                    (str(simulator.peek_pauli_flips(instance_index=0))[1 : weight + 1], flags)
                )
    worst = 0
    for some in combinations(effects, faults):
        if not np.any(np.sum([flags for _, flags in some], axis=0) % 2):
            product = functools.reduce(
                lambda a, b: a * b, (stim.PauliString(errors) for errors, _ in some)
            )
            worst = max(worst, min((product * stim.PauliString(x * weight)).weight for x in "_X"))
    return worst


@pytest.mark.parametrize("weight", range(4, 9))
def test_no_single_fault_spreads_without_a_flag(weight):
    assert spread(named("standard").gadget("X", weight), weight, 1) >= weight // 2 > 1
    assert spread(named("flag").gadget("X", weight), weight, 1) == 1
    assert spread(named("shor").gadget("X", weight), weight, 1) == 1
    assert spread(shor(0).gadget("X", weight), weight, 1) >= weight // 2


@pytest.mark.parametrize("weight", (5, 6))
def test_no_two_faults_make_three_errors_without_a_flag(weight):
    assert spread(flag(2).gadget("X", weight), weight, 2) == 2
    assert spread(shor(2).gadget("X", weight), weight, 2) == 2
    assert spread(flag(1).gadget("X", weight), weight, 2) > 2


@pytest.mark.parametrize(
    "circuit, said",
    [
        ("RX 2\nCX 2 0\nMX 2", "this is no gadget for X0*X1: it does not measure X0*X1"),
        ("RX 2\nCX 2 0 2 1\nMX 2\nR 3\nCX 0 3\nM 3", "it does not leave X0 alone"),
        ("MXX 0 2\nMXX 1 2", "it does not leave Z0*Z1 alone"),
        (
            "RX 2\nCX 2 0 2 1\nMX 2\nCX rec[-1] 0",
            "CX rec[-1] 0 acts on something else than a qubit",
        ),
        ("RX 2\nCX 2 0 2 1\nMX !2", "MX !2 acts on something else than a qubit"),
        ("RX 2\nCX 0 1", "CX 0 1 joins two data qubits, but every gate may touch only one of them"),
        (
            "RX 2\nCX 2 0 2 1\nMX 2\nX_ERROR(0.1) 2",
            "it contains X_ERROR(0.1) 2, but only gates, resets and measurements of one or two "
            "qubits can be in it",
        ),
        ("RX 2\nCX 2 0 2 1\nMX(0.1) 2", "without noise and without detectors"),
        ("MPP X0*X1", "only gates, resets and measurements of one or two qubits"),
        ("nonsense", "line 1: unknown instruction NONSENSE"),
    ],
)
def test_what_is_no_gadget_is_refused(circuit, said):
    code = CheckMatrices([[1, 1]], np.zeros((0, 2)))
    with pytest.raises(ValueError) as error:
        code.memory(1, scheme=lambda w: circuit)
    assert said in str(error.value)


def test_refusals_of_other_gadgets():
    def backwards(w):
        return f"RX {w}\nCX {' '.join(f'{w} {q}' for q in reversed(range(w)))}\nMX {w}"

    def by_y(w):
        return (
            f"RX {w}\nR {w + 1}\nCY "
            + " ".join(f"{w} {q}" for q in range(w))
            + f"\nCX {' '.join(f'{q} {w + 1}' for q in range(w))}\nMX {w}\nM {w + 1}"
        )

    with pytest.raises(
        ValueError, match="comes to data qubit 2 after others whose turn is later in the schedule"
    ):
        FOUR.memory(1, scheme=backwards)
    with pytest.raises(
        ValueError,
        match="a gate must act on a data qubit by X or by Z, as CX and CZ do, and not as CY does",
    ):
        gadgets._letter("CY", 1)
    assert [
        gadgets._letter(*x)
        for x in (("CX", 0), ("CX", 1), ("CZ", 1), ("XCZ", 0), ("MXX", 0), ("MZZ", 1))
    ] == [*"ZXZXXZ"]
    with pytest.raises(
        ValueError, match="C_XYZ has no mirror image here: give the gadgets for X and for Z checks"
    ):
        FOUR.memory(
            1,
            scheme=lambda w: (
                f"RX {w}\nC_XYZ {w}\nC_XYZ {w}\nC_XYZ {w}\nCX "
                f"{' '.join(f'{w} {q}' for q in range(w))}\nMX {w}"
            ),
        )
    with pytest.raises(
        ValueError,
        match="superdense measures an X and a Z check on the same qubits together, but not every check of this code has such a partner",
    ):
        SURFACE.memory(1, scheme="superdense")
    for text, meant in (
        ("flag(2)", flag(2)),
        ("shor(0)", shor(0)),
        ("shor(3)", shor(3)),
        ("steane(2)", steane(2)),
        ("knill(0)", knill(0)),
    ):
        assert (FOUR.memory(2, scheme=text) == FOUR.memory(2, scheme=meant)) and named(
            text
        ).name == text
    with pytest.raises(ValueError, match=r"unknown scheme 'superdense\(2\)'"):
        FOUR.memory(1, scheme="superdense(2)")
    with pytest.raises(
        ValueError,
        match="unknown scheme 'flags': give one of the names standard, flag, shor, superdense, steane, knill, or a function",
    ):
        SURFACE.memory(1, scheme="flags")
    for maker, value in ((flag, 0), (flag, True), (shor, -1), (steane, 1.5), (knill, "1")):
        with pytest.raises(ValueError, match="must be an integer, at least"):
            maker(value)


def test_the_proof_of_a_whole_round(monkeypatch):
    """The gadgets of a round are compared with the checks and the logical operators once more, all
    together.
    """
    keep = ldpc.placed

    def wrong(*args):
        found = keep(*args)
        found.reads[0], found.reads[1] = found.reads[1], found.reads[0]
        return found

    monkeypatch.setattr(ldpc, "placed", wrong)
    assert SURFACE.memory(1)  # here the condition on the schedule is the proof
    with pytest.raises(
        ValueError,
        match="with this schedule the gadgets of flag disturb each other, although each of them alone measures its check",
    ):
        SURFACE.memory(1, scheme="flag")


# ------------------------------------------------------------------------------------------------
# whole circuits


@pytest.mark.parametrize("name", SCHEMES)
@pytest.mark.parametrize("seed", range(12))
def test_random_codes(name, seed):
    """Every certain sum of outcomes is found, as with one ancilla: the checks of a random code may
    depend on each other, which `css_memory` does not use.
    """
    rng = np.random.default_rng([seed, len(name)])
    code = (
        random_code(rng)
        if seed % 3
        else [SURFACE, COLOR, codes.planar_code(2), codes.surface_code(2, 3)][seed // 3]
    )
    options = {
        "rounds": 1 + seed % 4,
        "common_readout": (False, True, "two steps")[int(rng.integers(3))],
        "basis": ("X", "Z", "XZ")[int(rng.integers(3))],
    }
    if options["basis"] != "XZ":
        options["ideal"] = ("", "start", "end", "start end")[int(rng.integers(4))]
    circuit, plain = code.memory(scheme=SCHEMES[name], **options), code.memory(**options)
    circuit.detector_error_model()  # Stim agrees that all detectors and observables are certain
    assert (
        lost(circuit) == lost(plain)
        and not collides(circuit)
        and circuit.num_observables == plain.num_observables
    )


@pytest.mark.parametrize("seed", range(12))
def test_random_codes_with_equal_checks(seed):
    rng = np.random.default_rng(seed)
    code = random_code(rng, same=True)
    for scheme in "superdense", Gadgets(both=superdense().both, x=flag().x):
        options = {
            "rounds": 1 + seed % 4,
            "common_readout": (False, True, "two steps")[seed % 3],
            "basis": ("X", "Z", "XZ")[seed // 3 % 3],
        }
        circuit = code.memory(scheme=scheme, **options)
        circuit.detector_error_model()
        assert lost(circuit) == lost(code.memory(**options)) and not collides(circuit)


@pytest.mark.parametrize(
    "scheme", [*(name for name in SCHEMES if name != "standard"), "superdense"]
)
@pytest.mark.parametrize("basis", "XZ")
def test_stability(scheme, basis):
    square = np.array([[1, 1, 0, 0], [0, 0, 1, 1], [1, 1, 1, 1]])
    code = CheckMatrices(square, square)
    circuit = code.stability(3, basis, scheme=SCHEMES.get(scheme, scheme))
    circuit.detector_error_model()
    assert lost(circuit) == lost(code.stability(3, basis)) and circuit.num_observables == 1


def test_the_flags_are_marked():
    circuit = SURFACE.memory(5, scheme=flag(2))
    flags = [op for op in circuit.flattened() if op.name == "DETECTOR" and op.tag == "flag"]
    assert len(flags) == 5 * 4  # the four checks of weight 4 have one each
    rows = {tuple(op.gate_args_copy()) for op in flags}
    heavy = [
        (row, kind)
        for kind, h in enumerate((SURFACE.hx, SURFACE.hz))
        for row in np.flatnonzero(np.sum(h, axis=1) == 4)
    ]
    assert rows == {(row, r, kind, 0) for row, kind in heavy for r in range(5)}
    # With the checks of one type only: a fault on the ancilla of an X check is an X error, which
    # the Z checks see.
    only = [
        op
        for op in SURFACE.memory(2, scheme="flag", detectors="Z").flattened()
        if op.name == "DETECTOR" and op.tag == "flag"
    ]
    assert len(only) == 2 * 2 and all(op.gate_args_copy()[2] == 0 for op in only)


def test_nothing_happens_in_the_step_of_the_reset():
    """A check of weight 1 can be measured without an ancilla.

    Its measurement is not in the step in which the data qubits are reset.
    """
    code = CheckMatrices([[1, 0, 0]], [[0, 1, 1]])
    circuit = code.memory(3, "XZ", scheme=Gadgets(lambda w: "MX 0" if w == 1 else gadgets.bare(w)))
    circuit.detector_error_model()
    assert (
        lost(circuit) == 0
        and not collides(circuit)
        and not collides(
            code.memory(3, "Z", scheme=lambda w: "MX 0" if w == 1 else gadgets.bare(w))
        )
    )


@pytest.mark.parametrize(
    "scheme, distances",
    [
        ("standard", (2, 3)),
        ("flag", (3, 5)),
        ("shor", (3, 5)),
        ("superdense", (3, 5)),
        (flag(2), (3, 5)),
    ],
)
def test_the_circuit_distance_of_color_codes(scheme, distances):
    """One ancilla for each check halves the distance.

    All other schemes have the distance of the code.
    """
    for d, expected in zip((3, 5), distances):
        for basis in "XZ":
            assert (
                circuit_distance(SD6.apply(codes.color_code(d).memory(2, basis, scheme=scheme)))
                == expected
            )


def test_superdense_needs_fewer_steps_than_one_ancilla_for_each_check():
    def steps(scheme):
        return (
            codes.color_code(5).memory(4, scheme=scheme).num_ticks
            - codes.color_code(5).memory(3, scheme=scheme).num_ticks
        )

    assert (steps("superdense"), steps("standard"), steps("flag")) == (11, 12, 14)
    assert (
        codes.color_code(5).memory(3, scheme="superdense").num_qubits
        == codes.color_code(5).memory(3).num_qubits
    )


def test_the_table_of_costs_in_the_guide():
    """docs/schemes.md: qubits in use at the same time, and time steps per round."""
    page = (Path(__file__).parents[2] / "docs" / "schemes.md").read_text(encoding="utf-8")
    rows = page[page.index("| Scheme | Steane code: qubits") :].split("\n\n")[0].splitlines()[2:]
    assert len(rows) == 6
    for row in rows:
        name, *cells = (cell.strip() for cell in row.strip("|").split("|"))
        for code, cell in zip((COLOR, codes.color_code(5), SURFACE), cells):
            if cell == "not possible":
                with pytest.raises(ValueError, match=name):
                    code.memory(3, scheme=name)
                continue
            three, four = code.memory(3, scheme=name), code.memory(4, scheme=name)
            found = cost(three).qubits, four.num_ticks - three.num_ticks
            assert [*found] == [int(number) for number in cell.split(",")[:2]], (name, cell)


def old_standard(w):
    """One ancilla, as in `StabCode`: the outcome is turned into Z before it is read."""
    return f"R {w}\nH {w}\nCX {' '.join(f'{w} {q}' for q in range(w))}\nH {w}\nM {w}"


def old_flag(w):
    return (
        f"R {w} {w + 1}\nH {w}\nCX {w} {w + 1} "
        + " ".join(f"{w} {q}" for q in range(w))
        + f" {w} {w + 1}\nH {w}\nM {w} {w + 1}"
    )


def old_flag_z(w):
    return (
        f"R {w} {w + 1}\nH {w + 1}\nCX {w + 1} {w} "
        + " ".join(f"{q} {w}" for q in range(w))
        + f" {w + 1} {w}\nH {w + 1}\nM {w} {w + 1}"
    )


def halves(first, last):
    middle = (first + last + 1) // 2
    return (
        [] if last - first < 2 else [(first, middle), *halves(first, middle), *halves(middle, last)]
    )


def old_shor(w, z=False):
    """The cat state of `StabCode`, which is not verified but taken apart again."""
    tree = [(w + b, w + a) if z else (w + a, w + b) for a, b in halves(0, w)]
    turned = "\n".join(f"H {q}" for q in (range(w + 1, 2 * w) if z else [w]))
    couple = [(q, w + q) if z else (w + q, q) for q in range(w)]
    gates = "\n".join(f"CX {a} {b}" for a, b in [*tree, *couple, *reversed(tree)])
    return (
        f"R {' '.join(map(str, range(w, 2 * w)))}\n{turned}\n{gates}\n{turned}\nM "
        f"{' '.join(map(str, range(w, 2 * w)))}"
    )


def old_knill(p, blocks):
    """The Bell pair is encoded by a measurement of all checks on one half, and not verified."""
    for data in blocks:
        plus, zero = p.block(data.code, "+"), p.block(data.code, "0")
        p.cx(plus, zero)
        p.idle(1, zero)
        p.cx(data, plus)
        p.swap(data, zero)
        p.measure(zero, "X")
        p.measure(plus, "Z")


# The old circuits begin at other times with their ancillas, and turn qubits with H where the new
# ones have other resets and measurements.
GATES_ONLY = CustomNoiseModel(
    after={"two-qubit gate": "DEPOLARIZE2(0.001)", "one-qubit gate": "", "reset": "FLIP(0.002)"},
    before={"measurement": "FLIP(0.003)"},
    idle="",
)
OLD = {
    "Standard": (
        Gadgets(old_standard, lambda w: gadgets.mirrored(gadgets.bare(w))),
        SIDNoiseModel(0.001),
    ),
    "Flag": (Gadgets(old_flag, old_flag_z), SIDNoiseModel(0.001)),
    "Shor": (Gadgets(old_shor, lambda w: old_shor(w, True)), SIDNoiseModel(0.001)),
    "Knill": (OnBlocks(old_knill), GATES_ONLY),
}


@pytest.mark.parametrize("make", [steaneCode, lambda: SurfaceCode(3)])
@pytest.mark.parametrize("basis", "XZ")
@pytest.mark.parametrize("name", OLD)
def test_the_schemes_of_stabcode_are_the_same_experiments(make, basis, name):
    """Two programs that share no code write circuits with the same error model."""
    scheme, noise = OLD[name]
    old = make()
    old.scheme, old.rounds, old.basis = name, 3, basis
    old.construct_circuit()
    checks = old.stabilizers
    steps = np.zeros((len(checks), old.n), int)
    for t, layer in enumerate(old._cx_schedule):
        for pair in layer:
            steps[max(pair) - old.n, min(pair)] = t + 1
    is_x = np.array([{*check} <= {*"IX"} for check in checks])
    code = CheckMatrices(steps[is_x] > 0, steps[~is_x] > 0, (steps[is_x], steps[~is_x]))
    new = code.memory(3, basis, scheme=scheme, common_readout=True)
    assert same_experiment(old.stimcirc, new, noise=noise)


# ------------------------------------------------------------------------------------------------
# whole blocks


@pytest.mark.parametrize("name", BLOCKS)
@pytest.mark.parametrize("code", [SURFACE, COLOR, FOUR])
def test_steane_and_knill(name, code):
    for basis in "X", "Z", "XZ":
        circuit = code.memory(2, basis, scheme=BLOCKS[name], common_readout=basis == "X")
        assert (
            lost(circuit) == 0
            and not collides(circuit)
            and circuit.num_observables == code.k * len(basis)
        )
        verified = [
            op for op in circuit.flattened() if op.name == "DETECTOR" and "verify" in op.tag.split()
        ]
        assert bool(verified) == ("(0)" not in name)


@pytest.mark.parametrize("name", BLOCKS)
def test_checks_that_depend_on_each_other(name):
    """Each round measures the checks of the ancilla blocks once.

    So wrong outcomes show only because the checks depend on each other, and every check is compared
    with those of the data in every round.
    """
    for basis in "XZ":
        sizes = [DEPENDENT.memory(rounds, basis, scheme=BLOCKS[name]) for rounds in (2, 3, 4)]
        assert [lost(circuit) for circuit in sizes] == [0, 0, 0]
        assert np.diff([circuit.num_detectors for circuit in sizes], 2) == 0


@pytest.mark.parametrize("scheme", ["steane", "knill"])
def test_the_circuit_distance_with_whole_blocks(scheme):
    assert circuit_distance(SD6.apply(COLOR.memory(2, "XZ", scheme=scheme))) == 3
    # nobody looks for errors that spread
    assert (
        circuit_distance(
            SD6.apply(COLOR.memory(2, "XZ", scheme=named(scheme).name and BLOCKS[f"{scheme}(0)"]))
        )
        == 2
    )
    assert circuit_distance(SD6.apply(SURFACE.memory(2, "XZ", scheme=scheme))) == 3


def test_the_logical_operators_have_an_order():
    """First all logical X, then all logical Z operators, as in `css_memory`."""
    for scheme in "steane", "knill":
        p = Program(scheme=scheme)
        p.block(FOUR, name="a")
        p.idle(2)
        assert p.flows() == [f"{x}_a[{i}] -> {x}_a[{i}]" for x in "XZ" for i in range(2)]


def test_qubits_are_used_again():
    sizes = [
        COLOR.memory(rounds, scheme=scheme).num_qubits
        for scheme in ("steane", "knill")
        for rounds in (1, 2, 5)
    ]
    # the data and four ancilla blocks, whose last three qubits measure nothing
    assert {*sizes} == {5 * 13 - 3}


def test_a_scheme_on_blocks_of_your_own():
    def half(p, blocks):
        for a in blocks:
            zero = p.block(a.code, "0")
            p.idle(1, zero, checks="unknown")
            p.cx(zero, a)
            p.measure(zero, "X")

    p = Program(scheme=OnBlocks(half, "flag"))
    a, b = p.block(COLOR, "+"), p.block(COLOR, "+")
    p.idle(3)
    p.idle(2, a)
    p.surgery("ZZ", a, b, rounds=2)  # with the gadgets of the scheme
    p.measure(a, "X")
    p.measure(b, "X")
    circuit = p.circuit()
    assert lost(circuit) == 0 and any(op.tag == "flag" for op in circuit.flattened())


def test_refusals_of_schemes_on_blocks():
    with pytest.raises(
        ValueError,
        match="bad has measured the block q0, but the blocks stay: `Program.swap` gives a block the qubits of another one",
    ):
        COLOR.memory(1, scheme=OnBlocks(lambda p, blocks: p.measure(blocks[0], "X"), name="bad"))
    with pytest.raises(
        ValueError,
        match="bad has left the block q1 behind: a round has to measure all blocks that it makes",
    ):
        COLOR.memory(1, scheme=OnBlocks(lambda p, blocks: p.block(COLOR, "0"), name="bad"))
    with pytest.raises(
        ValueError,
        match="mine needs a scheme with ancillas for its single checks, and steane works on whole blocks, too",
    ):
        OnBlocks(print, "steane", "mine")
    for call in (
        lambda: COLOR.stability(3, scheme="steane"),
        lambda: COLOR.memory(3, scheme="knill", detectors="Z"),
        lambda: COLOR.memory(3, scheme="knill", ideal="end"),
    ):
        with pytest.raises(
            ValueError,
            match="works on whole blocks: there is only a memory experiment, with the detectors of all checks, and without `ideal`",
        ):
            call()
    p = Program(scheme="steane")
    with pytest.raises(ValueError, match="there is no block"):
        p.idle()
    p.block(COLOR)
    with pytest.raises(ValueError, match="rounds must be a positive integer, not 0"):
        p.idle(0)
    with pytest.raises(ValueError, match="steane works on whole blocks, and measures all checks"):
        p.idle(1, checks="X")


# ------------------------------------------------------------------------------------------------
# programs


def draw(rng, blocks):
    """A random program with random schemes. Steps that the codes do not allow are left out."""
    every = {**SCHEMES, **BLOCKS, "superdense": "superdense"}

    def scheme():
        return every[list(every)[rng.integers(len(every))]]

    p = Program(common_readout=(False, True, "two steps")[rng.integers(3)], scheme=scheme())
    for _ in range(rng.integers(1, 3)):
        p.block(blocks[rng.integers(len(blocks))], (None, "0", "+", "S")[rng.integers(4)])
    for _ in range(rng.integers(3, 9)):
        some = [p.blocks[i] for i in rng.permutation(len(p.blocks))]
        what, rounds = rng.integers(10), int(rng.integers(1, 5))
        try:
            if what == 0 and len(some) < 4:
                p.block(blocks[rng.integers(len(blocks))], "0+"[rng.integers(2)])
            elif what <= 2:
                p.idle(rounds, scheme=scheme())
            elif what == 3:
                p.idle(rounds, some[0])
            elif what == 4:
                p.idle(
                    rounds,
                    *some[: rounds % 2],
                    checks=("X", "Z", "unknown")[rng.integers(3)],
                    scheme=scheme(),
                )
            elif what == 5:
                p.cx(*some[: 2 * (len(some) // 2)])
            elif what == 6 and len(some) > 1:
                p.swap(*some[:2])
            elif what == 7:
                p.surgery("XZ"[rounds % 2] * 2, *(b[0] for b in some[:2]), rounds=rounds)
            elif what == 8:
                p.h(some[0])
            elif what == 9 and len(some) > 1:
                p.idle(1, some[0], scheme="standard")
                p.measure(some[0], "XZ"[rounds % 2], detect=rounds > 2)
        except (ValueError, TypeError):
            pass
    p.idle(1, scheme="standard")
    return p


@pytest.mark.parametrize(
    "blocks", [[SURFACE, codes.surface_code(2)], [COLOR], [FOUR], [codes.planar_code(2)]]
)
@pytest.mark.parametrize("seed", range(25))
def test_random_programs(blocks, seed):
    """`Program.circuit` compares every program with perfect logical qubits.

    Here Stim counts the certain sums: none is lost, and none is there twice.
    """
    p = draw(np.random.default_rng(seed), blocks)
    circuit = p.circuit()
    detectors, observables = sums(circuit)
    assert (
        rank(detectors + observables) == len(detectors) + len(observables)
        and lost(circuit) == 0
        and not collides(circuit)
    )
    p.postselect("detectors")
    # without those of the perfect end
    assert len(p.postselected) == circuit.num_detectors - sum(
        len(b.code.hx) + len(b.code.hz) for b in p.blocks
    )


def test_some_of_the_checks():
    p = Program()
    a = p.block(COLOR, "0")
    p.block(COLOR, "+")
    p.idle(2, checks="unknown")  # three X checks of the first, and three Z checks of the second
    assert p.circuit().num_measurements == 2 * 6 + 12 + 1 + 1  # and the perfect end
    p.idle(1, checks="unknown")
    assert p.circuit().num_measurements == 2 * 6 + 12 + 1 + 1  # there is none any more
    p.idle(1, a, checks="Z")
    p.idle(3, checks="X", scheme="flag")
    assert (
        p.circuit().num_measurements == 2 * 6 + 3 + 3 * 2 * 6 + 12 + 1 + 1
        and lost(p.circuit()) == 0
    )
    with pytest.raises(ValueError, match='checks must be "XZ", "X", "Z" or "unknown", not \'Y\''):
        p.idle(1, checks="Y")


def test_pairs_of_blocks():
    p = Program()
    a, b, c, d = (p.block(FOUR, name=x) for x in "abcd")
    p.idle()
    p.cx(a, b, c, d)
    assert p.circuit().num_ticks == Program_ticks(1) and "X_c[0] -> X_c[0]*X_d[0]" in p.flows()
    with pytest.raises(ValueError, match="CX is between pairs of blocks, but there are 3"):
        p.cx(a, b, c)
    with pytest.raises(
        ValueError, match="q4 have 4 and 7 data qubits: a transversal gate needs the same number"
    ):
        p.cx(a, b, c, p.block(COLOR))


def Program_ticks(gates):
    p = Program()
    a, b = p.block(FOUR), p.block(FOUR)
    p.idle()
    for _ in range(gates):
        p.cx(a, b)
    return p.circuit().num_ticks


def test_swap():
    p = Program()
    a, b = p.block(FOUR, name="a"), p.block(FOUR, name="b")
    before = a.qubits
    p.swap(a, b)
    p.idle(2)
    assert np.array_equal(b.qubits, before) and "X_a[1] -> X_b[1]" in p.flows()
    p.measure(b, "Z")
    assert "Z_a[0] -> 1" in p.flows()
    with pytest.raises(ValueError, match="a and c have 2 and 1 logical qubits"):
        p.swap(a, p.block(COLOR, name="c"))
    with pytest.raises(ValueError, match="the block a is there twice"):
        p.swap(a, a)


def test_logical_outcomes_as_detectors():
    """Two blocks in the same state, one of which is measured: its logical outcome is certain."""
    p = Program()
    a, b = p.block(COLOR, "0"), p.block(COLOR, "0")
    p.idle(1, checks="unknown", scheme="flag")
    p.cx(a, b)
    with p.tagged("mine"), p.tagged("other"):
        p.measure(b, "Z", detect=True)
    circuit = p.circuit()
    mine = [op for op in circuit.flattened() if op.tag == "mine other"]
    assert len(mine) == 4 and lost(circuit) == 0 and circuit.num_observables == 1
    assert len([op for op in circuit.flattened() if op.tag == "flag"]) == 2 * 3
    p.postselect("other")
    numbers = [
        i
        for i, op in enumerate(op for op in circuit.flattened() if op.name == "DETECTOR")
        if "other" in op.tag
    ]
    assert p.postselected == numbers
    p.postselect("flag", "outcomes")
    assert len(p.postselected) == 4 + 6
    with pytest.raises(
        ValueError,
        match='post-selection is on "detectors", "outcomes" or on detectors with a tag, but none has the tag \'nonsense\' so far',
    ):
        p.postselect("nonsense")
    with pytest.raises(ValueError, match="a tag is one word, not 'two words'"):
        with p.tagged("two words"):
            pass


def test_the_tag_of_flags_in_a_tagged_block():
    p = Program(scheme=cat_by_measurements)
    p.block(FOUR, "0")
    with p.tagged("late"):
        p.idle(4, scheme=twice)
        p.idle(1, scheme=with_cz)
        p.idle(5, scheme=pairs_only)
    tags = {op.tag for op in p.circuit().flattened() if op.name == "DETECTOR"}
    assert tags == {"flag late", "late", ""} and lost(p.circuit()) == 0
    p.postselect("flag")
    assert len(p.postselected) == 4 * 2
