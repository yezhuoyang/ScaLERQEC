"""The noise models of the papers, written as texts: they give the circuits of reproductions/.

Every case takes a noisy circuit from the script of a paper, and the same circuit without noise. The
text must write the same noise into it. Layers of noise that belong to no operation become marks,
I_ERROR[round] 0 1 2. If a channel stands at another place, such as in front of a measurement instead
of behind it, all errors of the circuit are compared: the detectors that they flip, and how likely
they are.
"""

import importlib
import re
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest
import stim

FOLDER = Path(__file__).parents[1] / "reproductions"
if not FOLDER.exists():
    pytest.skip("the folder reproductions is not part of the package", allow_module_level=True)
sys.path.insert(0, str(FOLDER))

from noises import PAPERS, TEXTS, WITHOUT_A_TEXT, noise_of  # noqa: E402

from scalerqec import SD6NoiseModel, SI1000NoiseModel  # noqa: E402
from scalerqec.claims.edges import shares_of  # noqa: E402
from scalerqec.logicalq import noises  # noqa: E402

P = 0.004
MODELS = ["EM3NoiseModel", "SD6NoiseModel", "SI1000NoiseModel", "NoiseModel", "CustomNoiseModel"]
QUIET = {"TICK", "DETECTOR", "OBSERVABLE_INCLUDE", "QUBIT_COORDS", "SHIFT_COORDS"}


def script(paper):
    """The script of a paper. If its circuits are texts in LogicalQ now, with the functions that made them before."""
    name = f"s{re.sub('[^0-9a-z]', '_', paper)}"
    now = importlib.import_module(name)
    if not (Path(__file__).parent / "old_reproductions" / f"{name}.py").exists():
        return now
    before = importlib.import_module(f".old_reproductions.{name}", __package__)
    return SimpleNamespace(**{**vars(now), **vars(before)})


def is_noise(op):
    gate = stim.gate_data(op.name)
    return gate.is_noisy_gate and not gate.produces_measurements


def written(name, targets, args=(), tag=""):
    return stim.CircuitInstruction(name, targets, args, tag=tag)


# ---------------------------------------------------------------- the circuit without its noise


def without_noise(circuit, mark=lambda op, last: None, ideal=lambda op: False, step=None):
    """The same circuit without noise.

    `mark` gives names to layers of noise, with the operation in front of them. `ideal` says which
    operations have no noise. A time step ends in front of the operations for which `step` is true.
    """
    bare, last = stim.Circuit(), None
    for op in circuit.flattened():
        if is_noise(op):
            if name := mark(op, last):
                bare.append(written("I_ERROR", op.targets_copy(), tag=name))
            continue
        if step is not None and op.name not in QUIET and step(op, last):
            bare.append("TICK")
        measures = stim.gate_data(op.name).produces_measurements
        args = [] if measures else op.gate_args_copy()
        bare.append(written(op.name, op.targets_copy(), args, "ideal" if ideal(op) else op.tag))
        if op.name not in QUIET:
            last = op
    return bare


def layer(op, last):
    """A mark for every layer of DEPOLARIZE1 that does not stand behind a gate on the same qubits."""
    return op.name == "DEPOLARIZE1" and op.targets_copy() != last.targets_copy() and "round"


def every(op, last):
    return "round"


def perfect(op):
    """A measurement without wrong results, in a circuit in which the others have them."""
    return stim.gate_data(op.name).produces_measurements and not op.gate_args_copy()


class NoNoise:
    """Instead of the noise models of a script: it gives back the circuit, and marks what it got."""

    def __init__(self, *args, **options):
        pass

    def apply(self, circuit):
        got = stim.Circuit()
        for op in circuit.flattened():
            tag = op.tag if op.tag == "ideal" else "noisy"
            got.append(written(op.name, op.targets_copy(), op.gate_args_copy(), tag))
        return got


def built(monkeypatch, paper, build, instead=NoNoise):
    """What the script builds if its noise models do nothing. Whatever it adds to the circuit later
    has no noise, and begins and ends with a time step of its own.
    """
    module_of_paper = script(paper)
    with monkeypatch.context() as patch:
        for name, module in list(sys.modules.items()):
            if re.fullmatch(r"(.+\.)?s(quant|\d{4})_\w+", name):
                for model in MODELS:
                    if hasattr(module, model):
                        patch.setattr(module, model, instead)
                if hasattr(module, "NOISE"):
                    patch.setattr(module, "NOISE", dict.fromkeys(module.NOISE, instead))
        circuit = build(module_of_paper)
    bare, before, new = stim.Circuit(), None, True
    for op in circuit.flattened():
        if is_noise(op):
            continue
        inside = op.tag in ("noisy", "ideal")
        if op.name not in QUIET:
            if before not in (None, inside) and not new:
                bare.append("TICK")
            before = inside
        new = op.name == "TICK" or (new and op.name in QUIET)
        tag = "ideal" if op.tag != "noisy" and op.name not in QUIET else ""
        bare.append(written(op.name, op.targets_copy(), op.gate_args_copy(), tag))
    return bare


def resting(circuit, chosen):
    """The qubits that have nothing to do in some time steps rest there without noise: I[ideal].

    `chosen` gives the numbers of these steps, from what the operations of every step are called.
    """
    steps = [[]]
    for op in circuit:
        steps[-1].append(op)
        if op.name == "TICK":
            steps.append([])
    numbers = chosen([{op.name for op in step} for step in steps])
    result = stim.Circuit()
    for i, step in enumerate(steps):
        busy = {
            t.qubit_value
            for op in step
            if op.name not in QUIET and op.name != "I_ERROR"
            for t in op.targets_copy()
            if t.qubit_value is not None
        }
        free = sorted(set(range(circuit.num_qubits)) - busy)
        if i in numbers and free:
            result.append(written("I", free, tag="ideal"))
        for op in step:
            result.append(op)
    return result


# ---------------------------------------------------------------- the two comparisons


def parts(circuit):
    """The operations in their order, and every channel with its qubits and its place: after how many
    operations on each of these qubits.
    """
    operations, noise, done = [], Counter(), Counter()
    for op in circuit.flattened():
        if op.name in ("I_ERROR", "TICK", "I"):
            continue
        args = tuple(float(f"{x:.5g}") for x in op.gate_args_copy())
        for group in op.target_groups():
            qubits = [t.qubit_value for t in group if t.qubit_value is not None]
            if not is_noise(op):
                right = any(args) and stim.gate_data(op.name).produces_measurements
                operations.append((op.name, args if right else (), tuple(map(str, group))))
                done.update(qubits)
            elif any(args):
                place = tuple(done[q] for q in qubits)
                noise[op.name, args, tuple(map(str, group)), place] += 1
    return operations, noise


def errors(circuit):
    """Which detectors and observables flip together, and how likely this is."""
    found = {}
    model = circuit.flattened().detector_error_model(approximate_disjoint_errors=True)
    for error in model.flattened():
        if error.type == "error":
            key = frozenset(map(str, error.targets_copy()))
            p, q = found.get(key, 0.0), error.args_copy()[0]
            found[key] = p + q - 2 * p * q
    return {key: p for key, p in found.items() if p > 1e-15 and key}


def agree(ours, theirs, same):
    if same == "circuit":
        assert parts(ours) == parts(theirs)
    else:
        assert parts(ours) != parts(theirs)  # else the case could say more
        a, b = errors(ours), errors(theirs)
        assert a.keys() == b.keys() and a
        assert max(abs(p / b[key] - 1) for key, p in a.items()) < 1e-5


def text_writes(paper, name, values, bare):
    model = noise_of(paper, name).noise(**(values or {"p": P}))
    return model.compile(unproved=True).apply(bare)


# ---------------------------------------------------------------- the papers

# paper, name of the model, the numbers if they are not p = P, what is the same, and the circuit
WITH_MODELS = [
    ("2108.10457", "SD6", {}, "circuit", lambda s: s.honeycomb("SD6", 4, "H", P)),
    ("2108.10457", "SI1000", {}, "circuit", lambda s: s.honeycomb("SI1000", 4, "V", P)),
    ("2108.10457", "EM3", {}, "circuit", lambda s: s.honeycomb("EM3", 4, "H", P)),
    ("2108.10457", "SD6", {}, "circuit", lambda s: s.surface("SD6", 3, "X", P)),
    ("2108.10457", "SI1000", {}, "circuit", lambda s: s.surface("SI1000", 3, "Z", P)),
    ("2109.14609", None, {}, "circuit", lambda s: s.memory("[[625,25]]", P)),
    ("2202.11845", None, {}, "circuit", lambda s: s.pairs(2, 4, "H", P)),
    ("2204.13834", None, dict(u=P, m=0.01), "errors", lambda s: s.build("memory", 3, 3, 0.01, P)),
    ("2206.12780", None, {}, "circuit", lambda s: s.circuit(3, "X", P)),
    ("2302.02192", "uniform", {}, "errors", lambda s: s.square_grid("uniform", "X", 3, P)),
    ("2302.02192", "SI1000", {}, "errors", lambda s: s.square_grid("SI1000", "X", 3, P)),
    ("2302.02192", "uniform", {}, "errors", lambda s: s.hexagonal_grid("uniform", "X", 3, P)),
    ("2302.07395", None, {}, "errors", lambda s: s.memory("X", 3, P)),
    ("2302.12292", None, {}, "circuit", lambda s: s.hook("i", "measured", 3, 2, 5, P, True)[0]),
    ("2307.10147", None, {}, "circuit", lambda s: s.default("X", 3, 3, P)),
    ("2308.03750", "EM3", {}, "circuit", lambda s: s.circuit("EM3", 1, 2, "X", P)),
    ("2308.03750", "SD6", {}, "circuit", lambda s: s.circuit("SD6", 1, 2, "X", P)),
    ("2308.07915", None, {}, "circuit", lambda s: s.memory("[[72,12,6]]", 2, P)),
    ("2511.15177", "bicycle circuit", {}, "circuit", lambda s: s.circuit_noise("BB", 6, P)),
    ("2308.08648", None, {}, "circuit", lambda s: s.memory("[[625,25,6]]", 3, P)),
    ("2312.04522", None, {}, "errors", lambda s: s.patch(3, 2, P)),
    ("2312.08813", "uniform", dict(p=0.001), "errors", lambda s: s.surface(3, "X")),
    ("2312.11605", None, {}, "circuit", lambda s: s.memory("X", 3, 3, P)),
    ("2312.11605", None, {}, "circuit", lambda s: s.hadamard("X", 3, P)),
    ("2406.14445", None, {}, "circuit", lambda s: s.memory("[[90,8,10]]", "Z", 2, P)),
    ("2407.13826", "SDMB", {"p": P, "η": 5}, "errors", lambda s: s.biased("memory", 1, 3, P, 5)),
    ("2407.13826", "SI", {}, "circuit", lambda s: s.superconducting("stability", 2, 4, P)),
    ("2408.00758", None, {}, "circuit", lambda s: s.memory(3, P, "unconditional")),
    ("2409.17595", None, {}, "circuit", lambda s: s.idling(3, P)),
    ("2503.10988", None, {}, "circuit", lambda s: s.bicycle_memory("[[72,12,6]]", 2, P)),
    ("2505.13587", None, {}, "circuit", lambda s: s.noisy(3, P)),
    ("2505.13599", "SI1000", {}, "circuit", lambda s: s.layers("S", "X", 3, P)),
    ("2510.06159", None, {}, "circuit", lambda s: s.self_dual_code(7, 2, P)),
    ("2603.01628", "SD6", {}, "circuit", lambda s: s.noisy("normal", 3, P)),
    ("2603.01628", "SI1000", {}, "circuit", lambda s: s.noisy("normal", 3, P, "SI1000")),
]
# circuits in which the noise is already written, without time steps for idle qubits
WITH_LAYERS = [
    (
        "1108.5738",
        "perfect syndromes",
        dict(p=P, q=0),
        "errors",
        every,
        lambda s: s.perfect_syndrome(3, P),
    ),
    (
        "1108.5738",
        "noisy syndromes",
        dict(p=P, q=P),
        "errors",
        every,
        lambda s: s.noisy_syndromes(3, P),
    ),
    ("1904.02703", None, {}, "circuit", every, lambda s: s.depolarized(next(iter(s.CODES)), P)),
    ("2005.07016", None, dict(p=P, q=0), "circuit", every, lambda s: s.x_errors(5, P)),
    (
        "2105.13082",
        "perfect syndromes",
        dict(p=P, q=0),
        "circuit",
        every,
        lambda s: s.perfect_syndromes(4, P),
    ),
    (
        "2105.13082",
        "noisy syndromes",
        dict(p=P, q=P),
        "circuit",
        every,
        lambda s: s.noisy_syndromes(4, P),
    ),
    ("2303.15933", None, {}, "circuit", layer, lambda s: s.memory(3, P)),
    (
        "2312.08813",
        "between rounds",
        dict(p=0.01, q=0.01),
        "circuit",
        every,
        lambda s: s.noisy_checks("surface", 3),
    ),
    ("2403.03272", None, dict(p=P, q=0), "errors", every, lambda s: s.half(3, P, "Z", True)),
    ("2403.18901", "data qubits", dict(p=P, q=0), "circuit", every, lambda s: s.data_noise(72, P)),
    ("2404.07482", "bit flips", dict(p=P, q=0), "circuit", every, lambda s: s.bit_flips(3, P)),
    ("2406.18655", "surface codes", {}, "circuit", layer, lambda s: s.surface_memory(3, P)),
    ("2406.18655", "one layer", {}, "circuit", every, lambda s: s.product_code(P)),
    ("2406.19151", None, {}, "circuit", every, lambda s: s.one_layer(next(iter(s.CODES)), P)),
    ("2502.07150", None, {}, "circuit", layer, lambda s: s.surface_code(3, P)),
    (
        "2505.13599",
        "between gates",
        dict(p=P, q=2 * P * (1 - P)),
        "circuit",
        every,
        lambda s: s.phenomenological("S", "X", 3, P),
    ),
    (
        "2511.15177",
        "one layer",
        dict(p=P, q=0),
        "circuit",
        every,
        lambda s: s.bit_flips("RT", 4, P),
    ),
    ("2511.15177", "surface circuit", {}, "circuit", layer, lambda s: s.circuit_noise("RS", 3, P)),
    (
        "quant-ph/0207088",
        None,
        dict(p=P, q=0),
        "circuit",
        every,
        lambda s: s.perfect_syndromes(4, P),
    ),
]


@pytest.mark.parametrize("paper, name, values, same, build", WITH_MODELS)
def test_the_text_writes_the_noise_of_the_script(monkeypatch, paper, name, values, same, build):
    theirs, bare = build(script(paper)), built(monkeypatch, paper, build)
    agree(text_writes(paper, name, values, bare), theirs, same)


@pytest.mark.parametrize("paper, name, values, same, mark, build", WITH_LAYERS)
def test_the_text_writes_layers_of_noise(paper, name, values, same, mark, build):
    theirs = build(script(paper))
    bare = without_noise(theirs, mark, perfect if values.get("q") else lambda op: False)
    agree(text_writes(paper, name, values, bare), theirs, same)


def test_only_the_middle_has_idle_qubits_2010_09626(monkeypatch):
    """The first and the last three steps belong to the perfect beginning and end."""

    def build(s):
        return s.circuit(4, "ZXZX", P)

    bare = built(monkeypatch, "2010.09626", build)
    ours = text_writes("2010.09626", None, {}, resting(bare, lambda steps: range(4)))
    assert "DEPOLARIZE1" in str(ours)  # at the end
    bare = resting(bare, lambda steps: {*range(4), *range(len(steps) - 4, len(steps))})
    ours = text_writes("2010.09626", None, {}, bare)
    assert "DEPOLARIZE1" not in str(ours)
    agree(ours, build(script("2010.09626")), "circuit")


def test_no_noise_beside_the_last_measurement_2505_23567(monkeypatch):
    def build(s):
        return s.deep(1, 3, P)

    def last(steps):
        return {max(i for i, names in enumerate(steps) if "M" in names)}

    bare = resting(built(monkeypatch, "2505.23567", build), last)
    agree(text_writes("2505.23567", None, {}, bare), build(script("2505.23567")), "errors")


def test_the_data_are_measured_one_step_later_2404_07482(monkeypatch):
    def build(s):
        return s.circuit(3, 2, P, "Z")

    bare, data = stim.Circuit(), range(script("2404.07482").color_code(3).n)
    for op in built(monkeypatch, "2404.07482", build):
        targets = [t.value for t in op.targets_copy()] if op.name == "M" else []
        if {*targets} & {*data}:
            assert targets[-1] in data, "the data have the last results"
            bare.append("M", [q for q in targets if q not in data])
            bare.append("TICK")
            bare.append("M", [q for q in targets if q in data])
        else:
            bare.append(op)
    agree(text_writes("2404.07482", "circuit", {}, bare), build(script("2404.07482")), "circuit")


def test_time_steps_written_by_hand_2203_04948():
    """A step ends after the preparations and after every layer of gates. The measurements and the
    next preparations together take one step. Nothing happens to the data at the start and the end.
    """
    d, theirs = 3, script("2203.04948").memory(3, P)
    data = range(d * d)

    def ideal(op):
        return op.name == "MPP" or op.targets_copy()[0].value in data and op.name[0] in "RM"

    def after_gates(op, last):
        return op.name == "DEPOLARIZE1" and last.name == "CX" and "end of a step"

    bare = stim.Circuit()
    for op in without_noise(
        theirs, after_gates, ideal, lambda op, last: op.name == "CX" and last.name[0] == "R"
    ):
        bare.append(stim.CircuitInstruction("TICK") if op.name == "I_ERROR" else op)
    agree(text_writes("2203.04948", None, dict(p=P, data=data), bare), theirs, "errors")


def test_time_steps_written_by_hand_1308_6270():
    theirs = script("1308.6270").circuit(1, "paths", P, 3)
    first = next(op for op in theirs if op.name == "DEPOLARIZE1")  # beside the preparations
    data = {t.value for t in first.targets_copy()}

    def ideal(op):
        return op.name[0] in "RM" and op.targets_copy()[0].value in data

    def step(op, last):
        return last is not None and (
            op.name == "CX" or op.name[0] != last.name[0] or ideal(op) or ideal(last)
        )

    bare = without_noise(theirs, ideal=ideal, step=step)
    agree(text_writes("1308.6270", "circuit", {}, bare), theirs, "errors")


@pytest.mark.parametrize("kind", ["paths", "loops"])
def test_no_errors_in_the_holes_1308_6270(kind):
    s = script("1308.6270")
    theirs = s.perfect_syndromes(1, kind).circuit(s.flips(1, kind, P))
    known = dict(p=P, data=s.with_errors(1, kind))
    agree(text_writes("1308.6270", kind, known, without_noise(theirs, every)), theirs, "circuit")
    data, _, _ = s.lattice(1, kind)
    noisy = [op for op in theirs if op.name == ("X_ERROR" if kind == "paths" else "Z_ERROR")]
    assert sum(len(op.targets_copy()) for op in noisy) == len(known["data"]) <= len(data)


def test_the_noise_of_the_fold_2412_01391():
    d, theirs = 3, script("2412.01391").build("close", 3, P)

    def mark(op, last):
        return len(op.targets_copy()) == d * d and last.name == "MR" and "round"

    values = dict(p=P, data=range(d * d))
    ours = text_writes("2412.01391", None, values, without_noise(theirs, mark))
    agree(ours, theirs, "circuit")


def test_turned_bases_2604_21472():
    s = importlib.import_module(".old_reproductions.s2604_21472", __package__)
    clean, data = [], []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            s, "circuit_level", lambda c, q, p: (clean.append(c), data.extend(map(int, q)))
        )
        s.memory("X", 3, P)
    theirs = s.circuit_level(clean[0], data, P)

    def mark(op, last):
        of_data = {t.value for t in op.targets_copy()} == set(data)
        return op.name == "DEPOLARIZE1" and of_data and "R" in last.name and "round"

    bare = without_noise(theirs, mark)
    agree(text_writes("2604.21472", None, dict(p=P, data=data), bare), theirs, "circuit")


class Recorder:
    """Instead of a dynamic circuit: it runs the program once, with results that are all 0."""

    def __init__(self):
        self.texts = []

    def __call__(self, text):
        self.texts.append(stim.Circuit(str(text)))
        return [0] * max(1, self.texts[-1].num_measurements)

    def compute(self, function, *args):
        return False if getattr(function, "__name__", "") == "differ" else [0] * 64

    def x(self, *args, **options):
        pass

    z = observable = count = x


def recorded(monkeypatch, paper, build):
    """The noisy pieces of a circuit that depends on results."""
    s, c = script(paper), Recorder()
    with monkeypatch.context() as patch:
        patch.setattr(s, "dynamic", lambda *f, **options: f[0] if f else lambda f: f)
        program = build(s)
    program(c)
    return [
        piece for piece in c.texts if any(is_noise(op) and op.gate_args_copy()[0] for op in piece)
    ]


def test_cat_states_2208_05601(monkeypatch):
    """The gates that prepare a cat state are ideal, and then all its qubits have noise."""
    pieces = recorded(monkeypatch, "2208.05601", lambda s: s.error_correction(3, "Shor", P))
    assert pieces
    for theirs in pieces:
        bare, new = stim.Circuit(), []
        for op in without_noise(theirs, lambda op, last: op.name == "DEPOLARIZE1" and "cat"):
            new.append(op)
            if op.name == "I_ERROR":  # everything since the last measurement has prepared the state
                for old in new[:-1]:
                    bare.append(written(old.name, old.targets_copy(), tag="ideal"))
                bare.append(op)
                new = []
            elif op.name == "MX":
                for old in new:
                    bare.append(old)
                new = []
        assert not new
        agree(text_writes("2208.05601", "circuit", {}, bare), theirs, "circuit")


def test_flags_2305_00784(monkeypatch):
    """An ancilla that was made ready by a flip has a mark, and one that was reset has none."""
    pieces = recorded(
        monkeypatch, "2305.00784", lambda s: s.error_correction("[[5,1,3]]", "unmodified", P)
    )
    ready = 0
    for theirs in pieces:
        alone = len(theirs) == 1
        ready += alone

        def mark(op, last, alone=alone):
            return alone and f"ready_{'Z' if op.name == 'X_ERROR' else 'X'}"

        bare = without_noise(theirs, mark)
        model = noise_of("2305.00784", "circuit").noise(p=P).compile(unproved=True)
        # the text wants all its marks in a circuit, so both are in front of every piece
        others = stim.Circuit(f"X_ERROR({4 * P / 15}) 99\nZ_ERROR({4 * P / 15}) 99")
        marks = stim.Circuit("I_ERROR[ready_Z] 99\nI_ERROR[ready_X] 99")
        assert parts(model.apply(marks + bare)) == parts(others + theirs)
    assert ready and ready < len(pieces)


def test_only_magic_states_fail_1905_06903(monkeypatch):
    s, seen = script("1905.06903"), {}

    def look(program, noise, **options):
        seen.update(program=program, noise=noise)
        raise StopIteration

    monkeypatch.setattr(s, "logical_error_rate", look)
    with pytest.raises(StopIteration):
        s.perfect_gates(P, "15-to-1", "X, Y, Z")
    bare = seen["program"].circuit()
    agree(text_writes("1905.06903", None, {}, bare), seen["noise"].apply(bare), "circuit")


def test_the_noise_in_the_files_of_the_authors_2609_18922():
    """The circuits come with noise, up to the end of the last time step. The rest is ideal. S stands
    for T, because Stim has no T gates.
    """
    text = script("2609.18922").cultivation(3, P)
    theirs = stim.Circuit(text.replace("T_DAG", "S_DAG").replace("T ", "S "))
    end = max(i for i, op in enumerate(theirs) if op.name == "TICK") + 1
    assert not any(is_noise(op) for op in theirs[end:])
    noisy = theirs[:end]
    agree(text_writes("2609.18922", None, {}, without_noise(noisy)), noisy, "circuit")


def without_flags(circuit, flags):
    """The circuit of the script without errors and without the qubits that report them."""
    bare = stim.Circuit()
    for op in circuit:
        targets = op.targets_copy()
        if is_noise(op) or op.name == "MR" and targets[0].value >= flags:
            continue
        if op.name == "DETECTOR" and op.gate_args_copy()[3]:
            continue
        bare.append(op)
    return bare


@pytest.mark.parametrize("share", [1, 0.98, 0.5])
def test_erasures_2201_03540(share):
    """The script has one more qubit for every gate of a layer and measures all of them at once. The model has one
    for all gates, and measures it behind each. The detectors are the same, in the same order."""
    d, layers = 3, script("2201.03540")
    theirs = layers.erasure_circuit(d, 0.02, share)
    # the results of the flags lie between those of the checks, so the numbers of these change
    n, flags, bare = 2 * d * (d - 1), (2 * d - 1) ** 2 + 1, stim.Circuit()
    for op in without_flags(theirs, flags):
        if op.name == "DETECTOR":
            now = op.targets_copy()[0].value
            op = written(
                "DETECTOR", [stim.target_rec(now), stim.target_rec(now - n)], op.gate_args_copy()
            )
        elif op.name == "OBSERVABLE_INCLUDE":
            now = op.targets_copy()[0].value
            first = now - 2 - (d + 2) * n
            op = written(
                op.name, [stim.target_rec(now), stim.target_rec(first)], op.gate_args_copy()
            )
        bare.append(op)
    ours = text_writes("2201.03540", None, {"p": 0.02, "R": share}, bare)
    assert (
        ours.num_detectors == theirs.num_detectors
        and ours.num_measurements == theirs.num_measurements
    )
    one, two = (
        sorted(
            (str(e.targets_copy()), round(e.args_copy()[0], 12))
            for e in c.detector_error_model(approximate_disjoint_errors=True).flattened()
            if e.type == "error"
        )
        for c in (ours, theirs)
    )
    assert one == two and len(one) > 500


# ---------------------------------------------------------------- the file itself


def test_every_paper_has_a_noise_model_or_a_reason():
    scripts = {
        re.sub(r"^s", "", f.stem) for f in FOLDER.glob("s*.py") if re.match(r"s(quant|\d)", f.stem)
    }
    named = {re.sub("[^0-9a-z]", "_", paper) for paper in [*PAPERS, *WITHOUT_A_TEXT]}
    assert scripts == named
    used = {source.model for models in PAPERS.values() for source in models.values()}
    assert used - {*noises.__all__} == {*TEXTS} and not {*noises.__all__} & {*TEXTS}


def test_every_model_is_compared_with_the_circuit_of_its_paper():
    alone = [
        ("1308.6270", "circuit"),
        ("1308.6270", "paths"),
        ("1308.6270", "loops"),
        ("1905.06903", None),
        ("2010.09626", None),
        ("2201.03540", None),
        ("2203.04948", None),
        ("2208.05601", "circuit"),
        ("2208.05601", "d = 3"),  # in test_reproductions_programs_same.py
        (
            "2208.05601",
            "d = 3, p = 1",
        ),  # the same errors: test_the_cat_gates_written_error_by_error
        ("2305.00784", "circuit"),
        ("2305.00784", "program"),  # in test_reproductions_flags.py
        ("2403.18901", "circuit"),  # in test_reproductions_texts.py
        ("2404.07482", "circuit"),
        ("2406.18655", "bicycle codes"),  # in test_reproductions_texts.py
        ("2412.01391", None),
        ("2505.23567", None),
        ("2604.21472", None),
        ("2609.18922", None),
    ]
    compared = {(paper, name) for paper, name, *_ in [*WITH_MODELS, *WITH_LAYERS, *alone]}
    for paper, models in PAPERS.items():
        for name in models:
            assert (paper, name if len(models) > 1 else None) in compared or (
                paper,
                name,
            ) in compared


def test_the_standard_models_are_those_of_the_library():
    for name, model in ("SD6", SD6NoiseModel), ("SI1000", SI1000NoiseModel):
        text = next(m for models in PAPERS.values() for m in models.values() if m.model == name)
        assert text.noise.definition == model(P).written.definition


def test_what_the_paper_does_not_say_is_said():
    for paper, models in PAPERS.items():
        for name, source in models.items():
            assert source.words or source.open, (paper, name)
            assert source.where and len(source.words) < 330, (paper, name)


def test_asking_for_a_model():
    assert noise_of("2109.14609").model == "SD6"
    with pytest.raises(KeyError, match="several noise models: SD6, SI1000, EM3"):
        noise_of("2108.10457")
    with pytest.raises(
        KeyError, match="an error model without a circuit|An error model without a circuit"
    ):
        noise_of("2009.07851")
    with pytest.raises(KeyError, match="no noise model for the paper"):
        noise_of("1234.5678")
    assert "Appendix A" in str(noise_of("2505.23567"))


def test_the_first_lines_of_the_file():
    """noise_of(...)(p=0.001) is a noise model."""
    circuit = stim.Circuit("R 0 1\nTICK\nCX 0 1\nTICK\nM 1")
    model = noise_of("2505.23567")(p=0.001)
    assert model.apply(circuit) == noise_of("2505.23567").noise(p=0.001).apply(circuit) != circuit


def test_the_cat_gates_written_error_by_error():
    """The model for p = 1 has the same errors with the same probabilities as the one that ends at p = 3/4."""
    circuit = stim.Circuit(
        """
        R 0 1 2 3
        TICK
        H 0 1
        TICK
        CX 0 2 1 0 1 3
        TICK
        M 0 1 2 3
        DETECTOR rec[-1]
        DETECTOR rec[-2]
        DETECTOR rec[-3]
        OBSERVABLE_INCLUDE(0) rec[-4]
        """
    )
    first, second = (noise_of("2208.05601", name) for name in ("d = 3", "d = 3, p = 1"))
    for p in (Fraction(1, 1000), Fraction(3, 4)):
        rows = [shares_of(model(p=p, data={2, 3}).on(circuit)) for model in (first, second)]
        assert rows[0] == rows[1]
    for row in shares_of(second(p=1, data={2, 3}).on(circuit)):
        assert sum(share for _, share in row) == 1
