"""BP+OSD as one program in DecoderIR: it gives the answers of the C++ engine, for all options, and it
always ends. Lean makes the same machine code and the same memory.
"""

import pickle
from functools import partial

import numpy as np
import pytest
import stim

from scalerqec import BpOsd, SD6NoiseModel, codes, decoders
from scalerqec.certified import CompiledBpOsd, Refused
from scalerqec.rare import Experiment, monte_carlo
from tests.test_decoders.in_lean import Refused as NotAccepted
from tests.test_decoders.in_lean import compiled, replay_tabled
from tests.test_decoders.small import every_row, surface


def random_model(rng: np.random.Generator) -> stim.DetectorErrorModel:
    """Errors of all sizes and probabilities. Often many have the same one, so that there are ties."""
    n, observables, lines = int(rng.integers(1, 40)), int(rng.integers(0, 5)), []
    alike = rng.random() < 0.3
    for _ in range(rng.integers(1, 90)):
        size = min(n, int(rng.integers(1, 7)))
        targets = [f"D{d}" for d in rng.choice(n, size, replace=False)]
        targets += [f"L{k}" for k in range(observables) if rng.random() < 0.3]
        p = 0.01 if alike else float(np.exp(rng.uniform(-12, np.log(0.5))))
        lines.append(f"error({0.5 if rng.random() < 0.03 else p!r}) {' '.join(targets)}")
    lines += [f"detector D{n - 1}"] + [f"logical_observable L{k}" for k in range(observables)]
    return stim.DetectorErrorModel("\n".join(lines))


def random_options(rng: np.random.Generator) -> dict:
    starts = int(rng.integers(1, 7))
    return {
        "iterations": rng.integers(1, 40, size=starts).tolist(),
        "scale": rng.choice([0.0, 0.5, 0.6, 0.625, 1.0, 1e-9], size=starts).tolist(),
        "order": int(rng.choice([0, 1, 2, 7, 20])),
        "schedule": str(rng.choice(["serial", "parallel"])),
    }


KINDS = ("search", "osd_0", "osd_cs", "osd_e", None)


@pytest.mark.parametrize("osd", KINDS)
@pytest.mark.parametrize("seed", range(20))
def test_the_answers_of_the_engine(seed, osd):
    """Random models with random options. Half of the syndromes have few errors, and half have many.
    Belief propagation alone has no answer for some.
    """
    rng = np.random.default_rng([seed, KINDS.index(osd)])
    model, options = random_model(rng), random_options(rng) if seed % 4 else {}
    options["osd"] = osd
    if osd == "osd_e":
        options["order"] = min(options.get("order", 5), 7)
    few = model.compile_sampler(seed=seed).sample(20)[0]
    errors = [
        [t.val for t in e.targets_copy() if t.is_relative_detector_id()]
        for e in model.flattened()
        if e.type == "error"
    ]
    many = np.zeros((20, model.num_detectors), dtype=bool)
    for row in many:
        for e in np.flatnonzero(rng.random(len(errors)) < rng.uniform(0, 0.5)):
            row[errors[e]] ^= True
    det = np.vstack([few, many])
    program, engine = CompiledBpOsd(model, **options), BpOsd(model, **options)
    det = np.packbits(det, axis=1, bitorder="little")
    (answers, silent), (expected, none) = program.attempt(det), engine.attempt(det)
    assert (answers == expected).all() and (silent == none).all()
    assert osd is None or not silent.any()


@pytest.mark.parametrize("options", [{}, {"schedule": "parallel", "scale": 0}], ids=str)
def test_a_code(options):
    circuit = SD6NoiseModel(0.01).apply(codes.surface_code(3).memory(3, "XZ"))
    model = circuit.detector_error_model()
    det = circuit.compile_detector_sampler(seed=1).sample(300, bit_packed=True)
    program, engine = CompiledBpOsd(model, **options), BpOsd(model, **options)
    answers = program.decode_batch(det, bit_packed_shots=True)
    assert (answers == engine.decode_batch(det, bit_packed_shots=True)).all()
    assert len({tuple(x) for x in answers.tolist()}) == 4  # all outcomes occur
    again = pickle.loads(pickle.dumps(program))
    assert (again.decode_batch(det, bit_packed_shots=True) == answers).all()


def test_the_slow_processor():
    model = surface(3, 1, 0.001).detector_error_model()
    program = CompiledBpOsd(model, iterations=[4], scale=[0.625])
    assert program.replay(every_row(8)[[0, 1, 77]]) > 1000


def test_it_always_ends():
    """No answer for a syndrome without an explanation, after too many turns, or at an address that
    is outside of the memory.
    """
    model = stim.DetectorErrorModel("error(0.1) D0 D1\nerror(0.1) D1 D2 L0")
    program = CompiledBpOsd(model)
    assert program.decode_batch(np.array([[0, 1, 1]])).tolist() == [[1]]
    with pytest.raises(Refused, match="no answer for shot 0, .* fired: 0$"):
        program.decode_batch(np.array([[1, 0, 0]]))
    good = program._start.copy()
    for place, value in [(43, [20, 0]), (45, [100]), (24, [2**31]), (8, [2**31])]:
        program._start[:] = good
        program._start[place : place + len(value)] = value  # the turns are two words
        with pytest.raises(Refused):
            program.decode_batch(np.array([[0, 1, 1]]))
    program._start[:] = good
    program.decode_batch(np.array([[0, 1, 1]]))


def test_the_program_is_the_one_in_lean(library, tmp_path):
    """The machine code, the memory at the start and the end of the program."""
    rng = np.random.default_rng(5)
    for k, osd in enumerate(("search", "osd_cs", "osd_e", None)):
        model = random_model(rng)
        options = {**random_options(rng), "osd": osd, "order": 3}
        program = CompiledBpOsd(model, **options)
        det = model.compile_sampler(seed=k).sample(4, bit_packed=True)[0]
        compiled(library, tmp_path, f"Model{k}", program.proof.lean)
        assert replay_tabled(library, program, det, tmp_path, f"Model{k}") >= 1
    program.code = program.code.copy()
    program.code[-5] ^= 1 << 20
    with pytest.raises(NotAccepted, match="other machine code|differs from the one"):
        replay_tabled(library, program, det, tmp_path, f"Model{k}")


def test_belief_propagation_alone_counts_its_silence_as_wrong():
    """The program and the engine: the same failures, the same warning, and names that say what
    they are.
    """
    circuit = SD6NoiseModel(0.004).apply(codes.surface_code(3).memory(3, "Z"))
    alone = {"schedule": "parallel", "scale": 0, "iterations": 10, "osd": None}
    ours, engine = (
        monte_carlo(Experiment(circuit, d), shots=2000, seed=3)
        for d in (decoders.bp_osd(**alone), partial(BpOsd, **alone))
    )
    assert ours.ler == engine.ler > 0
    for answer in (ours, engine):
        (said,) = (w for w in answer.warnings if "counted as logical errors" in w)
        assert said.startswith("BP alone had no answer for ") and "nothing comes after it" in said
    dem = circuit.detector_error_model()
    names = [BpOsd(dem, order=9, osd=osd).name for osd in KINDS]
    assert names == ["BP+OSD", "BP+OSD-0", "BP+OSD-CS9", "BP+OSD-E9", "BP alone"]
