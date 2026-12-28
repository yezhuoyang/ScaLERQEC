"""The parts that connect the proofs with the rest of the package: what is missing, names and noise."""

import subprocess
import sys

import numpy as np
import pytest
import stim

import scalerqec
import scalerqec.decoders
from scalerqec.certify import (
    LeanError,
    Unsupported,
    certify,
    compile_decoder,
    lean,
    routes,
)


def surface(p=0.01, distance=3):
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=distance,
        rounds=distance,
        after_clifford_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )


@pytest.mark.parametrize("name", ["networkx", "numba"])
def test_a_missing_package_is_named_with_the_command_that_installs_it(name):
    program = (
        "import sys\n"
        f"sys.modules[{name!r}] = None\n"
        "import scalerqec\n"
        "try:\n"
        "    from scalerqec.certify import certify\n"
        "except ImportError as error:\n"
        "    print(error)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True, stdin=subprocess.DEVNULL
    )
    assert name in done.stdout and "scalerqec[proofs]" in done.stdout, done.stderr


def test_without_lean_the_message_comes_before_the_search(monkeypatch, tmp_path):
    monkeypatch.setattr(lean.shutil, "which", lambda *args, **options: None)
    monkeypatch.setattr(routes, "plain_model", lambda circuit: pytest.fail("this came too late"))
    monkeypatch.setattr(lean, "require", lambda: lean._tool("lean"))
    with pytest.raises(LeanError, match="lean-lang.org"):
        certify(surface(), "pymatching", directory=tmp_path)


def test_the_circuit_can_be_any_input_of_the_package_and_get_noise():
    clean = surface(0.0)
    noisy = routes.noisy_circuit(clean, scalerqec.SI1000NoiseModel(0.001))
    assert noisy.num_detectors == clean.num_detectors
    assert noisy.detector_error_model().num_errors > 0
    assert routes.noisy_circuit(str(noisy)) == noisy
    with pytest.raises(Unsupported, match="error models"):
        routes.noisy_circuit(noisy.detector_error_model())


@pytest.mark.parametrize("name", ["matching", "pymatching", "correlated", "bposd"])
def test_the_names_mean_the_decoders_of_the_package(name):
    made = scalerqec.decoders.matching() if name == "matching" else name
    circuit = surface()
    model = circuit.detector_error_model(decompose_errors=True)
    syndromes, _ = circuit.compile_detector_sampler(seed=5).sample(2000, separate_observables=True)
    here = compile_decoder(name, model)(syndromes)
    packed = np.packbits(syndromes, axis=1, bitorder="little")
    there = np.unpackbits(scalerqec.Decoder(model, made)(packed), axis=1, bitorder="little")[:, :1]
    # equally light corrections can be chosen differently
    assert np.count_nonzero(here != there) <= 4


def test_an_unknown_name_lists_the_known_ones():
    with pytest.raises(ValueError, match="'correlated'"):
        compile_decoder("macthing", stim.DetectorErrorModel("error(0.1) D0 L0"))
