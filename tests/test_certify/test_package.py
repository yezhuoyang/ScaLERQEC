"""What is missing is named before a long search, and the public names are few."""

import subprocess
import sys

import pytest
import stim

import scalerqec.certify
from scalerqec.certify import LeanError, error_rate
from scalerqec.certify import _fewest as fewest
from scalerqec.certify import _lean as lean
from scalerqec.certify import _rates as rates

CIRCUIT = stim.Circuit.generated(
    "surface_code:rotated_memory_z", distance=3, rounds=2, after_clifford_depolarization=0.002
)


def test_the_public_names():
    """Each end that these names give is the last line of a derivation."""
    names = [
        "Contradiction", "Distances", "End", "EveryDistance", "LeanError", "RateBounds", "RateCurve", "Step", "Unsupported",
        "distance_for", "error_rate", "every_surface_memory", "surface_memory",
    ]  # fmt: skip
    assert sorted(scalerqec.certify.__all__) == names


def test_a_missing_package_is_named_with_the_command_that_installs_it(tmp_path):
    program = (
        "import sys\n"
        "sys.modules['numba'] = None\n"
        "import stim\n"
        "from scalerqec.certify import error_rate, _lean as lean, _rates as rates, _syndromes\n"
        "_syndromes.MOST = 0\n"  # the sum over all syndromes does not need it
        "lean.require = lambda: None\n"
        "rates._measure = lambda circuit: None\n"
        "try:\n"
        f"    error_rate(stim.Circuit({str(CIRCUIT)!r}), check=True, directory=sys.argv[1])\n"
        "except ImportError as error:\n"
        "    print(error)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", program, str(tmp_path)],
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
    )
    assert "numba" in done.stdout and "scalerqec[proofs]" in done.stdout, done.stderr


def test_without_lean_the_message_comes_before_the_search(monkeypatch, tmp_path):
    def late(*args, **options):
        pytest.fail("this came too late")

    monkeypatch.setattr(lean, "tool", lambda name: None)
    monkeypatch.setattr(fewest, "search", late)
    monkeypatch.setattr(rates, "_measure", late)
    monkeypatch.setattr(lean, "require", lambda: lean._tool("lean"))
    with pytest.raises(LeanError, match="lean-lang.org"):
        error_rate(CIRCUIT, at_most="1/100", check=True, directory=tmp_path)
