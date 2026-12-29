"""The generator of the averages of arXiv:2208.05601 (verified/rates/cat_states.py).  Lean checks what it writes; here are its numbers and what it refuses."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[2] / "verified" / "rates" / "cat_states.py"
if not SCRIPT.exists():
    pytest.skip("the sources of the proofs are not here", allow_module_level=True)
spec = importlib.util.spec_from_file_location("cat_states", SCRIPT)
assert spec and spec.loader
cat_states = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cat_states)


@pytest.mark.parametrize(
    "rule, p, said, noise",
    [
        ("Shor", "0.001", "2.171755431 ≤ 𝔼[ rounds ] ≤ 2.171755433", "CatGates"),
        ("strong", "0.001", "2.116030836 ≤ 𝔼[ rounds ] ≤ 2.116030837", "CatGates"),
        ("weak", "0.001", "1.059973307 ≤ 𝔼[ rounds ] ≤ 1.059973308", "CatGates"),
        ("weak", "1", "1.984374996 ≤ 𝔼[ rounds ] ≤ 1.984374997", "CatGatesTo1"),
    ],
)
def test_the_numbers(rule, p, said, noise):
    text = cat_states.text("rounds", rule, p)
    assert said in text and f"∥ {noise}({p}, data)" in text


@pytest.mark.parametrize(
    "rule, said",
    [
        ("Shor", "1.58353·10^−3 ≤ ℙ[ Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g) ] ≤ 1.58354·10^−3"),
        ("strong", "1.66242·10^−3 ≤ ℙ[ Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g) ] ≤ 1.66243·10^−3"),
        ("weak", "4.17510·10^−4 ≤ ℙ[ Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g) ] ≤ 4.17511·10^−4"),
    ],
)
def test_the_rates(rule, said):
    assert said in cat_states.text("rate", rule, "0.001")


def test_the_mean_agrees_with_samples():
    # A test of the text, not a proof: 200,000 shots of the circuit with all rounds that there can be.
    shots = cat_states.rounds(3, "0.01").compile_detector_sampler(seed=1).sample(200_000)
    first, second, third = (shots[:, 6 * r : 6 * r + 6] for r in range(3))
    differ = (first != second).any(axis=1)
    again = differ & (second != third).any(axis=1)
    assert abs(2 + differ.mean() + again.mean() - 3.2168) < 0.01


def test_no_model_between_three_quarters_and_one(tmp_path):
    run = subprocess.run(
        [sys.executable, SCRIPT, "rounds", "weak", "0.8", tmp_path], capture_output=True, text=True
    )
    assert run.returncode == 1 and "for p ≤ 3/4" in run.stderr
    assert not list(tmp_path.iterdir())
