"""15-to-1 distillation: against a simulation of the 15 qubits and the published formula."""

import numpy as np
import pytest
import stim

from scalerqec.QEC.magic import MGDDistillation


def bravyi_kitaev(p):
    """Acceptance and error from quant-ph/0403025, for Z checks that are fixed instead of 0."""
    q = 1 - 2 * p
    accepted = (1 + 15 * q**8) / 16
    return accepted, (1 - 15 * q**7 + 15 * q**8 - q**15) / (32 * accepted)


def apply(pauli, state):
    """A Pauli operator, as a stim.PauliString, on a state vector of 15 qubits (qubit 0 = bit 0)."""
    xs, zs = pauli.to_numpy()
    index = np.arange(state.size)
    flip = sum(1 << q for q in np.flatnonzero(xs))
    parity = sum((index >> q & 1) for q in np.flatnonzero(zs)) % 2
    phase = pauli.sign * 1j ** int(np.count_nonzero(xs & zs))
    return (phase * (1 - 2 * parity) * state)[index ^ flip]


def simulate(angle, errors=()):
    """Project 15 copies of (|0> + exp(i angle)|1>) with Z errors on the checks being 0.

    Returns the probability and <X>, <Y>, <Z> of the logical qubit.
    """
    state = np.ones(1, complex)
    for q in reversed(range(15)):
        one = np.exp(1j * angle) * (-1 if q in errors else 1)
        state = np.kron(state, np.array([1, one]) / np.sqrt(2))
    for s in MGDDistillation().stabilizers:
        check = stim.PauliString(
            [s.pauli if q in s.support else "I" for q in range(15)]
        )
        state = (state + apply(check, state)) / 2
    accepted = np.vdot(state, state).real
    x, z = stim.PauliString("X" * 15), stim.PauliString("Z" * 15)
    bloch = [
        np.vdot(state, apply(p, state)).real / accepted for p in (x, 1j * x * z, z)
    ]
    return accepted, bloch


def bloch(rho):
    return [2 * rho[0, 1].real, -2 * rho[0, 1].imag, (rho[0, 0] - rho[1, 1]).real]


def test_the_checks_define_the_reed_muller_code():
    checks = MGDDistillation().stabilizers
    assert [(s.pauli, len(s.support)) for s in checks] == 4 * [("X", 8)] + 4 * [
        ("Z", 8)
    ] + 6 * [("Z", 4)]
    assert checks[0].support == tuple(range(7, 15))
    assert checks[-1].support == (2, 6, 10, 14)
    for x in checks[:4]:
        assert all(len({*x.support} & {*z.support}) % 2 == 0 for z in checks[4:])


def test_perfect_inputs_give_a_perfect_t_state():
    """T|+>, not T_DAG|+>, which used to be reported as T|+> (audit QB-22)."""
    accepted, rho = MGDDistillation().output()
    simulated, vector = simulate(-np.pi / 4)
    assert accepted == pytest.approx(1 / 1024) and simulated == pytest.approx(1 / 1024)
    assert np.allclose(vector, [0.5**0.5, 0.5**0.5, 0])
    assert np.allclose(bloch(rho), vector)
    assert MGDDistillation.fidelity_to_T(rho) == pytest.approx(1)
    assert np.allclose(simulate(np.pi / 4)[1], [0.5**0.5, -(0.5**0.5), 0])


def test_errors_on_all_inputs():
    accepted, rho = MGDDistillation().output(1.0)
    simulated, vector = simulate(-np.pi / 4, range(15))
    assert accepted == pytest.approx(simulated)
    assert np.allclose(bloch(rho), vector)
    assert np.allclose(vector, [-(0.5**0.5), -(0.5**0.5), 0])  # a logical Z error


@pytest.mark.parametrize(
    "errors, accepted, sign",
    [
        ([4], 0, 0),  # one or two errors are always found
        ([4, 11], 0, 0),
        ([0, 1, 2], 1, -1),  # three on a line are a logical error
        ([0, 1, 3], 0, 0),
        ([2, 3, 4, 1, 5, 6, 0], 1, -1),
        ([0, 1, 3, 6], 1, 1),
    ],
)
def test_which_errors_are_found(errors, accepted, sign):
    """These are the terms of the sum over all errors in output()."""
    probability, vector = simulate(-np.pi / 4, errors)
    assert probability == pytest.approx(accepted / 1024, abs=1e-12)
    if accepted:
        assert np.allclose(vector, [sign * 0.5**0.5, sign * 0.5**0.5, 0])


@pytest.mark.parametrize("p", [1e-3, 0.01, 0.1, 0.3, 0.5, 0.9])
def test_against_the_published_formula(p):
    accepted, rho = MGDDistillation().output(p)
    expected, error = bravyi_kitaev(p)
    assert accepted == pytest.approx(expected / 1024)
    assert 1 - MGDDistillation.fidelity_to_T(rho) == pytest.approx(error, abs=1e-13)
    if p == 1e-3:
        assert error == pytest.approx(35 * p**3, rel=0.01)


def test_p_is_a_probability():
    for p in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match="probability"):
            MGDDistillation().output(p)
