"""Noise models that many papers have in common. The promises of each one are proved for every circuit and every p.

.. code-block:: python

    from scalerqec.logicalq.noises import SD6

    print(SD6)                                          # its promises and rules
    logical_error_rate(program, noise=SD6(p=0.001))     # for every function of ScaLERQEC
    memory_rate(memory, SD6, p="1/1000")                # and for theorems, where p stays open

Copy one of these functions to write a model of your own: it is another model, and gets a proof of its own.
"""

# mypy: disable-error-code="comparison-overlap"
# `noise` reads these functions, and nobody runs them: `p == 0` in a promise is a formula

from . import (
    SWAP,
    ℝ,
    Pauli,
    X,
    Z,
    after,
    at,
    before,
    depolarize,
    depolarize2,
    each,
    ensures,
    flip,
    flip_result,
    gate1,
    gate2,
    ideal,
    idle,
    implies,
    independent,
    joint,
    local,
    measure,
    noise,
    nothing,
    requires,
    reset,
    wait,
)

__all__ = [
    "SD6",
    "SI1000",
    "SI1000M",
    "BitAndPhaseFlips",
    "BitFlips",
    "Depolarizing",
    "PhaseFlips",
    "Phenomenological",
    "Uniform",
    "WithoutIdle",
]


@noise
def SD6(p: ℝ):
    """Every step fails with the probability p: gates, resets, measurements and waiting qubits. The standard circuit noise of most papers."""
    requires(p <= 3 / 4)
    ensures(
        independent,
        local,
        each <= p,
        Pauli,
        implies(p == 0, ideal),
        gate1 | gate2 | reset | measure == p,
        idle == p,
    )
    return {
        gate1: after(depolarize(p)),
        gate2: after(depolarize2(p)),
        reset: after(flip(p)),
        measure: before(flip(p)),
        idle: depolarize(p),
    }


@noise
def SI1000(p: ℝ):
    """Superconducting qubits with a cycle of 1000 ns: slow, bad measurements, and good gates on one qubit. `wait` is a qubit that waits during a reset or a measurement."""
    requires(p <= 1 / 5)
    ensures(
        independent,
        local,
        each <= 5 * p,
        Pauli,
        implies(p == 0, ideal),
        gate2 == p,
        gate1 == p / 10,
        reset == 2 * p,
        measure == 5 * p,
        idle & wait == 1 - (1 - p / 10) * (1 - 2 * p),
        idle == p / 10,
        wait == 2 * p,
    )
    return {
        gate1: after(depolarize(p / 10)),
        gate2: after(depolarize2(p)),
        reset: after(flip(2 * p)),
        measure: before(flip(5 * p)),
        idle: depolarize(p / 10),
        wait: depolarize(2 * p),
    }


@noise
def SI1000M(p: ℝ):
    """SI1000, but the qubit is also depolarized after a measurement, as it is in circuits whose qubits are used again without a reset."""
    requires(p <= 1 / 5)
    ensures(
        independent,
        local,
        each <= 6 * p,
        Pauli,
        implies(p == 0, ideal),
        gate2 == p,
        gate1 == p / 10,
        reset == 2 * p,
        measure == 1 - (1 - 5 * p) * (1 - p),
        idle & wait == 1 - (1 - p / 10) * (1 - 2 * p),
        idle == p / 10,
        wait == 2 * p,
    )
    return {
        gate2: after(depolarize2(p)),
        gate1: after(depolarize(p / 10)),
        reset: after(flip(2 * p)),
        measure: [flip_result(5 * p), after(depolarize(p))],
        idle: depolarize(p / 10),
        wait: depolarize(2 * p),
    }


@noise
def WithoutIdle(p: ℝ):
    """SD6 without errors of waiting qubits."""
    requires(p <= 3 / 4)
    ensures(
        independent,
        local,
        each <= p,
        Pauli,
        implies(p == 0, ideal),
        gate1 | gate2 | reset | measure == p,
    )
    return {
        gate2: after(depolarize2(p)),
        gate1: after(depolarize(p)),
        reset: after(flip(p)),
        measure: before(flip(p)),
    }


@noise
def Uniform(p: ℝ):
    """Every step fails with the probability p, and a measurement gives a flipped result and leaves an error, each with p."""
    requires(p <= 3 / 4)
    ensures(
        independent,
        local,
        each <= 2 * p,
        Pauli,
        implies(p == 0, ideal),
        gate1 | gate2 | reset == p,
        measure == 1 - (1 - p) ** 2,
        idle == p,
    )
    return {
        gate2: after(depolarize2(p)),
        gate1: after(depolarize(p)),
        reset: after(flip(p)),
        measure: [flip_result(p), after(depolarize(p))],
        idle: depolarize(p),
    }


@noise
def Depolarizing(p: ℝ):
    """Depolarized qubits after gates on two qubits and resets and before measurements. Gates on one qubit are perfect."""
    requires(p <= 3 / 4)
    ensures(
        independent,
        local,
        each <= p,
        Pauli,
        implies(p == 0, ideal),
        SWAP | gate1 == 0,
        gate2 | reset | measure == p,
    )
    return {
        SWAP | gate1: nothing,
        gate2: after(depolarize2(p)),
        reset: after(depolarize(p)),
        measure: before(depolarize(p)),
    }


@noise
def BitFlips(p: ℝ, q: ℝ):
    """X on each qubit once in a round with the probability p, and each result is flipped with q. Gates are perfect."""
    requires(p <= 1, q <= 1)
    ensures(
        independent,
        local,
        each <= max(p, q),
        Pauli,
        implies(p == 0 and q == 0, ideal),
        at.round == p,
        measure | joint == q,
        gate1 | gate2 | reset == 0,
    )
    return {
        at.round: {X: p},
        measure | joint: flip_result(q),
        gate1 | gate2 | reset: nothing,
    }


@noise
def PhaseFlips(p: ℝ, q: ℝ):
    """Z on each qubit once in a round with the probability p, and each result is flipped with q. Gates are perfect."""
    requires(p <= 1, q <= 1)
    ensures(
        independent,
        local,
        each <= max(p, q),
        Pauli,
        implies(p == 0 and q == 0, ideal),
        at.round == p,
        measure | joint == q,
        gate1 | gate2 | reset == 0,
    )
    return {
        at.round: {Z: p},
        measure | joint: flip_result(q),
        gate1 | gate2 | reset: nothing,
    }


@noise
def BitAndPhaseFlips(p: ℝ, q: ℝ):
    """X and, independent of it, Z on each qubit once in a round, each with the probability p, and each result is flipped with q."""
    requires(p <= 1, q <= 1)
    ensures(
        independent,
        local,
        each <= max(2 * p, q),
        Pauli,
        implies(p == 0 and q == 0, ideal),
        at.round == 1 - (1 - p) ** 2,
        measure | joint == q,
        gate1 | gate2 | reset == 0,
    )
    return {
        at.round: [{X: p}, {Z: p}],
        measure | joint: flip_result(q),
        gate1 | gate2 | reset: nothing,
    }


@noise
def Phenomenological(p: ℝ, q: ℝ):
    """Each qubit is depolarized once in a round with the probability p, and each result is flipped with q. With q = 0: the noise of the code alone."""
    requires(p <= 3 / 4, q <= 1)
    ensures(
        independent,
        local,
        each <= max(p, q),
        Pauli,
        implies(p == 0 and q == 0, ideal),
        at.round == p,
        measure | joint == q,
        gate1 | gate2 | reset == 0,
    )
    return {
        at.round: depolarize(p),
        measure | joint: flip_result(q),
        gate1 | gate2 | reset: nothing,
    }
