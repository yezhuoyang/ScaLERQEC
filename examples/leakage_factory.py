"""The 15-to-1 factory: fifteen noisy T gates make one good T state, or none.

    python -m examples.leakage_factory --seconds 20

The last fourteen qubits are measured at the end. If any of them reads 1, the state is thrown away.
Then the last T gate and the H turn a perfect state into |0>, so L0 tells whether the state was
wrong. If each T gate has a Z error of probability p and nothing else fails, the probability of a
wrong state is known in closed form; it is 35 p^3 for small p. A few leaks after the CX gates are
much worse, because a single one can spoil the state without an alarm.
"""

import argparse

from scalerqec.leakage import experiment
from scalerqec.rare import monte_carlo, stratified

STABILIZERS = [
    (0, (5, 6, 9, 10, 11, 12)),
    (1, (4, 6, 8, 10, 11, 13)),
    (2, (4, 5, 8, 9, 11, 14)),
    (3, (4, 5, 6, 11, 12, 13, 14)),
    (7, tuple(range(8, 15))),
]


def factory(after_t="", after_cx="", t="T {q}"):
    """The circuit.

    `after_t` is the noise after a T gate on qubit {q}, `after_cx` after a CX on {a} and {b}, and
    `t` the T gate itself.
    """
    encoder = [
        line
        for a, targets in STABILIZERS
        for b in targets
        for line in (f"CX {a} {b}", after_cx.format(a=a, b=b))
    ]
    lines = ["R " + " ".join(map(str, range(15))), "H 0 1 2 3 7", *encoder]
    lines += [line for q in range(15) for line in (t.format(q=q), after_t.format(q=q))]
    lines += [
        *encoder,
        "CX 1 0",
        after_cx.format(a=1, b=0),
        "CX 2 0",
        after_cx.format(a=2, b=0),
        "H 1 2 3 7",
    ]
    lines += [
        "M " + " ".join(map(str, range(1, 15))),
        *(f"DETECTOR rec[{i - 14}]" for i in range(14)),
        "T 0",
        "H 0",
        "M 0",
        "OBSERVABLE_INCLUDE(0) rec[-1]",
    ]
    return "\n".join(line for line in lines if line)


def closed_form(p):
    """(P(the state is kept), P(it is wrong | it is kept)) if the only errors are Z errors of
    probability p after the T gates.
    """
    a, b = 1 - 2 * p, 15 * (1 - 2 * p) ** 8
    return (1 + b) / 16, (1 - 15 * a**7 + b - a**15) / (2 * (1 + b))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seconds", type=float, default=20, help="time for each result")
    seconds = parser.parse_args().seconds
    checks = range(14)  # the shots in which one of these detectors fires are discarded
    for p in (1e-2, 1e-3, 1e-4):
        e = experiment(factory(after_t=f"Z_ERROR({p})" + " {q}"), postselect=checks)
        print(
            f"Z errors {p:g}: exact {closed_form(p)[1]:.4g}, {stratified(e, seconds=seconds)}",
            flush=True,
        )
    e = experiment(
        factory(after_t="Z_ERROR(0.001) {q}", after_cx="LEAKAGE(0.00012) {a} {b}"),
        postselect=checks,
    )
    for method in (stratified, monte_carlo):
        print(
            f"Z errors 0.001 and leaks 0.00012 after every CX: {method(e, seconds=seconds)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
