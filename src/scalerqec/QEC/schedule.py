"""Time steps for the two-qubit gates of a syndrome round.

A schedule is a list of layers. A layer is a list of pairs ``(control, target)`` of a data
qubit ``q < n`` and the ancilla ``n + s`` of check ``s``. No qubit is used twice in a layer.
For a check of Z only, the data qubit is the control; for all others it is the ancilla.

If two checks act on a data qubit with different Paulis, their gates there do not commute:
exchanging them adds a CZ between the two ancillas. The checks commute, so they meet on an
even number of such qubits. Both outcomes are right if, and only if, the first check goes
first on an even number of them. It is enough that it goes first on all of them.
"""

from __future__ import annotations

from collections import Counter


def is_z_check(stab: str) -> bool:
    """Whether a Pauli string has no letters but I and Z."""
    return set(stab) <= set("IZ")


def support(pauli: str) -> list[int]:
    """The qubits on which a Pauli string is not I."""
    return [q for q, p in enumerate(pauli) if p != "I"]


def build_schedule(stabs: list[str], orders: list[list[int] | None]) -> list[list[tuple[int, int]]]:
    """Pack the gates of all checks greedily into layers.

    A layer first takes the gates of the data qubits and checks with the most work left.

    Args:
        stabs: The checks as Pauli strings.
        orders: For every check the order in which its ancilla meets the data qubits, or
            None if any order will do.
    """
    n = len(stabs[0])
    checks_on: list[list[int]] = [[] for _ in range(n)]
    for s, stab in enumerate(stabs):
        for q in support(stab):
            checks_on[q].append(s)

    def rivals(s, q):
        return [j for j in checks_on[q] if stabs[j][q] != stabs[s][q]]

    # Checks that disturb each other get different ranks, and the lower rank goes first on
    # every qubit. For a CSS code all X checks have one rank and all Z checks the other.
    rank: list[int] = []
    for s, stab in enumerate(stabs):
        near = {rank[j] for q in support(stab) for j in rivals(s, q) if j < s}
        rank.append(min(set(range(len(near) + 1)) - near))

    todo = {(s, q) for s, stab in enumerate(stabs) for q in support(stab)}
    schedule = []
    while todo:
        work = Counter(q for _, q in todo) + Counter(n + s for s, _ in todo)
        ready = []
        for s, q in todo:
            order = [p for p in orders[s] or () if (s, p) in todo]
            if q in order[1:]:
                continue
            if any(rank[j] < rank[s] and (j, q) in todo for j in rivals(s, q)):
                continue
            ready.append((rank[s], -work[q], -work[n + s], s, q))
        busy: set[int] = set()
        layer = []
        for *_, s, q in sorted(ready):
            if not busy & {q, n + s}:
                busy |= {q, n + s}
                todo.remove((s, q))
                layer.append((q, n + s) if is_z_check(stabs[s]) else (n + s, q))
        schedule.append(layer)
    return schedule


def verify_schedule(stabs: list[str], schedule: list[list[tuple[int, int]]]) -> None:
    """Raise ValueError unless the schedule measures exactly the given checks."""
    n = len(stabs[0])
    met: list[list[int]] = [[] for _ in stabs]
    before: list[list[int]] = [[] for _ in range(n)]  # the checks that had their gate
    odd: set[tuple[int, int]] = set()
    for t, layer in enumerate(schedule):
        used = [q for pair in layer for q in pair]
        if len(set(used)) < len(used):
            raise ValueError(f"Layer {t} of the schedule uses a qubit twice.")
        for pair in layer:
            q, s = min(pair), max(pair) - n
            if not (0 <= q < n and 0 <= s < len(stabs)):
                raise ValueError(f"{pair} is not a pair of a data qubit and an ancilla.")
            if (pair[0] == q) != is_z_check(stabs[s]):
                raise ValueError(f"Control and target of {pair} are exchanged.")
            met[s].append(q)
            for j in before[q]:
                if stabs[j][q] != stabs[s][q]:
                    odd ^= {(j, s)}
            before[q].append(s)
    for s, stab in enumerate(stabs):
        if sorted(met[s]) != support(stab):
            raise ValueError(
                f"The schedule couples check {s} ({stab}) to the qubits {sorted(met[s])}."
            )
    if odd:
        i, j = min(odd)
        raise ValueError(
            f"The schedule mixes the gates of checks {i} and {j}: each goes first on an odd "
            "number of the qubits where they do not commute. Their outcomes would be random."
        )
