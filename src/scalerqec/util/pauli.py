"""Utility functions for Pauli operator manipulation.

Provides commutation checks and string-level multiplication for
multi-qubit Pauli operators represented as strings of ``I``, ``X``,
``Y``, ``Z`` characters (one per qubit).

Global phases are ignored in all operations since they do not affect
measurement outcomes or error correction.
"""


def _checked(p: str, q: str) -> tuple[str, str]:
    assert len(p) == len(q), "Pauli strings must have the same length."
    p, q = p.upper(), q.upper()
    if unknown := set(p + q) - set("IXYZ"):
        raise ValueError(
            f"a Pauli string consists of I, X, Y and Z, not of {', '.join(sorted(unknown))}"
        )
    return p, q


def commute(stab1: str, stab2: str) -> bool:
    """Check if two Pauli operators (stabilizer generators) commute.

    Two Pauli strings commute if and only if the number of positions
    where they anti-commute (both non-identity and different) is even.

    Args:
        stab1 (str): The first Pauli string (e.g., "XZZXI").
        stab2 (str): The second Pauli string (e.g., "IXZZX").

    Returns:
        bool: True if the operators commute, False otherwise.

    Raises:
        AssertionError: If the two strings have different lengths.
        ValueError: If a character is not one of ``I``, ``X``, ``Y``, ``Z``.

    Examples:
        >>> commute("XZZXI", "IXZZX")
        True
        >>> commute("IXYZ", "IYZX")
        False
    """
    anti_commute_count = sum(
        1 for a, b in zip(*_checked(stab1, stab2)) if a != "I" and b != "I" and a != b
    )
    return anti_commute_count % 2 == 0


def anticommute(stab1: str, stab2: str) -> bool:
    """Check if two Pauli operators anti-commute.

    Args:
        stab1 (str): The first Pauli string.
        stab2 (str): The second Pauli string.

    Returns:
        bool: True if the operators anti-commute, False otherwise.
    """
    return not commute(stab1, stab2)


def multiply_pauli_strings(p: str, q: str) -> str:
    """Multiply two Pauli strings, ignoring global phase.

    Uses the standard Pauli multiplication table modulo phases:
        I*P = P*I = P
        X*X = Y*Y = Z*Z = I
        X*Z = Z*X = Y (up to phase)
        X*Y = Y*X = Z (up to phase)
        Y*Z = Z*Y = X (up to phase)

    Args:
        p (str): First Pauli string.
        q (str): Second Pauli string.

    Returns:
        str: The product Pauli string (ignoring global phase).

    Raises:
        AssertionError: If the two strings have different lengths.
        ValueError: If a character is not one of ``I``, ``X``, ``Y``, ``Z``.
    """
    order = "IXZY"  # the position has bit 0 for an X part and bit 1 for a Z part, and Y has both
    return "".join(order[order.index(a) ^ order.index(b)] for a, b in zip(*_checked(p, q)))
