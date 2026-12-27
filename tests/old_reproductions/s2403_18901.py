"""The circuits of 2403.18901 as they were written before there was a language. The tests compare the new ones with them."""

from scalerqec import codes

from .s2406_18655 import bicycle_memory

__all__ = ["CODES", "bicycle_memory", "data_noise"]

CODES = {
    72: "[[72,12,6]]",
    90: "[[90,8,10]]",
    108: "[[108,8,10]]",
    144: "[[144,12,12]]",
    288: "[[288,12,18]]",
}


def data_noise(code, p):
    """One layer of X errors, and perfect Z checks."""
    return codes.bicycle_code(CODES[code]).code_capacity(f"X_ERROR({p})", basis="Z")
