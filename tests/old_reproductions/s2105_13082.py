"""The circuits of 2105.13082 as they were written before there was a language. The tests compare the new ones with them."""

from scalerqec import codes


def perfect_syndromes(L, p):
    return codes.toric_code(L).code_capacity(f"X_ERROR({p})", basis="Z")


def noisy_syndromes(L, p):
    return codes.toric_code(L).phenomenological(
        rounds=L, data=f"X_ERROR({p})", readout=p, basis="Z"
    )
