"""The circuits of 2510.06159 as they were written before there was a language. The tests compare the new ones with them."""

from scalerqec import CustomNoiseModel, codes


def noise(p):
    depolarize = f"DEPOLARIZE1({p})"
    return CustomNoiseModel(
        after={"two-qubit gate": f"DEPOLARIZE2({p})", "reset": depolarize},
        before={"measurement": depolarize},
    )


def self_dual_code(m, cycles, p):
    """hx = hz = [c | c^T] with c = 1 + y^3 + x y^2 + x y^4 and x^3 = y^m = 1.

    All X checks have their gates before all Z checks.
    """
    x, y = codes.direct_product(codes.cyclic(3, "x"), codes.cyclic(m, "y")).generators
    c = 1 + y**3 + x * y**2 + x * y**4
    transposed = 1 + y ** (m - 3) + x**2 * y ** (m - 2) + x**2 * y ** (m - 4)
    code = codes.two_block_code(c, transposed)
    return noise(p).apply(codes.css_memory(code.hx, code.hz, cycles, "X", detectors="X"))
