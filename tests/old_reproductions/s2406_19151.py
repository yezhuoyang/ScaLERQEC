"""The circuits of 2406.19151 as they were written before there was a language. The tests compare the new ones with them."""

from scalerqec import codes

CODES = {
    "[[112,8,5]] w4": (7, 8, "x^2y^2 + x^6y^6", "x + x^6"),
    "[[64,2,8]] w4": (8, 4, "x + x^2", "x^3 + y"),
    "[[72,2,8]] w4": (4, 9, "x + y^2", "x^2 + y^2"),
    "[[96,2,8]] w4": (6, 8, "x^5 + y^6", "x y + x^4y^4"),
    "[[112,2,10]] w4": (7, 8, "x^6y^6 + x^5", "x^2y^2 + y^5"),
    "[[144,2,12]] w4": (8, 9, "x^3 + y^7", "x + y^5"),
    "[[30,4,5]] w5": (3, 5, "x + x^4y^4", "x + y^2 + x^2y^2"),
    "[[72,4,8]] w5": (4, 9, "x + y^3", "x^2 + y + y^2"),
    "[[96,4,8]] w5": (8, 6, "x^6 + x^3", "x^5y^5 + x^5 + y"),
    "[[30,6,4]] w6": (5, 3, "x^4 + x^3y^3", "x^4 + x + x^4y^4 + y"),
    "[[48,6,6]] w6": (4, 6, "x^2 + y^4", "x^3 + x^3y^3 + y^2 + y"),
    "[[40,4,6]] w6": (4, 5, "x^2 + y", "y^4 + y^2 + x^3 + x"),
    "[[48,4,6]] w6": (4, 6, "x^3 + y^5", "x + x^5y^5 + y^5 + y^2"),
    "[[30,4,5]] w7": (5, 3, "x^4 + x^2", "x + x^2 + y + x^2y^2 + x^3y^3"),
}


def one_layer(code, p):
    code = codes.bicycle_code(*CODES.get(code, [code]))
    return code.code_capacity(f"DEPOLARIZE1({p})", basis="XZ")
