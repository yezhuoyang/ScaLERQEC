"""All small changes of a proof: another sign, letter, number, rule or name, and lines that are away, twice or in another order."""

from dataclasses import fields, is_dataclass, replace

from scalerqec.logicalq import _proof_text as text

KINDS = [
    ("mul", "and", "or", "xor", "eq", "ne"),
    ("I", "X", "Y", "Z"),
    ("x", "y", "z"),
]
RULES = (text.HInit, text.HMeas, text.HGate, text.HSeq, text.HAbort, text.HSkip)


def commands(rule):
    """What a line does, whatever the name of its rule is."""
    if isinstance(rule, text.HInit):
        return (text.Init(rule.q),)
    if isinstance(rule, text.HMeas):
        return (text.Meas(rule.op),)
    if isinstance(rule, text.HAbort):
        return (text.Abort(),)
    return rule.gates if isinstance(rule, text.HGate) else getattr(rule, "commands", ())


def changes(v, path=""):
    """Every small change of a part of a text: where it is, and the new part."""
    if isinstance(v, bool):
        yield path, not v
    elif isinstance(v, int):
        yield from ((path, w) for w in sorted({v + 1, v ^ 1, v ^ 2, max(0, v - 1)} - {v}))
    elif v is None:
        yield path, 0
    elif path.endswith(".signs") and v in ("", "any"):
        yield path, "any" if v == "" else ""
    elif isinstance(v, str) and v:
        kind = next((k for k in KINDS if v in k), (v[:-1] + chr(ord(v[-1]) ^ 1), v + v[-1]))
        yield from ((path, w) for w in kind if w != v)
    elif isinstance(v, tuple):
        for i, x in enumerate(v):
            yield f"{path}[{i}] away", v[:i] + v[i + 1 :]
            yield f"{path}[{i}] twice", v[:i] + (x,) + v[i:]
            if i + 1 < len(v) and v[i] != v[i + 1]:
                yield f"{path}[{i}] order", (*v[:i], v[i + 1], x, *v[i + 2 :])
            for p, y in changes(x, f"{path}[{i}]"):
                yield p, (*v[:i], y, *v[i + 1 :])
    elif is_dataclass(v):
        for f in fields(v):
            for p, y in changes(getattr(v, f.name), f"{path}.{f.name}"):
                yield p, replace(v, **{f.name: y})
        if isinstance(v, RULES):
            for kind in {text.HGate, text.HSeq} - {type(v)}:
                yield f"{path} rule", kind(v.before, commands(v))
        if isinstance(v, (text.And, text.Or, text.Xor)):
            others = {text.And, text.Or, text.Xor} - {type(v)}
            yield from ((f"{path} sign", kind(v.a, v.b)) for kind in others)
        if isinstance(v, (text.No, text.Minus, text.Negated)):
            yield f"{path} no sign", v.of
        if isinstance(v, (text.Cases, text.HCases)):
            yield f"{path} order", type(v)(v.of, v.no, v.yes)
            yield f"{path} one case", v.yes


def harmless(path):
    """Comments, theorems or names in another order, and a sign that says nothing: m, where m is 0."""
    return (
        path.endswith((".note", ".title", ".says", ".about", ".middle.no.sign"))
        or path.endswith("order")
        and any(part in path for part in (".theorems[", ".results["))
    )
