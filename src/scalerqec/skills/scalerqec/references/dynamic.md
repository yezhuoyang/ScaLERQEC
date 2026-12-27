# Circuits that use their own results

A circuit can repeat a preparation until a check passes, measure again after a flag, or apply a gate that depends on a result. `ler`, `diagnose` and `compare` take such a circuit as a text: Stim's language with
`IF`, `WHILE` and names for results. `check`, `circuit`, `sweep` and `threshold` do not take it.

A cat state of four qubits, made again until its check passes, written to a file:

```python
from pathlib import Path

CAT = """
LET bad = 1
WHILE bad MAX 20 THEN FAIL {
    COUNT attempts
    R 0 1 2 3 4
    TICK
    H 0
    TICK
    CX 0 1
    TICK
    CX 1 2
    TICK
    CX 2 3 0 4
    TICK
    CX 3 4
    TICK
    bad = M 4
}
a, b, d = MPP[ideal] Z0*Z1 Z1*Z2 Z2*Z3
LET two_flips = (a & d) | (b & !a & !d)
FAIL IF two_flips
"""
Path("cat.txt").write_text(CAT)
Path("once.txt").write_text(CAT.replace("MAX 20 THEN FAIL", "MAX 1 THEN DISCARD"))
```

```bash
scalerqec ler cat.txt --noise SD6 --p 0.001 --seconds 20
scalerqec diagnose cat.txt --noise SD6 --p 0.001 --seconds 20 --save cat.json --html cat.html
scalerqec report cat.json --section decisions
scalerqec report cat.json --what-if "CX=0.5"
scalerqec compare cat.txt once.txt --noise SD6 --p 0.001 --seconds 20
```

## The language

Everything that Stim has, and:

| Line | Meaning |
|---|---|
| `a, b = M 4 5` | names for results. A name can get a new value. `x1`, `y2`, `z3` are Pauli operators and no names |
| `LET c = a ^ b` | a bit from others: `^`, `&`, `\|`, `!`. Different signs need parentheses |
| `IF a {` ... `} ELIF b {` ... `} ELSE {` ... `}` | a decision. A block begins and ends on lines of its own |
| `WHILE a MAX 20 THEN FAIL {` ... `}` | again, as long as `a` is 1. A shot that needs more than 20 turns is a failure, or does not count with `THEN DISCARD` |
| `FAIL IF a`, `DISCARD IF a` | ends the shot, as a failure or as one that does not count |
| `X[ideal] 3`, `M[ideal] 0` | an operation without noise, to look at the state from outside |
| `CX a 3`, `CZ a 3` | a Pauli operator if `a` is 1. It takes no time and has no noise. A real gate stands in an `IF` |
| `SYNDROME a b` | each of these is the result of a check, and the decoder may use it |
| `r = DECODE z` | what the decoder says about the result `z`, before the circuit goes on. `DECODE[bposd] z` takes this one and not that of `--decoder` |
| `OBSERVABLE_INCLUDE(0) rec[-1]` | as in Stim: a wrong observable at the end is a failure |
| `COUNT attempts` | counts how often a shot comes here. The answer has the mean |

There must be something that can fail: an observable or `FAIL IF`.

**Who corrects the errors?** With `SYNDROME` (or `DETECTOR`), a decoder at the end does, one for each path, and `--decoder` chooses it. Without them the circuit must correct itself, for example with `IF` and `X`. The
answer says after `decoder:` which one it was. Do not calculate detectors by hand if the checks are random or repeated: `SYNDROME` finds their certain sums on every path.

## What you get

`ler` has two more fields in `program`: `counts`, and `ends`, how shots end: by `fail`, with a `wrong` observable, by `discard`, or at the `limit` of a loop. `kept` is the part that counts.

A diagnosis has no map of qubits and no rounds, but these sections:

* `lines`: the lines of the text, those that matter most first
* `decisions`: how often each `IF` and `WHILE` gets a yes, in all shots and in failing shots, and the logical error rate after a yes
* `ways`: the answers on the paths that failing shots take most often
* `ends`: how failing shots end
* `mistakes`: with `DECODE`, in which part of the failing shots the decoder was wrong, and where

## Rules

* **Is it fault-tolerant?** Read the first finding of a diagnosis. "One fault alone can cause a logical error" means no, and there is an example with its line.
* Put a `TICK` between layers of gates. A decision ends a time step, too.
* A decision takes no time. If it takes time on the real machine, put noise there yourself, such as `DEPOLARIZE1(0.001) 0 1 2`, or use `wait=` in Python.
* Every `IF` can double the number of paths. For a Pauli correction take `CX a 3`, which needs no path.
* Do not remember more than you need: paths join again where all names that are read later have the same values.
* Say how many shots are kept or how many attempts are needed next to every logical error rate. A circuit that discards more is not better for free.

In Python a circuit like this is a function with `@dynamic`, whose own `if` and `while` decide. It can do more: tables, any function of bits, your own decoders.

```python
from scalerqec import SD6NoiseModel, dynamic, logical_error_rate

@dynamic(most=20)
def pair(c):
    """Two qubits in the same state, made again until their parity is right."""
    while c("R 0 1 2\nTICK\nH 0\nTICK\nCX 0 1\nTICK\nCX 0 2\nTICK\nCX 1 2\nTICK\nM 2"):
        c.count("again")
    c.fail(when=c("MPP[ideal] Z0*Z1"))

answer = logical_error_rate(pair, noise=SD6NoiseModel(0.001), seconds=5)
print(answer, answer.details["program"]["counts"])
```

The function runs once for every path, not for every shot: it must do nothing but describe the circuit.
