# Every program is a picture

```python
from scalerqec import diagram

diagram(Rep3Memory)          # the same as Rep3Memory.diagram()
```

In a notebook, `Rep3Memory` alone in the last line of a cell is enough. This is [the textbook theorem](one_example.md) about three qubits:

[![The theorem as a circuit. In front of it stands what holds at the beginning, and behind it, with a green check mark, the rate that Lean has proved. A star marks each error, and the box Majority is the decoder](images/diagram_theorem-light.svg)](https://yezhuoyang.github.io/ScaLERQEC/diagrams/theorem.html)

[Open it and try it](https://yezhuoyang.github.io/ScaLERQEC/diagrams/theorem.html):

| You | You see |
|---|---|
| move the mouse over a part | everywhere what belongs to it: in the circuit, on the code, in the graph, in the decoder and in the text |
| click on a star, a qubit or a line of the graph | an error happens there: what it flips, what the decoder says, and whether the event of the theorem happens |
| click on the box of a program or a decoder | what is inside |

A green check mark stands only at what Lean has proved.

## What has a picture

| What | How |
|---|---|
| A theorem about an error rate | `diagram(theorem)`: all layers, and the assertion that is proved |
| A program in LogicalQ | `diagram(SurfaceRound)`: with buttons for some distances. `diagram(SurfaceRound(3))`: one of them |
| An experiment with its noise | `diagram(SurfaceRound(3).memory(3), noise=SI1000(p=0.001))`: the circuit, the code, and the graph that the decoder sees |
| Any code | [below](#codes) |
| A noise model | `diagram(SI1000)`: each star knows its rule. Also for correlated errors, erasure and leakage |
| A decoder | `diagram(UnionFind)`: its program with its loops, and what it promises |
| A circuit with `if` and `while` | `diagram(program)` for a [dynamic](dynamic.md) function or text: both sides of every decision |
| A circuit of Stim, or a detector error model | `diagram(circuit)`. With `decoder="bposd"`, this decoder answers the clicks |

## Codes

The logical operators are on the picture, so you see what X̄ and Z̄ in a specification stand for. A click puts an error on a qubit: the checks with the value −1 light up, and the bar says whether the error is a logical one.

```python
from scalerqec import codes, diagram

diagram(codes.bicycle_code("[[72,12,6]]"))                    # on its torus
diagram(codes.lifted_product(a, b))                           # each block of the product in its place
diagram(["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"])                 # your own checks, as words
```

[![The bicycle code with 72 qubits on its torus: one X check, one Z check, and a logical operator X̄ and Z̄](images/diagram_bicycle-light.svg)](https://yezhuoyang.github.io/ScaLERQEC/diagrams/bicycle.html)

The places of the qubits are found from the checks: a lattice, a torus, a product or a ring. If you know better ones, give them with `coordinates`. [Every published code and circuit](https://yezhuoyang.github.io/ScaLERQEC/diagrams/) that ScaLERQEC reproduces has its picture.

## Keep it

```python
picture = diagram(Rep3Memory)
picture.save("rep3.html")          # the page, for any browser
picture.save("rep3.svg")           # only the drawing, for a paper or a talk
```

A circuit with thousands of qubits is drawn step after step, each time step on the chip. What is left out is said below the picture.
