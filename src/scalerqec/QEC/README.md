# scalerqec.QEC: codes, noise models and circuits

These guides explain what most people need:

* [Codes and circuits](../../../docs/qstabir_noise_and_schemes.md): `StabCode`, the four extraction schemes,
  gate orders and the circuit distance.
* [Code families](../../../docs/codes.md) and [logical operations](../../../docs/logical.md) on them.
* [Noise models](../../../docs/noise_models.md): SD6, SI1000, EM3, SID and your own rates, on any Stim circuit.

| File | Content |
|---|---|
| `qeccircuit.py` | `StabCode`: checks and logical operators, the memory IR, compilation to Stim |
| `surface.py`, `small.py`, `csscode.py` | `SurfaceCode`, `RepetitionCode`, `steaneCode`, `ShorCode`, `fivequbitCode`, `cssCode` |
| `schedule.py` | time steps for the two-qubit gates, and the check that a schedule is right |
| `extraction.py` | the circuits of the schemes Standard, Flag, Shor and Knill |
| `families.py`, `groups.py`, `floquet.py` | families of codes; finite groups for lifted products; Floquet and subsystem codes |
| `ldpc.py`, `gadgets.py` | circuits for any CSS code; rounds that are made of gadgets, and the proof that a round measures the checks |
| `surgery.py`, `growth.py`, `tracking.py` | what `scalerqec.Program` is made of: codes that are joined or grow, and what is known about every operator, from which the detectors come |
| `native.py`, `layout.py` | circuits with CZ in place of CNOT; positions of qubits in pictures |
| `noisemodel.py` | noise models |
| `distance.py` | `circuit_distance`, `distance_bounds` |
| `analyzer.py` | checks of a code: commutation, logical operators, transversal gates, distance |
| `autolabel.py` | the kind of every noise location: data, ghost, hook, measurement |
| `qiskitIRcompiler.py` | `StabCode.to_qiskit()` |
| `logic.py`, `logicQcompiler.py` | the languages LogicQ and LogicQIR, see below |
| `magic.py` | 15-to-1 distillation of T states with perfect Clifford gates, computed exactly |

## The languages

```text
LogicQ  ->  LogicQIR  ->  QStabIR  ->  Stim
```

This is the plan. To simulate a logical program today, write it with [`scalerqec.Program`](../../../docs/logical.md) in Python, or as a short text for the command line. Of the languages there is this:

| Language | Describes | Implemented |
|---|---|---|
| LogicQ | logical gates on blocks of a code family | parser (`logic.py`), and `program()`, which makes a [`Program`](../../../docs/logical.md) with a circuit and a logical error rate. T gates can be written down only. |
| LogicQIR | logical gates and QEC cycles on blocks with explicit checks | parser, and compiler to QStabIR (`logicQcompiler.py`) |
| QStabIR | Pauli measurements, decoding and gates on physical qubits | The memory experiments of `StabCode` are compiled to Stim. Programs with `Decode` and `Correct` are text and Python objects only: nothing here simulates them. |

What a parser or compiler does not know, it refuses with the number of the line.

### LogicQ

```python
from scalerqec import SD6NoiseModel, logical_error_rate
from scalerqec.QEC.logic import LogicalParser

bell = LogicalParser().parse("""
Type surface
surface q1 [13,1,3]           # a block with n, k, d
surface q2 [13,1,3]
LogicalH q1[0]
LogicalCNOT q1[0], q2[0]
c[0] = LogicalMeasure q1[0]
c[1] = LogicalMeasure q2[0]
""")
program = bell.program(rounds=3)     # real blocks, transversal gates, and 3 rounds of checks after every gate
print(logical_error_rate(program, noise=SD6NoiseModel(0.001), seconds=10))      # the two outcomes must agree
```

Every block begins in logical 0. The package proves that the circuit does what the logical gates say, and finds all detectors and the products of outcomes that are certain
([docs/logical.md](../../../docs/logical.md)). `program(families={"mine": function})` takes codes of your own: a function from the distance to the code. A gate that is not transversal on its blocks is refused.

| Statement | Meaning |
|---|---|
| `Type surface` | declare a code family |
| `surface q1 [n,k,d]` | allocate a block |
| `LogicalH q1[i]`, `LogicalT q1[i]`, `LogicalReset q1[i]` | gates on logical qubit i |
| `LogicalCNOT q1[i], q2[j]` | control first |
| `c[m] = LogicalMeasure q1[i]` | measure logical Z |
| `t0 = Distill15to1_T[d=25]` | make a T state |
| `InjectT q1[i], t0` | T gate on a logical qubit; uses up the T state |

### LogicQIR

```python
from scalerqec.QEC.logicQcompiler import LogicQCompiler, LogicQIRProgram

program = LogicQIRProgram()
program.parse_from_string("""
[[7,1,3,'Standard']] q1 {
    IIIXXXX; IXXIIXX; XIXIXIX;
    IIIZZZZ; IZZIIZZ; ZIZIZIZ;
}
[[7,1,3,'Standard']] q2 {
    IIIXXXX; IXXIIXX; XIXIXIX;
    IIIZZZZ; IZZIIZZ; ZIZIZIZ;
}
Logical H q1[0]
QECCycle q1
Transversal CNOT q1[0], q2[0]
c1 = Measure Logic Z q2[0]
""")
print(LogicQCompiler().compile(program))
```

The result is QStabIR. Qubits are physical, and the blocks follow each other: q1 has the qubits 0 to 6 and
q2 the qubits 7 to 13.

```text
H 0 , 1 , 2 , 3 , 4 , 5 , 6
q1_s0_0 = Prop X[3]X[4]X[5]X[6]
q1_s0_1 = Prop X[1]X[2]X[5]X[6]
q1_s0_2 = Prop X[0]X[2]X[4]X[6]
q1_s0_3 = Prop Z[3]Z[4]Z[5]Z[6]
q1_s0_4 = Prop Z[1]Z[2]Z[5]Z[6]
q1_s0_5 = Prop Z[0]Z[2]Z[4]Z[6]
E_q1_0 = Decode q1_s0_0,q1_s0_1,q1_s0_2,q1_s0_3,q1_s0_4,q1_s0_5
Correct E_q1_0
CNOT 0->7 , 1->8 , 2->9 , 3->10 , 4->11 , 5->12 , 6->13
c1 = Prop Z[7]Z[8]Z[9]Z[10]Z[11]Z[12]Z[13]
```

| Instruction | Compiled to |
|---|---|
| `QECCycle q1` | one `Prop` per check, `Decode`, `Correct` |
| `Logical X q1[i]`, `Logical Z q1[i]` | the logical Pauli operator |
| `Logical H q1[i]`, `Transversal H q1[i]` | H on every qubit of the block |
| `Transversal CNOT q1[i], q2[j]` | CNOT between qubits in the same place of two blocks |
| `c = Measure Logic Z q1[i]` | `Prop` of logical Z |

**A gate is only compiled if it is a logical gate of the codes.** The compiler checks that it maps checks to
products of checks and acts as named on the logical operators, with the right signs, and that it leaves all
other logical qubits alone. H or CNOT on every qubit of the five-qubit code, for example, is refused:

```text
'Transversal H q[0]': No logical H is known for this code. H on every qubit: it maps the check
XZZXI to ZXXZI, which is not a product of checks.
```

The text has no logical operators. For k = 1, logical Z is Z on all qubits if that is a logical operator of
the code. In other cases, set it before compiling:
`program.code_blocks["q1"].code.set_logical_Z(0, "ZIIZIIZII")`.

### QStabIR

| Instruction | Meaning |
|---|---|
| `c = Prop X[3]X[4]` | measure a Pauli operator |
| `E = Decode c0,c1` | find the error that explains the outcomes |
| `Correct E` | undo it |
| `X 0 , 1`, `Y ...`, `Z ...`, `H ...` | the same gate on several qubits |
| `X[1]Z[4]` | a Pauli operator with different letters |
| `CNOT 0->7 , 1->8` | CNOT gates |

In a `StabCode`, `show_IR()` prints the memory experiment in the same language: `Prop` with round and check,
`DataMeasure`, and `Parity` for detectors and observables.

## Magic states

```python
from scalerqec.QEC.magic import MGDDistillation

accepted, state = MGDDistillation().output(p=0.01)
print(accepted * 1024)                             # 0.860
print(1 - MGDDistillation.fidelity_to_T(state))    # 3.6e-05
```

This is the exact result for 15 noisy inputs with a Z error of probability p each, and perfect Clifford gates.
For small p the output error is 35 p³. The factor 1024 is there because the 10 Z checks are random for these
inputs: a real protocol corrects them with Clifford gates instead of rejecting.

## Planned: code families as chain complexes

Not implemented. The idea is to define a scalable code by cells and boundary maps instead of by lists of
checks, with `d1(d2(F)) = 0` as the condition that all checks commute:

```text
code surface(d: Int) as CellComplex over Z2 {
  cells {
    faces     F[x,y]  in 0..(d-2), 0..(d-2);
    edges_x   Ex[x,y] in 0..(d-2), 0..(d-1);
    edges_y   Ey[x,y] in 0..(d-1), 0..(d-2);
    vertices  V[x,y]  in 0..(d-1), 0..(d-1);
  }
  boundary {
    d2(F[x,y]) = Ex[x,y] + Ey[x+1,y] + Ex[x,y+1] + Ey[x,y];
    d1(Ex[x,y]) = V[x,y] + V[x+1,y];
    d1(Ey[x,y]) = V[x,y] + V[x,y+1];
  }
  css { hx = matrix(d2); hz = transpose(matrix(d1)); }
}
surface q1[d = 5]
```
