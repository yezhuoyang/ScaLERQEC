# LogicalQ: programs with a proved specification

Circuits for quantum error correction are long, and one wrong gate is hard to see. In LogicalQ every program says first what it has to do: this is its **specification**.
ScaLERQEC finds the proof that the program does this, and [Lean 4](https://lean-lang.org) checks it. Only then does the program become a circuit. So people read a few lines, and an AI agent may write the rest.

```python
from scalerqec.logicalq import program

teleport = program("""
    def Teleport (a : 𝒬) : (b : 𝒬) ⊨ X(a) ↦ X(b), Z(a) ↦ Z(b) ≔
      b ← |0⟩ ;
      x ← M(X(a)·X(b)) ;
      z ← M(Z(a)) ;
      Z(b)^x ; X(b)^z ;
      return b
""")
print(teleport.spec)
print(teleport.proof.status)
```

```text
Teleport (a : 𝒬) : (b : 𝒬)
         ⊨ X(a) ↦ X(b),
           Z(a) ↦ Z(b)
○ proof recorded (Lean 4.29.1, 2026-12-26), not checked here
```

The last line is the status. ○ says that Lean has accepted the proof of exactly this text, and that your computer has only the record of it. Here Python has checked every line again. If [Lean is on your computer](#with-and-without-lean), it checks the proof there, and you see ✓.

Every sign can also be typed with a normal keyboard: `|->` for ↦, `|=` for ⊨, `:=` for ≔, `<-` for ←, `Qubit` for 𝒬. The [list](#the-syntax) is below.

## Read a specification

The specification stands between `⊨` and `≔`. It is a list of flows:

| Flow | What it says, for every input and for all results on the way |
|---|---|
| `X(a) ↦ X(b)` | to measure X(b) after the program is the same as to measure X(a) before it |
| `Z(a) ↦ (−1)^m·Z(b)` | the same, but the sign depends on the result m, which the program returns |
| `1 ↦ Z(b)` | Z(b) is 1 at the end, whatever was there before |
| `Z(a) ↦ (−1)^m` | m is the value that Z(a) had |
| `1 ↦ (−1)^(s ⊕ t)` | s ⊕ t is always 0, so the results s and t are equal. A detector is such a line |

If X and Z of every qubit are in the list, nothing is open. `review` says what the specification leaves open, and whether shots are discarded:

```python
print(teleport.review)
```

```text
Teleport (a : 𝒬) : (b : 𝒬)
         ⊨ X(a) ↦ X(b),
           Z(a) ↦ Z(b)
○ proof recorded (Lean 4.29.1, 2026-12-26), not checked here

• X(a) ↦ X(b): at the end, X(b) has the value that X(a) had.
• Z(a) ↦ Z(b): at the end, Z(b) has the value that Z(a) had.

Nothing is open: the specification fixes what happens to every input.
No shot is discarded.
```

A specification says nothing about shots that the program discards with `abort`. A program that discards every shot meets every specification, and then `review` and the status say so.

## Build a program in Python

The same program can be built step by step, as you know it from Stim:

```python
from scalerqec.logicalq import Program, X, Z

t = Program("Teleport")
a = t.input("a")
b = t.zero("b")                        # b ← |0⟩
x = t.measure(X(a) * X(b), name="x")   # without a name it is m1, m2, …
z = t.measure(Z(a), name="z")
t.z(b, when=x)                         # Z(b)^x
t.x(b, when=z)
t.returns(b)
t.ensures(X(a) >> X(b), Z(a) >> Z(b))  # the specification
print(t == teleport)
print(t)
```

```text
```

`print` shows the text, and `program` reads it again. Both ways give the same tree, and the same proof. Every text has its method:

| Python | Text |
|---|---|
| `t.input("a", 7)`, `t.input("a", Surface(3))` | `(a : 𝒬^7)`, `(a : Surface(3))` |
| `t.input("x", "𝔹")`, `t.input("b", "𝔹^(2 × 8)")` | `(x : 𝔹)`, `(b : 𝔹^(2 × 8))`: a bit, and a table of bits with the parts `b[0, 0]` to `b[1, 7]` |
| `t.zero("b")`, `t.one("b")`, `t.plus("b")`, `t.minus("b")` | `b ← \|0⟩`, … A name makes a new qubit; with a qubit, as in `t.zero(b)`, this one is prepared again |
| `t.h(a)`, `t.cx(a, b)`, and so on for every gate | `H(a)`, `CX(a, b)` |
| `t.h(a, when=x)` | `if x { H(a) }` |
| `t.apply(X(a) * X(b), when=x)` | `(X(a)·X(b))^x` |
| `with t.when(x ^ y):`, then `with t.otherwise():` | `if x ⊕ y { … } else { … }` |
| `x & y`, `x \| y`, `~x`, `x == y`, `x != y` | `x ∧ y`, `x ∨ y`, `¬x`, `x = y`, `x ≠ y` |
| `t.let("w", x ^ y)` | `w ← x ⊕ y` |
| `b = t.call(teleport, a)`, `q = t.call(zero)` | `b ← Teleport(a)`, `q ← Zero` for a program into which nothing goes |
| `t.abort()`, `t.tick()` | `abort`, `tick` |
| `Xbar(a)`, `Zbar[1](a)`, `S[0](a)`, `Letters("XZZXI")(a)` | `X̄(a)`, `Z̄[1](a)`, `S[0](a)`, `XZZXI(a)` |
| `Surface(3).Zbar(m)`, `Surface(3).S[0](m)` | `Surface(3).Z̄(m)`, `Surface(3).S[0](m)`: [a sum of the bits m](#a-whole-experiment-as-one-program) |
| `(-1)**x * Z(b)`, `1 >> Z(b)` | `(−1)^x·Z(b)`, `1 ↦ Z(b)` |

An operator, a type or a line of the specification can also be a text, such as `t.measure("X(a)·X(b)")`, and `t.append("Z(b)^x ; X(b)^z")` adds steps as text. `t["x"]` is what has the name x.
After every change the proof is made again when it is needed. A mistake names the line of your Python file. There is no method for `for` and for recursion: a loop of Python writes the steps one by one, and what is proved for every number has to be a text.

`scalerqec.logical.Program` is something else: it puts ready-made logical operations on blocks of codes together to a circuit with detectors, whose logical error rate is then measured. It has no specification, and nothing is proved about it.

## See the proof

The proof is a list of lines `{ A } command { B }`: what is known before the command and what is known after it. The last word of a line is the rule that allows it.

```python
print(teleport.proof)
```

```text
Teleport   ○ proof checked by Lean 4.29.1 (recorded 2026-12-27), and every line checked again here by Python

  X(a) ↦ X(b)
  1  { X(a) }          b ← |0⟩            { X(a) }          by H-init
  2  { X(a) }          x ← M(X(a)·X(b))   { (−1)^x·X(b) }   by H-meas, X(a)·X(b) = (−1)^x
  3  { (−1)^x·X(b) }   z ← M(Z(a))        { (−1)^x·X(b) }   by H-meas, Z(a) commutes
  4  { (−1)^x·X(b) }   Z(b)^x             { X(b) }          by H-pauli, Z(b) anticommutes
  5  { X(b) }          X(b)^z             { X(b) }          by H-pauli, X(b) commutes
  ∴  { X(a) } Teleport { X(b) }   by H-seq, lines 1 to 5

  Z(a) ↦ Z(b)
  1  { Z(a) }          b ← |0⟩            { Z(a)·Z(b) }     by H-init
  2  { Z(a)·Z(b) }     x ← M(X(a)·X(b))   { Z(a)·Z(b) }     by H-meas, X(a)·X(b) commutes
  3  { Z(a)·Z(b) }     z ← M(Z(a))        { (−1)^z·Z(b) }   by H-meas, Z(a) = (−1)^z
  4  { (−1)^z·Z(b) }   Z(b)^x             { (−1)^z·Z(b) }   by H-pauli, Z(b) commutes
  5  { (−1)^z·Z(b) }   X(b)^z             { Z(b) }          by H-pauli, X(b) anticommutes
  ∴  { Z(a) } Teleport { Z(b) }   by H-seq, lines 1 to 5
```

`{ A } command { B }` means: in every course of events, measuring `B` after the command is the same as measuring `A` before it. So line 1 says that a new qubit changes nothing about X(a). Line 2 says that after the measurement (−1)^x·X(b) is what X(a) was before. The last line puts the others together. In a terminal and in a notebook the proof has colors, X is red and Z is blue. `teleport.proof.latex` is the same for a paper.

`teleport.proof.rules` shows the rules that a proof uses. This is one of them:

```python
from scalerqec.language import hoare

print(hoare.TABLE["H-meas"])
```

```text
P·A = A·P
─────────────────────────────────────────────────────── H-meas
{ A } m ← M(P) { A }      { A } m ← M(P) { (−1)^m·P·A }

What commutes with P stays. Afterwards P is (−1)^m, so it can be added with this sign.
```

| Rule | Used for |
|---|---|
| H-init | a new qubit, `q ← \|0⟩` |
| H-meas | a measurement, `m ← M(P)` |
| H-gate | gates, such as `H(a)` |
| H-pauli | a correction, `P^m` |
| H-if | a decision, with one proof for each branch |
| H-abort, H-skip | a discarded shot, and a command that does nothing |
| H-seq | several commands after each other |
| H-weaken | the checks of the blocks that go in are 1 |
| H-cases, H-never | one proof for each value of some results, and results that never happen |
| H-rec | a program that calls itself |
| H-repeat | any number of rounds of the same program |

Decoders have rules of the same family. Each rule for programs is a theorem. The table at the top of [`Hoare.lean`](../verified/prob/LogicalQ/Hoare.lean) says which one.

**What is printed is what Lean checks.** `teleport.proof.lean` is the text that Lean reads, and it has the same lines with the same rules. The printed proof is made from this text, and not from what the search for the proof has found. Before it is printed, Python reads the text for Lean, checks every line again with a second checker, and compares it with the program and with the specification. So a computer without Lean has checked the lines, too.

A wrong program has no proof. The message names the step that cannot be right, and gives a counterexample: results for which the specification is not true. `RemoteCX` is a CX between two qubits that are far from each other. They share a Bell pair: `e` is near `a`, and `f` is near `b`.

```python
from scalerqec.logicalq import Unproved

text = """
    def RemoteCX (a b : 𝒬) : (a b : 𝒬)
             ⊨ X(a) ↦ X(a)·X(b), Z(a) ↦ Z(a), X(b) ↦ X(b), Z(b) ↦ Z(a)·Z(b) ≔
      e ← |0⟩ ; f ← |0⟩ ; H(e) ; CX(e, f) ;    -- the Bell pair
      m ← M(Z(a)·Z(e)) ; X(f)^m ;
      CX(f, b) ;
      n ← M(X(f)) ; Z(a)^n ;
      return a, b
"""
try:
    program(text).compile()
except Unproved as error:
    print(error)
```

```text
RemoteCX, in the line 'm ← M(Z(a)·Z(e))': measuring Z(a)·Z(e) destroys X(a)·X(f)
```

It is the proof of the first flow that breaks. At the end X(a)·X(b) is wanted, so after the measurement of Z(a)·Z(e) it has to be X(a)·X(f), and this measurement makes X(a)·X(f) random. The counterexample says what X(a) really becomes: there is a factor X(e) in it, so `e` is still entangled with `a`. It has to be measured, too, and `a` corrected:

```python
remote = program(text.replace("return", "k ← M(X(e)) ; Z(a)^k ; return"))
print(remote.proof.status)
```

```text
○ proof recorded (Lean 4.29.1, 2026-12-26), not checked here
```

This is a real mistake, not one that was made for this page. It was in the first version of a program that was written to try LogicalQ. A table of zeros and ones does not show it, because the other three flows are right. On |0⟩ and |1⟩ the wrong program is a perfect CX.

`compile(unproved=True)` gives the circuit of a program without a proof. Then it has a mark, `SPECIFICATION NOT PROVED`, which is printed above it.

## Codes

A stabilizer code has the same shape as a program. After ⊨ stands its specification, which is proved, and after ≔ stands the list of its checks.

```python
from scalerqec.logicalq import code

five = code("code Five ⊨ ⟦5, 1, 3⟧, X̄ = XXXXX, Z̄ = ZZZZZ, weight ≤ 4 ≔ ⟨XZZXI, IXZZX, XIXZZ, ZXIXZ⟩")
print(five.review)
```

```text
```

This is what a specification can say:

| Promise | Meaning |
|---|---|
| `⟦n, k⟧` | n qubits, k logical qubits, and n − k independent checks. This stands first |
| `X̄ = …`, `Z̄ = …` | the logical operators, `⟨…, …⟩` for more than one. If they are not there, they are chosen for you, and the printed specification shows them |
| `⟦n, k, d⟧` | the distance is d, not less and not more |
| `⟦n, k, ≥ d⟧`, `⟦n, k, ≤ d⟧` | only one end of the distance |
| `distance ≥ d` | the same as a promise of its own, also with ≤ and = |
| `weight ≤ w` | every check is on at most w qubits |
| `degree ≤ w` | every qubit is in at most w checks |
| `CSS` | every check has only X or only Z |

The proof has one line and one rule for each of them:

```python
print(five.proof)
```

```text
```

Here, too, everything that is shown was read in the text for Lean, `five.proof.lean`, and checked again in Python. `five.proof.rules` says what each rule needs. A code with many checks has a line for each of them, and only some are printed: `proof.whole` shows them all, and in a notebook they unfold. The second checker does not use the tables in the proof: it looks at the errors itself. If there are too many of them, the status says which promise was not checked again.

For the lower end of the distance there are three ways, and Python takes one that is short enough:

- a complete table of all errors up to half of the distance;
- d copies of every logical operator that have no qubit in common: an error on fewer than d qubits misses one of them;
- if each check has only X or only Z, a search for a smallest error, one qubit after the other. Until the end some check is violated, so one of its few qubits has to be next. The search turns back as soon as more checks are violated than the remaining qubits can repair. If shifts of the qubits do not change the code, a few first qubits are enough.

The upper end needs only one operator.

A promise that is wrong is refused, if possible with an error that shows it:

```python
print(code("code Four ⊨ ⟦4, 2, 3⟧ ≔ ⟨XXXX, ZZZZ⟩").proof.gap)
```

```text
```

For a large code, all of them can take too long. Then you can write what you believe, with `assume` before it. It is not proved, and this is printed with the code, with every program that uses the code, and with every circuit of such a program:

```python
from scalerqec import codes

@code("⟦288, 12⟧, weight ≤ 6, degree ≤ 6, CSS, assume distance ≥ 18")
def Large():
    return codes.bicycle_code("[[288,12,18]]")

print(Large.spec)
print(Large.proof.status)
```

```text
```

Here a Python function gives the checks. They can also come as a dictionary, such as `{"S": ["XXXX", "ZZZZ"]}`. Without a function, a code is

```python
from scalerqec.logicalq import Code

again = Code("Five", n=5, k=1, d=3, x="XXXXX", z="ZZZZZ", checks=["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"], weight=4)
print(again == five)
```

```text
```

with `css=True`, `degree=4`, `d="≤ 12"` and `assume=["distance ≥ 12"]` for the other promises.

A code can depend on numbers. `Surface(d)`, `XZZX(d)`, `Toric(d)`, `Planar(d)` and `Iceberg(m)` are in the library, and with rows and columns `SurfaceRectangle(a, b)`, `ToricRectangle(a, b)` and `PlanarRectangle(a, b)`. Their promises are proved for every size. For `StabilityPatch(a, b)`, which has no logical qubit, and for the triangular color code `Color(d)` each size has a proof of its own.

```python
from scalerqec.logicalq import Surface

print(Surface)
print(Surface(3).spec)
print(Surface(3).program)
```

```text
```

### A code inside a code

`Outer ∘ Inner`, or `Outer <o> Inner`, is a concatenated code: a block of the inner code is in the place of every qubit of the outer code. Its checks are those of the inner code in every block, and then those of the outer code with X̄ and Z̄ of the blocks in the place of X and Z. X̄ and Z̄ are made in the same way, so they are not in the text. The inner code has one logical qubit.

```python
yoked = code("code Yoked (m d : ℕ) ⊨ ⟦(2·m + 2)·d², 2·m, 2·d⟧, CSS ≔ Iceberg(m) ∘ Surface(d)")
print(yoked.proof)
print(yoked(1, 3).proof)
```

```text
```

This is the yoked surface code of [Gidney and others](https://arxiv.org/abs/2312.04522): two checks over all patches double the distance. It is in the library as `YokedSurface(m, d)`. The reason is one theorem in Lean for all pairs of codes: with distances of at least c and d, `Outer ∘ Inner` has at least the distance c·d. This is only the lower end. The specification may say `⟦n, k, c·d⟧` if there is a logical operator on so few qubits, and otherwise it says `≥`:

| In the library | Specification | What it is |
|---|---|---|
| `SurfacePatches(k, d)` | `⟦k·d², k, d⟧, weight ≤ 4, CSS` | `Qubits(k) ∘ Surface(d)`: k patches side by side |
| `YokedSurface(m, d)` | `⟦(2·m + 2)·d², 2·m, 2·d⟧, CSS` | `Iceberg(m) ∘ Surface(d)`: one X check and one Z check over all patches |
| `YokedSurfaceY(k, d)` | `⟦(k + 1)·d², k, ≥ d⟧` | `ParityY(k) ∘ Surface(d)`: one Y check over all patches |

Both parts can be codes of yours, with or without numbers. A family has a proof for every size if both parts have one; else each size has its own proof, with the proofs of the two parts inside. A concatenated code can be a part again, under its own name:

```python
levels = code("""
code Five ⊨ ⟦5, 1, 3⟧, X̄ = XXXXX, Z̄ = ZZZZZ ≔ ⟨XZZXI, IXZZX, XIXZZ, ZXIXZ⟩
code Two ⊨ ⟦25, 1, ≥ 9⟧ ≔ Five ∘ Five
code Three ⊨ ⟦125, 1, ≥ 27⟧ ≔ Five ∘ Two
""")
print(levels.proof)
```

```text
```

In Python, `concatenated(Iceberg(1), Surface(3), "Yoked")` writes such a text and fills in the numbers.

### Checks that are the rows of a matrix

The checks can be given by two matrices of bits, one for X and one for Z. Every row is one check: the product of X, or of Z, on the qubits where the row has a 1. `product` writes such a text for two matrices of yours. Here one is the check matrix of the Hamming code, and one compares the neighbors on a ring of three bits:

```python
from scalerqec.logicalq import product

hamming = [[1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]]
ring = [[1, 1, 0], [0, 1, 1], [1, 0, 1]]
mine = product(ring, hamming, "Mine")
print(mine.definition)
print(mine.proof)
```

```text
```

| In a matrix | Meaning |
|---|---|
| `[1010, 0110]` | two rows, with four columns |
| `1[n]` | n rows and n columns, with a 1 in the diagonal |
| `Aᵀ`, or `A^T` | rows and columns exchanged |
| `A ⊗ B` | the matrix B in the place of every 1 of A |
| `A + B`, `A·B` | the sum and the product modulo 2 |
| `A²`, or `A^2` | A·A, and so on |
| `[A \| B]` | B at the right side of A |
| `[A \| B, C \| D]` | the same with several rows: `[A \| B]`, and below it `[C \| D]`. So a matrix can have polynomials as its entries |
| `x, y ∈ ℤ₁₂ × ℤ₆`, or `x, y in Int[12] * Int[6]` | x and y are the shifts by one step in the first and in the second direction, as matrices with 12·6 rows. Here `1` is the matrix without a shift |

This code is a hypergraph product, and for these there is a theorem in the library, for all pairs of matrices: the distance is at least that of the four classical codes with the check matrices h, g, hᵀ and gᵀ. A classical code of this size has few words, so the proof counts all of them. The formula for the checks is part of what is proved: Lean gets the matrices as they stand in the text, computes the rows itself, and compares them with the checks that programs use.

A polynomial in shifts is a matrix, too. So bicycle codes look as in the paper of [Bravyi and others](https://arxiv.org/abs/2308.07915). The search from above proves their distance. `bicycle(12, 6, "x³ + y + y²", "y³ + x + x²")` writes such a text and looks for the numbers, and `bicycle("[[144,12,12]]")` knows the codes of the paper:

```python
gross = code("""
code Gross ⊨ ⟦144, 12, 12⟧, weight ≤ 6, degree ≤ 6, CSS ≔
  ⟨X: [a | b], Z: [bᵀ | aᵀ]⟩
  where x, y ∈ ℤ₁₂ × ℤ₆,
        a = x³ + y + y²,
        b = y³ + x + x²
""")
print(gross.proof)
```

```text
```

## Programs between codes

A block of a code is an input like a qubit. The program may use that all its checks are 1. For every block that it returns, it is proved that the checks are 1 again. [Other types](#checks-that-are-not-1) say that the checks have other values.

```python
turn = program("def Turn (a : Five) : (a : Five) ⊨ X̄(a) ↦ Ȳ(a), Z̄(a) ↦ X̄(a) ≔ C_XYZ(a)", Five=five)
print(turn.proof)

hadamard = program("def Wrong (a : Five) : (a : Five) ⊨ X̄(a) ↦ Z̄(a), Z̄(a) ↦ X̄(a) ≔ H(a)", Five=five)
print(hadamard.proof.gap)
```

```text
Turn   ○ proof recorded (Lean 4.29.1, 2026-12-26), not checked here

  X̄(a) ↦ Ȳ(a)
  that is XXXXX(a) ↦ YYYYY(a)
  ────────────────────────────────────────
  { XXXXX(a) }
      C_XYZ(a)
  { YYYYY(a) }

  Z̄(a) ↦ X̄(a)
  that is ZZZZZ(a) ↦ XXXXX(a)
  ────────────────────────────────────────
  { ZZZZZ(a) }
      C_XYZ(a)
  { XXXXX(a) }

  the checks of the result are 1
  ────────────────────────────────────────
  S[0](a)    comes from S[0](a)·S[2](a)·S[3](a)
  S[1](a)    comes from S[0](a)·S[2](a)
  S[2](a)    comes from S[1](a)·S[3](a)
  S[3](a)    comes from S[0](a)·S[1](a)·S[3](a)
the check S[0](a) of the result is not certain: it needs ZXXZI(a) = 1 at the beginning, and nothing says so
```

H on every qubit exchanges X̄ and Z̄ of this code. But it is no logical gate, because it leads out of the code. This is why the checks are always proved, without being asked for.

Programs can use each other. They can have numbers as parameters, and each number gives a program with its own proof. Here `Repair` measures the checks of a repetition code and corrects one error:

```python
repair = program("""
    code Bits ⊨ ⟦3, 1⟧, X̄ = XXX, Z̄ = ZII ≔ ⟨ZZI, IZZ⟩

    def Correct (a : 𝒬^3) : (a : Bits) ≔
      s ← M(Z(a[0])·Z(a[1])) ; t ← M(Z(a[1])·Z(a[2])) ;
      if s ∧ ¬t { X(a[0]) } ; if s ∧ t { X(a[1]) } ; if ¬s ∧ t { X(a[2]) }

    def Repair (q : ℕ) (a : Bits) : (b : Bits) ⊨ X̄(a) ↦ X̄(b), Z̄(a) ↦ Z̄(b) ≔
      X(a[q]) ; b ← Correct(a) ; return b
""")
for q in range(3):
    print(repair(q=q).proof.status)
print(repair(q=0).compile())
```

```text
○ proof for q = 0 recorded (Lean 4.29.1, 2026-12-26), not checked here
○ proof for q = 1 recorded (Lean 4.29.1, 2026-12-26), not checked here
○ proof for q = 2 recorded (Lean 4.29.1, 2026-12-26), not checked here
X 0
correct_s = MPP Z0*Z1
correct_t = MPP Z1*Z2
IF correct_s & !correct_t {
    X 0
}
IF correct_s & correct_t {
    X 1
}
IF !correct_s & correct_t {
    X 2
}
```

### Checks that are not 1

When the checks are measured, they become 1 or −1, and the results say which. The type of a block tells what is known about its checks:

| Type | Checks of the block |
|---|---|
| `q : Bits` | all checks are 1 |
| `q : Bits[s]` | check i is `(−1)^s[i]`. The program has `s : 𝔹^2`, too, with a bit for each check: a result if q comes out, a parameter if q goes in |
| `q : Bits[?]` | nothing is said, they can have every value |

```python
rounds = program("""
    code Bits ⊨ ⟦3, 1⟧, X̄ = XXX, Z̄ = ZII ≔ ⟨ZZI, IZZ⟩

    def Measure (q : Bits[?]) : (q : Bits[s], s : 𝔹^2)
      ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), S[i](q) ↦ (−1)^s[i] | i ∈ {0..1} ≔
      s ← ⟨M(Z(q[0])·Z(q[1])), M(Z(q[1])·Z(q[2]))⟩ ; return q, s

    def Memory : (s t : 𝔹^2, m : 𝔹^3)
      ⊨ 1 ↦ (−1)^(s[i] ⊕ t[i]) | i ∈ {0..1}, 1 ↦ (−1)^(t[i] ⊕ m[i] ⊕ m[i + 1]) | i ∈ {0..1} ≔
      for i ∈ {0..2} { q[i] ← |+⟩ } ; q, s ← Measure(q) ; q, t ← Measure(q) ;
      m ← ⟨M(Z(q[i])) | i ∈ {0..2}⟩ ; return s, t, m
""")
print(rounds.review)
```

```text
```

The first results `s` are random here, because the three qubits begin in |+⟩. Without noise, the second round has the same results. The specification of `Memory` says this, and its proof uses the types of `Measure`.

A program that takes `Bits[?]` takes every block of this code, and also qubits that were in no block. A program that takes `Bits` only takes a block whose checks are 1. For all other blocks there is an error that says what is known about them.

The bits can also go in, together with the block. This is a correction as a program of its own, and its type says what it does: it takes a block with any checks, and all checks are 1 afterwards.

```python
correct = program("""
    code Bits ⊨ ⟦3, 1⟧, X̄ = XXX, Z̄ = ZII ≔ ⟨ZZI, IZZ⟩

    def Correct (q : Bits[s]) (s : 𝔹^2) : (q : Bits) ⊨ X̄(q) ↦ X̄(q) ≔
      if s[0] ∧ ¬s[1] { X(q[0]) } ;
      if s[0] ∧ s[1] { X(q[1]) } ;
      if ¬s[0] ∧ s[1] { X(q[2]) }
""")
print(correct.review)
```

```text
```

Another program can write `q, s ← Measure(q) ; q ← Correct(q, s)`. With other bits than those of the checks of `q`, this is refused. On the left side of a line, `(−1)^s[0]` is the bit that goes in, and on the right side stand only bits that come out. A program that takes the bits of checks has no circuit of its own, because they are known only after a measurement. Its proof begins with a measurement of these checks: the results are known then, and they are the bits.

### A whole experiment as one program

Bits can also go in without a block. Then every line of the specification holds for each of their values. This is a memory experiment: the bit `x` is stored in the code, the checks are measured `n` times, and at the end somebody reads the bit.

```python
memory = program("""
    code Bits ⊨ ⟦3, 1⟧, X̄ = XXX, Z̄ = ZII ≔ ⟨ZZI, IZZ⟩

    def Zero : (q : Bits) ⊨ 1 ↦ Z̄(q) ≔ for j ∈ {0..2} { q[j] ← |0⟩ } ; return q

    def Measure (q : Bits[?]) : (q : Bits[s], s : 𝔹^2)
      ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), S[i](q) ↦ (−1)^s[i] | i ∈ {0..1} ≔
      s ← ⟨M(Z(q[0])·Z(q[1])), M(Z(q[1])·Z(q[2]))⟩ ; return q, s

    def Memory (n : ℕ) (x : 𝔹) : (L : 𝔹, d : 𝔹^(n × 2), e : 𝔹^2)
      ⊨ (−1)^x ↦ (−1)^L,
        1 ↦ (−1)^d[r, i] | r ∈ {0..n − 1}, i ∈ {0..1},
        1 ↦ (−1)^e[i] | i ∈ {0..1} ≔
      q ← Zero ;
      if x { X̄(q) } ;
      for i ∈ {0..1} { s[0, i] ← 0 } ;                 -- at the beginning, the checks are 1
      for r ∈ {0..n − 1} {
        q, s[r + 1] ← Measure(q) ;
        for i ∈ {0..1} { d[r, i] ← s[r, i] ⊕ s[r + 1, i] }
      } ;
      m ← ⟨M(Z(q[j])) | j ∈ {0..2}⟩ ;
      for i ∈ {0..1} { e[i] ← s[n, i] ⊕ Bits.S[i](m) } ;
      L ← Bits.Z̄(m) ;
      return L, d, e
""")
print(memory(3).review)
print(memory(3).compile(x=1))
```

```text
```

The first line of the specification is the purpose of the experiment: the result `L` is `x`. The others say which sums of results are always 0. So the lines that begin with `1 ↦` are the detectors, and the first line is the observable. Without noise, nothing is left to say about this circuit.

- `𝔹^(n × 2)` is a table of bits with n rows. `d[r, i]` is one of its bits, and `s[r]` is a row, which another program can give or take.
- `q ← Zero` uses a program into which nothing goes.
- `Bits.Z̄(m)` is a sum of bits. If `m[j]` is the result of the qubit `j` of the code, then it is the value of Z̄, here `m[0]`, and `Bits.S[1](m)` is `m[1] ⊕ m[2]`. This is only possible for an operator with one kind of letters. It stands only in steps, because a specification names what the program returns.
- `x` is chosen before the experiment, and set without noise. `compile(x=1)` is the circuit for x = 1, and `compile()` the one for x = 0. A list of bits is given as a list, and a table as a list of rows.

`logical_error_rate(memory(3).trial(), noise=…)` finds how often the first line fails under noise, [as for every program](#how-often-a-program-fails). There, x is 0.

For the rounds of the library, `memory_program` writes this program:

```python
from scalerqec.logicalq.rounds import SurfaceRound, memory_program

print(memory_program(SurfaceRound).text)
```

```text
```

It gives a program for every odd d and every n: `memory_program(SurfaceRound)(3, 9)` is the experiment with d = 3 and 9 rounds. For even d, this code has one X check more than Z checks, and `memory_program(SurfaceRound, even=True)` is the program for them. In the first round only the Z checks have a detector, because the X checks are random in the state |0…0⟩. With `memory_program(SurfaceRound, "X")` it is the
memory of the other basis: the qubits begin in |+⟩, the bit x goes in with Z̄, all qubits are measured in the basis X at the end, and L is the value of X̄ from these results. Then the first detectors are those of the X checks. With `apart="start end"`, the qubits of the code are prepared before the ancillas and measured after them, in time steps of their own.

When a program is called again, its ancillas are the same qubits as before. This needs a `tick` between them, or a measurement of the ancilla as its last step: a qubit can be measured and prepared again in one time step.

### A program for every number

A recursion over a number, `match n { 0 ⇒ … | n + 1 ⇒ … }`, has one proof for all numbers. So far this works for programs that call themselves in their last step, and that have no block of a code as input.

## A round of all checks

A quantum computer measures the checks again and again, each with an ancilla qubit. The library has this round for the families of codes, as a program with a specification: `SurfaceRound`, `ToricRound`, `PlanarRound`, and the same with `Rectangle`, for rows and columns.

```python
from scalerqec.logicalq.rounds import SurfaceRound

print(SurfaceRound)
```

```text
```

The specification is one line for each logical operator, and one for each check: nothing happens to X̄ and Z̄, and the result `s[i]` is the value that the check `S[i]` had before. That all checks are 1 again at the end needs no line, because the round returns a block of the code.

- `tick` ends a time step. What stands between two ticks happens at the same time. It changes nothing in the proof, and noise models need it.
- `x[r, c]` is a qubit with two numbers in its name. `for r ∈ …, c ∈ …` is a loop for both, and the last variable goes fastest.
- `⟨M(…) | r ∈ …, c ∈ …⟩` is a list of measurements. Their results are s[0], s[1], and so on.
- A line of a specification can have a range, too: `S[i](q) ↦ (−1)^s[i] | i ∈ {0..d² − 2}`.

Each size has a proof of its own. The proof looks at 64 lines of the specification at once, so it stays short for many qubits. Then `proof` prints them together, and `proof.line(0)` prints the first line alone, step by step.

The order of the gates matters. With another one, the results can be random, and then there is no proof. An error on an ancilla spreads to those qubits of its check that come later. `SurfaceRound` has the order in which this does not make the distance of the circuit smaller. The specification does not say this: it is about circuits without noise.

`check_matrices` gives the code to the rest of ScaLERQEC, with the time steps of the round. So this is a memory experiment, ready for a noise model:

```python
circuit = Surface(5).check_matrices(SurfaceRound).memory(rounds=5, common_readout=True)
print(circuit.num_detectors)
```

```text
```

`codes.surface_code(5)` is the same code with the same gates: it is made in this way. `bicycle_round("[[144,12,12]]")` writes the round of a bicycle code with the seven steps of gates of the paper. With `steps=8` it is the whole cycle of the paper, in which the ancillas of the Z checks are prepared at the end of a round for the next one. `checks_round(code, schedule)` is the round for your own code.

`SurfaceRoundCZ` measures the same checks with CZ and Hadamard gates, in ten time steps, as arXiv:2312.04522 does. `SurfaceRoundH` is the round of `stim.Circuit.generated`: all ancillas are prepared and measured in the basis Z, with a Hadamard gate before and after the gates of an X check. `memory_program(SurfaceRoundH, tick=False)` has the errors of the whole circuit of Stim, with the same probabilities. For machines with CZ gates there are `SurfaceRectangleRoundCZ`, for rows and columns, and `bicycle_round("[[72,12,6]]", gates="CZ")`, too.

`direct_round(Toric)` measures every check as one product, without ancillas and gates. This is the round for noise on the qubits of the code alone, or for such noise and wrong results.

## How often a program fails

Under noise, a specification can fail. `logical_error_rate` and [`Test`](claims.md) take a program with its noise and say how often:

```python
from scalerqec import SI1000NoiseModel, logical_error_rate
from scalerqec.logicalq.rounds import SurfaceRound

answer = logical_error_rate(SurfaceRound(3).memory(rounds=10), noise=SI1000NoiseModel(0.002), seconds=5)
```

Nobody has to say what the detectors and the observables are: they are the lines of the specification. A line about something that is known before is a detector, such as `S[i](q) ↦ (−1)^s[i]`, because the checks were measured before the program. A line about a logical
operator, such as `X̄(q) ↦ X̄(q)`, is an observable, and a shot fails if such a line is not true at the end, after the correction of the decoder. So the logical error rate is a number about the specification. The program runs between perfect measurements, and its logical
qubits are entangled with qubits that have no noise. This is why X̄ and Z̄ are tested in the same shot. `memory(10, "X")` looks only at X̄.

With fixed Pauli errors, every line of the specification is still true in every course of events, up to one sign that depends only on the errors. So a detector has one value for these errors, and for several errors its value is the parity of those for the single errors. This is why a table with one row for every single error is enough to sample. Lean has proved it, in [`Seen.lean`](../verified/prob/LogicalQ/Seen.lean), for every circuit in which an `if` asks for a parity of results and contains only Pauli operators. For other circuits it can be wrong: with `if m { H(a) }`, one error can flip a detector in some shots and not in others. The program that samples is not part of this proof.

`memory(rounds)` repeats a program that gives back what it gets. `program.trial()` runs any program once, also one without a code, and `program` alone is short for it. `trial().circuit(noise)` is the circuit, for Stim or for another tool.

A result can be known before and still be what the experiment asks for. In a stability experiment, the product of all Z checks is 1, so the line `1 ↦ (−1)^L` about the sum L of their results is certain without noise. `trial(observables=["L"])` makes the lines about L observables, and all other lines stay detectors.

`detectors="X"` hides the results of the Z checks from the decoder, as in articles that decode one kind of errors alone. They are measured in spite of this. `memory_program` has the same option, and there the lines are not even in the specification.

The coordinates of a detector are its number and its time. The rounds have the times 0, 1, 2, …, also if they are all in one program: a detector is later than every other one with whose results it is compared. Decoders that look at a few rounds at a time, such as `scalerqec.windows.Windows`, use this.

If a program contains all rounds, a line such as `1 ↦ (−1)^(s[r − 1, i] ⊕ s[r, i])` says that the results of two rounds are equal. Then the perfect measurements at the end are compared with the last round.

A program without a proof is refused here, too. With `unproved=True` it is tested in spite of this, and the answer says so.

One proof is enough for every number of rounds. The rule is H-repeat: what every round gives back, up to a sign, all rounds together give back, with all these signs. So if one round is proved, any number of rounds meets the specification, with the results of all of them:

```python
print(SurfaceRound(3).repeated)
```

```text
```

It does not matter how one round was proved. What stands around the rounds is not in this proof: before and after them, all checks are measured without noise, and X̄ and Z̄ together with qubits that have no noise.

So there are two ways to test a memory, and every page says with the same words which one was taken:

| | The proof is about | The noise is in |
|---|---|---|
| `SurfaceRound(3).memory(9)` | every number of rounds, ends perfect | the rounds |
| `memory_program(SurfaceRound)(3, 9)` | this distance and this number of rounds, ends included | the rounds, the preparation and the last measurements |

## What a specification means

This is what Lean proves about a program with the specification `A₁ ↦ B₁, A₂ ↦ B₂, …`. A course of events is one possible list of results `t`. In this course, the program does `K` to the state: the product of its gates, and of (1 + (−1)^t·P)/2 for every measurement of `P` with the result `t`. A shot that `abort` discards is no course of events.

```text
For every state ψ with S·ψ = ψ for all checks S of the blocks that go in,
and for every course of events, with the results t and with K:

    S·K·ψ = K·ψ              for all checks S of the blocks that come out
    B(t)·K·ψ = K·A·ψ         for every line A ↦ B
```

The left side of a line must not change a check whose value the type says. For `q : Bits`, the line `X(q[0]) ↦ X(q[0])` is refused with these words:

```text
X(q[0]) changes the value of S[0](q), and the type of q says what this value is. With the type Bits[?] it says nothing about the checks
```

`X(q[0])` takes a state of `Bits` to a state that is not of this type, and then nobody can say what the line promises. With `q : Bits[?]` it is a line about all states of three qubits.

A block such as `q : Bits[?]` is left out of both. For a block with the type `q : Bits[s]`, the checks are `(−1)^s[i]·S[i](q)`. If it goes in, all this is said for every value of the bits `s`, and `A` can depend on them. The same is true for all other bits that go in: they stand in `t` before the results.

So it is the same to measure `A` before, or `B(t)` afterwards. `B(t)` is the operator `B` for these results:

| Text | Meaning |
|---|---|
| `X(a)`, `Y(a)`, `Z(a)` | the Pauli matrix on the qubit `a` |
| `XZZXI(a)`, `XX(a, b)` | the product with one letter for every qubit |
| `S[i](a)`, `X̄(a)`, `Z̄(a)` | the operator of the code, on the qubits of the block `a` |
| `Ȳ(a)` | i·X̄(a)·Z̄(a) |
| `P·Q`, `−P`, `1` | the product of the matrices, −1 times the matrix, the identity |
| `(−1)^e` | −1 if `e` is true for these results, and 1 if not |
| `¬`, `∧`, `∨`, `⊕`, `=`, `≠` | not, and, or, exclusive or, equal, not equal |

Lean gets the specification part by part, as it is written. Nothing is simplified on the way: every simplification is a step of the proof. Then Lean prints it again, and the proof counts only if this is your text. The end of `teleport.proof.lean` is

```lean
theorem meets : program.Meets spec
```

and `Program.Meets` is the definition above. It stands in [`Spec.lean`](../verified/prob/LogicalQ/Spec.lean), one page that people have to read.

## Write a proof yourself

If the search finds no proof, or if you want another one, then write it: you, a colleague or an AI agent. It counts exactly like one of ours, and nobody has to trust its author.

The easy way is the notation in which proofs are printed. Every part begins with a line of the specification. Below it stand the lines of the program, each with what holds before it:

```python
flip = program("def Flip (a : 𝒬) : (b : 𝒬) ⊨ X(a) ↦ Z(b) ≔ b ← |0⟩ ; m ← M(X(a)·Z(b)) ; X(b)^m")
by_hand = """
X(a) ↦ Z(b)
  { X(a) }         b ← |0⟩
  { X(a) }         m ← M(X(a)·Z(b))
  { (−1)^m·Z(b) }  X(b)^m
"""
print(flip.prove(by_hand))
```

```text
```

What `print(flip.proof)` shows can be read in the same way, with numbers, rules and all. You can leave out assertions, and also whole parts: they are looked for. A wrong assertion gets a reason:

```python
print(flip.prove(by_hand.replace("(−1)^m·", "")))
```

```text
```

The other way is Lean. `flip.goal` is what has to be proved, and it is always written by ScaLERQEC:

```python
print(flip.goal)
```

```text
```

A text in Lean stands behind this one and ends with `theorem proof : Goal := …`. If it begins with `by`, then this line is added. In Lean, qubits and results have numbers, and `goal` shows them: here `b` is qubit 1 and `m` is result 1, so (−1)^m·Z(b) is `.is (.Z 1) 0b10`.

```python
print(flip.prove("""
    by
      refine Program.meets (S := []) (W := []) (products := []) (by decide +kernel) (by decide +kernel) (by simp) ?_
      let lines : Derivation 2 :=
        H_init (.is (.X 0) 0) 1 <| H_meas (.is (.X 0) 0) (.mul (.X 0) (.Z 1)) <| H_pauli (.is (.Z 1) 0b10) (.back 0) (.X 1) .done
      have right : On [] circuit (.X 0) (.is (.Z 1) 0) := .all (H_lines lines (A' := .X 0) 0 (by decide +kernel) (by decide +kernel))
      simpa [spec] using (right : On [] program.circuit (program.before line1) (program.after line1))
    """).status)
```

```text
```

`goal` and `prove` are there for programs, codes and noise models. If the proof is right, then `flip.proof` is this one from now on. If not, everything stays as it was.

The text can define things and prove theorems. It cannot run a program, use `sorry` or a new axiom, switch off a check, bring a new notation, or import a file. When Lean has read it, the kernel of Lean checks all of it once more, on top of the statement as it was before, and that `proof` proves `Goal` with the three standard axioms. [`Given.lean`](../verified/prob/LogicalQ/Given.lean) does this. The tests have more than thirty texts that try to prove something false.

A family of codes with an open number has no statement for proofs from outside yet: give the number a value.

## The syntax

There are two layers. LogicalQ is the upper one. It is translated to the Clifford layer, which is Stim's language with names for results and with decisions.
`logicalq.lark` in [`scalerqec/logicalq`](../src/scalerqec/logicalq/logicalq.lark) and `clifford.lark` in [`scalerqec/language`](../src/scalerqec/language/clifford.lark) are the complete grammars. Tests compare them with the parsers. This is the shape of LogicalQ:

```text
file    ::=  (code | program)+
code    ::=  "code" name params "⊨" "⟦" expr "," expr ["," ["≥" | "≤"] expr] "⟧" ("," promise)* "≔" checks
checks  ::=  family  |  type "∘" type  |  "⟨" "X:" matrix "," "Z:" matrix "⟩" ["where" name "=" matrix "," …]
promise ::=  "X̄" "=" family  |  "Z̄" "=" family  |  ["assume"] (("distance" | "weight" | "degree") ("≤" | "≥" | "=") expr | "CSS")
family  ::=  expr  |  "⟨" expr ["|" range, …] "," … "⟩"
program ::=  "def" name params ":" results ["⊨" flow "," …] "≔" step ";" …
params  ::=  ("(" name … ":" type "," … ")")*
results ::=  "(" name … ":" type "," … ")"  |  type "⊗" …
type    ::=  ("𝒬" | "𝔹" | "ℕ" | name ["(" expr "," … ")"] ["[" (name | "?") "]"])
             ["^" (expr | "(" expr "×" expr ")")]
flow    ::=  expr "↦" expr ["|" range "," …]
step    ::=  name "," … "←" ("|0⟩" | "|1⟩" | "|+⟩" | "|−⟩" | expr | family)
          |  expr                                               a gate H(a), a correction X(b)^m, or a program
          |  "if" expr "{" steps "}" ["else" ("{" steps "}" | "if" …)]
          |  "for" range "," … "{" steps "}"
          |  "match" name "{" "0" "⇒" steps "|" name "+ 1" "⇒" steps "}"
          |  "return" name "," …  |  "abort"  |  "skip"  |  "tick"
range   ::=  name "∈" "{" expr ".." expr "}" ["with" expr]
expr    ::=  numbers with + − · / %, comparisons = ≠ ≤ ≥, bits with ∧ ∨ ⊕ ¬, Pauli operators with ·, powers with ^,
             "∏" range "," expr, names with numbers a[i] and a[i, j], "M(" expr ")", which measures a Pauli operator,
             and sums of bits such as Surface(3).Z̄(m)
```

| Sign | Keyboard | Sign | Keyboard | Sign | Keyboard |
|---|---|---|---|---|---|
| ↦ | `\|->` | 𝒬 | `Qubit` | ∧ | `and` |
| ℤ | `Int` | × | `*` | ∘ | `<o>` |
| ⊨ | `\|=` | 𝔹 | `Bit` | ∨ | `or` |
| ≔ | `:=` | ℕ | `Nat` | ¬ | `not` |
| ← | `<-` | X̄, Ȳ, Z̄ | `Xbar`, `Ybar`, `Zbar` | ⊕ | `xor` |
| ⇒ | `=>` | ⟨ ⟩ | `< >` | ∏ | `prod` |
| ⊗ | `(*)` | ⟦ ⟧ | `[[ ]]` | ∈ | `in` |
| · | `*` | \|0⟩ | `\|0>` | ≤, ≥ | `<=`, `>=` |
| − | `-` | \|−⟩ | `\|minus>` | ≠ | `!=` |

## What is proved, and what you have to trust

Proved in Lean, from its three standard axioms, in [`verified/prob/LogicalQ`](../verified/prob/LogicalQ):

- the rules for the six commands of which every program is made, from what these commands do to a state;
- every gate is its usual matrix, up to a phase that nobody can see;
- a program whose lines are all right meets its specification, for every input and every course of events;
- the rules H-…, each as a theorem about `{ A } command { B }`;
- no rule is missing (`Source.complete`): if a program meets its specification, then there is a proof with these rules that Lean accepts. This is said about programs as they are written, with `for`, `if`, `abort`, calls of other programs, and bits that go in. It needs three things: the text is allowed, so every name has a value where it is used; the specification is allowed, so different names are different qubits, and each left side is an observable that changes no check of a block that goes in; and the codes of the blocks that go in are proved. So if a true specification stays open, then only the search has not found its proof. A recursion for every number is not covered. The rule for it uses one assertion that is right for every number. If the program discards shots, each number can need another one. Such a proof has to be written in Lean, see [above](#write-a-proof-yourself);
- fixed Pauli errors change the sign of a line in every course of events or in none, if every `if` asks for a parity of results and contains only Pauli operators;
- every promise of a code that is accepted, except those with `assume`, and for the library at every size. What each promise means stands in [`Code.lean`](../verified/prob/LogicalQ/Code.lean), one page that people have to read.

To be trusted, because it is only tested:

- **Python reads the text.** It makes a tree of it, writes the ranges out, and puts the numbers in the place of their names. Lean prints specification, promises, operators, circuit and names again from this tree, and compares them with `.spec` and with the circuit that you get. So look at what `print` shows, and not only at what you have typed.
- **The tree in `Source.complete`.** The theorem is about the steps of a program as a tree in Lean. That this is the tree of your text, with the same circuit as ours, is tested on 65 programs and not proved. No proof of a program depends on it.
- **Matrices.** They are not computed by Python: they stand in the text for Lean as in yours, and Lean makes the checks from them. What each sign means there is written in [`Tables.lean`](../verified/prob/LogicalQ/Tables.lean), one page that people have to read. Lean does not print them again.
- **A family for every size.** The library has a family in Lean, and its text in LogicalQ. For each size that is used, Lean compares the operators of the two. For all sizes at once, nobody compares them.
- **What Lean prints.** The circuit that you get is the one in the proof: Lean writes it down, too, and compares every line, and also which qubits and bits have which name (`compile().inputs`, `.qubits` and `.bits`). How a line such as `x = MPP X0*Z1` is printed stands in [`Text.lean`](../verified/prob/LogicalQ/Text.lean), one page that people have to read. The tests run circuits with Stim on random states, and compare every line of the specification.
- **The second checker, if you have no Lean.** It is a small part of Python that knows only products of Pauli operators and the rules, and it uses nothing of the search. The tests change signs, letters, names and lines of proofs one by one: whatever Lean refuses, it refuses, too. For a code with given numbers it looks at every promise itself, and the status names those that would take too long. A theorem for every size of a family cannot be checked in this way. ○ stands for a record and this checker, and only ✓ for Lean on your computer.
- "EVERY SHOT IS DISCARDED" and the hints of `review` come from Python.
- For a proof from outside in Lean: the program [`Given.lean`](../verified/prob/LogicalQ/Given.lean), which reads it. Without Lean, such a proof counts only if there is a record. The second checker cannot read it.
- A proof of a program is about circuits without noise. [Noise models](noise.md) have proofs of their own. The distance is about errors between two perfect rounds of checks, not about faults inside of a circuit. For these, see [`logical_error_rate`](automatic.md).

## With and without Lean

**With Lean.** Lean checks every new proof on your computer: about 20 seconds each, and once for every text. The status begins with ✓. `proof.check()` asks Lean again, and believes no record. For this, Lean has to be on the computer, and the rules have to be compiled once. The package has the files.

```bash
scalerqec lean                     # what is here, what is missing, how large it is and how long it takes
scalerqec lean --build logicalq    # downloads a part of mathlib, and compiles the rules
```

Nothing is downloaded or compiled without the second command. It downloads about 180 MB: the part of [mathlib](https://github.com/leanprover-community/mathlib4), the library of mathematics for Lean, that the rules import, already compiled, and without its history. Then it compiles the rules. On our computer this took 18 minutes, one file at a time. All of it takes 2.6 GB. You need git, and Lean from [its own installer](https://lean-lang.org/install), which is a download of about 600 MB more, and takes 3 GB. If you work in a checkout of ScaLERQEC, `lake build LogicalQ` in `verified/prob` does the same.

**Without Lean.** The package has records for the programs on this page and in the [tutorial](../tutorials/basics/16_programs_with_proofs.ipynb), for Surface(d) and XZZX(d) up to d = 9, for Toric(d) and Planar(d) up to d = 7, and for Iceberg(m) up to m = 5. Your own folder of proofs can have more: `~/.scalerqec/proofs`, or the folder that `SCALERQEC_PROOFS` names. Copy it from a computer with Lean.
For all other texts the proof is written down, but nobody has checked it, so the program does not compile without `unproved=True`.
