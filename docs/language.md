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
print(teleport)
```

```text
Teleport (a : 𝒬) : (b : 𝒬)
         ⊨ X(a) ↦ X(b)
         , Z(a) ↦ Z(b)
○ proof recorded (Lean 4.29.1, 2026-12-26), not checked here
```

The last line is the status. ○ says that Lean has accepted the proof of exactly this text, and that your computer has only the record. If [Lean is on your computer](#with-and-without-lean), it checks the proof there, and you see ✓.

Every sign can also be typed with a normal keyboard: `|->` for ↦, `|=` for ⊨, `:=` for ≔, `<-` for ←, `Qubit` for 𝒬. The [list](#the-syntax) is below.

## Read a specification

The specification stands between `⊨` and `≔`. It is a list of flows:

| Flow | What it says, for every input and for all results on the way |
|---|---|
| `X(a) ↦ X(b)` | to measure X(b) after the program is the same as to measure X(a) before it |
| `Z(a) ↦ (−1)^m·Z(b)` | the same, but the sign depends on the result m, which the program returns |
| `1 ↦ Z(b)` | Z(b) is 1 at the end, whatever was there before |
| `Z(a) ↦ (−1)^m` | m is the value that Z(a) had |

If X and Z of every qubit are in the list, nothing is open. `review` says what the specification leaves open, and whether shots are discarded:

```python
print(teleport.review)
```

```text
Teleport (a : 𝒬) : (b : 𝒬)
         ⊨ X(a) ↦ X(b)
         , Z(a) ↦ Z(b)
○ proof recorded (Lean 4.29.1, 2026-12-26), not checked here

• X(a) ↦ X(b): at the end, X(b) has the value that X(a) had.
• Z(a) ↦ Z(b): at the end, Z(b) has the value that Z(a) had.

Nothing is open: the specification fixes what happens to every input.
No shot is discarded.
```

A specification says nothing about shots that the program discards with `abort`. A program that discards every shot meets every specification, and then `review` and the status say so.

## See the proof

The proof is a list of lines: what holds before every step. It is written from the end to the beginning.

```python
print(teleport.proof)
```

```text
Teleport   ○ proof recorded (Lean 4.29.1, 2026-12-26), not checked here

  X(a) ↦ X(b)
  ────────────────────────────────────────
  { X(a) }
      b ← |0⟩
  { X(a) }
      x ← M(X(a)·X(b))    X(a)·X(b) = (−1)^x
  { (−1)^x·X(b) }
      z ← M(Z(a))         commutes
  { (−1)^x·X(b) }
      Z(b)^x              anticommutes with Z(b)
  { X(b) }
      X(b)^z              commutes
  { X(b) }

  Z(a) ↦ Z(b)
  ────────────────────────────────────────
  { Z(a) }
      b ← |0⟩             b is new
  { Z(a)·Z(b) }
      x ← M(X(a)·X(b))    commutes
  { Z(a)·Z(b) }
      z ← M(Z(a))         Z(a) = (−1)^z
  { (−1)^z·Z(b) }
      Z(b)^x              commutes
  { (−1)^z·Z(b) }
      X(b)^z              anticommutes with X(b)
  { Z(b) }
```

**What is printed is what Lean checks.** The lines `{ … }` are not a summary of a proof that is somewhere else. Lean gets exactly these lines, and checks each step. `teleport.proof.lean` is the text that Lean reads.

A wrong program has no proof, and the message names the step that cannot be right. `RemoteCX` is a CX between two qubits that are far from each other. They share a Bell pair: `e` is near `a`, and `f` is near `b`.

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

It is the proof of the first flow that breaks. At the end X(a)·X(b) is wanted, so after the measurement of Z(a)·Z(e) it has to be X(a)·X(f), and this measurement makes X(a)·X(f) random. What is left of X(a) is X(a)·X(e)·X(f): `e` is still entangled with `a`. It has to be measured, too, and `a` corrected:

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

A stabilizer code is its list of checks. What stands behind the name is a claim, and it is proved, too.

```python
from scalerqec.logicalq import code

five = code("code Five : ⟦5, 1, 3⟧ ≔ ⟨XZZXI, IXZZX, XIXZZ, ZXIXZ⟩, X̄ ≔ XXXXX, Z̄ ≔ ZZZZZ")
print(five.review)
```

```text
Five : ⟦5, 1, 3⟧
○ proof recorded (Lean 4.29.1, 2026-12-26), not checked here

⟦5, 1, 3⟧ says
• there are 4 checks. They commute, and none is a product of the others
• X̄ and Z̄ commute with all checks, and they anticommute with each other
• an error on fewer than 3 qubits that no check sees changes no logical qubit

The distance is not larger than 3: ZIXXI is on 3 qubits, no check sees it, and it changes a logical qubit.
```

The distance is proved in one of two ways. A complete search looks at all errors up to half of the distance. For larger codes, d copies of every logical operator that have no qubit in common are enough: an error on fewer than d qubits misses one of them.
If neither works, the claim is refused, and you can write `⟦n, k⟧` without a distance. A distance that is too large is always refused, if possible with an error that shows it:

```python
print(code("code Four : ⟦4, 2, 3⟧ ≔ ⟨XXXX, ZZZZ⟩").proof.gap)
```

```text
the error IZZI is on 2 qubits, no check sees it, and it changes a logical qubit. So the distance is not 3
```

A code can depend on numbers. `Surface`, `XZZX` and `Iceberg` are in the library: their parameters are proved for every size. A Python function can also give the operators, or a code of [`scalerqec.codes`](codes.md):

```python
from scalerqec import codes
from scalerqec.logicalq import Surface

print(Surface)
print(Surface(3).program)

@code("⟦n², 1, n⟧")
def Planar(n):
    return codes.surface_code(n)

print(Planar(5))
```

```text
Surface (d : ℕ) : ⟦d^2, 1, d⟧
○ proof for every d ≥ 1 recorded (Lean 4.29.1, 2026-12-26), not checked here
⟨IXXIIIIII,
 XXIXXIIII,
 IIIIXXIXX,
 IIIIIIXXI,
 ZIIZIIIII,
 IZZIZZIII,
 IIIZZIZZI,
 IIIIIZIIZ⟩,
X̄ ≔ XIIXIIXII,
Z̄ ≔ ZZZIIIIII
Planar(n = 5) : ⟦25, 1, 5⟧
○ proof recorded (Lean 4.29.1, 2026-12-26), not checked here
```

## Programs between codes

A block of a code is an input like a qubit. The program may use that all its checks are 1. For every block that it returns, it is proved that the checks are 1 again.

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
    code Bits : ⟦3, 1⟧ ≔ ⟨ZZI, IZZ⟩, X̄ ≔ XXX, Z̄ ≔ ZII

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

A recursion over a number, `match n { 0 ⇒ … | n + 1 ⇒ … }`, has one proof for all numbers. So far this works for programs that call themselves in their last step, and that have no block of a code as input.

## The syntax

There are two layers. LogicalQ is the upper one. It is translated to the Clifford layer, which is Stim's language with names for results and with decisions.
`logicalq.lark` in [`scalerqec/logicalq`](../src/scalerqec/logicalq/logicalq.lark) and `clifford.lark` in [`scalerqec/language`](../src/scalerqec/language/clifford.lark) are the complete grammars. Tests compare them with the parsers. This is the shape of LogicalQ:

```text
file    ::=  (code | program)+
code    ::=  "code" name params ":" "⟦" expr "," expr ["," expr] "⟧" "≔" family ["," "X̄" "≔" family "," "Z̄" "≔" family]
family  ::=  expr  |  "⟨" expr ["|" range, …] "," … "⟩"
program ::=  "def" name params ":" results ["⊨" flow "," …] "≔" step ";" …
params  ::=  ("(" name … ":" type "," … ")")*
results ::=  "(" name … ":" type "," … ")"  |  type "⊗" …
type    ::=  ("𝒬" | "𝔹" | "ℕ" | name ["(" expr "," … ")"]) ["^" expr]
flow    ::=  expr "↦" expr
step    ::=  name "," … "←" ("|0⟩" | "|1⟩" | "|+⟩" | "|−⟩" | expr)
          |  expr                                               a gate H(a), a correction X(b)^m, or a program
          |  "if" expr "{" steps "}" ["else" ("{" steps "}" | "if" …)]
          |  "for" range "{" steps "}"
          |  "match" name "{" "0" "⇒" steps "|" name "+ 1" "⇒" steps "}"
          |  "return" name "," …  |  "abort"  |  "skip"
range   ::=  name "∈" "{" expr ".." expr "}" ["with" expr]
expr    ::=  numbers with + − · / %, comparisons = ≠ ≤, bits with ∧ ∨ ⊕ ¬, Pauli operators with ·, powers with ^,
             "∏" range "," expr, and "M(" expr ")", which measures a Pauli operator
```

| Sign | Keyboard | Sign | Keyboard | Sign | Keyboard |
|---|---|---|---|---|---|
| ↦ | `\|->` | 𝒬 | `Qubit` | ∧ | `and` |
| ⊨ | `\|=` | 𝔹 | `Bit` | ∨ | `or` |
| ≔ | `:=` | ℕ | `Nat` | ¬ | `not` |
| ← | `<-` | X̄, Ȳ, Z̄ | `Xbar`, `Ybar`, `Zbar` | ⊕ | `xor` |
| ⇒ | `=>` | ⟨ ⟩ | `< >` | ∏ | `prod` |
| ⊗ | `(*)` | ⟦ ⟧ | `[[ ]]` | ∈ | `in` |
| · | `*` | \|0⟩ | `\|0>` | ≤ | `<=` |
| − | `-` | \|−⟩ | `\|minus>` | ≠ | `!=` |

## What is proved, and what you have to trust

Proved in Lean, from its three standard axioms, in [`verified/prob/LogicalQ`](../verified/prob/LogicalQ):

- the rules for the six commands of which every program is made, from what these commands do to a state;
- every gate is its usual matrix, up to a phase that nobody can see;
- a program whose lines are all right meets its specification, for every input and every course of events;
- what ⟦n, k, d⟧ says about a code, for every code that is accepted, and for the library at every size.

To be trusted, because it is only tested:

- **Python reads the text.** It translates program, specification and checks to the commands and operators in the text for Lean, and prints them.
- **The text of a circuit.** The circuit that you get is the one in the proof: Lean writes it down, too, and compares every line. What a line such as `x = MPP X0*Z1` means stands in [`Text.lean`](../verified/prob/LogicalQ/Text.lean), one page that people have to read.
  Which qubits and bits of the circuit are the results of the program (`compile().qubits` and `.bits`) comes from Python. The tests run circuits with Stim on random states, and compare every flow.
- "EVERY SHOT IS DISCARDED" and the hints of `review` come from Python.
- A proof is about circuits without noise. The distance is about errors between two perfect rounds of checks, not about faults inside of a circuit. For these, see [`logical_error_rate`](automatic.md).

## With and without Lean

**With Lean.** If you run ScaLERQEC from a checkout, and have called `lake build LogicalQ` in `verified/prob`, Lean checks every new proof on your computer: about 20 seconds each, and once for every text. The status begins with ✓. `proof.check()` asks Lean again, and believes no record.

**Without Lean.** The package has records for the programs on this page and in the [tutorial](../tutorials/basics/15_programs_with_proofs.ipynb), for Surface(d) and XZZX(d) up to d = 9, and for Iceberg(m) up to m = 5. Your own folder of proofs can have more: `~/.scalerqec/proofs`, or the folder that `SCALERQEC_PROOFS` names. Copy it from a computer with Lean.
For all other texts the proof is written down, but nobody has checked it, so the program does not compile without `unproved=True`.
