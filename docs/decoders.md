# Decoders that say what they promise

A decoder of ScaLERQEC says what it promises, and its program carries the invariants that prove the promises with the rules of Hoare logic.
[Lean 4](https://lean-lang.org) checks this proof for every graph and every syndrome, and a proved compiler turns the program into the machine code
that runs. You write all of it as one Python function:

```python
import stim
from scalerqec import logical_error_rate
from scalerqec.logicalq import *

def G(g):                                                    # which code this is
    return (
        g.edges == g.detectors + 1
        and all(g.near[d] == {d, d + 1} for d in range(g.detectors))  # compares qubits d, d + 1
        and all(g.flips[e] == (e == 0) for e in range(g.edges))       # the readout is qubit 0
    )

@decoder
def Majority(g: Graph, s: Syndrome, T: Errors):              # T[i] is 1 if qubit i has flipped
    requires(s == boundary(T), 2 * size(T) < g.edges, G(g))
    ensures(total, answer == L(T))
    x = 0
    w = 0
    for d in range(g.detectors):
        invariant(x == T[0] ^ T[d])                          # whether qubit d differs from qubit 0
        invariant(w == sum(T[0] ^ T[i] for i in range(1, d + 1)))     # how many of 1 to d do
        x ^= s[d]
        w += x
    return w > g.detectors - w                               # most do: qubit 0 has flipped

three = stim.Circuit("""
X_ERROR(0.1) 0 1 2
MZZ 0 1 1 2
DETECTOR rec[-2]
DETECTOR rec[-1]
M 0
OBSERVABLE_INCLUDE(0) rec[-1]
""")
print(logical_error_rate(three, decoder=Majority))           # 0.028, which is 3p² − 2p³
```

The function is read, not called. `print(Majority)` shows the text that Lean checks:

```text
decoder Majority (g : Graph, s : Syndrome)
    ⊨ total,
      ∀ T, 2·|T| < g.edges ∧ G(g): { s = ∂T } ↦ { c = L(T) }
    where G(g) ≔ g.edges = g.detectors + 1
               ∧ (∀ d < g.detectors, g.near[d] = {d, d + 1})
               ∧ ∀ e < g.edges, g.flips[e] = (e = 0) ≔ {
  x ← 0 ; w ← 0 ;
  for d < g.detectors
      invariant x = T[0] ⊕ T[d]
      invariant w = Σ 1 ≤ i < d + 1, T[0] ⊕ T[i] {
    x ← x ⊕ s[d] ; w ← w + x
  } ;
  return w > g.detectors − w
}
```

`c` is what the program returns, `∂T` is the syndrome of a set `T` of errors, and `L(T)` says whether `T` flips the logical operator. So the
promise reads: for every number of qubits, whenever errors on less than half of them have happened, `Majority` returns what they flip.
`print(Majority.proof)` shows why, line by line. In front of a command stands what is known before it, so the invariants stand there with 0,
`d + 1` and `g.detectors` in the place of `d`:

```text
s = ∂T  ∀ v < g.detectors, s[v] = ⊕ e ∈ g.near[v], T[e]
|T|     Σ e < g.edges, T[e]
L(T)    ⊕ e < g.edges, T[e]·g.flips[e]
c       w > g.detectors − w

1    { s = ∂T }
         x ← 0 ; w ← 0                by H-assign and H-weaken
2    { s = ∂T ∧ x = T[0] ⊕ T[0] ∧ w = 0 }
         for d < g.detectors          by H-for, line 2.1
2.1    { s = ∂T ∧ d < g.detectors ∧ x = T[0] ⊕ T[d] ∧ w = Σ 1 ≤ i < d + 1, T[0] ⊕ T[i] }
           x ← x ⊕ s[d] ; w ← w + x   by H-assign and H-weaken
       { s = ∂T ∧ x = T[0] ⊕ T[d + 1] ∧ w = Σ 1 ≤ i < d + 2, T[0] ⊕ T[i] }
     { s = ∂T ∧ x = T[0] ⊕ T[g.detectors] ∧ w = Σ 1 ≤ i < g.detectors + 1, T[0] ⊕ T[i] }
∴  { s = ∂T ∧ 2·|T| < g.edges ∧ G(g) } Majority { c = L(T) }   by H-seq, lines 1 to 2, and H-weaken
2·|T| < g.edges and G(g) hold at every line: they say nothing about a variable of the program.
Each loop has one more invariant: enough turns are left for the rest of the program. So c ≠ ⊥.
```

At the end, `w` is the number of qubits that differ from qubit 0. If qubit 0 has not flipped, these are the `|T|` qubits that have, less than half
of all. If it has, they are the others, more than half.

**One changed line, and Lean refuses the proof.** `w += s[d]` counts the detectors that fired. Without a proof no function takes this decoder,
and [if you insist](#without-a-proof), the first circuit shows a set `T` for which the promise is false:

```text
PromiseBroken: Majority promises ∀ T, 2·|T| < g.edges ∧ G(g): { s = ∂T } ↦ { c = L(T) }, but for the set T of the edges with the
detectors {D0}, with s = {D0}, it returns c = 0, and L(T) = 1 (as bits)
```

Lean also refuses `2 * w > g.detectors`, which looks the same: numbers have 32 bits, and `2 * w` is too large for them from more than 2³¹ qubits on.

`diagram(Majority)` draws a decoder with its promise and its invariants: [union-find](https://yezhuoyang.github.io/ScaLERQEC/diagrams/unionfind.html), [all decoders](https://yezhuoyang.github.io/ScaLERQEC/diagrams/).

## A decoder of your own

`g` is the graph of the errors of a circuit, with one edge for each error, and `s` is the syndrome. What the function returns is `c`, with one bit
for each observable.

| Line | What it says |
| --- | --- |
| `requires(s == boundary(T), φ)` | for which sets `T` of errors something is promised |
| `ensures(total, answer == L(T))` | what is promised |
| `invariant(…)` | what is true before a loop and after each turn. A loop needs one if it changes what the promise speaks of |
| `x = ghost(bits(g.edges))` | a variable for the proof only. No code is made for it |
| `require(…)` | if this is false, the program ends without an answer |
| `g.near[d]`, `g.ends[e]` | the edges at detector `d`, and the detectors of edge `e` |
| `g.flips[e]`, `g.weight[e]` | the observables that edge `e` flips, and its weight |

With `g: Graph2` an edge has at most two detectors, as for matching. A text such as `print(Majority)` shows is a decoder, too: `decoder(text)`.

These promises have proof rules:

| Promise | In words | How it is known |
| --- | --- | --- |
| `∀ T, φ: { s = ∂T } ↦ { c = L(T) }` | If just the errors `T` have happened, and `φ` is true for them, the program returns what they flip. | proved with invariants that speak of `T`. Otherwise it is only tried, once for each circuit |
| `{ any s } ↦ { c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) }` | What the program returns is what some set `C` with this syndrome flips. | proved with invariants. Otherwise it is checked in every shot |
| `total` | For every syndrome the program ends. | proved for every program |
| `steps ≤ n` | It ends after at most `n` instructions. | proved for every program |

"Proved" means derived with the rules of Hoare logic on the program, for every graph, or, for `total` and `steps`, a theorem about every program. What was only run is
*checked*. `print(Majority.review)` says for each promise which of these it is, and what is left open.

Longer examples are in the reference: [a table for the five-qubit code](decoders_reference.md#a-table-for-the-five-qubit-code), and
[a greedy decoder for every graph](decoders_reference.md#a-greedy-decoder-for-every-graph). There is also [the whole language](decoders_reference.md#the-language).

## Run it

Every function with a `decoder=` takes your decoder and those of the package:

```python
from scalerqec import SD6NoiseModel, decoders

circuit = SD6NoiseModel(0.003).apply(stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=3))
ours = decoders.matching()
print(ours)               # the whole text: what it promises, the program, and how the promises are known
print(ours.spec)          # what it promises
print(ours.review)        # the promises in words, how each one is known, and what is left open
print(ours.proof)         # the same as a list, with the names of the theorems
print(ours.compiled)      # the machine code
print(ours.check())       # asks Lean now
print(logical_error_rate(circuit, decoder=ours))
```

Two things help while you write one. `Majority.run_in_python(g, s)` runs the function itself, with your `print` lines and with a debugger. And if a program gives no answer for
some shots, these are counted as logical errors, and each result says how many there were.

### Without a proof

`Majority` runs on every computer, because the package has a record that Lean has checked just this program. If you change one line of it, there
is no record. Then Lean is asked when the decoder is used for the first time, and the answer is kept on your computer. If Lean is not there or
finds no proof for it, `logical_error_rate` and all other functions raise `Unproved`:

```text
Majority: NOT PROVED. Lean has not checked that the machine code is this program, nor any of its promises: the proof is written
down, but there is no Lean here to check it ('scalerqec lean' says how to get it), and there is no record that it was checked.
To use it in spite of this, write decoder=Majority.compile(unproved=True): then every result says so
```

There are two ways from here. One is [Lean](decoders_reference.md#checking-the-proofs-yourself). For `total` and `steps` you need no proof of your own. The other
is for the time while you still work on the decoder:

```py
print(logical_error_rate(circuit, decoder=Majority.compile(unproved=True)))
```

This is the same decoder, and Lean is not asked. Each result says that nobody has checked it, in `warnings` and when you print it. With
`unproved=True` in `logical_error_rate`, `compare`, `sweep` and the others, it is also so for programs and noise models without a proof.

## The decoders of the package

| Function | What it does | What it promises | Instructions |
| --- | --- | --- | --- |
| `matching()` | minimum-weight matching, the same as `decoder="matching"` | `total`, and no set with this syndrome weighs less than `C` | 208 |
| `two_passes()` | matching in two passes, for errors that both kinds of checks see | `total`, and this is so in each pass, for its weights | 482 |
| `search()` | the fewest errors, for errors that flip any number of detectors | the same as `matching()` | 476 |
| `bp_osd()` | belief propagation with ordered statistics, the decoder `"bposd"`, and its variants (`osd="osd_cs"`, `"osd_e"`, `"osd_0"`, or `None` for belief propagation alone) | `total` | 3,792 |
| `blossom()` | minimum-weight matching, all of it in [one program](decoders_reference.md#matching-as-one-program) | `total`, `lightest`, there is an answer if at most 64 detectors fired, or [up to 1024](decoders_reference.md#matching-as-one-program) with `most`, and `c = L(T)` for errors below half of the distance | 1,984 |
| `union_find()` | clusters that grow, with weights | `total`, `steps ≤ 300·(g.edges + g.detectors + 10)²`, there is a set `C`, and [`c = L(T)` for all errors below half of the distance](decoders_reference.md#errors-below-half-of-the-distance) | 800 |
| `elimination()` | ordered statistics decoding of order 0, the last part of BP+OSD, with the edges in the order of their weights | `total`, `lowest`, and there is an answer | 646 |
| `one_turn()` | BP+OSD with one turn of belief propagation, for errors that are equally likely | `total`, there is an answer, and `c = L(T)` for every single error, if no two errors flip the same detectors | 713 |
| `one_turn_sweep()` | the same, and a sweep: ordered statistics decoding of order 1 | `total`, there is an answer, and `\|C\| ≤ \|T\|` if at most one error of `T` is outside of the basis. For up to three errors this is so in many LDPC codes: [they come first](decoders_reference.md#six-decoders-with-a-proof-on-the-whole-program) | 966 |
| `fewest(errors=4, near=8)` | a search for the fewest errors, up to as many as you say, for errors that flip any number of detectors | `total`, `C` is the first of the sets with this syndrome and the fewest errors, and there is an answer for up to `errors` errors, if no detector sees more than `near` | 525 |
| `lightest()` | the lightest set of errors, from a table for all syndromes. For small codes | `total`, `lightest`, there is an answer, and `c = L(T)` for all errors below half of the distance | 310 |
| `likeliest()` | the most likely answer, from a table of probabilities. For small codes | `total`, `likeliest(g.edges)`, and there is an answer | 345 |

In `matching()`, `two_passes()` and `search()` a fast search proposes a set of errors, and the proved program checks it. It returns what the set flips, or
nothing: [how this works, and how fast it is](decoders_reference.md#a-program-that-checks-each-answer). A decoder that was written elsewhere can have promises, too, and these are
checked in every shot: [decoders from outside](decoders_reference.md#decoders-from-outside).

## In a statement about the error rate

A promise says nothing about how often `c ≠ L(T)` happens: this depends on the noise, too. But it turns the question about the decoder into one about the noise. For
`Majority` on three qubits, `2·|T| < 3` is enough for `c = L(T)`. So `c ≠ L(T)` only if two or three qubits have flipped:

```text
ℙ[ c ≠ L(T) ] ≤ ℙ[ |T| ≥ 2 ] = 3·p²·(1 − p) + p³
```

For these three qubits both sides are equal, because `Majority` returns the same for `T` and for the qubits that are not in `T`, and only one of the two sets flips the logical
operator.

## What you have to trust

What a program and a promise mean is written in Lean, for people to read. Lean checks the rest, down to the machine code. Three things are tested, and not proved: that the text says the
same as your function, that the graph in the memory is the one of the circuit, and the C++ code that executes the instructions.
[Check the proofs yourself](decoders_reference.md#checking-the-proofs-yourself).
