<p align="center">
  <img src="Figures/logo.png" alt="ScaLERQEC" width="480"/>
</p>
<h2 align="center">Scalable, faster, and reliable testing of quantum error correction circuits</h2>
<h3 align="center"><a href="#what-is-verified"><img src="Figures/verified.svg" alt="✅" width="44" align="middle"/></a>&nbsp; Verifiably correct: programs with proofs, from the code to the logical error rate</h3>
<p align="center">
  <a href="https://pypi.org/project/scalerqec/"><img src="https://img.shields.io/pypi/v/scalerqec" alt="PyPI"></a>
  <a href="https://pypi.org/project/scalerqec/"><img src="https://img.shields.io/pypi/pyversions/scalerqec" alt="Python versions"></a>
  <a href="https://github.com/yezhuoyang/ScaLERQEC/actions/workflows/pr-validation.yml"><img src="https://github.com/yezhuoyang/ScaLERQEC/actions/workflows/pr-validation.yml/badge.svg?branch=main" alt="Tests"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT license"></a>
  <a href="https://doi.org/10.22331/q-2026-12-09-2292"><img src="https://img.shields.io/badge/paper-Quantum%2010%2C%202292-53257F" alt="Paper in Quantum"></a>
  <a href="https://colab.research.google.com/github/yezhuoyang/ScaLERQEC/blob/main/tutorials/basics/02_one_call.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a>
</p>
<p align="center">
  <a href="#install">Install</a> ·
  <a href="#every-program-is-a-picture">Programs as pictures</a> ·
  <a href="#programs-with-proofs">Programs with proofs</a> ·
  <a href="#start-in-30-seconds">Start</a> ·
  <a href="#what-is-verified">What is verified</a> ·
  <a href="#ai-native-ask-your-own-agent">For AI agents</a> ·
  <a href="tutorials/README.md">Tutorials</a> ·
  <a href="https://yezhuoyang.github.io/ScaLERQEC/">Documentation</a> ·
  <a href="docs/reproductions.md">Published results</a> ·
  <a href="https://github.com/yezhuoyang/ScaLERQEC/discussions">Discussions</a>
</p>

---

How often does your circuit fail? Write the code, the circuit, the noise and the decoder as Python functions that say what they promise. Lean proves the promises, and from them the logical error rate.
Both ends of a rate are proved even at 10<sup>-25</sup>. Where no proof reaches yet, ScaLERQEC measures, down to 10<sup>-17</sup>.

```bash
pip install scalerqec
```

## Every program is a picture

Codes, circuits, noise models and decoders are programs, and `diagram(x)` draws each of them. This one stores a bit in three qubits. A star is an error with probability p, two checks are measured, and a decoder decides. The green check mark is the logical error rate that Lean has proved:

<p align="center"><a href="https://yezhuoyang.github.io/ScaLERQEC/diagrams/theorem.html">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/diagram_theorem-dark.svg">
    <img src="docs/images/diagram_theorem-light.svg" alt="A circuit with three qubits. In front of it stands what holds at the beginning. Three stars are errors with probability p, two checks ZZ are measured, and the box Majority reads the results and gives c. Behind it, with a green check mark: at the end, proved by Lean, the probability of the event is 3p² − 2p³" width="720">
  </picture>
</a></p>

**Inside the decoder.** `Majority` goes along the checks with a loop. You see what stays true in every turn, and what it promises at the end. Here T are the errors, s is what the checks see of them, and L(T) says whether they flip the logical value:

<p align="center"><a href="https://yezhuoyang.github.io/ScaLERQEC/diagrams/theorem.html">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/diagram_decoder-dark.svg">
    <img src="docs/images/diagram_decoder-light.svg" alt="The decoder Majority as a circuit of its variables s, x, w and c: a box for the loop, with an exclusive or and a sum in it, and the comparison at the end. With green check marks: what holds in every turn of the loop, and the answer c = L(T) at the end" width="640">
  </picture>
</a></p>

**Watch a decoder at work.** Click on errors, and `diagram(decoders.union_find())` runs its program step after step: which line, which numbers, and what grows on the graph:

<p align="center">
  <img src="docs/images/watch_decoder.gif" alt="The union-find decoder at work on a surface code with distance 5. Three errors are clicked, and four detectors fire. The program runs step after step: orange edges grow around these detectors, rings show the clusters, and at the end green edges explain the errors" width="820">
</p>
<p align="center"><sub><a href="https://yezhuoyang.github.io/ScaLERQEC/diagrams/unionfind.html">Try it in the browser</a></sub></p>

The pictures answer when you move the mouse over them, also in a notebook. [More of them: codes, leakage, circuits with `if`, lattice surgery](#look-at-any-program-code-noise-model-or-decoder) · [The gallery](https://yezhuoyang.github.io/ScaLERQEC/diagrams/) · [How to draw your own](docs/diagrams.md)

## Programs with proofs

The example in the first picture is one that you can check on paper: three qubits store one bit as 000 or 111, each qubit flips with probability p, and a majority vote decides. The vote gives the other bit if two or three qubits have flipped, so with probability 3p²(1 − p) + p³ = 3p² − 2p³. Here is the same as a theorem:

```python
from scalerqec.logicalq import *


@code
def Rep3():
    ensures(parameters(3, 1, 1), X̄ == X[0] * X[1] * X[2], Z̄ == Z[0])
    return Z[0] * Z[1], Z[1] * Z[2]


@program
def Wait(q: Rep3):
    d = bits(2)
    for i in range(2):
        d[i] = measure(S[i](q))
    ensures(X̄(q) >> X̄(q), Z̄(q) >> Z̄(q), all(1 >> (-1) ** d[i] for i in range(2)))
    return q, d


@noise
def Flip(p: ℝ):
    requires(p <= 1 / 2)
    ensures(independent, local, Pauli, at.round == p)
    return {at.round: {X: p}, joint: nothing}


def G(g):  # a chain: check d compares the qubits d and d + 1
    return (
        g.edges == g.detectors + 1
        and all(g.near[d] == {d, d + 1} for d in range(g.detectors))
        and all(g.flips[e] == (e == 0) for e in range(g.edges))
    )


@decoder
def Majority(g: Graph, s: Syndrome, T: Errors):
    requires(s == boundary(T), 2 * size(T) < g.edges, G(g))
    ensures(total, answer == L(T))
    x = 0
    w = 0
    for d in range(g.detectors):
        invariant(x == T[0] ^ T[d])
        invariant(w == sum(T[0] ^ T[i] for i in range(1, d + 1)))
        x ^= s[d]
        w += x
    return w > g.detectors - w


@theorem
def Rep3Memory(p: ℝ, x: 𝔹, q: Rep3):
    requires(p <= 1 / 2, Z̄(q) == (-1) ** x)
    with Flip(p):
        q, d = Wait(q)
    c = Majority(d)
    ensures(ℙ(Z̄(q) != (-1) ** (x ^ c)) == 3 * p**2 - 2 * p**3)
```

**From the code to the picture.** `Rep3Memory.diagram()` in a notebook. Move the mouse over a part to see what belongs to it, or click on an error:

<p align="center">
  <img src="docs/images/diagram.gif" alt="A notebook: the diagram of the theorem appears. The mouse is on the logical operator, and its qubit lights up on the code. A click on the star of the first qubit makes an error: d is 10, Majority says c = 1, and the event does not happen. A second click on the next star: d is 01, Majority says c = 0, and the event happens. At last a click on the box Majority shows the program of the decoder with its invariants" width="860"/>
</p>
<p align="center"><sub>One flipped qubit is repaired, two are not. Recorded in JupyterLab: the cell took 2 s, and only this waiting is cut short. <a href="https://yezhuoyang.github.io/ScaLERQEC/diagrams/theorem.html">Try it in the browser</a></sub></p>

`requires` is what holds before, the function is the program, and `ensures` is what holds after it. This is a Hoare triple, on every layer. `print(Rep3Memory.proof)` shows the derivation:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/layer_theorem-dark.png">
    <img src="docs/images/layer_theorem-light.png" alt="The theorem Rep3Memory in mathematical notation: if p is at most 1/2 and Z̄ has the sign (−1)^x before, then after Wait, Flip and Majority the probability that Z̄ is not (−1)^(x ⊕ c) is 3p² − 2p³. Below it the derivation in six lines, each with its rule: H-flow, H-decoder, a line by the kernel, H-weaken, H-sum, H-promise, and Born's rule" width="860">
  </picture>
</p>

* **The proof uses what the decoder promises, not how it works** (line 2). With another decoder that promises the same, it stays as it is.
* **The sign changes exactly if two or three qubits flip** (line 4). The other qubits together have the same syndrome, and Majority answers for them.
* **No decoder that reads d has a lower rate.** `print(Rep3Memory.proof.every_decoder)` shows this proof: both sets get the same answer, and it fits only one of them.
* **Counting agrees.** `logical_error_rate(Rep3Memory, p=0.1)` samples the event in ℙ: 0.028, with a 95 % interval from 0.026 to 0.031. The theorem says 0.028.

**The decoder has a proof of its own**, about its program, for every number of qubits:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/layer_decoder-dark.png">
    <img src="docs/images/layer_decoder-light.png" alt="The decoder Majority as mathematical text, and its derivation: a triple before and after each command, with the rules H-assign, H-for and H-weaken, and the invariants of the loop" width="860">
  </picture>
</p>

<details><summary>The proofs of the code, the circuit and the noise</summary>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/layer_code-dark.png">
    <img src="docs/images/layer_code-light.png" alt="The code Rep3 with its parameters 3, 1, 1 and its proof" width="860">
  </picture>
</p>
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/layer_program-dark.png">
    <img src="docs/images/layer_program-light.png" alt="The circuit Wait, which measures both checks, and its proof" width="860">
  </picture>
</p>
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/layer_noise-dark.png">
    <img src="docs/images/layer_noise-light.png" alt="The noise Flip, which flips each qubit with probability p, and its proof" width="860">
  </picture>
</p>
</details>

**A claim that does not hold is refuted**, with exact numbers. 3p² is close, but it is not the rate:

<p align="center">
  <img src="docs/images/rep3.gif" alt="A notebook: the code, the circuit, the noise and the decoder are typed as Python functions. A theorem claims the logical error rate 3p². The answer is REFUTED: for p = 1/100 it is 0.000298, and not 0.0003. With 3p² − 2p³ the proof appears, line by line, with the rule of each step" width="860"/>
</p>
<p align="center"><sub>Recorded in JupyterLab. Only the waiting is cut short: the first cell took 2 s, the others 1 s each. Lean has checked this proof, and the package has the record. If you have Lean, it is checked again on your computer.</sub></p>

**The same for surface codes.** Lean has checked both ends: L for every decoder that reads the Z checks, and U for [`blossom`](docs/decoders_reference.md#matching-as-one-program), a matching decoder with a proof:

<!-- rates: SD6 short -->
| d | L ≤ ℙ[E] | ℙ[E] ≤ U | U / L |
| --- | --- | --- | --- |
| 3 | 1.029e-3 | 1.305e-3 | 1.27 |
| 5 | 1.430e-4 | 2.377e-4 | 1.66 |
| 7 | 1.556e-5 | 3.514e-5 | 2.26 |
<!-- end -->

One block of the rotated surface code with input |0̄⟩, d rounds, `SD6(1/1000)`, and all data qubits measured in Z. E is c = ⊥ ∨ (⊕ i ∈ Z̄, m[i]) ⊕ c ≠ 0, where c is the answer of the decoder, and ⊥ if it has none. [What exactly is proved, lattice surgery, and other noise](docs/certify.md)

| You write | It can promise | In the library |
|---|---|---|
| [a code](docs/language.md#codes) | ⟦n, k, d⟧, its logical operators, the weight of its checks | surface, XZZX, toric and planar codes, for every size |
| [a program](docs/language.md) | what happens to every Pauli operator | rounds of checks and whole memories |
| [a noise model](docs/noise.md) | how large every probability is, and what is independent | SD6, SI1000 and the others |
| [a decoder](docs/decoders.md) | it always stops; its correction explains the syndrome; no other one weighs less | BP+OSD: the first; union-find: two; matching: all three |

[From paper to proof, and how to do it for your own case](docs/one_example.md)

## Rates that are too small to count

```python
from scalerqec.certify import surface_memory

low, high = surface_memory(11).at(1e-6, rounds=11)  # 2.35e-25 and 4.99e-25: both are proved, and you have them at once
```

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/surface_memory-dark.svg">
    <img src="docs/images/surface_memory-light.svg" alt="Logical error rate of the rotated surface code against p, for the distances 3 to 11 with d rounds: a narrow band between two proved ends for every p up to 1/1000, down to 10^-19 at p = 10^-5, and samples inside the bands" width="760">
  </picture>
</p>

**Which distance do I need?** `distance_for(1e-12, p=1e-4)` says that d = 11 is enough, and that 9 is not. Both are proved. With `noise=SI1000NoiseModel` it is 17. [How](docs/certify.md#which-distance-is-enough)

One theorem for each distance, about every p up to 1/1000 and 1 to 100000 rounds. Both ends are about the same decoder, a program with a proof. The samples are not a part of it: they are there to compare.
[The theorems](docs/certify.md#one-theorem-for-every-p)

**All layers in one theorem**: `memory_curve(d)` says it for d = 3, 5, 7, 9 and 11 about the program in LogicalQ, with its code, its noise and its decoder, for every number of rounds. [What it says](docs/claims.md#the-error-rate-of-a-memory)

**Your own round and noise**: `memory_rate(Memory(3, 3), SD6, p="1/1000")` finds both ends, 0.001517578 and 0.001517718, and writes the file for Lean. [How](docs/claims.md#the-error-rate-of-a-memory)

## Rates that are measured

Most circuits are too large for a proof today. For them there is the fast part of ScaLERQEC: it looks for the failures instead of waiting for them, and a second method checks the result.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/against_sinter-dark.svg">
    <img src="docs/images/against_sinter-light.svg" alt="Time to a 5 % error against the logical error rate, for surface codes from d = 3 to d = 31. Stim and sinter would count failures for 59 million years for the largest code; ScaLERQEC takes less than five minutes for each." width="860">
  </picture>
</p>
<p align="center"><sub>Surface codes with d rounds, p = 0.001, four processes on a desktop computer. The time of Stim + sinter is calculated from their measured speed. <a href="benchmark/against_sinter.py">Script</a></sub></p>

## Why ScaLERQEC

* **Programs with proofs.** Codes, circuits, noise, decoders, and theorems about all of them together. Without a proof a program does not run, unless you ask for it. [See it](#programs-with-proofs)
* **Verifiably correct.** The way from quantum mechanics to the C code that draws the shots is proved, too. [What is verified, and what is not](#what-is-verified)
* **One call.** `logical_error_rate(circuit)` takes any [Stim](https://github.com/quantumlib/Stim) circuit with any noise, chooses the decoder and the method, gives an error bar, and checks itself.
* **Very small rates.** Six methods that work differently, from plain counting to following failures from strong to weak noise, and exact sums for small circuits. `cross_check` tests them against each other.
* **Not only surface codes.** Bicycle, product, color and Floquet codes, codes of your own, a fast BP+OSD decoder, or the decoder that you bring. SD6, SI1000, EM3 or noise from your own rules, leakage and T gates.
* **Logical operations, too.** Lattice surgery, transversal gates, magic state factories and cultivation are a few lines of Python, and every circuit is checked: it must do what the program says.
* **Feedback in the loop.** Circuits that decide with `if` and `while` on their own results: again until a check passes, more checks after a flag, or a gate that the decoder asks for in the middle of the circuit.
* **It tells you why.** Which noise matters, where on the chip, which patterns of faults, and what better hardware would give: as text, as JSON, and as an interactive page.
* **Fast.** On one core the sampler is 5 to 43 times faster than Stim built with AVX2 (median 16 over 35 circuits). With the same decoder, counting failures is 1.9 to 3.1 times faster than with Stim and sinter.
* **AI native.** Ask in plain words, right in your Jupyter notebook: your own Claude Code or Codex programs the cells, runs them, and explains what came out. [See how](#ai-native-ask-your-own-agent)

## What is verified

A logical error rate of 10<sup>-12</sup> cannot be checked by looking at it. So the part on which every result rests is proved in [Lean 4](https://lean-lang.org), which checks that every step
of a proof follows from the axioms of mathematics.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/verified-dark.svg">
    <img src="docs/images/verified-light.svg" alt="Proved in Lean 4: what a code, a circuit, a noise model and a decoder promise, and from these promises the logical error rate, for small codes and for the surface codes in the table. Also proved: the way from Born's rule to the C code of the sampler. Tested, not proved: decoders from outside, the error rates of large circuits, the C++ and Python around the inner loops, and the random numbers." width="860">
  </picture>
</p>

**The main theorem.** Whatever you calculate from the shots of a run, every result has the probability that quantum mechanics predicts for the noisy circuit, up to the rounding error of the
tables (1.2 · 10<sup>-10</sup> for 1024 shots of the surface code with d = 5) and what your calculation can notice of the random number generator.

| Verified | What it means for you |
|---|---|
| ✅ What every error flips | A proved checker compares the compiled circuit with quantum mechanics: matrices, projections and Born's rule. Run it on your own circuit: `python verified/tools/certify.py my.stim` |
| ✅ The rates of the noise | Every noise channel is the same as the random faults that the sampler draws for it. |
| ✅ The shots | They have the law of the noise model, for short and for long circuits. The error is known and tiny. |
| ✅ The C code of the inner loops | Lean prints it. It stays inside its arrays, comes to an end, and computes what the theorems need. |
| ✅ The formulas for rare events | Stratified sampling, importance sampling and the ladder are unbiased, for every noise model and every decoder. |
| ✅ The sums for post-selection | They give the share of the kept shots and their logical error rate as quantum mechanics predicts them. |
| ✅ Logical error rates | For [these cases](docs/certify.md): a theorem about the code, the circuit, the noise and the decoder together. |
| ✅ Codes, logical operations, noise models | What you write after `⊨` holds for the program that runs. The status says whether Lean has checked it, and for which sizes. |
| ✅ Our own decoders | What each one promises, for every graph that it takes, down to the machine code. Each answer of `decoders.matching()` is a lightest correction. |

**Tested, not proved:** PyMatching and all other decoders from outside; the logical error rates of all other circuits; the C++ and Python around the inner loops; the C compiler; the random number generator; the rules for leakage and
T gates. For these there are more than 14,000 tests and 1,825 published results. [All theorems, and what each of them assumes](verified/README.md)

## Install

```bash
pip install scalerqec
```

Python 3.10 to 3.14 on Linux, macOS and Windows; no compiler is needed. [More about systems, extras and building from source](docs/installation.md)

## Start in 30 seconds

```python
import stim
from scalerqec import SI1000NoiseModel, logical_error_rate

circuit = stim.Circuit.generated("surface_code:rotated_memory_z", distance=5, rounds=5)
print(logical_error_rate(circuit, noise=SI1000NoiseModel(1e-4)))
```

```text
LER = 5.266e-07, 95 % interval [5.17e-07, 5.41e-07]
  event: L ≠ c: the observable L0 is not what the decoder answers, c
  method: min_weight. Plain Monte Carlo would need about 2e+10 shots for this accuracy, 29 minutes here; min_weight took 0.9 s.
  check: Monte Carlo gives 2.07e-07 [2.5e-08, 7.5e-07] and min_weight 5.27e-07 (z = 1.4)
  check: the ladder gives 5.51e-07 [4.5e-07, 6.9e-07] and min_weight 5.27e-07 (z = -0.4)
  check: at 13.1 times the noise, Monte Carlo gives 0.00128 [0.0011, 0.0015] and the ladder 0.00118 (z = -0.8)
  noise: SI1000NoiseModel, p = 0.0001; decoder: PyMatching; 3 s
```

<p align="center">
  <img src="docs/images/one_call.gif" alt="A notebook: a few lines of Python are typed and run, and print the logical error rate of a surface code with distance 5, then with distance 17, with intervals and checks" width="860"/>
</p>
<p align="center"><sub>Recorded in JupyterLab. Only the waiting is cut short: the two cells took 5 s and 20 s.</sub></p>

If plain counting is good enough in the time that you give, it is used, because it assumes nothing. Otherwise a short pilot run decides which method is best for your circuit.
[How the choice works, and how it was tested](docs/automatic.md)

## What you can do

### Look at any program, code, noise model or decoder

```python
from scalerqec import codes, decoders, diagram, schemes
from scalerqec.logicalq.rounds import SurfaceRound
from scalerqec.logicalq.noises import SI1000

diagram(codes.bicycle_code("[[72,12,6]]"))                   # any code, also your own, with its logical operators
diagram(SurfaceRound(3).memory(3), noise=SI1000(p=0.001))    # an experiment, its code, and the graph that the decoder sees
diagram(schemes.knill())                                     # a way to measure checks, or your Program with logical operations
diagram(decoders.union_find())                               # a decoder at work, also your own
```

<table>
  <tr>
    <td width="50%" valign="top"><a href="https://yezhuoyang.github.io/ScaLERQEC/diagrams/surface.html">A code: what X̄ and Z̄ are</a><br>
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="docs/images/diagram_surface-dark.svg">
        <img src="docs/images/diagram_surface-light.svg" alt="The surface code with nine qubits: its eight checks, the logical operator X̄ on three qubits in a row, and Z̄ on three qubits in a column" width="410">
      </picture>
    </td>
    <td width="50%" valign="top"><a href="https://yezhuoyang.github.io/ScaLERQEC/diagrams/repair.html">A circuit that decides</a><br>
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="docs/images/diagram_repair-dark.svg">
        <img src="docs/images/diagram_repair-light.svg" alt="A circuit with three boxes, if, elif and else if, with an X gate on another qubit in each. The results a and b go into them" width="410">
      </picture>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top"><a href="https://yezhuoyang.github.io/ScaLERQEC/diagrams/leakage.html">Leakage, correlated errors and erasure</a><br>
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="docs/images/diagram_leakage-dark.svg">
        <img src="docs/images/diagram_leakage-light.svg" alt="A circuit with stars for its noise: leakage of single qubits, leakage that moves through a gate, one error on three qubits, and an erasure that is reported" width="410">
      </picture>
    </td>
    <td width="50%" valign="top"><a href="https://yezhuoyang.github.io/ScaLERQEC/diagrams/bicycle.html">A large code on its torus</a><br>
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="docs/images/diagram_bicycle-dark.svg">
        <img src="docs/images/diagram_bicycle-light.svg" alt="The bicycle code with 72 qubits on a torus: an X check, a Z check and logical operators" width="410">
      </picture>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top"><a href="https://yezhuoyang.github.io/ScaLERQEC/diagrams/surgery.html">Lattice surgery: which checks give the outcome</a><br>
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="docs/images/diagram_surgery-dark.svg">
        <img src="docs/images/diagram_surgery-light.svg" alt="Two blocks as thick wires with a joint measurement of Z̄(a) and Z̄(b), and below the two patches, joined by three new qubits. Eight marked checks multiply to Z̄(a)·Z̄(b)" width="410">
      </picture>
    </td>
    <td width="50%" valign="top"><a href="https://yezhuoyang.github.io/ScaLERQEC/diagrams/experiment.html">The graph that a decoder sees</a><br>
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="docs/images/diagram_experiment-dark.svg">
        <img src="docs/images/diagram_experiment-light.svg" alt="The detectors of three rounds of the surface code as points, and an edge for each error. The red ones also flip the logical value" width="410">
      </picture>
    </td>
  </tr>
</table>

A click makes an error, and you see which checks report it and whether it is a logical one. [The gallery](https://yezhuoyang.github.io/ScaLERQEC/diagrams/) has theorems, decoders, noise models, and the codes and circuits of 50 papers.
[How to draw your own](docs/diagrams.md)

### See why a circuit fails

```python
from scalerqec import SD6NoiseModel, codes, diagnose

report = diagnose(codes.surface_code(5).memory(rounds=5), noise=SD6NoiseModel(0.002), seconds=10)
report.save("report.html")      # or print(report), or just `report` in a notebook
```

<p align="center">
  <img src="docs/images/diagnosis.gif" alt="A notebook: diagnose is typed and run, and the page of the report appears. A slider makes the CX gates better, the logical error rate falls at once, and a map shows where failures begin" width="860"/>
</p>
<p align="center"><sub>The report is the last line of the cell, so the page shows itself. The run took 6 s; only the waiting is cut short.</sub></p>

Move a slider to make one kind of noise weaker, and see at once what it would change. `compare({"A": ..., "B": ...})` does the same for two designs, and tests whether the difference can be chance.
[Read the page](docs/diagnosis.md)

### Take a code from the literature, or your own

```python
from scalerqec import CustomNoiseModel, codes, threshold

code = codes.bicycle_code("[[144,12,12]]")                   # also lifted products, color, toric and Floquet codes
noise = CustomNoiseModel(after={"two-qubit gate": "DEPOLARIZE2(0.002)", "reset": "FLIP(0.001)"},
                         before={"measurement": "FLIP(0.005)"}, idle="DEPOLARIZE1(0.0001)")
noisy = noise.apply(code.memory(rounds=12, common_readout=True))

def toric(d, p):
    return codes.toric_code(d).code_capacity(f"X_ERROR({p})", basis="Z")

print(threshold(toric, sizes=(5, 7, 9), ps=(0.05, 0.2), shots=5000))
```

<p align="center">
  <img src="docs/images/threshold.gif" alt="A notebook: the family of toric codes is defined in two lines, threshold is run, and the page with the crossing curves appears" width="860"/>
</p>
<p align="center"><sub>The threshold of the toric code for bit flips, with its curves. The run took 13 s; only the waiting is cut short.</sub></p>

[Families, noise models and thresholds](docs/codes.md)

### Test logical operations

```python
from scalerqec import Program, logical_error_rate

p = Program()
a, b = p.block(codes.surface_code(3)), p.block(codes.surface_code(3))
p.surgery("ZZ", a, b, rounds=3)           # lattice surgery measures the product of two logical operators
p.cx(a, b)                                # a transversal CNOT
p.idle(3)
print(p.flows())                          # what is tested: 'Z_q0*Z_q1 -> 1', the outcome of the surgery, and three more
print(logical_error_rate(p, noise=SD6NoiseModel(0.001), seconds=20).ler)
```

Detectors and observables are found for you. [Logical operations and factories](docs/logical.md) · [Magic state cultivation, with true T gates](docs/cultivation.md) ·
[Flags, Knill, Steane and gadgets of your own, with post-selection](docs/schemes.md)

### Circuits that decide

**With `if` and `while`.** A circuit can use its own results: prepare a state again until its check passes, measure more after a flag, or let a decoder choose the next gate. You write Python's own `if` and `while` in a function
with `@dynamic`. ScaLERQEC follows the paths, and finds rare failures and their causes on all of them, as for every other circuit.

<p align="center">
  <img src="docs/images/dynamic.gif" alt="A notebook: a program with while is typed, which prepares a cat state again until its check passes. It is run and prints a logical error rate of 4.0e-5. Then diagnose is run, and its page shows the source with the lines that matter, and how often each question is answered with yes" width="860"/>
</p>

Stim applies a Pauli gate that depends on a result (`CX rec[-1] 3`), but it cannot repeat or leave out a part of a circuit. Here `c.decode(...)` even asks a decoder in the middle. The same works as text, with `IF` and `WHILE` in
Stim's language, on the command line and for your agent. [Dynamic circuits](docs/dynamic.md)

### AI native: ask your own agent

**In your notebook.** `pip install "scalerqec[notebook]"`, open JupyterLab, and click on **Ask**. Type a wish. Your own Claude Code or Codex writes real cells, runs them in your kernel, reads the results, and
answers in words. Your variables stay, every cell is yours to change, and the next question goes on from there.

<p align="center">
  <img src="docs/images/notebook_agent.gif" alt="A notebook in JupyterLab: Ask opens a bar, and somebody types: does lattice surgery between two distance-3 surface codes fail more often than waiting? Two cells appear and run, a page compares both, and Claude answers: 1.57 times as often, with intervals. The next question, what if the readout were twice as good, is answered in the same way" width="860"/>
</p>
<p align="center"><sub>Recorded in JupyterLab with Claude Code. Only the waiting is cut short: the two answers took 17 s and 20 s.</sub></p>

It is your agent, with your login, and it runs cells with your rights: it asks before a cell that uses the network, starts programs or changes files. Tested with Claude Code; Codex is connected as its documentation says, and not tested yet.
[How it works, and what it may do](docs/notebook_agent.md)

**In the window of your agent.** ScaLERQEC gives it the tools (an MCP server) and the knowledge (a skill with the workflow, the meaning of every number, and the common mistakes):

```bash
pip install "scalerqec[mcp]"
claude mcp add scalerqec -- scalerqec serve        # Claude Code
codex mcp add scalerqec -- scalerqec serve         # Codex
scalerqec skill --install .claude/skills           # the knowledge as a skill; without it, the server hands it out
```

> *Compare a lattice surgery between two surface codes with d = 3 and with d = 5, for SI1000 noise at p = 0.001. Which noise should we improve first?*

ScaLERQEC itself sends nothing anywhere; your agent talks to its own provider, as always. [For AI agents and pipelines](docs/agents.md)

### Work from the shell

```bash
scalerqec diagnose my.stim --html my.html                                     # why does it fail?
scalerqec compare my.stim "decoder=correlated"                                # is this better, or is it chance?
scalerqec sweep "surface_code(d)" --sizes 3,5,7 --p 0.001 --noise SD6 --target 1e-12   # how large must the code be?
```

Every command has `--json`, for scripts and pipelines. [The command line](docs/agents.md#the-command-line)

### Draw the curves of a paper, and see how large the code must be

```python
from scalerqec import SD6NoiseModel, codes, sweep

def memory(d, p):
    return codes.surface_code(d).memory(rounds=d)

curves = sweep(memory, sizes=(3, 5, 7, 9), ps=(5e-4, 1e-3, 2e-3, 4e-3), noise=SD6NoiseModel, target=1e-12, workers=4)
curves.save("curves.html")      # an interactive page; .plot() draws with matplotlib, and .json keeps the numbers
```

<p align="center">
  <img src="docs/images/curves.gif" alt="A notebook: sweep is typed and run for four distances and four strengths of the noise, and the page shows the curves, how fast larger codes get better, and the distance for a rate of 1e-12" width="860"/>
</p>
<p align="center"><sub>Every point gets the method that suits it: exact, counting, or a method for rare events. The run took 58 s; only the waiting is cut short.</sub></p>

[Diagnoses, comparisons and curves](docs/diagnosis.md)

## How far it goes

Memory experiments with d rounds at p = 0.001, one call each, on a desktop computer:

| Code | Noise | Logical error rate | Standard error | Time |
|---|---|---|---|---|
| surface code, d = 17 | SI1000 | 7.3e-9 | 5 % | 18 s, one thread |
| surface code, d = 25 | SI1000 | 2.3e-12 | 5 % | 4.2 minutes, 4 processes |
| surface code, d = 31 | uniform | 2.2e-17 | 4 % | 2.1 minutes, 4 processes |
| bicycle code [[144,12,12]] | uniform | 1.8e-8 | 24 % | 3.5 minutes, 4 processes |
| color code, d = 11 | uniform | 3.4e-6 | 20 % | 3.3 minutes, 4 processes |
| product code [[450,32,8]] | uniform | 7.5e-6 | 21 % | 3.5 minutes, 4 processes |

It is hardest where many patterns of faults fail and the decoder is slow: large qLDPC codes near their threshold get wide error bars in minutes, and need more time for narrow ones.
[More codes, noise and decoders, and what sets the limits](docs/scale.md)

## ScaLERQEC, Stim and sinter

ScaLERQEC stands on [Stim](https://github.com/quantumlib/Stim) and [PyMatching](https://github.com/oscarhiggott/PyMatching): their circuits, error models and decoders go straight in.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-dark.svg">
    <img src="docs/images/speed-light.svg" alt="Shots per second on one core for surface codes from d = 3 to d = 25. Drawing shots: ScaLERQEC is 27 to 65 times faster than Stim from PyPI. Drawing and decoding with the same decoder: 1.9 to 3.1 times faster than Stim and sinter." width="860">
  </picture>
</p>
<p align="center"><sub>The same circuits, the same decoder (PyMatching), one core, p = 0.001, and the same logical error rates within their errors. <a href="docs/speed.md">How it was measured</a> · <a href="benchmark/against_sinter.py">Script</a></sub></p>

| | Stim | sinter | ScaLERQEC |
|---|---|---|---|
| Writes, reads and draws circuits | ● | | reads Stim's |
| Samples detectors | ● | ● | ● 5 to 43 times faster on one core |
| Counts failures with a decoder, on many cores | | ● | ● 1.7 to 3.1 times faster with the same decoder |
| Rates far below what counting can reach | | | ● |
| Checks a number with a second method | | | ● |
| Leakage and T gates | | | ● |
| Circuits that decide with `if` and `while` | Pauli gates that depend on a result | | ● |
| Says why a circuit fails | the shortest error | | ● |
| A few thousand shots of a large circuit | ● is done first | | compiles first, for 2 ms to 0.2 s |
| Years in use | since 2021 | since 2022 | new: please report what surprises you |

[How the speed was measured](docs/speed.md)

## Can I trust the numbers?

Do not take our word for it:

* **Small numbers get a second opinion.** `logical_error_rate` compares with another method and tells you if they disagree, or if there was no time to compare. `rare.cross_check` runs all of them.
* **Published results are a cross-check.** ScaLERQEC measures [1,825 numbers from 50 papers](docs/reproductions.md) again, with the ratio and its error for each curve. A number is **reproduced** only if Lean has checked a proof of both of its ends, and of the code, the program, the noise and the decoder that they are about: so far 258 numbers from fourteen papers. [Every paper has a page with its curves and our points](https://yezhuoyang.github.io/ScaLERQEC/papers/). Not every curve of these papers agrees yet, and the pages say how many do not.
* **The sampler is proved.** One theorem in Lean leads from Born's rule to the C code of the inner loops. [What is verified](#what-is-verified)
* **The tests are independent.** They compare with exact sums, closed forms, Stim and Clifft. More than 14,000 tests cover 98 % of the lines, on three systems.
* **It says when it does not know.** Intervals become wide, and warnings name the reason.

If a number still looks wrong, [tell us](https://github.com/yezhuoyang/ScaLERQEC/issues/new/choose). Wrong numbers come first.

## Learn

| You want to | Read |
|---|---|
| start from zero | [the course](tutorials/README.md): nineteen short notebooks with pictures |
| repeat a paper, or learn how | [twenty notebooks about published results](tutorials/README.md#repeat-published-results) |
| understand a rare-event method | [rare events](docs/rare_events.md), [the S-curve](docs/scurve.md) |
| prove a logical error rate, line by line | [one example](docs/one_example.md), [theorems and claims](docs/claims.md), [proved rates of surface codes](docs/certify.md) |
| claim a number, and have it confirmed or refuted | [claims](docs/claims.md) |
| see a program, a code or a decoder as a picture | [diagrams](docs/diagrams.md) |
| know what works at which size | [large codes and qLDPC codes](docs/scale.md) |
| use measurement results in the circuit, with `if` and `while` | [dynamic circuits](docs/dynamic.md) |
| define codes, noise and circuits | [codes](docs/codes.md), [noise models](docs/noise_models.md) and [how to prove what they promise](docs/noise.md), [StabCode and its intermediate representation](docs/qstabir_noise_and_schemes.md) |
| write a circuit together with a proof that it does what it has to do | [LogicalQ](docs/language.md) |
| simulate leakage or T gates | [leakage and Clifford + T](docs/leakage.md) |
| get P<sub>L</sub>(p) as a polynomial | [general noise](docs/general_noise_usage.md), [exact values for small circuits](docs/toolbox.md) |
| look inside | [how it works](docs/how_it_works.md), [the engine](QEPG/engine/README.md), [the proofs](verified/README.md) |
| find a function | [API reference](https://yezhuoyang.github.io/ScaLERQEC/) |

## Take part

ScaLERQEC wants to become the place where the community measures and compares logical error rates. You can help today:

* **Ask or show something** in the [discussions](https://github.com/yezhuoyang/ScaLERQEC/discussions).
* **Report a number that looks wrong**, a crash, or a sentence that is hard to understand in the [issues](https://github.com/yezhuoyang/ScaLERQEC/issues/new/choose).
* **Add** a code family, a decoder, a noise model, or the results of your paper: [CONTRIBUTING.md](CONTRIBUTING.md) shows how. The [roadmap](docs/roadmap.md) has larger projects.

What changed is in the [changelog](CHANGELOG.md).

## Cite

If ScaLERQEC helps your research, please cite the paper:

```bibtex
@article{Ye2026scalabletestingof,
      title={Scalable testing of quantum error correction},
      author={Ye, John Zhuoyang and Palsberg, Jens},
      journal={{Quantum}},
      volume={10},
      pages={2292},
      month=dec,
      year={2026},
      issn={2521-327X},
      doi={10.22331/q-2026-12-09-2292},
      url={https://doi.org/10.22331/q-2026-12-09-2292},
      eprint={2602.04921},
      archivePrefix={arXiv},
      primaryClass={quant-ph},
}
```

ScaLERQEC is free software under the [MIT license](LICENSE).
