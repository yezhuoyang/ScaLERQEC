---
hide-toc: true
---

# ScaLERQEC

**Scalable, faster, and reliable testing of quantum error correction circuits.** ✅ [Verifiably correct](how_it_works.md#what-is-proved-and-what-is-only-tested): programs with proofs, from the code to the logical error rate.

How often does your circuit fail? Write the code, the circuit, the noise and the decoder as Python functions that say what they promise. Lean proves the promises, and
from them the logical error rate. Both ends of a rate are proved even at 10⁻²⁵. Where no proof reaches yet, ScaLERQEC measures, down to 10⁻¹⁷, and checks the number with a second method.

```bash
pip install scalerqec
```

Three qubits with a majority vote, as in every textbook, but as a theorem:

```py
@theorem
def Rep3Memory(p: ℝ, x: 𝔹, q: Rep3):
    requires(p <= 1 / 2, Z̄(q) == (-1) ** x)
    with Flip(p):
        q, d = Wait(q)
    c = Majority(d)
    ensures(ℙ(Z̄(q) != (-1) ** (x ^ c)) == 3 * p**2 - 2 * p**3)
```

The same as a picture, with the rate that Lean has proved:

[![A circuit with three qubits. Three stars are errors with probability p, two checks ZZ are measured, and the box Majority reads the results and gives c. Behind it, with a green check mark, the proved probability 3p² − 2p³](images/diagram_theorem-light.svg)](https://yezhuoyang.github.io/ScaLERQEC/diagrams/theorem.html)

Every code, circuit, noise model and decoder [is a picture](diagrams.md), and you can [watch a decoder at work](diagrams.md#watch-a-decoder). The proof of this theorem:

![The theorem in mathematical notation, and its derivation in seven lines, each with its rule](images/layer_theorem-light.png)

[The whole example, from paper to proof](one_example.md)

The surface code has a theorem, too: both ends of its logical error rate, for every p up to 1/1000 and every number of rounds up to 100000.

![Logical error rate of the rotated surface code against p, for the distances 3 to 11 with d rounds: a narrow band between two proved ends, each with a green check mark, down to 10⁻¹⁹ at p = 10⁻⁵, and samples between them](images/surface_memory-light.svg)

[One theorem for every p](certify.md#one-theorem-for-every-p)

Any [Stim](https://github.com/quantumlib/Stim) circuit, measured:

```python
import stim
from scalerqec import SI1000NoiseModel, logical_error_rate

circuit = stim.Circuit.generated("surface_code:rotated_memory_z", distance=5, rounds=5)
result = logical_error_rate(circuit, noise=SI1000NoiseModel(1e-4))
print(result)         # LER = 5.266e-07, 95 % interval [5.17e-07, 5.41e-07], and how it was found
result.diagnose()     # why it fails: an interactive page in a notebook
```

![A notebook: a diagnosis is typed and run, its page appears, and a slider shows how much better CX gates would help](images/diagnosis.gif)

::::{grid} 1 2 2 3
:gutter: 3

:::{grid-item-card} Programs with proofs
:link: one_example
:link-type: doc
A code, its circuit, the noise and a decoder, and the theorem about its logical error rate.
:::

:::{grid-item-card} Proved error rates
:link: certify
:link-type: doc
Lower and upper ends for surface codes and lattice surgery, checked by Lean.
:::

:::{grid-item-card} Learn it step by step
:link: tutorials/index
:link-type: doc
Nineteen short notebooks with pictures, from one surface code to a magic state factory.
:::

:::{grid-item-card} Repeat a paper
:link: reproductions
:link-type: doc
Published logical error rates: which have a proof, which are measured, and twenty notebooks that show how.
:::

:::{grid-item-card} See the program
:link: diagrams
:link-type: doc
Every theorem, code, circuit, noise model and decoder as a picture that answers the mouse.
:::

:::{grid-item-card} See why it fails
:link: diagnosis
:link-type: doc
Which noise matters, where on the chip, and which patterns of faults.
:::

:::{grid-item-card} Large codes and qLDPC codes
:link: scale
:link-type: doc
What works at which size, how long it takes, and what sets the limits.
:::

:::{grid-item-card} Logical operations
:link: logical
:link-type: doc
Lattice surgery, transversal gates and factories, and a check that the circuit does what the program says.
:::

:::{grid-item-card} Ask your own AI agent
:link: notebook_agent
:link-type: doc
Type a wish in your notebook. Your Claude Code or Codex writes the cells, runs them, and explains the results.
:::

:::{grid-item-card} For AI agents
:link: agents
:link-type: doc
A command line with JSON, an MCP server, and a skill with the whole workflow.
:::
::::

## Find your way

| You have | Call |
|---|---|
| a circuit | {func}`~scalerqec.auto.logical_error_rate` |
| a claim about its logical error rate, or a published number | {class}`~scalerqec.claims.Test`, which confirms or refutes it |
| a circuit that fails too often | {func}`~scalerqec.diagnosis.diagnose` |
| two designs | {func}`~scalerqec.comparison.compare` |
| a family of codes | {func}`~scalerqec.curves.sweep`, {func}`~scalerqec.thresholds.threshold` |
| published numbers, samples and proved ends | {class}`~scalerqec.summary.Summary`, one picture of all of them |
| check matrices, or the name of a code | {mod}`scalerqec.codes` |
| a logical circuit | {class}`~scalerqec.logical.Program` |
| a circuit with `if` and `while` | {func}`~scalerqec.feedback.program.dynamic` |
| a circuit, and what it has to do | {func}`~scalerqec.logicalq.program`, which proves it |
| a decoder, and what it promises | {func}`~scalerqec.decoder_language.decoder`, which says what is proved and what is checked by running |
| only the wish for samples | {class}`~scalerqec.sampling.CompiledDetectorSampler`, as in Stim |

```{toctree}
:hidden:
:caption: Get started

installation
tutorials/index
reproductions
```

```{toctree}
:hidden:
:caption: Programs with proofs

one_example
diagrams
language
noise
decoders
decoders_reference
claims
rules
certify
certify_reference
```

```{toctree}
:hidden:
:caption: Logical error rates

automatic
scale
rare_events
scurve
leakage
```

```{toctree}
:hidden:
:caption: Codes, noise and circuits

codes
noise_models
schemes
dynamic
logical
cultivation
qstabir_noise_and_schemes
```

```{toctree}
:hidden:
:caption: Understand and improve

diagnosis
diagnosis_reference
notebook_agent
agents
```

```{toctree}
:hidden:
:caption: One simulation, many noise strengths

scaler
profiles
general_noise_usage
gate_scaled_noise_example
toolbox
```

```{toctree}
:hidden:
:caption: Behind the numbers

how_it_works
speed
project/engine
project/proofs
accuracy_control
general_noise_math
general_noise_validation
```

```{toctree}
:hidden:
:caption: Reference

api/index
```

```{toctree}
:hidden:
:caption: Project

project/contributing
project/code_of_conduct
project/changelog
roadmap
```
