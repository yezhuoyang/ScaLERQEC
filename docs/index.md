---
hide-toc: true
---

# ScaLERQEC

**Scalable, faster, and reliable testing of quantum error correction circuits.** ✅ [Verifiably correct](how_it_works.md#what-is-proved-and-what-is-only-tested): from Born's rule to the C code, the sampler is proved in Lean 4.

How often does your circuit fail, and why? ScaLERQEC finds the logical error rate of any
[Stim](https://github.com/quantumlib/Stim) circuit, also when it fails once in 10¹⁷ shots, checks the number with a second method, and shows what
causes the failures.

```bash
pip install scalerqec
```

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

:::{grid-item-card} Learn it step by step
:link: tutorials/index
:link-type: doc
Fifteen short notebooks with pictures, from one surface code to a magic state factory.
:::

:::{grid-item-card} Repeat a paper
:link: reproductions
:link-type: doc
Published logical error rates, measured again, and twenty notebooks that show how.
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
:caption: Logical error rates

automatic
claims
certify
certify_reference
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
language
noise
decoders
decoders_reference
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
