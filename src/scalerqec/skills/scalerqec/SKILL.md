---
name: scalerqec
description: Finds logical error rates (LER) of quantum error-correcting circuits, also far below 1e-9, explains why a circuit fails, and compares designs with an honest test. Use it for Stim circuits (.stim, .dem) and QEC codes when the user wants a logical error rate, a threshold or the code distance for a target, asks why a circuit, code, CNOT schedule or decoder performs badly, wants to choose between codes, syndrome-extraction schedules, decoders, noise budgets or post-selection, works on lattice surgery, magic state distillation or cultivation, or wants a test that a QEC circuit is right. Works through the command `scalerqec`, its MCP server, or Python.
---

# ScaLERQEC

It answers three questions about a quantum error-correcting circuit: how often does it fail, why, and which of two designs is better.

| Question | Command | MCP tool | Python |
|---|---|---|---|
| Is this the circuit that I mean? | `scalerqec check` | `check_circuit` | `protects`, `same_experiment` |
| How often does it fail? | `scalerqec ler` | `logical_error_rate` | `logical_error_rate` |
| Why does it fail? | `scalerqec diagnose` | `diagnose` | `diagnose` |
| More of this, and "what if"? | `scalerqec report` | `report` | `Diagnosis.what_if`, `.to_dict` |
| Which one is better, and why? | `scalerqec compare`, `--why` | `compare` | `compare` |
| How large must the code be? | `scalerqec sweep --target` | `sweep` | `sweep` |
| Below which noise do larger codes help? | `scalerqec threshold` | `threshold` | `threshold` |
| What is proved already? | `scalerqec proved` | `find_proved` | `proved.find("union find")` |
| How do I prove something? | `scalerqec lean` | `guide`, topic `proofs` | `@code`, `@program`, `@decoder`, `@theorem` |
| What does it look like? | `scalerqec diagram` | `draw_diagram` | `diagram(x)` |
| What codes are there? | `scalerqec codes`, `scalerqec circuit` | `list_codes`, `make_circuit` | `scalerqec.codes` |

All take the same source: a `.stim` or `.dem` file, or an expression such as `"surface_code(5)"` with `--rounds 5`. Add `--json` for output that a program reads. For the
people you work with, `--html FILE.html` writes an interactive page (`page=true` in the MCP tools), with nothing in it that is not in the JSON.
If the command is missing: `pip install "scalerqec[mcp]"`, or use `python -m scalerqec`.

## The loop

1. **Check** every circuit that you wrote or changed. It takes seconds, and saves you from optimizing the wrong thing.
   With `--code` it also says if the circuit has a smaller distance than the code, and which ancillas have their gates in a bad order.
2. **Diagnose** the design you have. Keep the details with `--save`.
3. **Change one thing** that the diagnosis points to: the order of the gates, the code, the decoder, the noise budget, the post-selection.
4. **Compare** old and new. Believe the verdict, not two numbers that look different.
   With `--why` it also says which noise makes the difference, and at which noise the order would change.
5. Repeat until the verdict says that nothing is better any more, or the target is reached. Confirm the winner with another `--seed`.

```bash
scalerqec circuit "surface_code(3)" --rounds 3 --noise SD6 --p 0.002 --save old.stim
scalerqec check old.stim --code "surface_code(3)"
scalerqec diagnose old.stim --seconds 20 --save old.json
scalerqec report old.json --section steps
scalerqec report old.json --what-if "CX=0.5,idle=0"
scalerqec compare old.stim "decoder=bposd; name=OSD" --seconds 20
scalerqec sweep "surface_code(d)" --sizes 3,5 --p 0.001,0.002 --noise SD6 --target 1e-9 --seconds 20
```

## Reading the answers

* **ler** is measured, and always comes with a 95 % interval, **low** to **high**. Say "measured": it is no proof, and neither end is a bound. Only a [theorem](references/proofs.md) is proved.
* **trust** is "good", "rough" (relative error above 30 %), "upper limit only" (no failure was seen: the rate is probably below **high**, which is also measured) or "check failed" (two methods disagree: do not use the number).
* **findings** in a diagnosis are the summary in sentences. Read them first.
* **power**: the LER follows the noise like p^power. A part of the noise with 40 % **share** has 40 % of this power: 10 % less of it makes the LER smaller by about 10 % x power x 0.4.
* **sizes**: how many faults a failure needs. They are left when all others are taken away, one by one. A circuit with distance D and a matching decoder needs at least D / 2.
* **verdict** in a comparison is the answer. If **best** is null, the measurements do not tell them apart, and **candidates** are the variants that can still be the best.
* **warnings** and **notes** are written for this case, and say what to do.

## Rules

* Name the noise model: `--noise SD6 --p 0.001` is the usual circuit-level noise. In Python, `p=0.001` alone is a weaker one (SID). Never compare across the two.
* With SI1000, add `--common-readout`: all ancillas are measured together. Otherwise the data qubits wait again and again, and the rate is several times too high.
* Use at least as many rounds as the distance.
* Do not rank designs by two separate runs of `ler`. Use `compare`.
* A rate per shot of different codes, or with different rounds, is not a comparison. `compare` then uses rates per round and observable.
* Tell the user the interval, the noise model, the decoder and the number of rounds with every number.

## More

Read these when you need them (`scalerqec skill NAME` prints them, and the MCP tool `guide` has them as topics):

* [diagnosis](references/diagnosis.md): what each part of a diagnosis means, and which change it suggests
* [design](references/design.md): how to write a gate schedule, a code, a noise model, a logical program, a decoder, post-selection
* [proofs](references/proofs.md): codes, circuits, noise and decoders that say what they promise, theorems about error rates, and the five steps for a case of your own
* [views](references/views.md): how to explain a proof, shorten what is shown of it, simplify it, and update it after a change
* [dynamic](references/dynamic.md): circuits that decide with `IF` and `WHILE` on their own results
* [statistics](references/statistics.md): honest comparisons, time budgets, tests in a pipeline
* [mistakes](references/mistakes.md): what agents get wrong most often. Read it before you report a result
* [fields](references/fields.md): all fields of the JSON answers, and the exit codes
* [notebook](references/notebook.md): everything from Python, with examples to copy. Read it when you write a notebook or a script
