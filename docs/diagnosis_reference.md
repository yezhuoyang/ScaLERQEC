# Diagnoses in detail

How the numbers of [a diagnosis](diagnosis.md) are made, how to read them, and what is in the files.

## How to read a diagnosis

**The error budget** says which kind of noise the logical error rate depends on. Its rows are the kinds of noise: CX, readout, reset, idling and so on, or
the tags of the noise instructions in your own circuit (`DEPOLARIZE2[CZ](0.001) 0 1`). "idle during readout" is all noise of qubits that wait for the readout of others, also of those that have a gate in this time, as in SI1000. The number behind a row is a power: at 1.4, one percent less of this noise gives 1.4 percent fewer
logical errors. The share is its part of the sum. The sliders change the noise, and the logical error rate follows at once.

**Where it happens** is a map of the qubits. It shows four things. *Influence* is the share of the error budget that belongs to the noise of a qubit; pale means less than
twice its statistical error. *Decisive faults* counts the faults without which there would have been no failure. *Detectors* shows how often the detectors of a check
fire; point at a check to see how often they do in shots that fail. *Pairs* colours the lines between the qubits: how much depends on the noise that hits both of them, such as that of
their gate. A coupler that is worse than the others is seen there at once. The bars beside it show the rounds and the blocks of a program. Select one of them to see it on the map.

**How it fails** shows the patterns. Most faults in a failing shot are bystanders. They are taken away one after the other as long as the shot still
fails. What is left is a *core*: without any one of its faults, the decoder would have been right. The page lists the kinds of cores, and shows examples with their faults,
the detectors that fire, and when it happens. No fault of a core can be spared, but the same shot can contain a smaller set of faults that fails. Cores with fewer faults than half the distance of the code point to a circuit or a decoder that wastes distance.
The smallest logical error is there too: the fewest faults that change the logical outcome without any detector that fires. It shows where a better schedule or layout could gain distance.

**In words**, in the details at the end, are the findings. They say the most important of all this in sentences, and name a qubit, a pair of qubits, a round or a step only if it matters more than others like it beyond any chance.

## What the numbers mean

Faults of a kind k happen independently of each other, r_k times in a shot on average. Then the following holds exactly:

    d ln(LER) / d ln(r_k)  =  E[faults of kind k in a failing shot] - E[faults of kind k in a kept shot]

Without post-selection, the second term is r_k. This is the power in the error budget. The same holds for the noise of one qubit, one round, one step or one block. A fault on two qubits
counts half for each. So the parts add up to the whole, and nothing in the budget is a model or a fit. The tests compare it with exact derivatives of circuits
whose logical error rate is known as a polynomial.

**What if** some noise becomes f_k times as strong: every failing shot gets the weight of the product of f_k over its faults, and

    new LER / old LER  =  E[product of the f_k over the faults of a failing shot] * exp(-sum of r_k (f_k - 1)).

This is exact, too. The factor `change.factor` has the relative standard error `change.error`, and this is often small: it says how much *better* the changed design is. How *good* it is depends on the
old rate, too, which is known to 3 % if you ask for nothing else. So the new rate `change.ler` has its own 95 % interval, `change.low` to `change.high`, and its own error, `change.rel_err`, with both parts in
them.

A sample tells nothing about shots with many more faults than its own. The error of the factor allows for this, from the tail of the largest products, and a
change in which it is above 30 % is marked as unreliable. An example, a distance-5 surface code at p = 0.002 (SD6), compared with new simulations:

| Strength of all noise | What-if | 95 % interval | Error of the factor | Simulated |
|---|---|---|---|---|
| × 0.5 | 0.00029 | 0.00028 to 0.00031 | 0.8 % | 0.00029 |
| × 1.5 | 0.0068 | 0.0064 to 0.0072 | 0.9 % | 0.0069 |
| × 2 | 0.0153 | 0.014 to 0.017 | 5 % | 0.0152 |
| × 3 | 0.048 | 0.0048 to 0.47 | 117 %, marked as unreliable | 0.044 |

To be sure about a large step, simulate the changed noise. The decoder is not adapted in a what-if: one that knows the new noise could do better.

**Rare failures.** Where ordinary shots do not fail often enough, the failing shots come from the splitting method (see [rare_events.md](rare_events.md)). They have common ancestors, so the report
says how many independent ones they are worth: as many as would give the average number of faults with the same error. With fewer than 100, it says that its numbers are rough.

## Comparing designs

What is given to `compare` holds for all designs; a dictionary holds for one. `per={"A": 5, "B": 7}` divides the shots into rounds, logical qubits or whatever is the fair unit. If two designs
cannot be told apart, the first finding says so, and `result.clear` is false. If they can, the next one names the noise that comes with most of the additional failures: the kind whose part of the logical error rate, share ×
LER, differs most. The powers would not tell this, because a better code often follows every noise more steeply.

Without `decoder=`, ScaLERQEC chooses the decoder for each circuit, see [automatic.md](automatic.md#which-decoder). If the designs get different ones, a finding says so: then a part of the difference may
come from the decoders. Name one decoder for all to compare only the circuits.

## Curves and the size for a target

Each point is a call of `logical_error_rate`, which chooses the method. So the curves also go where failures are far too rare for ordinary shots. With `file`, a run that was interrupted goes on
where it ended. Use a new file for every family, noise and decoder: a file with points of another circuit is refused.

The size for a target comes from a line through ln(LER) against the size. That is a law of experience: beyond the measured sizes, the result is called extrapolated. Its error also contains how much
the result changes without the smallest size. For example, "size 23 (21.8 +- 0.6, 21.2 without the smallest size, extrapolated from sizes up to 7)" says that the line is bent. If it goes on
bending, the true value is on the side of the second number, and two to five times as far away. Two sizes cannot test the line at all, and the result says so.

## The pages

The page shows nothing that is not in the JSON file, so a program or an AI agent can read everything that a person can see. The charts can be saved as SVG files for papers and talks: point at a chart,
and select SVG in its corner. The file has the size, the colours and the key that the chart has on the screen. The pages work on a phone and with the keyboard alone.
`Diagnosis.load("x.json")` reads the JSON file again, and so do `Comparison.load`, `Curves.load` and `Threshold.load`. What-ifs still work then.

## The JSON files

`to_dict()` gives the same as `save("x.json")`. All rates and shares are plain numbers, not percentages. The names below stay; new ones may be added. Every file has its `format` and the `version` of
ScaLERQEC that wrote it.

### `"format": "scalerqec diagnosis 1"`

| Key | Content |
|---|---|
| `ler` | `value`, `low`, `high` (95 % interval), `method`, `kept` (share of the shots after post-selection, or null), `checks` and `warnings` in words |
| `experiment` | `event`, what the logical error rate is the probability of, `noise`, `decoder`, `postselect`, and the numbers of `qubits` (0 for an error model), `qubits_at_once` (in use at the same time, or null), `rounds`, `detectors`, `observables`, `faults_per_shot` |
| `sample` | `failures` in the sample, how many independent ones they are worth (`effective`), `method`, `cores` that were found, `seconds` |
| `text`, `findings` | the summary as `print` shows it, and the most important results in sentences |
| `power` | `value` and `error`: the logical error rate follows the strength of all noise with this power |
| `budget` | a list of the kinds of noise, the most important first. Each has `name`, `rate` (faults per shot), `power`, `error` (standard error of the power), `share`, `in_cores`, and `if`: `removed`, `halved` and `doubled`, each with `ler`, its 95 % interval `low` and `high`, `factor` and `error` (relative, of the factor) |
| `selection` | with post-selection: d ln(kept) / d ln(rate) for each kind of noise |
| `qubits` | for each qubit `id`, `x`, `y`, `role` ("data", "X check", "Z check", ...), and the numbers of a part as in `budget` |
| `rounds`, `steps`, `blocks` | the same for rounds, for the steps in a round, and for blocks of qubits (with their `qubits`) |
| `couplers` | the same for pairs of qubits that have noise together, with `name` such as "3-7" and `qubits` |
| `cells` | `[qubit, round, share]`: the parts of the faults in cores |
| `detectors` | for each detector `id`, `coordinates`, `qubits`, `round`, `rate` (how often it fires) and `in_failures` (how often in failing shots) |
| `observables` | for each observable, the part of the failures in which the answer of the decoder differs from its measured value |
| `sizes` | the part of the cores with so many faults |
| `patterns` | the kinds of cores, the most frequent first: `share` of the failures, `size`, `kinds` of noise, `observables` whose answer differs from the measured value in some of them, `distinct` sets that were seen, and `examples` with their `faults` (each with `kind`, `pauli`, `qubits`, `round`, `tick`, `line` of the circuit, and a `text`), `detectors`, the `observables` that differ, and `share` |
| `smallest` | the smallest logical error that was found that no detector notices: its `faults` and the `observables` that it flips. Null if there was no search (more than 200,000 places for faults, or a decoder that sees other errors than matching) |
| `links`, `layers`, `reweight` | which qubits have gates with each other, names for copies of the map if several detectors of an error model have the same place, and the sample for the sliders. Only the page needs them |

### `"format": "scalerqec comparison 1"`

`text`, the summary; `event`, what the logical error rates are the probabilities of; `clear`, whether the best design is better than the next one by more than chance; `findings`; `warnings`, the last ones of them; `kinds` of noise; `changes`, a list with `noise`, `factor` and the `best` design from this strength on; and `designs`, the best first, each with `name`, `per`, `ler` (value, low and high in the
unit of the comparison) and its whole `diagnosis`.

### `"format": "scalerqec curves 1"`

`unit` ("shot" or "round"); `target`, if there was one; `event`, what the logical error rates are the probabilities of; `findings`; `warnings`, the last ones of them: what nobody may overlook; `points` with `size`, `p`, `ler`, `low`, `high`, `method`, `shots`, `failures`, `kept`, `event`, `origin` (what was simulated: a checksum of the
circuit, the decoder and more) and `doubts` (for how many shots the decoder had no answer or broke a promise, in words); `trends` for each p with the `factor` by which the logical error rate falls if the size grows by 2 and its `error`, the line `start` + `slope` × size with its covariance
`spread`, the factor `scatter` in it for points that are no line, and the same `without_smallest` size; and `threshold`, null for a sweep, else with `p`, `error`, `nu`, `curve`, `chi2`, `freedom`,
`without_smallest` and, if there is none, the `reason`.

## Limits

- Circuits with leakage or T gates have logical error rates (see [leakage.md](leakage.md)), but no diagnosis yet.
- Decoders for quantum LDPC codes are slow, and the search for cores decodes each shot many times. Give such a diagnosis minutes, or several `workers`.
- Error models without a circuit (`.dem` files) have detectors on the map in place of qubits, because they do not say where a fault happens. Detectors at the same place, such as X checks and Z checks, get a map each.
