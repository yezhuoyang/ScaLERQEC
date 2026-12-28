# How to read a diagnosis

```bash
scalerqec diagnose "surface_code(5)" --rounds 5 --noise SI1000 --common-readout --p 0.002 --seconds 30 --save d5.json --html d5.html
scalerqec report d5.json --section patterns --limit 3
scalerqec report d5.json --what-if "readout=0.5"
```

The first command samples failing shots and takes them apart. `report` only reads the file, so ask as often as you like. The HTML page is for people.

## The parts

* **budget**: every kind of noise with its `rate` (faults per shot), its `power` and its `share`. The kinds are found from the circuit: CX, readout, reset, idle,
  "idle during readout". If noise instructions have tags, such as `DEPOLARIZE2[coupler](0.001) 3 7`, the tags are the kinds. So tag what you want to tell apart.
* **power**: d ln(LER) / d ln(rate). All shares add up to the whole power. At low noise this is about (D + 1) / 2 for a circuit of distance D.
* **factor_if_halved**: the LER is multiplied by this if only this kind of noise is halved. It is exact up to sampling, not a linear guess.
* **share against rate**: `power / rate` is the harm per fault. A kind with a small rate and a large share sits at a bad place.
* **core**: most faults in a failing shot are bystanders. They are taken away one by one as long as the shot fails, and what is left is the core. None of its faults can be spared, but the same shot can contain
  a smaller set that fails. `sizes`, `patterns` and `in_cores` count cores.
* **patterns**: kinds of cores, with examples: `CX (round 2, step 14): YY on qubits 10, 2` is the error YY after the CX on these two qubits in time step 14. `lines` are the
  numbers of the instructions in the circuit without loops, from 0. `detectors` are those that fire.
* **steps**: the time steps of a round. A step that matters much more than others with the same gates is a hint at the order of the gates.
* **qubits**, **couplers**, **blocks**: where the harm is. `couplers` are pairs of qubits, for the noise of the gates between them, and `blocks` the parts of a logical program: memory blocks and surgeries.
  The findings name a qubit, a pair, a round or a step only if it matters more than others like it beyond any chance.
* **detectors**: `rate` in all shots, `in_failures` in failing ones.
* **selection**: with post-selection, how much of the losses each kind of noise causes.

## What you see, and what to try

| You see | It means | Try |
|---|---|---|
| `sizes` begins below (d + 1) / 2 for a code of distance d, and `check` says that the circuit has a smaller distance than the code | faults on ancillas spread along a logical operator ("hook errors") | look at `report --section smallest`: which gates make the chain? Then another order of these gates, see design. The CX faults in `patterns` name the ancillas |
| `sizes` begins below D / 2 although the circuit has the distance D | the decoder is wrong about sets of faults that could be corrected | `--decoder bposd` or `correlated`; look at the warnings of `check` |
| size 1 in `sizes` | one fault is enough: a missing detector, a wrong observable, or the wrong decoder | `check --code ...`, which writes the missing `DETECTOR` lines |
| "idle" or "idle during readout" leads | qubits wait too long | a schedule with fewer steps; readout of all ancillas at once if waiting costs most then (`--common-readout`), or the opposite |
| "readout" leads | outcomes are unreliable, not the data | more rounds, better readout. Compare for the same number of rounds |
| the first or last of `rounds` has much more than the middle | you see the ends of the experiment, not the memory | more rounds, or perfect ends: `memory(5, ideal="start end")` |
| power is near 1, or far below (D + 1) / 2 | the noise is near the threshold, where a larger code hardly helps | `threshold`; first reduce the noise |
| one observable fails much more often than others | the code or the schedule treats X and Z, or the logical qubits, differently | a rectangular patch `surface_code(3, 5)`, another basis, other logical operators |
| a few qubits have far more influence | they have more gates, or sit where patterns meet | better qubits there, or another layout |
| one pair in `couplers` has several times the influence of the others | its gate has more noise, or it sits in a bad place of the schedule | a better gate there, or an order of the gates in which its errors do not spread |
| no single kind has much more than its part of the rate | the design is balanced | a larger code or a better decoder rather than one better gate |

A budget belongs to one strength of the noise. What dominates at p = 0.003 need not dominate at p = 0.0003, so diagnose near the noise that you care about.

## What if

`--what-if "CX=0.5,idle=0"` gives the LER if CX faults were half as frequent and idle ones gone. The decoder stays the one for the old noise; one that is made
for the new noise is a little better. The LER comes with its 95 % interval. The factor against now has an error of its own, which is often much smaller, because it does not depend on how well the LER is known now. `noise=0.5` is all noise at once. If the answer has `"reliable": false`, run the changed noise itself. To decide which noise to improve first, take the effort
into account: ask for the improvement that is possible for each source, not for a factor of 2 for all.

## An example

Which noise of the memory `bicycle_code('[[72,12,6]]')` should become better first, for 6 rounds of SI1000 at p = 0.002?

1. `diagnose`: the rate is 0.0084. CX has 47 % of the budget and readout 31 %, so better CX gates seem to be the answer. But there is also a warning: qubits have gates while others are read out, which
   costs them extra noise, and `common_readout=True` avoids it.
2. One `compare` with all ideas: 0.0086 as it is, 0.0049 with half the noise of the CX gates, 0.0045 with half the readout errors, and 0.0028 with `common_readout=True`. The change that costs
   nothing is the best one, and this difference is more than chance.
3. `diagnose` again, now with the new circuit: the budget is another one. Readout has 49 % and CX 34 %. The what-if says 0.36 times the rate for half the readout errors, and 0.46 for half the CX errors.
4. `compare` with the changed noise confirms it: 0.36 and 0.49. So the readout comes first.

Three lessons: read the warnings, try what is free before you ask for better hardware, and diagnose again after every change.
